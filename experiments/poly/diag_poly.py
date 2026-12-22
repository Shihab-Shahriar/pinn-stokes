#!/usr/bin/env python3
"""Many-body diagonal (self-block) correction for spheres of unequal radii: cache -> train (src/poly/diag.py).

    python experiments/poly/diag_poly.py cache --data data/poly_v1 data/poly_v2_train --mono-v2 data/multibody_v2 \
        --two-body experiments/runs_poly/2b_L10_h32x2 --out data/poly_diag_cache.npz
    python experiments/poly/diag_poly.py train --cache data/poly_diag_cache.npz --name <name>

cache: one row per sphere (every sphere of a full-matrix configuration, the source spheres of a column-sampled
       one): features (diag.self_rows) and the dimensionless residual block
       B = (sym(M_tt) - M2b_tt) / block_scale(a_t), M2b_tt = isolated sphere + the two-body self terms of the
       pairs inside the pair cutoff, as the operator sums them.  Split by configuration (every 10th validates).
train: L1 over the 36 entries of B, AdamW + one-cycle, fp32 on the GPU.  Reports the share of the diagonal
       residual left, by size ratio.
Evaluate with experiments/poly/eval_n200.py --diag experiments/runs_poly/diag_<name>.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path = [p for p in sys.path if p != str(ROOT)]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from experiments.poly.nbody_poly import RUNS, iter_configs, iter_mono_v2  # noqa: E402
from src.poly import diag as dg  # noqa: E402
from src.poly import nbody as nb  # noqa: E402
from src.poly.operator import load_two_body  # noqa: E402


def cmd_cache(args):
    dev = "cuda"
    tb = load_two_body(args.two_body)
    stream = itertools.chain.from_iterable(iter_configs(d, sampled=True) for d in args.data)
    if args.mono_v2 is not None:
        stream = itertools.chain(stream, iter_mono_v2(args.mono_v2, args.mono_stride))
    Xs, Ys, cfg, lam, rel, nP = [], [], [], [], [], []
    t0 = time.time()
    for c, (meta, pos, a, M) in enumerate(stream):
        pos, a = torch.as_tensor(pos, dtype=torch.float64, device=dev), torch.as_tensor(a, dtype=torch.float64, device=dev)
        P = len(a)
        with torch.no_grad():
            M2 = nb.two_body_matrix(pos, a, tb)[0].reshape(P, 6, P, 6)
            if isinstance(M, tuple):
                t = torch.as_tensor(M[0], dtype=torch.long, device=dev)
                Mc4 = torch.as_tensor(M[1], dtype=torch.float64, device=dev).reshape(P, 6, len(t), 6)
                Mtt = Mc4[t, :, torch.arange(len(t), device=dev), :]
            else:
                t = torch.arange(P, device=dev)
                Mtt = torch.as_tensor(M, dtype=torch.float64, device=dev).reshape(P, 6, P, 6)[t, :, t, :]
            R = 0.5 * (Mtt + Mtt.transpose(1, 2)) - M2[t, :, t, :]
            step = max(16, int(2.0e5 / P))
            X = torch.cat([dg.self_rows(pos, a, t[k:k + step]) for k in range(0, len(t), step)])
            B = R / nb.block_scale(a[t])
        Xs.append(X.float().cpu().numpy()); Ys.append(B.reshape(-1, 36).float().cpu().numpy())
        cfg.append(np.full(len(t), c)); lam.append(np.full(len(t), meta["lam"]))
        nP.append(np.full(len(t), len(a)))
        rel.append((a[t] / a.min()).cpu().numpy())
    X, Y = np.concatenate(Xs), np.concatenate(Ys)
    del Xs, Ys
    lamv = np.concatenate(lam)
    np.savez(args.out, X=X, Y=Y, cfg=np.concatenate(cfg), lam=lamv, a_rel=np.concatenate(rel), P=np.concatenate(nP),
             two_body=str(args.two_body))
    print(f"[diag cache] {c + 1} configs, {len(X)} spheres -> {args.out}  ({time.time() - t0:.0f}s)")
    for l in np.unique(lamv):
        m = lamv == l
        print(f"  lam {l:g}: {m.sum()} spheres, mean |B| {np.abs(Y[m]).mean():.5f}")


def cmd_train(args):
    dev = "cuda"
    torch.manual_seed(args.seed)
    Xtr, Ytr, Xva, Yva, lam_va, bases = [], [], [], [], [], set()
    for f in args.cache:
        z = np.load(f)
        keep = z["lam"] <= args.lam_max + 1e-9
        if args.p_max is not None and "P" in z.files:
            keep &= z["P"] <= args.p_max
        val = (z["cfg"][keep] % 10) == 0
        X, Y = z["X"][keep], z["Y"][keep]
        Xtr.append(torch.as_tensor(X[~val])); Ytr.append(torch.as_tensor(Y[~val]))
        Xva.append(torch.as_tensor(X[val])); Yva.append(torch.as_tensor(Y[val]))
        lam_va.append(z["lam"][keep][val])
        bases.add(Path(str(z["two_body"])).name)
        del X, Y, z
    assert len(bases) == 1, f"caches built on different two-body nets: {bases}"
    Xtr, Ytr, Xva, Yva = (torch.cat(v).to(dev) for v in (Xtr, Ytr, Xva, Yva))
    lam_va = np.concatenate(lam_va)
    model = dg.PolySelf(channels=args.channels, hidden=tuple(args.hidden)).to(dev)
    model.fit_normalisation(Xtr[torch.randperm(len(Xtr), device=dev)[:200000]])
    print(f"[diag train] {args.name}: {len(Xtr)} train / {len(Xva)} val spheres, n_in {model.n_in}, n_coef {model.n_coef}, "
          f"{sum(p.numel() for p in model.parameters())} parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * (len(Xtr) // args.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)

    def evaluate():
        model.eval()
        with torch.no_grad():
            P = torch.cat([model(Xva[k:k + 16384]).reshape(-1, 36) for k in range(0, len(Xva), 16384)])
        model.train()
        out = {"l1": float((P - Yva).abs().mean()), "l1_base": float(Yva.abs().mean())}
        for l in np.unique(lam_va):
            m = torch.as_tensor(lam_va == l, device=dev)
            out[f"resid_left_L{l:g}"] = float((P[m] - Yva[m]).norm() / Yva[m].norm())
        return out
    t0 = time.time()
    for ep in range(args.epochs):
        perm = torch.randperm(len(Xtr), device=dev)
        tot = 0.0
        for k in range(0, len(Xtr), args.batch):
            idx = perm[k:k + args.batch]
            loss = (model(Xtr[idx]).reshape(-1, 36) - Ytr[idx]).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss) * len(idx)
        if ep % 10 == 9 or ep == args.epochs - 1:
            ev = evaluate()
            print(f"ep {ep + 1:3d} train {tot / len(Xtr):.6f} val {ev['l1']:.6f} (base {ev['l1_base']:.6f}) "
                  + " ".join(f"{k[11:]}:{v:.3f}" for k, v in ev.items() if k.startswith("resid")) + f" {time.time() - t0:.0f}s", flush=True)
    out = RUNS / f"diag_{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.wt")
    (out / "model.json").write_text(json.dumps(dict(
        channels=list(args.channels), hidden=list(args.hidden), cut=dg.CUT, lam_max=args.lam_max, two_body=bases.pop(),
        cache=[str(f) for f in args.cache], n_train=len(Xtr), epochs=args.epochs, seed=args.seed, **evaluate()), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--data", type=Path, nargs="*", default=[], help="datasets of src/poly/dataset.py")
    c.add_argument("--mono-v2", type=Path, default=None, help="equal-sphere dataset root, read as ratio-1 configurations")
    c.add_argument("--mono-stride", type=int, default=1)
    c.add_argument("--two-body", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("train")
    t.add_argument("--cache", type=Path, nargs="+", required=True)
    t.add_argument("--name", required=True)
    t.add_argument("--channels", nargs="+", default=["sat1", "sat3"])
    t.add_argument("--hidden", type=int, nargs="+", default=[128, 64, 128, 64])
    t.add_argument("--lam-max", type=float, default=99.0)
    t.add_argument("--p-max", type=int, default=None, help="only the spheres of configurations of at most this many spheres")
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--batch", type=int, default=2048)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--wd", type=float, default=1e-5)
    t.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"cache": cmd_cache, "train": cmd_train}[args.cmd](args)


if __name__ == "__main__":
    main()
