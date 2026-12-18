#!/usr/bin/env python3
"""Polydisperse n-body pair correction: cache -> train -> eval (src/poly/nbody.py, data from src/poly/dataset.py).

    python experiments/poly/nbody_poly.py cache --data data/poly_v1 --two-body experiments/runs_poly/2b_L4_h64x3
    python experiments/poly/nbody_poly.py cache --data data/poly_v1 data/poly_v1_hi_train --two-body ... --out ...
    python experiments/poly/nbody_poly.py train --cache data/poly_v1_cache.npz --name sat13 --channels sat1 sat3
    python experiments/poly/nbody_poly.py eval  --data data/poly_v1_test --two-body ... --models sat13 ...

cache: one row per unordered near pair (s = d/abar <= 8): features (nbody.pair_rows) and the dimensionless
       residual block B = (0.5 (M_ts + M_st^T) - M2b_ts) / block_scale(abar), with the two-body net as the operator
       evaluates it.  Split by configuration (every 10th is validation).
train: L1 over the 36 entries of B, AdamW + cosine, fp32 on the GPU.
eval:  dense operators RPY / two-body / two-body + n-body against the MFS matrix of held-out configurations.
       Error = || S (M_op - M) S ||_F / || S M S ||_F with S_i = [sqrt(6 pi a_i), sqrt(8 pi a_i^3)], i.e. the rms
       velocity error for random wrenches when every particle's velocity is measured in its own isolated-sphere
       units; also per species (rows of the small / large half) and relative to the interaction part S M S - I.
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

from src.poly import nbody as nb  # noqa: E402
from src.poly.models import TwoBodyPoly  # noqa: E402

RUNS = Path("experiments/runs_poly")


def load_two_body(run: Path, dtype=torch.float64, device="cuda") -> TwoBodyPoly:
    meta = json.loads((run / "model.json").read_text())
    m = TwoBodyPoly(meta["hidden"], meta["depth"])
    m.load_state_dict(torch.load(run / "model.wt"))
    return m.to(device=device, dtype=dtype).eval()


def iter_configs(data: Path):
    for d in sorted(p for p in data.iterdir() if p.is_dir()):
        for f in sorted(d.glob("shard_*.npz")):
            z = np.load(f)
            meta = json.loads(str(z["meta"]))
            for k in range(len(z["pos"])):
                yield meta, z["pos"][k], z["radii"][k], z["M"][k]


def cmd_cache(args):
    dev = "cuda"
    tb = load_two_body(args.two_body)
    Xs, Ys, cfg, lam, fam = [], [], [], [], []
    t0 = time.time()
    for c, (meta, pos, a, M) in enumerate(itertools.chain.from_iterable(iter_configs(d) for d in args.data)):
        pos, a = torch.as_tensor(pos, dtype=torch.float64, device=dev), torch.as_tensor(a, dtype=torch.float64, device=dev)
        P = len(a)
        Mt = torch.as_tensor(M, dtype=torch.float64, device=dev).reshape(P, 6, P, 6)
        with torch.no_grad():
            _, ni, nj, Kc = nb.two_body_matrix(pos, a, tb)
            if len(ni) == 0:
                continue
            X = nb.pair_rows(pos, a, ni, nj, centre_bands=args.centre_bands)
            R = 0.5 * (Mt[ni, :, nj, :] + Mt[nj, :, ni, :].transpose(1, 2)) - Kc
            B = R / nb.block_scale(X[:, 5])
        Xs.append(X.float().cpu()); Ys.append(B.reshape(-1, 36).float().cpu())
        cfg.append(np.full(len(ni), c)); lam.append(np.full(len(ni), meta["lam"])); fam.append(np.full(len(ni), meta["family"] == "box"))
    X, Y = torch.cat(Xs).numpy(), torch.cat(Ys).numpy()
    np.savez(args.out, X=X, Y=Y, cfg=np.concatenate(cfg), lam=np.concatenate(lam), box=np.concatenate(fam),
             two_body=str(args.two_body))
    print(f"[cache] {c + 1} configs, {len(X)} pairs -> {args.out}  ({time.time() - t0:.0f}s)")
    lamv = np.concatenate(lam)
    for l in np.unique(lamv):
        m = lamv == l
        print(f"  lam {l:g}: {m.sum()} pairs, mean |B| {np.abs(Y[m]).mean():.4f}")


def cmd_train(args):
    dev = "cuda"
    torch.manual_seed(args.seed)
    z = np.load(args.cache)
    keep = z["lam"] <= args.lam_max + 1e-9
    X, Y, cfg = z["X"][keep], z["Y"][keep], z["cfg"][keep]
    val = (cfg % 10) == 0
    Xtr, Ytr = torch.as_tensor(X[~val], device=dev), torch.as_tensor(Y[~val], device=dev)
    Xva, Yva = torch.as_tensor(X[val], device=dev), torch.as_tensor(Y[val], device=dev)
    lam_va = z["lam"][keep][val]
    model = nb.PolyMoments(channels=args.channels, use_beta=not args.no_beta).to(dev)
    model.fit_normalisation(Xtr[torch.randperm(len(Xtr), device=dev)[:200000]])
    print(f"[train] {args.name}: {len(Xtr)} train / {len(Xva)} val pairs, n_in {model.n_in}, n_coef {model.n_coef}, "
          f"{sum(p.numel() for p in model.parameters())} parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * (len(Xtr) // args.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)

    def evaluate():
        model.eval()
        with torch.no_grad():
            P = torch.cat([model(Xva[k:k + 16384]).reshape(-1, 36) for k in range(0, len(Xva), 16384)])
        model.train()
        out = {"l1": float((P - Yva).abs().mean()), "l1_2b": float(Yva.abs().mean())}
        for l in np.unique(lam_va):
            m = torch.as_tensor(lam_va == l, device=dev)
            # fraction of the residual removed, by size ratio (Frobenius)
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
            print(f"ep {ep + 1:3d} train {tot / len(Xtr):.5f} val {ev['l1']:.5f} (2b {ev['l1_2b']:.5f}) "
                  + " ".join(f"{k[11:]}:{v:.3f}" for k, v in ev.items() if k.startswith("resid")) + f" {time.time() - t0:.0f}s", flush=True)
    out = RUNS / f"nb_{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.wt")
    (out / "model.json").write_text(json.dumps(dict(channels=list(args.channels), use_beta=not args.no_beta, lam_max=args.lam_max,
                                                    cache=str(args.cache), epochs=args.epochs, **evaluate()), indent=1))


def load_nbody(name: str):
    run = RUNS / f"nb_{name}"
    meta = json.loads((run / "model.json").read_text())
    m = nb.PolyMoments(channels=meta["channels"], use_beta=meta["use_beta"])
    m.load_state_dict(torch.load(run / "model.wt"))
    return m.cuda().double().eval()


def metrics(Mop, M, a):
    S = nb.scale_matrix(a)
    T = S[:, None] * M * S[None, :]
    E = S[:, None] * (Mop - M) * S[None, :]
    P = len(a)
    small = (a <= a.median()).repeat_interleave(6)
    if small.all():
        small = torch.arange(6 * P, device=a.device) < 3 * P       # monodisperse: arbitrary halves
    tt = (torch.arange(6 * P, device=a.device) % 6) < 3
    I = torch.eye(6 * P, dtype=M.dtype, device=M.device)
    r = lambda x, y: float(x.norm() / y.norm())  # noqa: E731
    return dict(total=r(E, T), inter=r(E, T - I), tt=r(E[tt][:, tt], T[tt][:, tt]), small=r(E[small], T[small]),
                large=r(E[~small], T[~small]))


def cmd_eval(args):
    dev = "cuda"
    tb = load_two_body(args.two_body)
    models = {n: load_nbody(n) for n in args.models}
    rows = {}
    for meta, pos, a, M in iter_configs(args.data):
        pos, a = torch.as_tensor(pos, dtype=torch.float64, device=dev), torch.as_tensor(a, dtype=torch.float64, device=dev)
        Mt = torch.as_tensor(M, dtype=torch.float64, device=dev)
        Mt = 0.5 * (Mt + Mt.T)
        P = len(a)
        key = (meta["lam"], meta["dist"], meta["param"], meta["P"])
        res = rows.setdefault(key, {})
        with torch.no_grad():
            Mrpy = nb.two_body_matrix(pos, a, None)[0]
            M2, ni, nj, _ = nb.two_body_matrix(pos, a, tb)
            res.setdefault("rpy", []).append(metrics(Mrpy, Mt, a))
            res.setdefault("2b", []).append(metrics(M2, Mt, a))
            X = nb.pair_rows(pos, a, ni, nj)
            for n, m in models.items():
                D = m(X) * nb.block_scale(X[:, 5])
                Mn = M2.reshape(P, 6, P, 6).clone()
                Mn[ni, :, nj, :] += D
                Mn[nj, :, ni, :] += D.transpose(1, 2)
                res.setdefault(n, []).append(metrics(Mn.reshape(6 * P, 6 * P), Mt, a))
    ops = ["rpy", "2b"] + list(models)
    out = []
    for metric in ("total", "inter", "tt", "small", "large"):
        print(f"\n== {metric} error, % (mean over configurations) ==")
        print(f"{'lam':>4} {'dist':>5} {'phi':>5} {'P':>3} " + " ".join(f"{o:>10}" for o in ops))
        for key in sorted(rows):
            vals = [100 * np.mean([m[metric] for m in rows[key][o]]) for o in ops]
            print(f"{key[0]:4g} {key[1]:>5} {key[2]:5g} {key[3]:3d} " + " ".join(f"{v:10.2f}" for v in vals))
            out.append(dict(metric=metric, lam=key[0], dist=key[1], phi=key[2], P=key[3], n=len(rows[key]["rpy"]),
                            **{o: v for o, v in zip(ops, vals)}))
    if args.out:
        import csv
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader(); w.writerows(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--data", type=Path, nargs="+", default=[Path("data/poly_v1")], help="one or more datasets")
    c.add_argument("--two-body", type=Path, required=True)
    c.add_argument("--out", type=Path, default=Path("data/poly_v1_cache.npz"))
    c.add_argument("--centre-bands", action="store_true")
    t = sub.add_parser("train")
    t.add_argument("--cache", type=Path, default=Path("data/poly_v1_cache.npz"))
    t.add_argument("--name", required=True)
    t.add_argument("--channels", nargs="+", default=["sat1", "sat3"])
    t.add_argument("--no-beta", action="store_true")
    t.add_argument("--lam-max", type=float, default=99.0, help="train only on configurations up to this ratio")
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--batch", type=int, default=2048)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--wd", type=float, default=1e-5)
    t.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("--data", type=Path, default=Path("data/poly_v1_test"))
    e.add_argument("--two-body", type=Path, required=True)
    e.add_argument("--models", nargs="*", default=[])
    e.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    {"cache": cmd_cache, "train": cmd_train, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
