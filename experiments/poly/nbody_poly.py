#!/usr/bin/env python3
"""Polydisperse n-body pair correction: cache -> train -> eval (src/poly/nbody.py, data from src/poly/dataset.py).

    python experiments/poly/nbody_poly.py cache --data data/poly_v1 --two-body experiments/runs_poly/2b_L4_h64x3
    python experiments/poly/nbody_poly.py cache --data data/poly_v1 data/poly_v1_hi_train --two-body ... --out ...
    python experiments/poly/nbody_poly.py train --cache data/poly_v1_cache.npz --name sat13 --channels sat1 sat3
    python experiments/poly/nbody_poly.py eval  --data data/poly_v1_test --two-body ... --models sat13 ...

cache: one row per unordered near pair (s = d/abar <= 8): features (nbody.pair_rows) and the dimensionless
       residual block B = (0.5 (M_ts + M_st^T) - M2b_ts) / block_scale(abar), with the two-body net as the operator
       evaluates it.  Split by configuration (every 10th is validation).  Column-sampled shards (dataset.py
       plan train_big) give the pairs that contain a source sphere, from that sphere's columns (M_st = M_ts^T).
       --mono-v2 data/multibody_v2 [--mono-stride k] reads the equal-sphere dataset as ratio-1 configurations.
train: L1 over the 36 entries of B, AdamW + cosine, fp32 on the GPU; --cache takes several caches.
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

RUNS = Path("experiments/runs_poly")


from src.poly.operator import load_pair_model, load_two_body  # noqa: E402,F401


def iter_configs(data: Path, sampled: bool = False):
    """(meta, pos, radii, M) per configuration of a dataset of full matrices; with sampled=True also the
    column-sampled shards, as (meta, pos, radii, (src, Mc))."""
    for d in sorted(p for p in data.iterdir() if p.is_dir()):
        for f in sorted(d.glob("shard_*.npz")):
            z = np.load(f)
            meta = json.loads(str(z["meta"]))
            if "M" not in z.files:
                if sampled:
                    for k in range(len(z["pos"])):
                        yield meta, z["pos"][k], z["radii"][k], (z["src"][k], z["Mc"][k])
                continue
            for k in range(len(z["pos"])):
                yield meta, z["pos"][k], z["radii"][k], z["M"][k]


def iter_mono_v2(root: Path, stride: int = 1):
    """The equal-sphere dataset (src/create_dataset_multibody_v2.py) as ratio-1 configurations: every stride-th
    one, counted over the sorted shards.  Reads each shard once (nbody_features.iter_multibody_v2_configs
    re-reads the shard for every configuration)."""
    import glob
    c = 0
    for f in sorted(glob.glob(f"{root}/**/shard_*.npz", recursive=True)):
        d = np.load(f)
        meta = json.loads(str(d["meta"]))
        n = d["positions"].shape[0]
        pick = [i for i in range(n) if (c + i) % stride == 0]
        c += n
        if not pick:
            continue
        pos, M = d["positions"], d["M"]
        fam = "box" if meta["family"] in ("uniform", "lattice") else meta["family"]
        for i in pick:
            yield dict(lam=1.0, family=fam, dist="mono", P=int(meta["P"])), pos[i].astype(np.float64), \
                np.ones(pos.shape[1]), M[i].astype(np.float64)


def sampled_residual(Mc, src, ni, nj, Kc, P):
    """Residual blocks of the near pairs (ni < nj) that contain a source, from the columns Mc (6P, 6S) of the
    sources src: M_ij directly when j is a source, as M_ji^T when only i is, the mean when both are."""
    dev = Kc.device
    S = len(src)
    Mc4 = torch.as_tensor(Mc, dtype=torch.float64, device=dev).reshape(P, 6, S, 6)
    col = torch.full((P,), -1, dtype=torch.long, device=dev)
    col[torch.as_tensor(src, dtype=torch.long, device=dev)] = torch.arange(S, device=dev)
    ki, kj = col[ni], col[nj]
    keep = (ki >= 0) | (kj >= 0)
    ni, nj, ki, kj, Kc = ni[keep], nj[keep], ki[keep], kj[keep], Kc[keep]
    A = Mc4[ni, :, kj.clamp_min(0), :]                          # M_ij (valid where kj >= 0)
    Bt = Mc4[nj, :, ki.clamp_min(0), :].transpose(1, 2)         # M_ji^T (valid where ki >= 0)
    wi, wj = (ki >= 0).double()[:, None, None], (kj >= 0).double()[:, None, None]
    return ni, nj, (wj * A + wi * Bt) / (wi + wj) - Kc


def cmd_cache(args):
    dev = "cuda"
    tb = load_two_body(args.two_body)
    Xs, Ys, cfg, lam, fam = [], [], [], [], []
    t0 = time.time()
    stream = itertools.chain.from_iterable(iter_configs(d, sampled=True) for d in args.data)
    if args.mono_v2 is not None:
        stream = itertools.chain(stream, iter_mono_v2(args.mono_v2, args.mono_stride))
    Pn = []
    for c, (meta, pos, a, M) in enumerate(stream):
        pos, a = torch.as_tensor(pos, dtype=torch.float64, device=dev), torch.as_tensor(a, dtype=torch.float64, device=dev)
        P = len(a)
        with torch.no_grad():
            _, ni, nj, Kc = nb.two_body_matrix(pos, a, tb)
            if isinstance(M, tuple):
                ni, nj, R = sampled_residual(M[1], M[0], ni, nj, Kc, P)
            else:
                Mt = torch.as_tensor(M, dtype=torch.float64, device=dev).reshape(P, 6, P, 6)
                R = 0.5 * (Mt[ni, :, nj, :] + Mt[nj, :, ni, :].transpose(1, 2)) - Kc
            if len(ni) == 0:
                continue
            step = max(16, int(2.0e5 / P))
            X = torch.cat([nb.pair_rows(pos, a, ni[k:k + step], nj[k:k + step], centre_bands=args.centre_bands)
                           for k in range(0, len(ni), step)])
            B = R / nb.block_scale(X[:, 5])
        Xs.append(X.float().cpu().numpy()); Ys.append(B.reshape(-1, 36).float().cpu().numpy())
        cfg.append(np.full(len(ni), c)); lam.append(np.full(len(ni), meta["lam"])); fam.append(np.full(len(ni), meta["family"] == "box"))
        Pn.append(np.full(len(ni), P))
        if c % 2000 == 1999:
            print(f"[cache] {c + 1} configs, {sum(len(x) for x in Xs)} pairs ({time.time() - t0:.0f}s)", flush=True)
    X, Y = np.concatenate(Xs), np.concatenate(Ys)
    del Xs, Ys
    np.savez(args.out, X=X, Y=Y, cfg=np.concatenate(cfg), lam=np.concatenate(lam), box=np.concatenate(fam),
             P=np.concatenate(Pn), two_body=str(args.two_body))
    print(f"[cache] {c + 1} configs, {len(X)} pairs -> {args.out}  ({time.time() - t0:.0f}s)")
    lamv = np.concatenate(lam)
    for l in np.unique(lamv):
        m = lamv == l
        print(f"  lam {l:g}: {m.sum()} pairs, mean |B| {np.abs(Y[m]).mean():.4f}")


def cmd_train(args):
    dev = "cuda"
    torch.manual_seed(args.seed)
    Xtr, Ytr, Xva, Yva, lam_va, bases = [], [], [], [], [], set()
    for f in args.cache:                                   # split by configuration, cache by cache
        z = np.load(f)
        keep = z["lam"] <= args.lam_max + 1e-9
        if args.p_max is not None and "P" in z.files:      # caches without P are of the early plans, at most 32 spheres
            keep &= z["P"] <= args.p_max
        val = (z["cfg"] % 10) == 0
        tr, va = torch.as_tensor(keep & ~val, device=dev), torch.as_tensor(keep & val, device=dev)
        for key, a_tr, a_va in (("X", Xtr, Xva), ("Y", Ytr, Yva)):   # one array at a time, masked on the GPU:
            t = torch.as_tensor(z[key]).to(dev)                      # host memory holds a single copy of a cache
            a_tr.append(t[tr]); a_va.append(t[va])
            del t
        lam_va.append(z["lam"][keep & val])
        bases.add(Path(str(z["two_body"])).name)
        del z
    assert len(bases) == 1, f"caches built on different two-body nets: {bases}"
    Xtr, Ytr, Xva, Yva = (torch.cat(v) for v in (Xtr, Ytr, Xva, Yva))
    torch.cuda.empty_cache()
    lam_va = np.concatenate(lam_va)
    model = nb.PolyMoments(channels=args.channels, use_beta=not args.no_beta, hidden=tuple(args.hidden)).to(dev)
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
    (out / "model.json").write_text(json.dumps(dict(
        channels=list(args.channels), use_beta=not args.no_beta, hidden=list(args.hidden), lam_max=args.lam_max,
        two_body=bases.pop(), cache=[str(f) for f in args.cache], n_train=len(Xtr), epochs=args.epochs,
        seed=args.seed, **evaluate()), indent=1))


def load_nbody(name: str):
    return load_pair_model(RUNS / f"nb_{name}")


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
    c.add_argument("--data", type=Path, nargs="*", default=[Path("data/poly_v1")], help="datasets (none: only --mono-v2)")
    c.add_argument("--two-body", type=Path, required=True)
    c.add_argument("--out", type=Path, default=Path("data/poly_v1_cache.npz"))
    c.add_argument("--centre-bands", action="store_true")
    c.add_argument("--mono-v2", type=Path, default=None, help="equal-sphere dataset root, read as ratio-1 configurations")
    c.add_argument("--mono-stride", type=int, default=1, help="every k-th configuration of --mono-v2")
    t = sub.add_parser("train")
    t.add_argument("--cache", type=Path, nargs="+", default=[Path("data/poly_v1_cache.npz")])
    t.add_argument("--hidden", type=int, nargs="+", default=[128, 64, 128, 64])
    t.add_argument("--p-max", type=int, default=None, help="only the pairs of configurations of at most this many spheres")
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
