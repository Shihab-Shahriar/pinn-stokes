#!/usr/bin/env python3
"""Accuracy of the unequal-sphere operator (src/poly/operator.py) in the protocol of the paper's equal-sphere
accuracy panel: N = 200 spheres in a random box, one random forcing per configuration, velocity PRMSE against
MFS.

    python experiments/poly/eval_n200.py --pair experiments/runs_poly/nb_<name> [--diag experiments/runs_poly/diag_<name>]
        [--data data/poly_n200_test] [--mono-truth] --out figures/fig_unequal_n200.csv

Truths
  --data        shards of src/poly/dataset.py --plan paper200: positions, radii, two random forcings with their MFS
                velocities, and the matrix columns of five source spheres
  --mono-truth  the equal-sphere panel's own cases (tmp/nbody_moments_truth/uniform_N200_phi*_seed123..132.npz,
                benchmarks/paper_accuracy_v2.py --exp fig3), read as ratio 1
Operators: rpy, 2b, pair (two-body + many-body pair correction), all (+ many-body diagonal, with --diag).
Columns of the csv, per configuration and operator, in %:
  prmse, trans, rot    radius-scaled forcing (F = a^1/2 f, T = a^3/2 t, unit f and t): || S (V_op - V) || / || S V ||
                       with S_i = [a_i^1/2 x3, a_i^3/2 x3]; trans / rot = the U / Omega rows alone.  For equal
                       spheres this is the rel_rmse of benchmarks/paper_accuracy_v2.py.
  small, large         the same over the spheres below / above the geometric middle of the radius range
  unit                 unit forces and torques, unweighted velocities (rel_rmse as it stands)
  c_*                  from the matrix columns of the sources, || S_t (M_op - M)_ts S_s ||_F over a class of
                       blocks, relative to || S M S ||_F over all blocks of those columns: c_self (t = s),
                       c_near (pairs inside the two-body cutoff), c_far (pairs beyond it, plain RPY in every
                       operator); c_near_XY / c_far_XY by species of target X and source Y (S small, L large).
                       They add in quadrature to c_total.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path = [p for p in sys.path if p != str(ROOT)]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.poly.operator import PolyMob  # noqa: E402

MONO_PHIS = (0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2)
MONO_SEEDS = range(123, 133)


def scale(a: torch.Tensor) -> torch.Tensor:
    return torch.cat([a.sqrt()[:, None].expand(-1, 3), (a**1.5)[:, None].expand(-1, 3)], 1).reshape(-1)


def rel(x, y) -> float:
    return 100.0 * float(x.norm() / y.norm())


def forcing_metrics(M, F, V, a) -> dict:
    """F, V (P, 6, 2) torch: column 0 radius-scaled, column 1 unit."""
    P = len(a)
    S = scale(a)
    Vop = (M @ F.reshape(6 * P, -1))
    Vt = V.reshape(6 * P, -1)
    d0, t0 = S * (Vop[:, 0] - Vt[:, 0]), S * Vt[:, 0]
    tr = (torch.arange(6 * P, device=M.device) % 6) < 3
    mid = (a.min() * a.max()).sqrt()
    small = (a <= mid).repeat_interleave(6)
    out = dict(prmse=rel(d0, t0), trans=rel(d0[tr], t0[tr]), rot=rel(d0[~tr], t0[~tr]))
    out["small"] = rel(d0[small], t0[small])
    out["large"] = rel(d0[~small], t0[~small]) if (~small).any() else float("nan")
    out["unit"] = rel(Vop[:, 1] - Vt[:, 1], Vt[:, 1]) if Vt.shape[1] > 1 else out["prmse"]
    return out


def column_metrics(M, Mc, src, pos, a, pair_cut: float) -> dict:
    P, Sn = len(a), len(src)
    S = scale(a)
    cols = (6 * src[:, None] + torch.arange(6, device=M.device)[None]).reshape(-1)
    Sc = S[cols]
    E = (S[:, None] * (M[:, cols] - Mc) * Sc[None, :]).reshape(P, 6, Sn, 6).pow(2).sum((1, 3))      # (P, S)
    T = (S[:, None] * Mc * Sc[None, :]).pow(2).sum()
    d = torch.cdist(pos, pos[src])
    s = d / (0.5 * (a[:, None] + a[src][None, :]))
    self_ = torch.arange(P, device=M.device)[:, None] == src[None, :]
    near = (s <= pair_cut) & ~self_
    far = ~near & ~self_
    mid = (a.min() * a.max()).sqrt()
    sm_t, sm_s = (a <= mid)[:, None].expand(P, Sn), (a[src] <= mid)[None, :].expand(P, Sn)
    q = lambda m: 100.0 * float((E[m].sum() / T).sqrt())  # noqa: E731
    out = dict(c_total=q(torch.ones_like(near)), c_self=q(self_), c_near=q(near), c_far=q(far))
    for name, m in (("near", near), ("far", far)):
        for xt, mt in (("S", sm_t), ("L", ~sm_t)):
            for xs, ms in (("S", sm_s), ("L", ~sm_s)):
                out[f"c_{name}_{xt}{xs}"] = q(m & mt & ms)
    return out


def cases(args):
    """(tag dict, pos, radii, F (P,6,R), V (P,6,R), src or None, Mc or None)."""
    if args.mono_truth:
        for phi in MONO_PHIS:
            for seed in MONO_SEEDS:
                f = Path(f"tmp/nbody_moments_truth/uniform_N200_phi{phi:g}_seed{seed}.npz")
                if not f.exists():
                    continue
                z = np.load(f)
                yield (dict(set="mono", ratio=1.0, dist="mono", phi=phi, cfg=f"seed{seed}"), z["config"][:, :3],
                       np.ones(len(z["config"])), z["forces"][:, :, None], z["velocity"][:, :, None], None, None)
    for data in args.data:
        for d in sorted(p for p in Path(data).iterdir() if p.is_dir()):
            for f in sorted(d.glob("shard_*.npz")):
                z = np.load(f)
                if "V" not in z.files:
                    continue
                meta = json.loads(str(z["meta"]))
                if not (args.lam_min <= meta["lam"] <= args.lam_max):
                    continue
                for k in range(len(z["pos"])):
                    yield (dict(set=Path(data).name, ratio=meta["lam"], dist=meta["dist"], phi=meta["param"],
                                cfg=f"{d.name}/{f.stem}:{k}"), z["pos"][k], z["radii"][k], z["F"][k], z["V"][k],
                           z["src"][k], z["Mc"][k])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--two-body", type=Path, default=Path("experiments/runs_poly/2b_L10_h32x2"))
    ap.add_argument("--pair", type=Path, default=None)
    ap.add_argument("--diag", type=Path, default=None)
    ap.add_argument("--data", type=Path, nargs="*", default=[])
    ap.add_argument("--mono-truth", action="store_true")
    ap.add_argument("--lam-min", type=float, default=1.0)
    ap.add_argument("--lam-max", type=float, default=99.0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--resume", action="store_true",
                    help="keep the rows of --out and evaluate only the configurations it does not have (same models!)")
    args = ap.parse_args()
    op = PolyMob(args.two_body, pair=args.pair, diag=args.diag)
    terms = ["rpy", "2b"] + (["pair"] if args.pair else []) + (["all"] if args.diag else [])
    dev, t64 = op.device, lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64, device=op.device)  # noqa: E731
    rows = []
    if args.resume and args.out is not None and args.out.exists():
        import pandas as pd
        rows = pd.read_csv(args.out).to_dict("records")
    done = {(r["set"], round(float(r["phi"]), 6), r["cfg"]) for r in rows}
    for tag, pos, a, F, V, src, Mc in cases(args):
        if (tag["set"], round(float(tag["phi"]), 6), tag["cfg"]) in done:
            continue
        pos_t, a_t, F_t, V_t = t64(pos), t64(a), t64(F), t64(V)
        for term in terms:
            M = op.matrix(pos_t, a_t, term)
            r = dict(tag, op=term, **forcing_metrics(M, F_t, V_t, a_t))
            if src is not None:
                r.update(column_metrics(M, t64(Mc), torch.as_tensor(src, dtype=torch.long, device=dev), pos_t, a_t, op.pair_cut))
            rows.append(r)
        last = rows[-1]
        print(f"{tag['set']} ratio {tag['ratio']:g} {tag['dist']} phi {tag['phi']:g} {tag['cfg']}: "
              + "  ".join(f"{r['op']} {r['prmse']:.2f}" for r in rows[-len(terms):])
              + (f"  | columns of {last['op']}: self {last['c_self']:.2f} near {last['c_near']:.2f} far {last['c_far']:.2f}"
                 if "c_self" in last else ""), flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader(); w.writerows(rows)
    # summary: mean +- std over configurations of a (ratio, phi) cell
    import pandas as pd
    df = pd.DataFrame(rows)
    for col in ["prmse"] + (["c_self", "c_near", "c_far"] if "c_self" in df else []):
        t = df.pivot_table(index=["ratio", "phi"], columns="op", values=col, aggfunc="mean")[terms]
        print(f"\n== {col}, %, mean over configurations ==\n{t.round(2).to_string()}")
    n = df[df.op == terms[0]].groupby(["ratio", "phi"]).size()
    print(f"\nconfigurations per cell: min {n.min()} max {n.max()}")


if __name__ == "__main__":
    main()
