#!/usr/bin/env python3
"""Polydisperse multi-sphere dataset: configurations of P spheres with radii in [1, Lambda] and their full
grand mobility matrix M (6P x 6P) from HetMFS (src/poly/mfs_het.py; resolution follows the radius).

Lengths are in units of the smallest radius of the size distribution (a_min = 1), mu = 1.

Families
  box    random sequential addition in a box at volume fraction phi, surface gap >= GAP * min(a_i, a_j)
  grown  cluster growth: every new sphere is placed at gap delta * min(a_i, a_j) from a random existing one
Size distributions (--dist)
  bi     bidisperse {1, Lambda}, number fraction of the large species uniform in [0.2, 0.8]
  cont   log-uniform in [1, Lambda]
Lambda = 1 is the monodisperse control.

    python src/poly/dataset.py --out data/poly_v1 --time-budget 7200          # training plan, resumable
    python src/poly/dataset.py --out data/poly_v1_test --plan test --seed0 777
    python src/poly/dataset.py --out data/poly_paper_test --plan paper --seed0 2026 --lam-max 8 --max-rounds 5
    python src/poly/dataset.py --out data/poly_v1_hi_train --plan train_hi --seed0 61208 --lam-min 4 --lam-max 8 --max-rounds 3

Shards: <out>/<family>_<dist>_L<Lambda>_<param>_P<P>/shard_<k>.npz with pos (n,P,3), radii (n,P), M (n,6P,6P) fp32.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GAP = 0.1


def sample_radii(P: int, lam: float, dist: str, rng) -> np.ndarray:
    if lam == 1.0:
        return np.ones(P)
    if dist == "bi":
        nl = int(np.clip(round(P * rng.uniform(0.2, 0.8)), 1, P - 1))
        a = np.ones(P)
        a[:nl] = lam
        return a
    return np.sort(np.exp(rng.uniform(0, np.log(lam), P)))[::-1].copy()


def gen_box(a: np.ndarray, phi: float, rng, gap: float = GAP, max_attempts: int = 20000):
    """RSA in a cube sized from phi; spheres inserted largest first; whole spheres inside the box."""
    P = len(a)
    order = np.argsort(-a, kind="stable")
    L = (np.sum(4 / 3 * np.pi * a**3) / phi) ** (1 / 3)
    pos = np.zeros((P, 3))
    placed = []
    for i in order:
        lo, hi = a[i], L - a[i]
        if hi <= lo:
            return None
        for _ in range(max_attempts):
            x = rng.uniform(lo, hi, 3)
            if not placed:
                break
            pj = np.asarray(placed)
            d = np.linalg.norm(pos[pj] - x, axis=1)
            if np.all(d >= a[pj] + a[i] + gap * np.minimum(a[pj], a[i])):
                break
        else:
            return None
        pos[i] = x
        placed.append(i)
    return pos - pos.mean(0)


def gen_grown(a: np.ndarray, delta: float, rng, max_attempts: int = 10000):
    P = len(a)
    order = rng.permutation(P)
    pos = np.zeros((P, 3))
    placed = [order[0]]
    for i in order[1:]:
        pj = np.asarray(placed)
        for _ in range(max_attempts):
            j = pj[rng.integers(len(pj))]
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            x = pos[j] + (a[i] + a[j] + delta * min(a[i], a[j])) * u
            d = np.linalg.norm(pos[pj] - x, axis=1)
            if np.all(d >= a[pj] + a[i] + delta * np.minimum(a[pj], a[i]) - 1e-12):
                break
        else:
            return None
        pos[i] = x
        placed.append(i)
    return pos - pos.mean(0)


def min_rel_gap(pos, a):
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    g = (d - a[:, None] - a[None, :]) / np.minimum(a[:, None], a[None, :])
    np.fill_diagonal(g, np.inf)
    return float(g.min())


# Plan items: (family, dist, Lambda, param, P, configs per shard).  Costs grow like (sum a^2)^2 * P, so the large
# ratios get fewer particles and fewer configurations.
def plan_train():
    """One round = one small shard per item; rounds repeat until the time budget (5 rounds ~ 3 h on an RTX 4060)."""
    items = []
    for lam, Ps, n in ((1.0, (16, 32), 16), (1.5, (16, 32), 10), (2.0, (16, 24), 8), (3.0, (12, 20), 4), (4.0, (12, 16), 2)):
        dists = ("bi",) if lam == 1.0 else ("bi", "cont")
        for dist, P in itertools.product(dists, Ps):
            for phi in (0.05, 0.1, 0.2):
                items.append(("box", dist, lam, phi, P, n))
            for delta in (0.1, 0.3, 1.0):
                items.append(("grown", dist, lam, delta, P, max(1, n // 2)))
    return items


def plan_train_hi():
    """Training configurations at the size ratios the laptop cannot solve (6 and 8), and more at ratio 4, where
    plan_train is thin (about 3,000 near pairs): with them the many-body training set covers every ratio of the
    paper figure.  Same families and parameters as plan_train, at the particle counts of the held-out sets
    (16 and 24).  A plan of its own, so that plan_train's item indices, which seed its configurations, stay as
    they are; use a --seed0 other than the paper set's.  Needs a large GPU (slurm/gen_poly_train_hi.sbatch)."""
    items = []
    for lam in (4.0, 6.0, 8.0):
        for dist, P in itertools.product(("bi", "cont"), (16, 24)):
            for phi in (0.05, 0.1, 0.2):
                items.append(("box", dist, lam, phi, P, 2))
            for delta in (0.1, 0.3, 1.0):
                items.append(("grown", dist, lam, delta, P, 1))
    return items


def plan_test():
    """Held-out accuracy protocol: random boxes at phi = 0.1 and 0.2, bidisperse and continuous, larger P."""
    items = []
    for lam, P in ((1.0, 48), (1.5, 48), (2.0, 40), (3.0, 32), (4.0, 24)):
        for dist in (("bi",) if lam == 1.0 else ("bi", "cont")):
            for phi in (0.1, 0.2):
                items.append(("box", dist, lam, phi, P, 3))
    return items


def plan_hi():
    """Beyond the training ratios (extrapolation test).  Meant for a coarser solver (--n0 59 --gap 0.3: truth error
    <= 0.6 % for an isolated pair at ratio 8); Lambda = 4 is the control against the fine test set."""
    items = []
    for lam, P in ((4.0, 24), (6.0, 24), (8.0, 20)):
        for dist in ("bi", "cont"):
            for phi in (0.1, 0.2):
                items.append(("box", dist, lam, phi, P, 3))
    return items


PAPER_P = 24


def plan_paper():
    """Held-out set of the paper's unequal-sphere figure: ONE protocol for every size ratio, so that the ratio is
    the only thing that changes along the curve (plan_test / plan_hi differ in particle count, minimum gap and
    resolution).  Random boxes at phi = 0.1 and 0.2 for ratios 1-8, and at 0.025, 0.05 and 0.15 as well for ratios
    1, 2, 4 and 8; P = 24, bidisperse and continuous radii, default gap (0.1 small radii) and default resolution
    (n0 = 234).  Two configurations per shard, so --max-rounds 5 gives ten per cell in separately resumable
    pieces.  Ratios above 4 need a large GPU (slurm/gen_poly_paper_test.sbatch)."""
    items = []
    for lam in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
        for dist in (("bi",) if lam == 1.0 else ("bi", "cont")):
            for phi in (0.1, 0.2):
                items.append(("box", dist, lam, phi, PAPER_P, 2))
    # Added 2026-12-01 for the error-against-volume-fraction panel: three more volume fractions at the four size
    # ratios drawn there.  Appended, never inserted: an item's position in this list seeds its configurations.
    for lam in (1.0, 2.0, 4.0, 8.0):
        for dist in (("bi",) if lam == 1.0 else ("bi", "cont")):
            for phi in (0.025, 0.05, 0.15):
                items.append(("box", dist, lam, phi, PAPER_P, 2))
    return items


def item_dir(out: Path, it) -> Path:
    fam, dist, lam, par, P, _ = it
    return out / f"{fam}_{dist}_L{lam:g}_{par:g}_P{P}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/poly_v1"))
    ap.add_argument("--plan", choices=["train", "train_hi", "test", "hi", "paper"], default="train")
    ap.add_argument("--seed0", type=int, default=20261122)
    ap.add_argument("--n0", type=int, default=234)
    ap.add_argument("--time-budget", type=float, default=None)
    ap.add_argument("--max-rounds", type=int, default=1)
    ap.add_argument("--lam-max", type=float, default=4.0)
    ap.add_argument("--lam-min", type=float, default=1.0, help="with --lam-max: only the plan items in this ratio range")
    ap.add_argument("--gap", type=float, default=GAP, help="minimum surface gap of the box family, in units of the smaller radius")
    ap.add_argument("--mem-budget-gb", type=float, default=3.0)
    args = ap.parse_args()
    import torch
    from src.poly.mfs_het import HetMFS
    plans = dict(train=plan_train, train_hi=plan_train_hi, test=plan_test, hi=plan_hi, paper=plan_paper)
    # (index in the whole plan, item): the index seeds the item, so a ratio range gives the same configurations
    items = [(k, it) for k, it in enumerate(plans[args.plan]()) if args.lam_min <= it[2] <= args.lam_max]
    mfs = HetMFS(n0=args.n0, a_max=args.lam_max, backend="triton32", mem_budget_gb=args.mem_budget_gb)
    t0 = time.time()
    for rnd in range(args.max_rounds):
        for k, it in items:
            fam, dist, lam, par, P, n = it
            d = item_dir(args.out, it)
            f = d / f"shard_{rnd:04d}.npz"
            if f.exists():
                continue
            if args.time_budget is not None and time.time() - t0 > args.time_budget:
                print("[poly] time budget exhausted", flush=True)
                return
            rng = np.random.default_rng([args.seed0, rnd, k])
            cfgs, rads = [], []
            tries = 0
            while len(cfgs) < n and tries < 20 * n:
                tries += 1
                a = sample_radii(P, lam, dist, rng)
                pos = gen_box(a, par, rng, gap=args.gap) if fam == "box" else gen_grown(a, par, rng)
                if pos is not None:
                    cfgs.append(pos); rads.append(a)
            if not cfgs:
                continue
            ts = time.time()
            Ms, infos = mfs.solve_mobility_matrix_batch(cfgs, radii_list=rads, raise_on_fail=False)
            keep = [i for i, inf in enumerate(infos) if inf.converged]
            if not keep:
                continue
            d.mkdir(parents=True, exist_ok=True)
            np.savez(f, pos=np.stack([cfgs[i] for i in keep]), radii=np.stack([rads[i] for i in keep]),
                     M=np.stack([Ms[i].cpu().numpy() for i in keep]).astype(np.float32),
                     symm=np.array([infos[i].symm_err for i in keep]),
                     meta=json.dumps(dict(family=fam, dist=dist, lam=lam, param=par, P=P, n0=args.n0, gap=args.gap)))
            print(f"[poly] {f.relative_to(args.out)} n={len(keep)}/{len(cfgs)} {(time.time() - ts) / len(cfgs):.2f} s/config "
                  f"symm<={max(infos[i].symm_err for i in keep):.1e} [{(time.time() - t0) / 60:.1f} min]", flush=True)
            del Ms
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
