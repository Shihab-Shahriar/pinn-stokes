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
    python src/poly/dataset.py --out data/poly_v2_train --plan train_big --seed0 71219 --lam-max 8 --rounds 0:4
    python src/poly/dataset.py --out data/poly_n200_test --plan paper200 --seed0 2027 --lam-max 8 --rounds 0:5

Shards: <out>/<family>_<dist>_L<Lambda>_<param>_P<P>/shard_<k>.npz with pos (n,P,3), radii (n,P), M (n,6P,6P) fp32.
Column-sampled shards (directory suffix _S<n_src>; plans train_big and paper200) hold, instead of M, the columns
of M of n_src source spheres: src (n,S) and Mc (n,6P,6S), Mc[6t+i, 6k+j] = M[6t+i, 6 src[k]+j].  The solver's
cost is set by (sum a^2)^2 per block of 32 right-hand sides, whatever the block holds, so a large configuration
is only affordable for a few sources; an unordered pair needs one of its two columns (M_st = M_ts^T).
paper200 shards add the random forcings of the accuracy protocol: F (n,P,6,2) and V (n,P,6,2), column 0 with
every sphere's force and torque scaled by its radius (F = a^1/2 f, T = a^3/2 t, |f| = |t| = 1), column 1 unit
forces and torques.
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


BIG_PHIS = (0.025, 0.05, 0.1, 0.15, 0.2, 0.25)
# (P, n_src) per size ratio; n_src = 0: every sphere is a source (the full matrix).  Sized so that a round of one
# ratio stays within hours on an H200: the cost of a configuration is ~ (sum a^2)^2 * ceil(6 n_src / 32).
BIG_SIZES = {1.5: ((32, 0), (64, 0), (128, 32), (200, 32)),
             2.0: ((32, 0), (64, 0), (128, 32), (200, 32)),
             3.0: ((32, 0), (64, 0), (128, 32), (200, 32)),
             4.0: ((32, 0), (64, 32), (128, 16), (200, 16)),
             6.0: ((32, 0), (64, 16), (128, 5), (200, 5)),
             8.0: ((32, 0), (64, 16), (128, 5), (200, 5)),
             10.0: ((32, 0), (64, 16), (128, 5), (200, 5))}


def plan_train_big():
    """Training configurations for the N = 200 accuracy protocol (paper200): random boxes of 32 to 200 spheres
    at volume fractions 0.025-0.25, ratios 1.5-10, bidisperse and continuous radii.  The earlier training plans
    stop at 32 spheres (24 at ratios 4-8), and a model trained on them alone is far outside its data in a
    200-sphere cloud (ratio 1, phi = 0.2: 14 % against 8 % for the equal-sphere model, whose data go to 64).
    Large configurations are column-sampled (n_src sources).  Ratio 1 is not here: the equal-sphere dataset
    data/multibody_v2 serves it.  One configuration per shard; a round is one shard of every item."""
    items = []
    for lam, sizes in BIG_SIZES.items():
        for dist in ("bi", "cont"):
            for phi in BIG_PHIS:
                for P, n_src in sizes:
                    items.append(("box", dist, lam, phi, P, 1, n_src))
    return items


PAPER200_P = 200
PAPER200_PHIS = (0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2)       # panel (a) of the accuracy figure
PAPER200_SRC = 5


def plan_paper200():
    """Held-out set of the paper's unequal-sphere panel in the protocol of its equal-sphere panel: N = 200,
    the same eight volume fractions, one random forcing per configuration.  Bidisperse and continuous radii,
    one configuration per shard, so --rounds 0:5 gives ten configurations per (ratio, volume fraction).  Every
    shard also holds the matrix columns of five source spheres, for the error by pair type and distance."""
    items = []
    for lam in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0):
        for dist in (("bi",) if lam == 1.0 else ("bi", "cont")):
            for phi in PAPER200_PHIS:
                items.append(("box", dist, lam, phi, PAPER200_P, 1, PAPER200_SRC))
    return items


def claim(f: Path, hours: float) -> bool:
    """True if this process may solve shard f: no other live job has claimed it.  The claim is a file created
    with O_EXCL next to the shard, so of two jobs that reach an item together exactly one takes it."""
    c = f.with_suffix(".claim")
    c.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            os.close(os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return True
        except FileExistsError:
            try:
                if time.time() - c.stat().st_mtime < 3600.0 * hours:
                    return False
                c.unlink()                                   # a stale claim: remove it and try once more
            except FileNotFoundError:
                pass
    return False


def item_dir(out: Path, it) -> Path:
    fam, dist, lam, par, P = it[:5]
    n_src = it[6] if len(it) > 6 else 0
    return out / (f"{fam}_{dist}_L{lam:g}_{par:g}_P{P}" + (f"_S{n_src}" if n_src else ""))


def pick_sources(a: np.ndarray, n_src: int, rng) -> np.ndarray:
    """n_src source spheres; with two species, half from each (the rarer one is otherwise hardly sampled)."""
    P = len(a)
    n_src = min(n_src, P)
    small = np.flatnonzero(a < 0.5 * (a.min() + a.max()))
    large = np.setdiff1d(np.arange(P), small)
    if len(np.unique(a)) == 2:
        nl = min(len(large), max(n_src // 2, n_src - len(small)))
        src = np.concatenate([rng.choice(large, nl, replace=False), rng.choice(small, n_src - nl, replace=False)])
    else:
        src = rng.choice(P, n_src, replace=False)
    return np.sort(src)


def column_forces(P: int, src: np.ndarray) -> np.ndarray:
    """(P, 6, 6 S): column 6 k + j is a unit force/torque component j on sphere src[k]."""
    F = np.zeros((P, 6, 6 * len(src)))
    for k, s in enumerate(src):
        F[s, np.arange(6), 6 * k + np.arange(6)] = 1.0
    return F


def random_forcings(a: np.ndarray, rng) -> np.ndarray:
    """(P, 6, 2): column 0 radius-scaled (F = a^1/2 f, T = a^3/2 t), column 1 unit (F = f, T = t); f and t are
    independent unit vectors per sphere, the same in both columns."""
    P = len(a)
    u = rng.normal(size=(P, 2, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    unit = u.reshape(P, 6)
    scaled = unit * np.concatenate([np.sqrt(a)[:, None].repeat(3, 1), (a**1.5)[:, None].repeat(3, 1)], 1)
    return np.stack([scaled, unit], -1)


def warm_kernel(mfs, lam: float) -> None:
    """Compile and autotune the Oseen kernel on a four-sphere problem.  The kernel is tuned once per padded
    template size, on the first solve that has it: ten configurations, several runs each of that solve's
    operator, which on a 200-sphere configuration at ratio 8 is more than half an hour.  Two sizes are warmed:
    the template of radius lam and the one below it (the largest sphere of a continuous sample)."""
    rng = np.random.default_rng(0)
    for big in (lam, lam * 2.0 ** (-1.0 / mfs.bpo) * 0.999):
        if big <= 1.0:
            continue
        a = np.array([big, big, 1.0, 1.0])
        pos = np.array([[0.0, 0, 0], [3.0 * big, 0, 0], [0, 2.0 * big + 3, 0], [0, 0, 2.0 * big + 3]])
        ts = time.time()
        mfs.solve(pos, rng.normal(size=(4, 6, 96)), radii=a, raise_on_fail=False)
        print(f"[poly] kernel warmed for radius {big:.3g}: {time.time() - ts:.0f} s", flush=True)


def solve_sampled(mfs, args, f: Path, it, cfgs, rads, rng, with_forcings: bool) -> None:
    """Column-sampled shard: the matrix columns of n_src sources per configuration (and the two random forcings
    of the accuracy protocol), one solve per configuration."""
    fam, dist, lam, par, P, _, n_src = it
    pos_k, rad_k, src_k, Mc_k, F_k, V_k, conv_k, wall_k, res_k = [], [], [], [], [], [], [], [], []
    for pos, a in zip(cfgs, rads):
        src = pick_sources(a, n_src, rng)
        F = column_forces(P, src)
        if with_forcings:
            Fr = random_forcings(a, rng)
            F = np.concatenate([F, Fr], 2)
        ts = time.time()
        vel, info = mfs.solve(pos, F, radii=a, raise_on_fail=False)          # (P, 6, R)
        wall = time.time() - ts
        vel = vel.cpu().numpy()
        nc = 6 * len(src)
        print(f"[poly]   P={P} lam={lam:g} {dist} sum a^2={np.sum(a**2):.0f} R={F.shape[2]} iters={info.iters} "
              f"converged={info.converged} max dv={info.max_rel_dv:.1e} {wall:.1f} s", flush=True)
        if not info.converged:
            continue
        pos_k.append(pos); rad_k.append(a); src_k.append(src)
        Mc_k.append(vel[:, :, :nc].reshape(6 * P, nc).astype(np.float32))
        conv_k.append(info.max_rel_dv); wall_k.append(wall); res_k.append(info.max_rel_residual)
        if with_forcings:
            F_k.append(Fr); V_k.append(vel[:, :, nc:])
    if not pos_k:
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    out = dict(pos=np.stack(pos_k), radii=np.stack(rad_k), src=np.stack(src_k), Mc=np.stack(Mc_k),
               max_dv=np.array(conv_k), wall=np.array(wall_k),
               meta=json.dumps(dict(family=fam, dist=dist, lam=lam, param=par, P=P, n0=args.n0, gap=args.gap, n_src=n_src)))
    if with_forcings:
        out.update(F=np.stack(F_k), V=np.stack(V_k))
    tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **out)
    os.replace(tmp, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/poly_v1"))
    ap.add_argument("--plan", choices=["train", "train_hi", "test", "hi", "paper", "train_big", "paper200"], default="train")
    ap.add_argument("--seed0", type=int, default=20261122)
    ap.add_argument("--n0", type=int, default=234)
    ap.add_argument("--time-budget", type=float, default=None)
    ap.add_argument("--max-rounds", type=int, default=1)
    ap.add_argument("--rounds", default=None, help="a:b = rounds a..b-1 instead of 0..max-rounds-1 (parallel jobs take disjoint ranges)")
    ap.add_argument("--only", default=None, help="regular expression: only the items whose directory name matches")
    ap.add_argument("--dry-run", action="store_true", help="list the items and their estimated cost, solve nothing")
    ap.add_argument("--reverse", action="store_true", help="take the items of a round from the last to the first")
    ap.add_argument("--claim-hours", type=float, default=3.0,
                    help="jobs on the same rounds share the work through claim files (shard_NNNN.claim, written before a "
                         "solve); a claim older than this is taken to be from a dead job")
    ap.add_argument("--lam-max", type=float, default=4.0)
    ap.add_argument("--lam-min", type=float, default=1.0, help="with --lam-max: only the plan items in this ratio range")
    ap.add_argument("--gap", type=float, default=GAP, help="minimum surface gap of the box family, in units of the smaller radius")
    ap.add_argument("--mem-budget-gb", type=float, default=3.0)
    args = ap.parse_args()
    import torch
    from src.poly.mfs_het import HetMFS
    import re
    plans = dict(train=plan_train, train_hi=plan_train_hi, test=plan_test, hi=plan_hi, paper=plan_paper,
                 train_big=plan_train_big, paper200=plan_paper200)
    # (index in the whole plan, item): the index seeds the item, so a ratio range gives the same configurations
    items = [(k, it) for k, it in enumerate(plans[args.plan]()) if args.lam_min <= it[2] <= args.lam_max]
    if args.only:
        items = [(k, it) for k, it in items if re.search(args.only, item_dir(Path(""), it).name)]
    r0, r1 = (0, args.max_rounds) if args.rounds is None else map(int, args.rounds.split(":"))
    if args.dry_run:
        for k, it in items:
            print(k, item_dir(Path(""), it).name)
        print(f"{len(items)} items, rounds {r0}..{r1 - 1}")
        return
    mfs = HetMFS(n0=args.n0, a_max=args.lam_max, backend="triton32", mem_budget_gb=args.mem_budget_gb)
    if args.plan in ("train_big", "paper200"):
        for lam in sorted({it[2] for _, it in items}):
            warm_kernel(mfs, lam)
    t0 = time.time()
    for rnd in range(r0, r1):
        for k, it in (items[::-1] if args.reverse else items):
            fam, dist, lam, par, P, n = it[:6]
            n_src = it[6] if len(it) > 6 else 0
            d = item_dir(args.out, it)
            f = d / f"shard_{rnd:04d}.npz"
            if f.exists():
                continue
            if args.time_budget is not None and time.time() - t0 > args.time_budget:
                print("[poly] time budget exhausted", flush=True)
                return
            if not claim(f, args.claim_hours):
                continue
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
                print(f"[poly] {f.relative_to(args.out)}: no configuration placed", flush=True)
                continue
            ts = time.time()
            if n_src:
                solve_sampled(mfs, args, f, it, cfgs, rads, rng, with_forcings=args.plan == "paper200")
                print(f"[poly] {f.relative_to(args.out)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
                torch.cuda.empty_cache()
                continue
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
