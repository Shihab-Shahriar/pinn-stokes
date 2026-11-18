#!/usr/bin/env python3
"""Film, shape and overlap diagnostics for the 1M two-drop snapshots (Fig 14).

Reads positions_<t>.npy written by `two_suspensions_1M.py --snapshots` from one or
more run directories. Particles [0, N/2) are the leading drop (centre z = 0) and the
rest the trailing drop, which is the order two_suspensions_1M.py stacks them in.

Per run and snapshot it prints
  film   the clear-fluid layer between the drops: smallest distance from a trailing
         particle to a leading one, overall and by distance from the cloud axis;
  shape  the cloud's z range and largest distance from the axis;
  overlap the share of particles whose nearest neighbour is closer than 2a (touching
         spheres) and 1a.
With two or more runs from the same seed, it also prints the per-particle distance
between each run and the first one, and leaves "strays" (particles more than STRAY
from their position in the first run) out of the film and shape columns. Plain RPY
needs this: for nearly coincident spheres its far-field form is singular and flings a
few pairs ~1,700a sideways, which would otherwise decide every min/max.

    python benchmarks/two_drop_film.py --runs figures/drop_1M/moments_v3 figures/drop_1M/rpy
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

AXIS_BINS = ((0, 40), (40, 80), (80, 120), (120, 250))
STRAY = 5.0


def load(run: Path, t: float) -> np.ndarray:
    p = np.load(run / f"positions_{t:.1f}.npy").astype(np.float64)
    assert np.isfinite(p).all(), f"non-finite positions in {run} at t = {t}"
    return p


def diagnostics(p: np.ndarray, keep: np.ndarray) -> dict:
    half = len(p) // 2
    d_nn, _ = cKDTree(p).query(p, k=2)
    d_nn = d_nn[:, 1]
    lead, trail = p[:half][keep[:half]], p[half:][keep[half:]]
    p = p[keep]
    d_film, _ = cKDTree(lead).query(trail)
    axis = np.median(p[:, :2], axis=0)
    r_trail = np.hypot(*(trail[:, :2] - axis).T)
    by_r = {}
    for r0, r1 in AXIS_BINS:
        m = (r_trail >= r0) & (r_trail < r1) & (trail[:, 2] <= lead[:, 2].max())
        by_r[(r0, r1)] = d_film[m].min() if m.any() else np.nan
    return dict(film=d_film.min(), film_by_r=by_r, zmin=p[:, 2].min(), zmax=p[:, 2].max(),
                rmax=np.hypot(*(p[:, :2] - axis).T).max(),
                touch=100 * (d_nn < 2).mean(), half_overlap=100 * (d_nn < 1).mean())


def main(runs: list[Path], times: list[float]) -> None:
    ref = {}
    for run in runs:
        print(f"\n== {run}")
        print("    t   film  " + "  ".join(f"r{r0}-{r1:<4d}" for r0, r1 in AXIS_BINS)
              + "     z_min    z_max  r_max  NN<2a  NN<1a" + ("  |dx| vs first run: median   max  strays"
                                                             if run != runs[0] else ""))
        for t in times:
            p = load(run, t)
            dx = None if run == runs[0] else np.linalg.norm(p - ref[t], axis=1)
            d = diagnostics(p, np.ones(len(p), bool) if dx is None else dx <= STRAY)
            row = (f"  {t:.1f} {d['film']:6.1f}  "
                   + "  ".join(f"{d['film_by_r'][b]:8.1f}" for b in AXIS_BINS)
                   + f"  {d['zmin']:8.1f} {d['zmax']:8.1f} {d['rmax']:6.1f} {d['touch']:5.1f}% {d['half_overlap']:5.1f}%")
            if run == runs[0]:
                ref[t] = p
            else:
                row += f"  {np.median(dx):27.2f} {dx.max():6.1f} {(dx > STRAY).sum():7d}"
            print(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, nargs="+", required=True,
                    help="snapshot directories; the first is the reference for |dx|")
    ap.add_argument("--times", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a = ap.parse_args()
    main(a.runs, a.times)
