#!/usr/bin/env python3
"""Re-solve cached uniform-configuration truths with BatchedMFS (exact Oseen sum, no L_cut).

The Fig 3/4 random-forcing truths in tmp/nbody_moments_truth/ come from benchmarks.cluster.generate_uniform_testcase:
the Xfine cloud, but the Gauss-Seidel solver truncates the Oseen sum at L_cut = 25. This keeps each file's
configuration and wrench and re-solves the velocities with BatchedMFS (src/mfs_batched.py, all partners), writing a
drop-in file of the same name to --out (acc = "batched_<acc>_<backend>"), and prints the change against the old truth.

    python benchmarks/bmfs_uniform_truth.py --N 200 --phi 0.1 --seeds 123-132 --backend torch64   # exact fp64
    sbatch slurm/bmfs_truth.sbatch --N 200 --phi 0.1 --seeds 123-132    # same on an H200 (~70 s per config)

On the RTX 4060 one N = 200 Xfine configuration takes > 15 min even with triton32: use the cluster.

Evaluate against them with paper_accuracy_v2.py --truth-dir tmp/nbody_moments_truth_bmfs.

--forcing split solves the deep-dive cases (figures/fig5_deep_dive.py --write-cases <dir>, then --src <dir>): files
with a configuration and wrench but no old velocity, so nothing is compared.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path = [p for p in sys.path if p != str(ROOT)]
sys.path.insert(0, str(ROOT))

from src.mfs_batched import BatchedMFS  # noqa: E402

SRC = ROOT / "tmp" / "nbody_moments_truth"


def seeds_arg(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, default=200)
    ap.add_argument("--phi", type=float, default=0.1)
    ap.add_argument("--seeds", type=seeds_arg, default=seeds_arg("123-132"))
    ap.add_argument("--forcing", default="random", choices=["random", "gravity", "split"])
    ap.add_argument("--acc", default="Xfine", choices=["fine", "Xfine"])
    ap.add_argument("--backend", default="torch64", choices=["triton32", "torch64"])
    ap.add_argument("--mem-budget-gb", type=float, default=5.0)
    ap.add_argument("--out", type=Path, default=ROOT / "tmp" / "nbody_moments_truth_bmfs")
    ap.add_argument("--src", type=Path, default=SRC,
                    help="truth files to re-solve (the cluster's cache still has the legacy gap-0.05 seeds 123-125 at "
                         "N=200 that the laptop regenerated on 2026-10-11: copy the laptop's files and point here)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mfs = BatchedMFS(acc=args.acc, backend=args.backend, mem_budget_gb=args.mem_budget_gb)
    suffix = {"random": "", "gravity": "_grav", "split": "_split"}[args.forcing]
    for seed in args.seeds:
        name = f"uniform_N{args.N}_phi{args.phi:g}_seed{seed}{suffix}.npz"
        dst = args.out / name  # drop-in name; the backend is recorded in `acc`
        if dst.exists():
            print(f"skip {dst.name}")
            continue
        d = np.load(args.src / name)
        config, forces = d["config"], d["forces"]
        assert np.allclose(config[:, 3:], [0, 0, 0, 1]), "BatchedMFS uses the unrotated cloud"
        t0 = time.time()
        vel, info = mfs.solve(config[:, :3], forces[:, :, None])
        assert info.converged
        v = vel[:, :, 0].cpu().numpy()
        wall = time.time() - t0
        rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))  # noqa: E731
        if "velocity" in d.files:
            v_old = d["velocity"]
            print(f"{name}: {wall:.0f} s, iters {info.iters}; vs old truth (GS, L_cut 25, {d['acc']}): "
                  f"lin {rel(v[:, :3], v_old[:, :3]):.2e} ang {rel(v[:, 3:], v_old[:, 3:]):.2e}", flush=True)
        else:
            print(f"{name}: {wall:.0f} s, iters {info.iters}", flush=True)
        np.savez(dst, config=config, forces=forces, velocity=v, phi=args.phi, N=args.N, seed=seed,
                 acc=f"batched_{args.acc}_{args.backend}", wall=wall, source=str(args.src / name))


if __name__ == "__main__":
    main()
