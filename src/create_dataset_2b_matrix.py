"""Two-sphere grand mobility matrices for training the two-body net on full 6x6 blocks.

The published two-body model (data/models/two_body_combined_model.pt) was trained on 6-D velocities of
one sphere under random unit forces/torques on both (src/create_dataset_2b_both_sphere_only.py). This
generator instead stores the whole 12x12 grand mobility matrix of the isolated pair, from which the
self-correction block K_s = M_11 - M0 and the cross block K_t = M_12 are taken exactly
(experiments/train_2b_matrix.py).

Geometry: sphere 1 at the origin, sphere 2 at c = d * u, u uniform on the unit sphere (random direction
averages over the MFS point cloud's anisotropy). d is drawn from a 50/50 mixture of uniform in
[d_min, d_max] and log-uniform in the gap h = d - 2 over [d_min - 2, d_max - 2], so the near-contact range,
where the coefficients change fastest, is dense. The geometry depends only on --seed and --n, so runs at
different --acc share it (A/B of the label resolution).

Truth: BatchedMFS (src/mfs_batched.py), torch64 by default (exact fp64), all 12 unit columns at once.

    python src/create_dataset_2b_matrix.py --acc Xfine --n 24000     # ~85 min on the RTX 4060
    python src/create_dataset_2b_matrix.py --acc fine   --n 24000     # same pairs, ~17 min

Output: data/2b_matrix/<acc>_seed<seed>/part_<k>.npz with
  c (n, 3)        position of sphere 2 (sphere 1 at the origin)
  M (n, 12, 12)   grand mobility matrix, fp64, as solved (not symmetrised)
  symm_err (n,)   ||M - M^T|| / ||M||
Shards are written as they finish and skipped on rerun (resume).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from src.mfs_batched import BatchedMFS


def sample_pairs(n: int, seed: int, d_min: float, d_max: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    is_log = rng.random(n) < 0.5
    d_uni = rng.uniform(d_min, d_max, n)
    h = np.exp(rng.uniform(np.log(d_min - 2.0), np.log(d_max - 2.0), n))
    d = np.where(is_log, 2.0 + h, d_uni)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return d[:, None] * u


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=24000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--acc", default="Xfine", choices=["coarse", "medium", "fine", "Xfine"])
    ap.add_argument("--backend", default="torch64", choices=["torch64", "triton32"])
    ap.add_argument("--d-min", type=float, default=2.02)
    ap.add_argument("--d-max", type=float, default=8.5)
    ap.add_argument("--shard", type=int, default=1024, help="pairs per output file")
    ap.add_argument("--mem-budget-gb", type=float, default=3.0)
    ap.add_argument("--out", default="data/2b_matrix")
    args = ap.parse_args()

    out = Path(args.out) / f"{args.acc}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(vars(args), sampling="50/50 uniform-d / log-uniform-gap", sphere1="origin",
                note="M as solved by BatchedMFS (rows 6t+i, cols 6s+j); not symmetrised")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    C = sample_pairs(args.n, args.seed, args.d_min, args.d_max)
    mfs = BatchedMFS(acc=args.acc, backend=args.backend, mem_budget_gb=args.mem_budget_gb)
    t_all = time.time()
    for k, i0 in enumerate(range(0, args.n, args.shard)):
        f = out / f"part_{k:04d}.npz"
        if f.exists():
            continue
        c = C[i0:i0 + args.shard]
        pos = [np.stack([np.zeros(3), ci]) for ci in c]
        t0 = time.time()
        Ms, infos = mfs.solve_mobility_matrix_batch(pos)
        assert all(i.converged for i in infos)
        M = torch.stack(Ms).cpu().numpy()
        symm = np.array([i.symm_err for i in infos])
        np.savez(f.with_suffix(".tmp.npz"), c=c, M=M, symm_err=symm)
        os.replace(f.with_suffix(".tmp.npz"), f)
        print(f"[{args.acc}] shard {k}: {len(c)} pairs in {time.time() - t0:.1f}s, max symm_err {symm.max():.2e}, "
              f"total {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
