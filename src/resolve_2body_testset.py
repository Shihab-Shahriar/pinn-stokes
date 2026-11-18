"""Re-solve the truth of the Figure-1 two-body test set at a finer MFS resolution.

data/sphere_2body_28k.csv (28,000 isolated pairs, src/create_dataset_2body.py) has the target sphere at the
origin, the source at `center_xyz`, a random force/torque on the source only, and the target's rigid-body velocity
from the *fine* MFS cloud (234/204 points). Near contact fine MFS is itself off by up to tens of % in the squeeze
mode (artifacts/two_body_matrix_report.md), so the figure's error there measured the truth as much as the model.

This keeps every column of the CSV (geometry, wrench, the original quat_6d) and replaces only the six velocity
columns by BatchedMFS at --acc (torch64 = exact fp64 by default), one right-hand side per pair. The original
generator rotated the source sphere's point cloud by a random orientation; BatchedMFS uses the unrotated template,
which is a discretisation detail (checked by --check, which solves the first rows at `fine` and compares).

    python src/resolve_2body_testset.py --check 2000          # fine vs the CSV, sanity check of conventions
    python src/resolve_2body_testset.py --acc Xfine           # -> data/sphere_2body_28k_Xfine.csv
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.mfs_batched import BatchedMFS

SRC = Path("data/sphere_2body_28k.csv")
VEL = ["vel_x", "vel_y", "vel_z", "angvel_x", "angvel_y", "angvel_z"]
WRENCH = ["force_x", "force_y", "force_z", "torque_x", "torque_y", "torque_z"]


def solve(df: pd.DataFrame, acc: str, backend: str, batch: int, mem_gb: float) -> np.ndarray:
    mfs = BatchedMFS(acc=acc, backend=backend, mem_budget_gb=mem_gb)
    C = df[["center_x", "center_y", "center_z"]].values.astype(np.float64)
    W = df[WRENCH].values.astype(np.float64)
    U = np.empty((len(df), 6))
    t0 = time.time()
    for i0 in range(0, len(df), batch):
        sl = slice(i0, min(i0 + batch, len(df)))
        pos = [np.stack([np.zeros(3), c]) for c in C[sl]]            # sphere 0 = target, sphere 1 = source
        frc = []
        for w in W[sl]:
            F = np.zeros((2, 6, 1))
            F[1, :, 0] = w
            frc.append(F)
        vels, info = mfs.solve(pos, frc)
        assert info.converged
        U[sl] = np.stack([v[0, :, 0].cpu().numpy() for v in vels])
        print(f"[{acc}] rows {sl.start}-{sl.stop}: iters {info.iters}, {info.wall_s:.1f}s, total {time.time() - t0:.0f}s",
              flush=True)
    return U


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acc", default="Xfine", choices=["fine", "Xfine"])
    ap.add_argument("--backend", default="torch64", choices=["torch64", "triton32"])
    ap.add_argument("--batch", type=int, default=1024, help="pairs per BatchedMFS call")
    ap.add_argument("--mem-budget-gb", type=float, default=3.0)
    ap.add_argument("--check", type=int, default=0, help="solve the first N rows at `fine` and compare to the CSV")
    args = ap.parse_args()

    df = pd.read_csv(SRC, index_col=0)
    assert len(df) == 28_000 and np.allclose(np.linalg.norm(df[["center_x", "center_y", "center_z"]].values, axis=1),
                                             df["dist"].values, atol=1e-6)
    if args.check:
        sub = df.iloc[:args.check]
        U = solve(sub, "fine", args.backend, args.batch, args.mem_budget_gb)
        T = sub[VEL].values
        e = np.linalg.norm(U - T, axis=1) / np.linalg.norm(T, axis=1)
        b = pd.cut(sub["dist"], [2.0, 2.04, 2.1, 2.3, 3, 4, 6, 8.01])
        print("BatchedMFS fine vs the CSV (rel. velocity error):\n"
              + pd.Series(e, index=sub.index).groupby(b, observed=True).describe()[["count", "50%", "max"]].to_string())
        return

    U = solve(df, args.acc, args.backend, args.batch, args.mem_budget_gb)
    e = np.linalg.norm(U - df[VEL].values, axis=1) / np.linalg.norm(df[VEL].values, axis=1)
    b = pd.cut(df["dist"], [2.0, 2.04, 2.1, 2.3, 3, 4, 6, 8.01])
    print(f"{args.acc} vs the original fine truth (rel. velocity change):\n"
          + pd.Series(e, index=df.index).groupby(b, observed=True).describe()[["count", "50%", "max"]].to_string())
    out = df.copy()
    out[VEL] = U
    path = SRC.with_name(f"{SRC.stem}_{args.acc}.csv")
    out.to_csv(path)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
