"""Positive-definiteness map of the assembled grand mobility over (N, volume fraction).

For uniform random configurations (surface gap >= --gap, default 0.05) this assembles the dense
6N x 6N grand mobility of three operators and records the spectrum of its symmetric part:

    rpy     analytic self + RPY over every pair            (control: SPD for non-overlapping spheres)
    nemo2b  self + two-body MLP inside r = 8, RPY beyond   (NeMO 2-body)
    nemo    nemo2b + many-body pair and diagonal models    (current NeMO, accuracy configuration:
                                                            fp32 networks, directly summed RPY far field)

Assembly. Near field (self + learned terms over the r <= 8 neighbour list): one operator apply per
unit wrench, 6N applies. Far field (RPY over the complementary pairs): the operator's own RPY kernel
evaluated once per wrench component over all far pairs, which yields every far 6x6 block directly.
A random-wrench product M f is checked against the harness adapter's apply for every configuration
(column `apply_resid`).

    TORCH_COMPILE_DISABLE=1 bash docker/run_local.sh python benchmarks/spd_map.py run
    bash docker/run_local.sh python benchmarks/spd_map.py plot

The run is resumable: finished (N, phi, seed) cells in the CSV are skipped.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SHAPE = "sphere"
SELF_PATH = "data/models/self_interaction_model.pt"
TWO_BODY_WT = "data/models/two_body_mlp32_exact.wt"
PAIR_WT = "experiments/nbody_moments_v3_nb8lin_tr2_kinf_rc8_pc8c_t32.wt"
DIAG_WT = "experiments/nbody_diag_v2_pc8c_t32.wt"
CUTOFF = 8.0

N_GRID = [10, 15, 20, 35, 50, 75, 100, 150, 200, 250, 300, 400, 500, 625, 750, 875, 1000]
PHI_GRID = [0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25]   # 0.30 cannot be reached by random placement
DEFAULT_CSV = "data/spd_map_uniform_gap005.csv"
OPS = ["rpy", "nemo2b", "nemo"]


def md5(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()[:8]


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def make_config(n: int, phi: float, seed: int, gap: float):
    """Uniform cluster, or None when random sequential placement cannot reach this density."""
    from benchmarks.cluster import uniform_sphere_cluster
    try:
        with quiet():
            centers, _ = uniform_sphere_cluster(phi, n, seed=seed, min_separation=gap)
    except AssertionError:
        return None
    return centers


def min_gap(centers: np.ndarray) -> float:
    from scipy.spatial import cKDTree
    d, _ = cKDTree(centers).query(centers, k=2)
    return float(d[:, 1].min() - 2.0)


class Assembler:
    def __init__(self):
        import torch
        from src.gpu_mob_2b import NNMobTorch
        from src.gpu_nbody_moments import Mob_Nbody_Moments_Torch
        self.torch = torch
        self.dev = torch.device("cuda")
        with quiet():
            self.nemo = Mob_Nbody_Moments_Torch(
                shape=SHAPE, self_nn_path=SELF_PATH, two_nn_path=TWO_BODY_WT, moments_nn_path=PAIR_WT,
                diag_nn_path=DIAG_WT, near_field_2b="nn", far_field_2b=None, switch_dist=CUTOFF,
                neighbor_cutoff=CUTOFF, moments_backend="warp", moments_mlp_fp16=False)
            self.two = NNMobTorch(SHAPE, SELF_PATH, TWO_BODY_WT, near_field="nn", far_field=None,
                                  switch_dist=CUTOFF)

    def _rpy_blocks(self, pos, t_idx, s_idx, M):
        """Add the RPY 6x6 blocks of the ordered pairs (t, s) to the dense matrix M (numpy, float64)."""
        torch = self.torch
        if t_idx.numel() == 0:
            return
        rel = pos[t_idx] - pos[s_idx]
        t = t_idx.cpu().numpy()
        s = s_idx.cpu().numpy()
        for b in range(6):
            w = torch.zeros(rel.shape[0], 6, device=self.dev, dtype=torch.float32)
            w[:, b] = 1.0
            vel = self.nemo._rpy_velocity_compiled(rel, w, 1.0).double().cpu().numpy()
            for a in range(6):
                M[6 * t + a, 6 * s + b] += vel[:, a]

    def _probe(self, op, pos, quat, t_idx, s_idx):
        torch = self.torch
        n = pos.shape[0]
        M = np.zeros((6 * n, 6 * n))
        f = torch.zeros(n, 6, device=self.dev, dtype=torch.float32)
        with quiet():
            for col in range(6 * n):
                f.zero_()
                f[col // 6, col % 6] = 1.0
                v = op.apply(pos, quat, f, 1.0, t_idx=t_idx, s_idx=s_idx)
                M[:, col] = v.reshape(-1).double().cpu().numpy()
        return M

    def assemble(self, centers: np.ndarray) -> dict:
        torch = self.torch
        n = centers.shape[0]
        pos = torch.as_tensor(np.ascontiguousarray(centers, dtype=np.float32), device=self.dev)
        quat = torch.zeros(n, 4, device=self.dev, dtype=torch.float32)
        quat[:, 3] = 1.0
        with torch.no_grad():
            with quiet():
                t_idx, s_idx = self.nemo.get_neighbor_pairs(pos)
            mask = ~torch.eye(n, dtype=torch.bool, device=self.dev)
            all_t, all_s = torch.nonzero(mask, as_tuple=True)
            mask[t_idx, s_idx] = False
            far_t, far_s = torch.nonzero(mask, as_tuple=True)

            far = np.zeros((6 * n, 6 * n))
            self._rpy_blocks(pos, far_t, far_s, far)

            rpy = np.zeros((6 * n, 6 * n))
            self._rpy_blocks(pos, all_t, all_s, rpy)
            d = np.tile([1 / (6 * math.pi)] * 3 + [1 / (8 * math.pi)] * 3, n)
            rpy[np.arange(6 * n), np.arange(6 * n)] += d

            out = {"rpy": rpy}
            if t_idx.numel() == 0:      # no pair inside the cutoff: the learned terms are inactive
                out["nemo2b"] = rpy.copy()
                out["nemo"] = rpy.copy()
            else:
                out["nemo2b"] = self._probe(self.two, pos, quat, t_idx, s_idx) + far
                out["nemo"] = self._probe(self.nemo, pos, quat, t_idx, s_idx) + far
        out["_near_pairs"] = int(t_idx.numel())
        return out


def spectrum(M: np.ndarray) -> dict:
    n6 = M.shape[0]
    A = M - M.T
    S = 0.5 * (M + M.T)
    ev = np.linalg.eigvalsh(S)
    tt = np.arange(n6).reshape(-1, 6)[:, :3].reshape(-1)
    ev_tt = np.linalg.eigvalsh(S[np.ix_(tt, tt)])
    fro = float(np.linalg.norm(M))
    fro_asym = float(np.linalg.norm(A))
    # Weyl: symmetrising moves no eigenvalue by more than ||A||_2 / 2 <= ||A||_F / 2.
    tol = 0.5 * fro_asym
    lam_min = float(ev[0])
    verdict = "spd" if lam_min > tol else ("not_spd" if lam_min < -tol else "indeterminate")
    return {"lam_min": lam_min, "lam_max": float(ev[-1]), "n_neg": int((ev < 0).sum()),
            "n_neg_tol": int((ev < -tol).sum()), "lam_min_tt": float(ev_tt[0]),
            "rel_asym": fro_asym / fro, "max_asym": float(np.abs(A).max()), "tol": tol, "verdict": verdict}


def reference_apply(centers, forces):
    """The accuracy harness's adapter for the current stack, as an independent check of the assembly."""
    from benchmarks.paper_accuracy_v2 import build_op
    global _REF
    try:
        _REF
    except NameError:
        with quiet():
            _REF = build_op("M_mom_gpu_v3_t32_diag")
    n = centers.shape[0]
    q = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
    return _REF.apply_cpu(centers, q, forces, viscosity=1.0)


def cmd_run(args):
    done = {}   # (N, phi, seed) -> configuration could be generated
    if os.path.exists(args.csv):
        prev = pd.read_csv(args.csv)
        done = {(int(r.N), round(float(r.phi), 4), int(r.seed)): r.verdict != "infeasible" for r in prev.itertuples()}
    stamp = {"gap": args.gap, "git_sha": os.environ.get("NEMO_GIT_SHA", "unknown"),
             "two_body_md5": md5(TWO_BODY_WT), "pair_md5": md5(PAIR_WT), "diag_md5": md5(DIAG_WT)}
    print("stamp:", stamp, flush=True)
    asm = Assembler()
    import torch
    gpu = torch.cuda.get_device_name(0)
    for n in args.n:
        for phi in args.phi:
            # seeds are tried in order until args.seeds of them yield a configuration (random placement
            # can fail in a small dense box); k < 250 keeps the seeds of neighbouring cells disjoint
            good = 0
            for k in range(args.max_tries):
                if good >= args.seeds:
                    break
                seed = 100000 * n + 10 * int(round(phi * 1000)) + k
                key = (n, round(phi, 4), seed)
                if key in done:
                    good += done[key]
                    continue
                t0 = time.perf_counter()
                centers = make_config(n, phi, seed, args.gap)
                base = {"N": n, "phi": phi, "seed": seed, "gpu": gpu, **stamp}
                if centers is None:
                    rows = [{**base, "op": "none", "verdict": "infeasible"}]
                else:
                    good += 1
                    t1 = time.perf_counter()
                    mats = asm.assemble(centers)
                    t2 = time.perf_counter()
                    rng = np.random.default_rng(seed)
                    f = rng.standard_normal((n, 6))
                    ref = reference_apply(centers, f).reshape(-1)
                    resid = float(np.linalg.norm(mats["nemo"] @ f.reshape(-1) - ref) / np.linalg.norm(ref))
                    g = min_gap(centers)
                    rows = []
                    for op in OPS:
                        rows.append({**base, "op": op, "min_gap": g, "near_pairs": mats["_near_pairs"],
                                     "apply_resid": resid if op == "nemo" else np.nan, **spectrum(mats[op])})
                    t3 = time.perf_counter()
                    for r in rows:
                        r.update(gen_s=t1 - t0, assemble_s=t2 - t1, eig_s=t3 - t2)
                    s = {r["op"]: r for r in rows}
                    print(f"N={n:5d} phi={phi:.3f} seed={seed} gap={g:.3f} | "
                          + " ".join(f"{o}: {s[o]['lam_min']:.3e} [{s[o]['verdict']}]" for o in OPS)
                          + f" | asym {s['nemo']['rel_asym']:.1e} resid {resid:.1e}"
                          + f" | {t1 - t0:.0f}+{t2 - t1:.0f}+{t3 - t2:.0f} s", flush=True)
                df = pd.DataFrame(rows)
                cols = ["N", "phi", "seed", "op", "verdict", "lam_min", "lam_max", "lam_min_tt", "n_neg", "n_neg_tol",
                        "tol", "rel_asym", "max_asym", "min_gap", "near_pairs", "apply_resid", "gen_s", "assemble_s",
                        "eig_s", "gap", "gpu", "git_sha", "two_body_md5", "pair_md5", "diag_md5"]
                df = df.reindex(columns=cols)
                df.to_csv(args.csv, mode="a", header=not os.path.exists(args.csv), index=False)


def cmd_plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(args.csv)
    ok = df[df.op == args.op]
    ns = sorted(df.N.unique())
    phis = sorted(ok.phi.unique())
    Z = np.full((len(phis), len(ns)), np.nan)
    fs = 7 if len(ns) <= 10 else 5.5
    fig, ax = plt.subplots(figsize=(6.4 if len(ns) <= 10 else 7.4, 3.6))
    for i, phi in enumerate(phis):
        for j, n in enumerate(ns):
            v = ok[(ok.N == n) & np.isclose(ok.phi, phi)].verdict
            if v.empty:
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color="0.5")
                continue
            k = int((v == "spd").sum())
            Z[i, j] = 100.0 * k / len(v)
            ax.text(j, i, f"{k}/{len(v)}", ha="center", va="center", fontsize=fs, color="k")
    # sequential, one hue: share of seeds whose mobility matrix is positive definite
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("spd", ["#f2f4f7", "#4f93d2"])
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=100)
    ax.set_xticks(np.arange(-.5, len(ns)), minor=True)
    ax.set_yticks(np.arange(-.5, len(phis)), minor=True)
    ax.grid(which="minor", color="w", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(len(ns)), [str(n) for n in ns], fontsize=10 if len(ns) <= 10 else 7.5)
    ax.set_yticks(range(len(phis)), [f"{100 * p:g}" for p in phis])
    ax.set_xlabel("Number of particles $N$")
    ax.set_ylabel(r"Volume fraction $\phi$ (%)")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("Positive definite (% of configurations)")
    fig.tight_layout()
    fig.savefig(args.out)
    print("wrote", args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--n", type=int, nargs="+", default=N_GRID)
    r.add_argument("--phi", type=float, nargs="+", default=PHI_GRID)
    r.add_argument("--seeds", type=int, default=5)
    r.add_argument("--max-tries", type=int, default=240)
    r.add_argument("--gap", type=float, default=0.05)
    r.add_argument("--csv", default=DEFAULT_CSV)
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser("plot")
    p.add_argument("--csv", default=DEFAULT_CSV)
    p.add_argument("--out", default="figures/spd_map_uniform.pdf")
    p.add_argument("--op", default="nemo", choices=OPS)
    p.set_defaults(fn=cmd_plot)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
