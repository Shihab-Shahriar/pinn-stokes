"""Diagnostics on the dense matrices written by benchmarks/spd_dump.py: which term and which pair
distances make the assembled mobility indefinite, and what simple modifications restore definiteness.

    python benchmarks/spd_analyze.py artifacts/spd_diag/N200_phi0.15_gap0.05.npz ...
"""
import math
import sys

import numpy as np
from scipy.linalg import eigh

RC = 8.0
M0 = 1 / (6 * math.pi)


def sym(M):
    return 0.5 * (M + M.T)


def lam_min(M):
    return float(eigh(M, eigvals_only=True, subset_by_index=[0, 0])[0])


def expand(mask):
    """(N, N) particle mask -> (6N, 6N) entry mask."""
    return np.kron(mask, np.ones((6, 6), dtype=bool))


def scale_blocks(M, w):
    """Multiply every 6x6 block (i, j) of M by w[i, j]."""
    return M * np.kron(w, np.ones((6, 6)))


def taper(r, r0):
    x = np.clip((r - r0) / (RC - r0), 0.0, 1.0)
    return 1.0 - x * x * (3 - 2 * x)


def analyze(path):
    d = np.load(path)
    X = d["centers"]
    n = X.shape[0]
    rpy, two, nemo = sym(d["rpy"]), sym(d["nemo2b"]), sym(d["nemo"])
    r = np.linalg.norm(X[:, None] - X[None], axis=-1)
    eye = np.eye(n, dtype=bool)
    Bd = expand(eye)
    near = (r <= RC) & ~eye
    far = (r > RC)
    D0 = np.diag(np.tile([M0] * 3 + [1 / (8 * math.pi)] * 3, n))
    S2 = np.where(Bd, two, 0) - D0                 # two-body self corrections
    Sn = np.where(Bd, nemo - two, 0)               # many-body diagonal correction
    Orpy = np.where(Bd, 0, rpy)
    C2 = np.where(Bd, 0, two - rpy)                # two-body cross minus RPY (near pairs only)
    Cn = np.where(Bd, 0, nemo - two)               # many-body pair correction
    R = (np.linalg.norm(X - X.mean(0), axis=1).max())
    print(f"\n=== {path}  N={n}  cluster radius {R:.1f}  mean neighbours {near.sum() / n:.1f}  "
          f"far pairs {100 * far.sum() / (n * (n - 1)):.0f}%")

    base = D0 + Orpy
    combos = {
        "rpy": base,
        "rpy + S2 (2b self only)": base + S2,
        "rpy + C2 (2b cross only)": base + C2,
        "nemo2b = rpy + S2 + C2": base + S2 + C2,
        "nemo2b + Sn": base + S2 + C2 + Sn,
        "nemo2b + Cn": base + S2 + C2 + Cn,
        "nemo (all)": base + S2 + C2 + Sn + Cn,
        "rpy + Cn": base + Cn,
        "rpy + S2 + Sn (all self, rpy cross)": base + S2 + Sn,
    }
    print("-- lowest eigenvalue, units of the isolated-sphere mobility 1/(6 pi)")
    for k, M in combos.items():
        print(f"   {k:38s} {lam_min(M) / M0:+.4f}")

    # mean self mobility and mean pair coupling against distance
    tt = np.arange(6 * n).reshape(n, 6)[:, :3]
    def self_tt(M):
        return np.mean([np.trace(M[np.ix_(tt[i], tt[i])]) / 3 for i in range(n)]) / M0
    print(f"-- mean translational self mobility / m0: rpy 1.000  nemo2b {self_tt(two):.3f}  nemo {self_tt(nemo):.3f}")
    print("-- mean longitudinal / transverse TT pair coupling, ratio to RPY, by centre distance")
    iu = np.triu_indices(n, 1)
    rh = (X[iu[0]] - X[iu[1]]) / r[iu][:, None]
    def coeffs(M):
        blk = M.reshape(n, 6, n, 6)[iu[0], :3, iu[1], :3]      # (pairs, 3, 3)
        lon = np.einsum("pa,pab,pb->p", rh, blk, rh)
        tra = 0.5 * (np.einsum("paa->p", blk) - lon)
        return lon, tra
    cr, c2, cn = coeffs(rpy), coeffs(two), coeffs(nemo)
    edges = [2, 2.5, 3, 4, 5, 6, 7, 7.5, 8, 8.5, 9, 10, 12]
    for a, b in zip(edges[:-1], edges[1:]):
        m = (r[iu] > a) & (r[iu] <= b)
        if m.sum() == 0:
            continue
        print(f"   r in ({a:4.1f},{b:4.1f}]  pairs {m.sum():7d}  long: 2b {c2[0][m].sum() / cr[0][m].sum():.3f} "
              f"nemo {cn[0][m].sum() / cr[0][m].sum():.3f}   trans: 2b {c2[1][m].sum() / cr[1][m].sum():.3f} "
              f"nemo {cn[1][m].sum() / cr[1][m].sum():.3f}")

    # worst eigenvectors
    for name, M in (("nemo2b", combos["nemo2b = rpy + S2 + C2"]), ("nemo", combos["nemo (all)"])):
        w, V = eigh(M, subset_by_index=[0, 0])
        v = V[:, 0]
        p = (v.reshape(n, 6) ** 2).sum(1)
        rad = np.linalg.norm(X - X.mean(0), axis=1)
        print(f"-- worst eigenvector of {name}: lambda {w[0] / M0:+.4f}  translational share "
              f"{(v.reshape(n, 6)[:, :3] ** 2).sum():.2f}  participation {1 / (p ** 2).sum():.1f} of {n} particles  "
              f"weighted radius {np.sum(p * rad):.1f} (mean {rad.mean():.1f})")
        parts = {"D0": D0, "S2": S2, "Sn": Sn, "RPY near": np.where(expand(near), Orpy, 0),
                 "RPY far": np.where(expand(far), Orpy, 0), "C2": C2, "Cn": Cn}
        if name == "nemo2b":
            parts.pop("Sn"), parts.pop("Cn")
        print("   Rayleigh quotient by term: " + "  ".join(f"{k} {v @ P @ v / M0:+.3f}" for k, P in parts.items()))
        if name == "nemo":
            sh = []
            for a, b in zip([2, 3, 4, 5, 6, 7], [3, 4, 5, 6, 7, 8]):
                msk = expand((r > a) & (r <= b))
                sh.append(f"({a},{b}] {v @ np.where(msk, Cn, 0) @ v / M0:+.3f}")
            print("   Cn by distance shell: " + "  ".join(sh))

    full = combos["nemo (all)"]
    corr = full - rpy
    rng = np.random.default_rng(0)
    f = rng.standard_normal(6 * n)
    def report(tag, M):
        print(f"   {tag:52s} lambda_min {lam_min(M) / M0:+.4f}   change in M f: "
              f"{100 * np.linalg.norm((M - full) @ f) / np.linalg.norm(full @ f):.2f}%")
    print("-- candidate modifications (change is relative to the unmodified NeMO velocity for a random wrench)")
    report("unmodified", full)
    for r0 in (2.0, 4.0, 6.0, 7.0):
        w = taper(r, r0)
        report(f"taper pair corrections C2 + Cn from r = {r0:g} to 8", base + S2 + Sn + scale_blocks(C2 + Cn, w))
    w = taper(r, 4.0)
    report("taper only Cn from r = 4 to 8", base + S2 + Sn + C2 + scale_blocks(Cn, w))
    # extend the mean many-body screening of the pair coupling beyond the cutoff
    shell = expand((r > 7) & (r <= 8))
    s = float((np.where(shell, full, 0) * Orpy).sum() / (np.where(shell, Orpy, 0) ** 2).sum())
    report(f"far RPY scaled by its near-cutoff ratio s = {s:.3f}", full + (s - 1) * np.where(expand(far), Orpy, 0))
    for alpha in (0.75, 0.5, 0.25):
        report(f"rpy + {alpha} (nemo - rpy)", rpy + alpha * corr)
    for alpha in (0.5, 0.0):
        report(f"many-body pair correction scaled by {alpha}", full - (1 - alpha) * Cn)
    w_, V_ = eigh(full)
    clip = (V_ * np.maximum(w_, 1e-3 * M0)) @ V_.T
    report(f"eigenvalue clipping ({(w_ < 0).sum()} negative of {6 * n})", clip)


if __name__ == "__main__":
    np.set_printoptions(linewidth=200)
    for p in sys.argv[1:]:
        analyze(p)
