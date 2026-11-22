"""Candidate modifications that restore positive definiteness, on the dense matrices of spd_dump.py.
Reports the lowest eigenvalue and, where the dump carries a reference solution, the velocity error.

    python benchmarks/spd_fix.py artifacts/spd_diag/*.npz
"""
import math
import sys

import numpy as np
from scipy.linalg import eigh, sqrtm

RC = 8.0
M0 = 1 / (6 * math.pi)


def sym(M):
    return 0.5 * (M + M.T)


def lam_min(M):
    return float(eigh(M, eigvals_only=True, subset_by_index=[0, 0])[0])


def expand(mask):
    return np.kron(mask, np.ones((6, 6), dtype=bool))


def analyze(path):
    d = np.load(path)
    X = d["centers"]
    n = X.shape[0]
    rpy, two, nemo = sym(d["rpy"]), sym(d["nemo2b"]), sym(d["nemo"])
    r = np.linalg.norm(X[:, None] - X[None], axis=-1)
    eye = np.eye(n, dtype=bool)
    Bd, Far = expand(eye), expand(r > RC)
    Near = ~Bd & ~Far
    d0 = np.tile([M0] * 3 + [1 / (8 * math.pi)] * 3, n)
    Orpy = np.where(Bd, 0, rpy)
    far_rpy = np.where(Far, rpy, 0)
    have_truth = "velocity" in d.files
    if have_truth:
        f, u = d["forces"].reshape(-1), d["velocity"].reshape(-1)
    tr = np.arange(6 * n).reshape(n, 6)[:, :3].reshape(-1)

    # A = blockdiag(M_ii^{1/2} D0^{-1/2}) from NeMO's own diagonal blocks: A D0 A^T = diag blocks of NeMO
    A = np.zeros_like(nemo)
    amean = 0.0
    for i in range(n):
        s = slice(6 * i, 6 * i + 6)
        A[s, s] = np.real(sqrtm(nemo[s, s])) / np.sqrt(d0[s])[None, :]
        amean += np.trace(A[s, s][:3, :3]) / 3 / n
    cong = A @ rpy @ A.T                                    # positive definite by construction
    far_loc = np.where(Far, A @ Orpy @ A.T, 0)
    print(f"\n=== {path}  N={n}  mean neighbours {(Near.sum() / 36) / n:.1f}  mean translational A = {amean:.3f}")

    def report(tag, M):
        w = eigh(M, eigvals_only=True)
        line = f"   {tag:44s} lambda_min {w[0] / M0:+.4f}  negative {int((w < 0).sum()):4d}"
        if have_truth:
            e = M @ f - u
            line += (f"   error: all {100 * np.linalg.norm(e) / np.linalg.norm(u):5.2f}%  "
                     f"translational {100 * np.linalg.norm(e[tr]) / np.linalg.norm(u[tr]):5.2f}%")
        print(line, flush=True)

    report("rpy", rpy)
    report("nemo2b", two)
    report("nemo", nemo)
    for s in (0.95, 0.9, 0.85, 0.8, 0.7):
        report(f"nemo, far RPY x {s}", nemo + (s - 1) * far_rpy)
    report("nemo, far RPY -> A_i RPY A_j^T", nemo - far_rpy + far_loc)
    report("A RPY A^T (self from nemo, all pairs RPY)", cong)
    # congruence base plus the learned near-field pair blocks, relative to the screened base
    for s in (1.0, 0.5):
        report(f"A RPY A^T + {s} (nemo - A RPY A^T) near pairs", cong + s * np.where(Near, nemo - cong, 0))
    w, V = eigh(nemo)
    report("nemo, eigenvalues clipped at 0", (V * np.maximum(w, 0)) @ V.T)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyze(p)
