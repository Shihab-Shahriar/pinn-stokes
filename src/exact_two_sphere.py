"""Exact mobility functions of two equal spheres (lambda = 1) at arbitrary separation: the labels of the current
stack's two-body net (TwoBodyMLP, data/models/two_body_mlp32_exact.*, experiments/train_2b_mlp.py).

- x^a, x^c (motion along / rotation about the line of centres): closed-form bispherical sums
  (Stimson & Jeffery 1926 co-moving; Brenner 1961 / Maude 1961 approaching; Jeffery 1915 rotation).
- y^a, y^b, y^c (transverse): Jeffrey & Onishi (1984) twin-multipole series, recurrences as corrected by
  Townsend (2023), summed to K = 300 terms after subtracting the near-contact singular parts
  (g1/xi, g2 ln(1/xi), g3 xi ln(1/xi)) in closed form, which makes the remainder converge fast.
- Resistance -> mobility by inverting the 12x12 two-sphere resistance matrix.

Accuracy: Wilson's tabulated mobility functions (d = 2.025..4.5) to 1.6e-7, the series X^A against the bispherical
sums to 6e-7, and K-convergence < 1e-6. The series coefficients are stored in data/two_sphere_series_K300.npz; only
regenerating them needs numba (`python src/exact_two_sphere.py --regen`, a few minutes).

    from src.exact_two_sphere import network_coefficients, mobility_functions
    c = network_coefficients(d)    # (n, 10) in the two-body nets' convention: cross c0..c4, self c5..c9
    f = mobility_functions(d)      # dict of the ten scalars xa11, ya11, yb11, xc11, yc11, xa12, ... (Wilson's convention)

Ported from the paper checkout (tmps/two_body_series/exact_two_sphere.py + build_exact_lut.to_coeffs), 2026-11-15.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np

K = 300  # series terms
SERIES_PATH = Path(__file__).resolve().parents[1] / "data" / "two_sphere_series_K300.npz"


# ----------------------------------------------------------------------------- series coefficients (numba, regen only)
def _binom_table(nmax):
    B = np.zeros((nmax + 1, nmax + 1))
    for n in range(nmax + 1):
        for k in range(n + 1):
            B[n, k] = float(comb(n, k))
    return B


def _rec_xa(K, BIN):
    P = np.zeros((K + 3, K + 1, K + 1)); V = np.zeros_like(P)
    P[1, 0, 0] = 1.0; V[1, 0, 0] = 1.0
    for T in range(1, K + 1):
        for p in range(T + 1):
            q = T - p
            for n in range(1, K + 2):
                o = 0.0; ov = 0.0
                for s in range(1, q + 1):
                    b = BIN[n + s, n]
                    t = 0.0
                    if p - n + 1 >= 0:
                        t += n * (2 * n + 1) * (2 * n * s - n - s + 2) / (2.0 * (n + 1) * (2 * s - 1) * (n + s)) * P[s, q - s, p - n + 1]
                        if q - s - 2 >= 0:
                            t -= n * (4 * n * n - 1) / (2.0 * (n + 1) * (2 * s + 1)) * V[s, q - s - 2, p - n + 1]
                    if p - n - 1 >= 0:
                        t -= n * (2 * n - 1) / (2.0 * (n + 1)) * P[s, q - s, p - n - 1]
                        ov += b * P[s, q - s, p - n - 1]
                    o += b * t
                P[n, p, q] = o
                V[n, p, q] = o - 2.0 * n / ((n + 1) * (2 * n + 3)) * ov
    return P


def _rec_y(K, BIN, yc):
    """yc=False: Y^A/Y^B family (P_100 = V_100 = 1); yc=True: Y^C family (Q_100 = 1)."""
    P = np.zeros((K + 3, K + 1, K + 1)); V = np.zeros_like(P); Q = np.zeros_like(P)
    if yc:
        Q[1, 0, 0] = 1.0
    else:
        P[1, 0, 0] = 1.0; V[1, 0, 0] = 1.0
    for T in range(1, K + 1):
        for p in range(T + 1):
            q = T - p
            for n in range(1, K + 2):
                o = 0.0; oq = 0.0; ov = 0.0
                for s in range(1, q + 1):
                    b = BIN[n + s, n + 1]
                    t = 0.0
                    if p - n + 1 >= 0:
                        t += ((2 * n + 1) / (2.0 * (n + 1)) * (3 * (n + s) - (n * s + 1) * (2 * n * s - s - n + 2))
                              / (s * (n + s) * (2 * s - 1)) * P[s, q - s, p - n + 1])
                        if q - s - 2 >= 0:
                            t += n * (4 * n * n - 1) / (2.0 * (n + 1) * (2 * s + 1)) * V[s, q - s - 2, p - n + 1]
                        if q - s - 1 >= 0:
                            t -= 2.0 * (4 * n * n - 1) / (3.0 * (n + 1)) * Q[s, q - s - 1, p - n + 1]
                    if p - n - 1 >= 0:
                        t += n * (2 * n - 1) / (2.0 * (n + 1)) * P[s, q - s, p - n - 1]
                        ov += b * P[s, q - s, p - n - 1]
                    o += b * t
                    if p - n >= 0:
                        tq = -3.0 / (2.0 * n * s * (n + 1)) * P[s, q - s, p - n]
                        if q - s - 1 >= 0:
                            tq += s / (n + 1.0) * Q[s, q - s - 1, p - n]
                        oq += b * tq
                P[n, p, q] = o
                Q[n, p, q] = oq
                V[n, p, q] = o + 2.0 * n / ((n + 1) * (2 * n + 3)) * ov
    return P, Q


def series_coeffs(K=K):
    """Recompute a_m (m = 0..K) such that each function = sum_m a_m u^m, u = 2/s, lambda = 1 (needs numba)."""
    from numba import njit
    rec_xa, rec_y = njit(_rec_xa), njit(_rec_y)
    BIN = _binom_table(2 * K + 4)
    m = np.arange(K + 1)
    two = 2.0 ** -m
    Pxa = rec_xa(K, BIN)
    Pya, Qya = rec_y(K, BIN, False)
    _, Qyc = rec_y(K, BIN, True)
    tot = lambda A: np.array([sum(A[1, k - q, q] for q in range(k + 1)) for k in range(K + 1)])  # noqa: E731
    a_xa = two * tot(Pxa)            # X^A_11 (even m), -X^A_12 (odd m)
    a_ya = two * tot(Pya)            # Y^A_11 (even), -Y^A_12 (odd)
    a_yb = 2 * two * tot(Qya)        # Y^B_11 (odd), -Y^B_12 (even)
    a_yc = two * tot(Qyc)            # Y^C_11 (even), Y^C_12 (odd)
    return dict(xa=a_xa, ya=a_ya, yb=a_yb, yc=a_yc)


@lru_cache(maxsize=1)
def _stored_coeffs():
    z = np.load(SERIES_PATH)
    return {k: z[k] for k in ("xa", "ya", "yb", "yc")}


def load_series_coeffs() -> dict:
    return dict(_stored_coeffs())


# ----------------------------------------------------------------------------- summation
# near-contact singular coefficients (Townsend 2023, lambda = 1): value ~ g1/xi + g2 ln(1/xi) + g3 xi ln(1/xi)
G = {"xa": (1 / 4, 9 / 40, 3 / 112), "ya": (0.0, 1 / 6, 0.0), "yb": (0.0, -1 / 4, -1 / 8),
     "yc11": (0.0, 1 / 5, 47 / 250), "yc12": (0.0, 1 / 20, 31 / 500)}


def _sing(u, parity, g, K):
    """Closed form S(u) and its Taylor coefficients s_m (same parity) for the singular part."""
    g1, g2, g3 = g
    m = np.arange(K + 1, dtype=float)
    sm = np.zeros(K + 1)
    if parity == 0:
        S = g1 / (1 - u**2) - g2 * np.log(1 - u**2) - g3 * (1 - u**2) * np.log(1 - u**2)
        ev = (np.arange(K + 1) % 2 == 0)
        sm[ev] = g1
        sm[2:][ev[2:]] += g2 * 2 / m[2:][ev[2:]]
        sm[2] += g3
        sel = ev & (np.arange(K + 1) >= 4)
        sm[sel] += -4 * g3 / (m[sel] * (m[sel] - 2))
    else:
        L = np.log((1 + u) / (1 - u))
        S = g1 * u / (1 - u**2) + g2 * L + g3 * (1 - u**2) * L
        od = (np.arange(K + 1) % 2 == 1)
        sm[od] = g1 + g2 * 2 / m[od]
        sm[1] += 2 * g3
        sel = od & (np.arange(K + 1) >= 3)
        sm[sel] += -4 * g3 / (m[sel] * (m[sel] - 2))
    return S, sm


def summed(a, u, parity, g, K=K, accelerate=True):
    u = np.atleast_1d(u)[:, None]
    m = np.arange(K + 1)
    mask = (m % 2 == parity)
    if not accelerate:
        return np.sum(np.where(mask, a[:K + 1] * u**m, 0.0), axis=1)
    S, sm = _sing(u[:, 0], parity, g, K)
    return S + np.sum(np.where(mask, (a[:K + 1] - sm) * u**m, 0.0), axis=1)


def resistance_series(s, coef=None, K=K):
    """The transverse (and X^A) resistance functions from the twin-multipole series."""
    coef = load_series_coeffs() if coef is None else coef
    u = 2.0 / np.asarray(s, float)
    R = {}
    R["XA11"] = summed(coef["xa"], u, 0, G["xa"], K)
    R["XA12"] = -summed(coef["xa"], u, 1, G["xa"], K)
    R["YA11"] = summed(coef["ya"], u, 0, G["ya"], K)
    R["YA12"] = -summed(coef["ya"], u, 1, G["ya"], K)
    R["YB11"] = summed(coef["yb"], u, 1, G["yb"], K)
    R["YB12"] = -summed(coef["yb"], u, 0, G["yb"], K)
    R["YC11"] = summed(coef["yc"], u, 0, G["yc11"], K)
    R["YC12"] = summed(coef["yc"], u, 1, G["yc12"], K)
    return R


def bispherical(s, nmax=4000):
    """Exact axisymmetric resistances (units 6 pi mu a, 8 pi mu a^3) from bispherical coordinates."""
    s = np.atleast_1d(np.asarray(s, float))
    out = {k: np.zeros_like(s) for k in ("co", "sq", "rot_counter", "rot_co")}
    for i, si in enumerate(s):
        al = np.arccosh(si / 2)
        nm = int(min(nmax, 340 / al))
        n = np.arange(1, nm + 1, dtype=float)
        w = n * (n + 1) / ((2 * n - 1) * (2 * n + 3))
        sh, sh2 = np.sinh(al), np.sinh(2 * al)
        A = np.sinh((n + 0.5) * al); C = np.cosh((n + 0.5) * al); D = np.sinh((2 * n + 1) * al)
        co = 1 - (4 * A**2 - (2 * n + 1)**2 * sh**2) / (2 * D + (2 * n + 1) * sh2)
        sq = (4 * C**2 + (2 * n + 1)**2 * sh**2) / (2 * D - (2 * n + 1) * sh2) - 1
        out["co"][i] = 4 / 3 * sh * np.sum(w * co)
        out["sq"][i] = 4 / 3 * sh * np.sum(w * sq)
        cs = (sh / np.sinh(n * al))**3
        out["rot_counter"][i] = np.sum(cs)
        out["rot_co"][i] = np.sum(cs * (-1.0)**(n + 1))
    return out


def eps_dot(d):
    e = np.zeros((3, 3))
    e[0, 1], e[1, 2], e[2, 0] = d[2], d[0], d[1]
    e[1, 0], e[2, 1], e[0, 2] = -d[2], -d[0], -d[1]
    return e


def mobility_functions(s, coef=None, K=K, yb_sign=1.0):
    """Ten mobility scalars at centre distances s > 2 (same projection/sign convention as the Wilson table)."""
    s = np.atleast_1d(np.asarray(s, float))
    assert np.all(s > 2.0), "overlapping or touching spheres"
    R = resistance_series(s, coef, K)
    B = bispherical(s)
    d = np.array([0.0, 0.0, 1.0]); P = np.outer(d, d); Q = np.eye(3) - P; E = eps_dot(d)
    out = {k: np.zeros_like(s) for k in ("xa11", "ya11", "yb11", "xc11", "yc11", "xa12", "ya12", "yb12", "xc12", "yc12")}
    for i in range(len(s)):
        XA11 = 0.5 * (B["co"][i] + B["sq"][i]); XA12 = 0.5 * (B["co"][i] - B["sq"][i])
        XC11 = 0.5 * (B["rot_co"][i] + B["rot_counter"][i]); XC12 = 0.5 * (B["rot_co"][i] - B["rot_counter"][i])
        A11 = 6 * np.pi * (XA11 * P + R["YA11"][i] * Q); A12 = 6 * np.pi * (XA12 * P + R["YA12"][i] * Q)
        C11 = 8 * np.pi * (XC11 * P + R["YC11"][i] * Q); C12 = 8 * np.pi * (XC12 * P + R["YC12"][i] * Q)
        B11 = yb_sign * 4 * np.pi * R["YB11"][i] * E; B12 = yb_sign * 4 * np.pi * R["YB12"][i] * E
        B22, B21 = -B11, -B12          # exchange symmetry for equal spheres (d -> -d)
        # rows (F1, T1, F2, T2), cols (U1, Om1, U2, Om2); Btilde_ab = B_ba^T
        Rm = np.block([[A11, B11.T, A12, B21.T],
                       [B11, C11, B12, C12],
                       [A12, B12.T, A11, B22.T],
                       [B21, C12, B22, C11]])
        M = np.linalg.inv(Rm)
        for tag, col in (("11", 0), ("12", 6)):
            a = M[0:3, col:col + 3] * 6 * np.pi
            b = M[3:6, col:col + 3] * 4 * np.pi
            c = M[3:6, col + 3:col + 6] * 8 * np.pi
            out["xa" + tag][i] = np.sum(a * P); out["ya" + tag][i] = np.sum(a * Q) / 2
            out["yb" + tag][i] = np.sum(b * E) / 2
            out["xc" + tag][i] = np.sum(c * P); out["yc" + tag][i] = np.sum(c * Q) / 2
    return out


# ----------------------------------------------------------------------------- the two-body nets' convention
def to_network_coefficients(f: dict) -> np.ndarray:
    """Mobility scalars -> the ten coefficients the two-body nets predict (n, 10): cross c0..c4 (FtModel), self
    c5..c9 (FsModel), with K_t = make_mobility(c0..c4), K_s = make_mobility(c5..c9) (model_archs.TwoBodyCombined)."""
    six, four, eight = 6 * np.pi, 4 * np.pi, 8 * np.pi
    return np.stack([f["xa12"] / six, f["ya12"] / six, -f["yb12"] / four, f["xc12"] / eight, f["yc12"] / eight,
                     (f["xa11"] - 1) / six, (f["ya11"] - 1) / six, -f["yb11"] / four,
                     (f["xc11"] - 1) / eight, (f["yc11"] - 1) / eight], 1)


def network_coefficients(d) -> np.ndarray:
    """Exact (n, 10) two-body coefficients at centre distances d (float64)."""
    return to_network_coefficients(mobility_functions(d))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regen", action="store_true", help=f"recompute the series coefficients into {SERIES_PATH}")
    args = ap.parse_args()
    if args.regen:
        c = series_coeffs()
        old = _stored_coeffs() if SERIES_PATH.exists() else None
        np.savez(SERIES_PATH, **c)
        if old is not None:
            print("max |new - stored| / |stored|:", max(float(np.max(np.abs(c[k] - old[k]) / np.maximum(np.abs(old[k]), 1e-300)))
                                                     for k in c))
        print(f"-> {SERIES_PATH}")
    d = np.array([2.01, 2.1, 3.0, 6.0])
    f = mobility_functions(d)
    for i, di in enumerate(d):
        print(f"d={di:5.2f}  " + "  ".join(f"{k}={f[k][i]:+.6f}" for k in f))
