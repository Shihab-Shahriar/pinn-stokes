"""Exact mobility of two UNEQUAL spheres (radii a1, a2, lambda = a2/a1) at arbitrary separation.

Generalises src/exact_two_sphere.py (lambda = 1) to any size ratio with the Jeffrey & Onishi (1984)
twin-multipole series: the recurrences there are already lambda-general (P_npq multiplies t1^p t2^q), so this
module stores the full P_1pq / Q_1pq tables instead of their q-sums, and sums

    f_k(lambda) = 2^k sum_q P_1(k-q)q lambda^q,   X_11 = sum_k f_k (1+lambda)^-k s^-k,   s = 2 r / (a1 + a2)

after subtracting the near-contact singular parts (g1/xi, g2 ln(1/xi), g3 xi ln(1/xi), lambda-dependent g's from
J&O) in closed form.  X^C (rotation about the line of centres, non-singular) is summed directly.  The 22 / 21
functions follow from lambda -> 1/lambda.  Resistance -> mobility by inverting the 12x12 matrix.

    M = pair_mobility(a1, a2, r)      # (n, 12, 12), sphere 1 at the origin, sphere 2 at +r z, mu = 1,
                                      # rows/cols (U1, Om1, U2, Om2) / (F1, T1, F2, T2)

Validated against src/exact_two_sphere.py at lambda = 1 and against the polydisperse MFS (tests/test_poly.py).
Series tables: data/two_sphere_series_poly_K<K>.npz (python src/poly/exact_two_sphere_poly.py --regen, numba).
"""
from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exact_two_sphere import _binom_table, _rec_xa, _rec_y, _sing  # noqa: E402

K = 400
SERIES_PATH = ROOT / "data" / f"two_sphere_series_poly_K{K}.npz"


def _rec_xc(K, BIN):
    Q = np.zeros((K + 3, K + 1, K + 1))
    Q[1, 0, 0] = 1.0
    for T in range(1, K + 1):
        for p in range(T + 1):
            q = T - p
            for n in range(1, K + 2):
                if p - n < 0:
                    continue
                o = 0.0
                for s in range(1, q + 1):
                    if q - s - 1 >= 0:
                        o += BIN[n + s, n] * s / (n + 1.0) * Q[s, q - s - 1, p - n]
                Q[n, p, q] = o
    return Q


def series_tables(K=K):
    from numba import njit
    BIN = _binom_table(2 * K + 4)
    Pxa = njit(_rec_xa)(K, BIN)[1].copy()
    rec_y = njit(_rec_y)
    Pya, Qya = rec_y(K, BIN, False)
    Pya, Qya = Pya[1].copy(), Qya[1].copy()
    _, Qyc = rec_y(K, BIN, True)
    Qyc = Qyc[1].copy()
    Qxc = njit(_rec_xc)(K, BIN)[1].copy()
    return dict(xa=Pxa, ya=Pya, yb=Qya, yc=Qyc, xc=Qxc)


@lru_cache(maxsize=1)
def _tables():
    z = np.load(SERIES_PATH)
    return {k: z[k] for k in ("xa", "ya", "yb", "yc", "xc")}


def _coef(tab, lam, extra_odd_lam=False, K=K):
    """c_m = 2^-m (1+lam)^-m f_m(lam) = sum_q T[m-q, q] (1/(1+lam))^(m-q) (lam/(1+lam))^q   (m = 0..K).
    extra_odd_lam: the Y^C / X^C convention f_k = 2^k sum_q Q lam^(q + k mod 2)."""
    x, y = 1.0 / (1.0 + lam), lam / (1.0 + lam)
    k = np.arange(K + 1)
    W = tab[:K + 1, :K + 1] * (x ** k)[:, None] * (y ** k)[None, :]          # T ~ 2^m, x^p y^q may underflow to 0
    m = k[:, None] + k[None, :]
    c = np.bincount(m.ravel(), weights=W.ravel(), minlength=2 * K + 1)[:K + 1]
    if extra_odd_lam:
        c[1::2] *= lam
    return c


def g_coeffs(lam):
    l = lam
    return {
        "xa": (2 * l**2 / (1 + l)**3, l * (1 + 7 * l + l**2) / (5 * (1 + l)**3),
               (1 + 18 * l - 29 * l**2 + 18 * l**3 + l**4) / (42 * (1 + l)**3)),
        "ya": (0.0, 4 * l * (2 + l + 2 * l**2) / (15 * (1 + l)**3),
               2 * (16 - 45 * l + 58 * l**2 - 45 * l**3 + 16 * l**4) / (375 * (1 + l)**3)),
        "yb": (0.0, -l * (4 + l) / (5 * (1 + l)**2), -(32 - 33 * l + 83 * l**2 + 43 * l**3) / (250 * (1 + l)**2)),
        "yc11": (0.0, 2 * l / (5 * (1 + l)), (8 + 6 * l + 33 * l**2) / (125 * (1 + l))),
        "yc12": (0.0, 4 * l**2 / (5 * (1 + l)**4), 2 * l * (43 - 24 * l + 43 * l**2) / (125 * (1 + l)**4)),
    }


def _summed(c, u, parity, g, K, accelerate=True):
    m = np.arange(K + 1)
    mask = (m % 2 == parity)
    if not accelerate or g is None:
        return np.sum(np.where(mask, c[:K + 1] * u**m, 0.0))
    S, sm = _sing(np.array([u]), parity, g, K)
    return S[0] + np.sum(np.where(mask, (c[:K + 1] - sm) * u**m, 0.0))


@lru_cache(maxsize=4096)
def _coef_set(lam, K):
    T = _tables()
    return dict(xa=_coef(T["xa"], lam, K=K), ya=_coef(T["ya"], lam, K=K), yb=2 * _coef(T["yb"], lam, K=K),
                yc=_coef(T["yc"], lam, True, K=K), xc=_coef(T["xc"], lam, True, K=K))


def resistance_11_12(s, lam, K=K, accelerate=True):
    """J&O resistance functions X^A_11, X^A_12, Y^A_11, Y^A_12, Y^B_11, Y^B_12, X^C_11, X^C_12, Y^C_11, Y^C_12
    at scaled distance s = 2r/(a1+a2) and ratio lam = a2/a1 (scalars)."""
    c = _coef_set(float(lam), K)
    g = g_coeffs(lam)
    u = 2.0 / s
    l1 = 1.0 + lam
    R = {}
    R["XA11"] = _summed(c["xa"], u, 0, g["xa"], K, accelerate)
    R["XA12"] = -(2 / l1) * _summed(c["xa"], u, 1, g["xa"], K, accelerate)
    R["YA11"] = _summed(c["ya"], u, 0, g["ya"], K, accelerate)
    R["YA12"] = -(2 / l1) * _summed(c["ya"], u, 1, g["ya"], K, accelerate)
    R["YB11"] = _summed(c["yb"], u, 1, g["yb"], K, accelerate)
    R["YB12"] = -(4 / l1**2) * _summed(c["yb"], u, 0, g["yb"], K, accelerate)
    R["YC11"] = _summed(c["yc"], u, 0, g["yc11"], K, accelerate)
    R["YC12"] = _summed(8 / l1**3 * c["yc"], u, 1, g["yc12"], K, accelerate)
    R["XC11"] = _summed(c["xc"], u, 0, None, K)
    R["XC12"] = -(8 / l1**3) * _summed(c["xc"], u, 1, None, K)
    return R


def _eps_z():
    e = np.zeros((3, 3))
    e[0, 1], e[1, 0] = 1.0, -1.0
    return e


def pair_resistance(a1, a2, r, K=K, accelerate=True):
    """12x12 resistance matrix: rows (F1, T1, F2, T2), cols (U1, Om1, U2, Om2); sphere 2 at +r z; mu = 1."""
    lam = a2 / a1
    s = 2 * r / (a1 + a2)
    assert s > 2.0
    R1 = resistance_11_12(s, lam, K, accelerate)
    R2 = resistance_11_12(s, 1.0 / lam, K, accelerate)       # 22 / 21 functions
    P = np.zeros((3, 3)); P[2, 2] = 1.0
    Q = np.eye(3) - P
    E = _eps_z()
    pi = np.pi
    A11 = 6 * pi * a1 * (R1["XA11"] * P + R1["YA11"] * Q)
    A22 = 6 * pi * a2 * (R2["XA11"] * P + R2["YA11"] * Q)
    A12 = 3 * pi * (a1 + a2) * (R1["XA12"] * P + R1["YA12"] * Q)
    C11 = 8 * pi * a1**3 * (R1["XC11"] * P + R1["YC11"] * Q)
    C22 = 8 * pi * a2**3 * (R2["XC11"] * P + R2["YC11"] * Q)
    C12 = pi * (a1 + a2)**3 * (R1["XC12"] * P + R1["YC12"] * Q)
    B11 = 4 * pi * a1**2 * R1["YB11"] * E
    B12 = pi * (a1 + a2)**2 * R1["YB12"] * E
    B22 = -4 * pi * a2**2 * R2["YB11"] * E
    B21 = -pi * (a1 + a2)**2 * R2["YB12"] * E
    return np.block([[A11, B11.T, A12, B21.T],
                     [B11, C11, B12, C12],
                     [A12, B12.T, A22, B22.T],
                     [B21, C12, B22, C22]])


def pair_mobility(a1, a2, r, K=K, accelerate=True):
    a1, a2, r = np.broadcast_arrays(*(np.atleast_1d(np.asarray(x, float)) for x in (a1, a2, r)))
    return np.stack([np.linalg.inv(pair_resistance(a1[i], a2[i], r[i], K, accelerate)) for i in range(len(r))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regen", action="store_true")
    args = ap.parse_args()
    if args.regen:
        np.savez(SERIES_PATH, **series_tables())
        print("->", SERIES_PATH)
    from src.exact_two_sphere import mobility_functions
    for d in (2.02, 2.1, 3.0, 6.0):
        f = mobility_functions(np.array([d]))
        M = pair_mobility(1.0, 1.0, d)[0]
        ref = np.array([f["xa11"][0], f["ya11"][0], f["xc11"][0], f["yc11"][0], f["xa12"][0], f["ya12"][0], f["xc12"][0], f["yc12"][0], f["yb11"][0], f["yb12"][0]])
        got = np.array([M[2, 2] * 6 * np.pi, M[0, 0] * 6 * np.pi, M[5, 5] * 8 * np.pi, M[3, 3] * 8 * np.pi,
                        M[2, 8] * 6 * np.pi, M[0, 6] * 6 * np.pi, M[5, 11] * 8 * np.pi, M[3, 9] * 8 * np.pi,
                        M[3, 1] * 4 * np.pi, M[3, 7] * 4 * np.pi])
        print(d, np.abs(got - ref).max(), np.abs(np.abs(got[8:]) - np.abs(ref[8:])).max())
