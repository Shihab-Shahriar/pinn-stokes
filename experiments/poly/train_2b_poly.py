#!/usr/bin/env python3
"""Train the two-body net for unequal spheres (src/poly/models.TwoBodyPoly) on the exact two-sphere mobility
(src/poly/exact_two_sphere_poly.py).  No MFS.

    python experiments/poly/train_2b_poly.py --lam-max 4 --hidden 64          # -> experiments/runs_poly/2b_L4_h64/

Data: unordered pairs (a_1 = 1, a_2 = lambda >= 1), lambda log-uniform in [1, lam_max] (a fraction --frac-equal
exactly 1); scaled distance s = 2 r / (a_1 + a_2) up to 8.5, half uniform in s and half log-uniform in the gap,
down to a surface gap of --gap-min small-sphere radii.  Both orderings of every pair are fitted.
Loss (all relative): cross-block error^2 / |cross block|^2 + self-block error^2 / |M0|^2, for both orderings,
+ --w-energy * the squared relative error of the 12x12 pair mobility in its own energy norm,
|| L^-1 (M_pred - M) L^-T ||_F^2 / 12 with M = L L^T, which weights the near-contact relative-motion (lubrication)
modes by their own small mobility.
Recipe: fp64, Adam (cosine 1e-2 -> 1e-5) then L-BFGS, full batch.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path = [p for p in sys.path if p != str(ROOT)]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.poly.exact_two_sphere_poly import pair_mobility  # noqa: E402
from src.poly.models import TwoBodyPoly, pair_features  # noqa: E402

PI = math.pi
M0N2 = 1 + 2 + 0.5625 * 3


def labels_from_M(M: np.ndarray, lam: np.ndarray):
    """Exact 12x12 (a_1 = 1 at the origin, a_2 = lam at +z) -> coefficients (n, 11) of the ordered pairs (1 <- 2), (2 <- 1)."""
    ab = 0.5 * (1 + lam)
    c12 = np.stack([(M[:, 2, 2] - 1 / (6 * PI)) * 6 * PI, (M[:, 0, 0] - 1 / (6 * PI)) * 6 * PI, M[:, 3, 1] * 4 * PI,
                    (M[:, 5, 5] - 1 / (8 * PI)) * 8 * PI, (M[:, 3, 3] - 1 / (8 * PI)) * 8 * PI,
                    M[:, 2, 8] * 6 * PI * ab, M[:, 0, 6] * 6 * PI * ab, M[:, 3, 7] * 4 * PI * ab**2, M[:, 0, 10] * 4 * PI * ab**2,
                    M[:, 5, 11] * 8 * PI * ab**3, M[:, 3, 9] * 8 * PI * ab**3], 1)
    c21 = np.stack([(M[:, 8, 8] - 1 / (6 * PI * lam)) * 6 * PI * lam, (M[:, 6, 6] - 1 / (6 * PI * lam)) * 6 * PI * lam,
                    -M[:, 9, 7] * 4 * PI * lam**2,
                    (M[:, 11, 11] - 1 / (8 * PI * lam**3)) * 8 * PI * lam**3, (M[:, 9, 9] - 1 / (8 * PI * lam**3)) * 8 * PI * lam**3,
                    M[:, 8, 2] * 6 * PI * ab, M[:, 6, 0] * 6 * PI * ab, -M[:, 9, 1] * 4 * PI * ab**2, -M[:, 6, 4] * 4 * PI * ab**2,
                    M[:, 11, 5] * 8 * PI * ab**3, M[:, 9, 3] * 8 * PI * ab**3], 1)
    return c12, c21


def assemble12(c12: torch.Tensor, c21: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """Coefficients of both orderings -> the 12x12 pair mobility (a_1 = 1, a_2 = lam, sphere 2 at +z)."""
    from src.poly.models import assemble_blocks, self_mobility
    n = len(lam)
    e = torch.zeros((n, 3), dtype=lam.dtype)
    e[:, 2] = 1.0
    one = torch.ones_like(lam)
    ab = 0.5 * (1 + lam)
    Ks1, K12 = assemble_blocks(c12, e, one, ab)
    Ks2, K21 = assemble_blocks(c21, -e, lam, ab)
    top = torch.cat([self_mobility(one) + Ks1, K12], 2)
    bot = torch.cat([K21, self_mobility(lam) + Ks2], 2)
    return torch.cat([top, bot], 1)


def sample(n: int, lam_max: float, gap_min: float, seed: int, frac_equal: float = 0.1, s_max: float = 8.5):
    rng = np.random.default_rng(seed)
    lam = np.exp(rng.uniform(0, np.log(lam_max), n)) if lam_max > 1 else np.ones(n)
    lam[rng.random(n) < frac_equal] = 1.0
    xi_min = gap_min * 2 / (1 + lam)                       # gap_min small radii, in units of abar
    xi = np.where(rng.random(n) < 0.5, rng.uniform(xi_min, s_max - 2, n),
                  np.exp(rng.uniform(np.log(xi_min), np.log(s_max - 2), n)))
    return lam, 2 + xi


def args_pool():
    return int(os.environ.get("POLY_LABEL_WORKERS", "8"))


def make_set(n, lam_max, gap_min, seed):
    lam, s = sample(n, lam_max, gap_min, seed)
    cache = ROOT / "tmp" / "poly_2b_labels" / f"n{n}_L{lam_max:g}_g{gap_min:g}_s{seed}.npy"
    if cache.exists():
        M = np.load(cache)
    else:
        from multiprocessing import Pool
        with Pool(args_pool()) as pool:                 # 26 ms per pair serially
            M = np.concatenate(pool.starmap(pair_mobility, [(1.0, l, x) for l, x in
                                                            zip(np.array_split(lam, 64), np.array_split(s * (1 + lam) / 2, 64))]))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, M)
    c12, c21 = labels_from_M(M, lam)
    Linv = np.linalg.inv(np.linalg.cholesky(M))
    t = lambda x: torch.as_tensor(x, dtype=torch.float64)  # noqa: E731
    return dict(lam=t(lam), s=t(s), beta=t((lam - 1) / (lam + 1)), c12=t(c12), c21=t(c21), M=t(M), Linv=t(Linv))


def cross_n2(c):
    return c[:, 5]**2 + 2 * c[:, 6]**2 + 2 * (1.5 * c[:, 7])**2 + 2 * (1.5 * c[:, 8])**2 + 0.5625 * (c[:, 9]**2 + 2 * c[:, 10]**2)


def self_n2(c):
    return c[:, 0]**2 + 2 * c[:, 1]**2 + 4 * (1.5 * c[:, 2])**2 + 0.5625 * (c[:, 3]**2 + 2 * c[:, 4]**2)


def errors(model, D):
    """Per-sample relative errors: cross block, self block / |M0| (both orderings, rms), 12x12 energy norm."""
    p12, p21 = model.coefficients(D["s"], D["beta"])
    ec = (cross_n2(p12 - D["c12"]) / cross_n2(D["c12"]) + cross_n2(p21 - D["c21"]) / cross_n2(D["c21"])) / 2
    es = (self_n2(p12 - D["c12"]) + self_n2(p21 - D["c21"])) / (2 * M0N2)
    dM = assemble12(p12, p21, D["lam"]) - D["M"]
    en = (D["Linv"] @ dM @ D["Linv"].transpose(1, 2)).pow(2).sum((1, 2)) / 12
    return ec, es, en


def table(model, lam_max, gap_min):
    """Max / rms errors (%) by size ratio and gap (in small-sphere radii) on a dense grid."""
    out = {}
    lams = [l for l in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0) if l <= lam_max * 1.0001]
    for lam in lams:
        for lo, hi in ((gap_min, 0.1), (0.1, 0.5), (0.5, 3.25 * (1 + lam))):
            g = np.exp(np.linspace(np.log(lo), np.log(hi), 80))
            l = np.full_like(g, lam)
            s = 2 + g * 2 / (1 + lam)
            M = pair_mobility(1.0, l, s * (1 + l) / 2)
            c12, c21 = labels_from_M(M, l)
            t = lambda x: torch.as_tensor(x, dtype=torch.float64)  # noqa: E731
            D = dict(lam=t(l), s=t(s), beta=t((l - 1) / (l + 1)), c12=t(c12), c21=t(c21), M=t(M),
                     Linv=t(np.linalg.inv(np.linalg.cholesky(M))))
            with torch.no_grad():
                ec, es, en = (100 * x.sqrt() for x in errors(model, D))
            out[f"lam {lam:g} gap {lo:g}-{hi:g}"] = [round(float(x), 4) for x in (ec.max(), es.max(), en.max(), en.pow(2).mean().sqrt())]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lam-max", type=float, default=4.0)
    ap.add_argument("--gap-min", type=float, default=0.02)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--n-train", type=int, default=24000)
    ap.add_argument("--adam-steps", type=int, default=20000)
    ap.add_argument("--lbfgs-iters", type=int, default=6000)
    ap.add_argument("--w-energy", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--labels-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = args.out or Path(f"experiments/runs_poly/2b_L{args.lam_max:g}_h{args.hidden}x{args.depth}")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    Dtr = make_set(args.n_train, args.lam_max, args.gap_min, 10)
    Dva = make_set(4000, args.lam_max, args.gap_min, 11)
    # consistency of the label conventions: the labels must rebuild the exact matrix, and c8(beta) = c7(-beta)
    assert float((assemble12(Dtr["c12"], Dtr["c21"], Dtr["lam"]) - Dtr["M"]).abs().max()) < 1e-12
    assert float((Dtr["c12"][:, 8] - Dtr["c21"][:, 7]).abs().max()) < 1e-10
    print(f"labels: {time.time() - t0:.0f}s", flush=True)
    if args.labels_only:
        return
    model = TwoBodyPoly(args.hidden, args.depth).double()
    X = torch.cat([pair_features(Dtr["s"], Dtr["beta"]), pair_features(Dtr["s"], -Dtr["beta"])])
    model.x_mean.copy_(X.mean(0)); model.x_std.copy_(X.std(0).clamp_min(1e-6))
    raw12 = torch.cat([Dtr["c12"][:, :7], Dtr["c12"][:, 9:], Dtr["c12"][:, 7:8]], 1)     # trunk output order
    raw21 = torch.cat([Dtr["c21"][:, :7], Dtr["c21"][:, 9:], Dtr["c21"][:, 7:8]], 1)
    Y = torch.cat([raw12, raw21])
    model.y_mean.copy_(Y.mean(0)); model.y_std.copy_(Y.std(0).clamp_min(1e-9))

    def loss(D):
        ec, es, en = errors(model, D)
        return (ec + es + args.w_energy * en).mean()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.adam_steps, eta_min=1e-5)
    for it in range(args.adam_steps):
        L = loss(Dtr)
        opt.zero_grad(); L.backward(); opt.step(); sched.step()
        if it % 2000 == 0:
            print(f"adam {it:6d} train {L.item():.3e} {time.time() - t0:.0f}s", flush=True)
    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=200, history_size=100, tolerance_grad=0,
                            tolerance_change=0, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        L = loss(Dtr)
        L.backward()
        return L
    for k in range(args.lbfgs_iters // 200):
        L = opt.step(closure)
        if k % 5 == 0:
            print(f"lbfgs {200 * (k + 1):6d} train {L.item():.3e} {time.time() - t0:.0f}s", flush=True)
    with torch.no_grad():
        final = {"train_loss": float(loss(Dtr)), "val_loss": float(loss(Dva)), "train_time_s": time.time() - t0}
    tab = table(model, args.lam_max, args.gap_min)
    torch.save(model.state_dict(), out / "model.wt")
    side = dict(model="TwoBodyPoly", hidden=args.hidden, depth=args.depth, lam_max=args.lam_max, gap_min=args.gap_min,
                parameters=int(sum(p.numel() for p in model.parameters())), w_energy=args.w_energy, **final,
                error_pct={"note": "max cross rel / max self over |M0| / max energy-norm / rms energy-norm", **tab})
    (out / "model.json").write_text(json.dumps(side, indent=1))
    print(json.dumps(side, indent=1))


if __name__ == "__main__":
    main()
