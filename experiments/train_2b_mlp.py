#!/usr/bin/env python3
"""Train the current stack's two-body net, TwoBodyMLP (src/model_archs.py), on the exact two-sphere mobility
functions (src/exact_two_sphere.py). No MFS.

    python experiments/train_2b_mlp.py                       # 32-wide -> experiments/runs_2b/mlp32_exact/
    python experiments/train_2b_mlp.py --publish             # ... and data/models/two_body_mlp32_exact.{pt,wt,json}
    python experiments/train_2b_mlp.py --hidden 16 --out experiments/runs_2b/mlp16_exact

Data: distances drawn as src/create_dataset_2b_matrix.py samples its pairs (d in [2.02, 8.5], 50/50 uniform in d /
log-uniform in d - 2), 6,000 for training (seed 10) and 2,000 for validation (seed 11); labels are the ten exact
coefficients (cross c0..c4, self c5..c9) at each distance. The orientation does not enter: the ten coefficients are
functions of d alone, so the fit is 1-D.
Inputs: TwoBodyCombined's four distance features [d, (d-5.01)^2, (d-5.01)^4, d-2]. Inputs and outputs are
standardised inside the trainer and the standardisation is folded into the first and last layer at the end, so the
saved trunk takes the raw features.
Loss (relative): cross-block relative error^2 + self-block error^2 / |M0|^2 + the mean over the five function types
of the relative error^2 of the relative-motion mode f11 - f12 (G = xa11 - xa12, H = ya11 - ya12, ...), each block
norm weighted as xa^2 + 2 ya^2 + 4 (1.5 yb)^2 + 0.5625 (xc^2 + 2 yc^2).
Recipe: fp64, Adam lr 1e-2 with cosine decay to 1e-5 over 30,000 full-batch steps, then L-BFGS (lr 1, 200
iterations per step, history 100, strong Wolfe) for 20,000 iterations; 4 CPU threads, seed 1. About 6 min on the
laptop CPU.

Run with 4 threads (the default --threads) to reproduce the published two_body_mlp32_exact bit-for-bit; this is a
port of the paper checkout's tmps/two_body_series/train_tiny_nets.py, which produced it.
Any new 2b net invalidates the n-body models: rebuild the cache (build_nbody_v2_cache.py --two-body ...) and retrain
the pair, diagonal and triplet corrections on it (CLAUDE.md, Current NeMO stack).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path = [p for p in sys.path if p != str(ROOT)]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.exact_two_sphere import network_coefficients  # noqa: E402
from src.model_archs import TwoBodyMLP  # noqa: E402

MEDIAN = 5.01
M0N2 = 1 + 2 + 0.5625 * 3          # |M0|^2 in the block norm below (x 6 pi units)
ISO = (1.0, 1.0, 0.0, 1.0, 1.0)    # isolated-sphere values of xa11, ya11, yb11, xc11, yc11
GAP_BINS = [(0.01, 0.02), (0.02, 0.1), (0.1, 0.5), (0.5, 6.5)]


def sample_distances(n: int, seed: int, d_min: float = 2.02, d_max: float = 8.5) -> np.ndarray:
    """|c| of src/create_dataset_2b_matrix.sample_pairs (same generator calls, so the same distances)."""
    rng = np.random.default_rng(seed)
    is_log = rng.random(n) < 0.5
    d_uni = rng.uniform(d_min, d_max, n)
    h = np.exp(rng.uniform(np.log(d_min - 2.0), np.log(d_max - 2.0), n))
    d = np.where(is_log, 2.0 + h, d_uni)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return np.linalg.norm(d[:, None] * u, axis=1)


def features(d: np.ndarray) -> np.ndarray:
    r2 = (d - MEDIAN) ** 2
    return np.column_stack([d, r2, r2 * r2, d - 2.0])


def functions(c):
    """Coefficients (n, 10) -> (f12, f11 - isolated) as 5-tuples (xa, ya, yb, xc, yc), Wilson's convention."""
    six, four, eight = 6 * np.pi, 4 * np.pi, 8 * np.pi
    f12 = (six * c[:, 0], six * c[:, 1], -four * c[:, 2], eight * c[:, 3], eight * c[:, 4])
    d11 = (six * c[:, 5], six * c[:, 6], -four * c[:, 7], eight * c[:, 8], eight * c[:, 9])
    return f12, d11


def block_norm2(xa, ya, yb, xc, yc):
    return xa**2 + 2 * ya**2 + 4 * (1.5 * yb)**2 + 0.5625 * (xc**2 + 2 * yc**2)


def make_loss(C):
    t12, t11 = functions(C)
    cross_n2 = block_norm2(*t12)
    mode = [ISO[k] + t11[k] - t12[k] for k in range(5)]          # exact f11 - f12

    def loss(P):
        p12, p11 = functions(P)
        e12 = [p - t for p, t in zip(p12, t12)]
        e11 = [p - t for p, t in zip(p11, t11)]
        L = block_norm2(*e12) / cross_n2 + block_norm2(*e11) / M0N2
        L = L + sum(((e11[k] - e12[k]) / mode[k])**2 for k in range(5)) / 5
        return L.mean()
    return loss


def error_table(model: TwoBodyMLP) -> dict:
    """Max error vs exact per gap range on a dense log grid: cross block (rel.), self block / |M0|, squeeze mode G (rel.), %."""
    gaps = np.logspace(np.log10(0.01), np.log10(6.5), 2000)
    d = 2.0 + gaps
    C = network_coefficients(d)
    with torch.no_grad():
        P = model.coefficients(torch.as_tensor(features(d), dtype=torch.float32)).double().numpy()   # fp32, as deployed
    t12, t11 = functions(C)
    p12, p11 = functions(P)
    e12 = [p - t for p, t in zip(p12, t12)]
    e11 = [p - t for p, t in zip(p11, t11)]
    cross = np.sqrt(block_norm2(*e12) / block_norm2(*t12))
    self_ = np.sqrt(block_norm2(*e11) / M0N2)
    G = np.abs((e11[0] - e12[0]) / (ISO[0] + t11[0] - t12[0]))
    out = {}
    for lo, hi in GAP_BINS:
        m = (gaps >= lo) & (gaps < hi)
        out[f"gap {lo}-{hi}"] = [round(100 * float(x[m].max()), 4) for x in (cross, self_, G)]
    return out


def train(hidden: int, adam_steps: int, lbfgs_iters: int, seed: int, log=print) -> tuple[TwoBodyMLP, dict]:
    torch.manual_seed(seed)
    d_tr, d_va = sample_distances(6000, seed=10), sample_distances(2000, seed=11)
    X_tr, X_va = (torch.as_tensor(features(x)) for x in (d_tr, d_va))
    C_tr, C_va = (torch.as_tensor(network_coefficients(x)) for x in (d_tr, d_va))
    # standardise inputs and outputs inside the net (folded into the weights at the end)
    xm, xs = X_tr.mean(0), X_tr.std(0)
    cm, cs = C_tr.mean(0), C_tr.std(0)
    loss_tr, loss_va = make_loss(C_tr), make_loss(C_va)
    net = torch.nn.Sequential(torch.nn.Linear(4, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, hidden),
                              torch.nn.Tanh(), torch.nn.Linear(hidden, 10)).double()

    def f(X):
        return net((X - xm) / xs) * cs + cm
    t0 = time.time()
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_steps, eta_min=1e-5)
    for it in range(adam_steps):
        L = loss_tr(f(X_tr))
        opt.zero_grad()
        L.backward()
        opt.step()
        sched.step()
        if it % 5000 == 0:
            log(f"H={hidden} adam {it:6d} train {L.item():.3e} {time.time() - t0:.0f}s")
    opt = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=200, history_size=100, tolerance_grad=0,
                            tolerance_change=0, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        L = loss_tr(f(X_tr))
        L.backward()
        return L
    for k in range(lbfgs_iters // 200):
        L = opt.step(closure)
        if k % 20 == 0:
            log(f"H={hidden} lbfgs {200 * (k + 1):6d} train {L.item():.3e} {time.time() - t0:.0f}s")
    with torch.no_grad():
        final = {"train_loss": float(loss_tr(f(X_tr))), "val_loss": float(loss_va(f(X_va))),
                 "train_time_s": time.time() - t0}
        log(f"H={hidden} final train {final['train_loss']:.3e} val {final['val_loss']:.3e}")
        model = TwoBodyMLP(hidden)       # fold the standardisation into the first and last layers
        model.trunk[0].weight.copy_((net[0].weight / xs).float())
        model.trunk[0].bias.copy_((net[0].bias - (net[0].weight / xs) @ xm).float())
        model.trunk[2].weight.copy_(net[2].weight.float())
        model.trunk[2].bias.copy_(net[2].bias.float())
        model.trunk[4].weight.copy_((net[4].weight * cs[:, None]).float())
        model.trunk[4].bias.copy_((net[4].bias * cs + cm).float())
    return model.eval(), final


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--adam-steps", type=int, default=30000)
    ap.add_argument("--lbfgs-iters", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads (4 reproduces the published net)")
    ap.add_argument("--out", type=Path, default=None, help="run directory (default experiments/runs_2b/mlp<H>_exact)")
    ap.add_argument("--publish", action="store_true", help="also copy to data/models/<name>.{pt,wt,json}")
    ap.add_argument("--publish-name", default=None, help="default two_body_mlp<H>_exact")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = args.out or Path(f"experiments/runs_2b/mlp{args.hidden}_exact")
    out.mkdir(parents=True, exist_ok=True)
    model, final = train(args.hidden, args.adam_steps, args.lbfgs_iters, args.seed)
    torch.save(model.state_dict(), out / "model.wt")
    torch.jit.script(model).save(str(out / "model.pt"))
    name = args.publish_name or f"two_body_mlp{args.hidden}_exact"
    side = {
        "name": name, "model": "TwoBodyMLP", "hidden": args.hidden,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "features": "[d, (d-5.01)^2, (d-5.01)^4, d-2] (TwoBodyCombined's)", "median_2b": MEDIAN,
        "outputs": "cross c0..c4 (FtModel convention), self c5..c9 (FsModel convention)",
        "labels": "exact two-sphere mobility functions (src/exact_two_sphere.py): twin-multipole series K=300 with the "
                  "near-contact singular parts summed in closed form, + bispherical sums for X^A/X^C",
        "training": {"script": "experiments/train_2b_mlp.py", "distances": "6000 train (seed 10) / 2000 val (seed 11), "
                     "d in [2.02, 8.5], 50/50 uniform / log-uniform gap", "adam_steps": args.adam_steps,
                     "lbfgs_iters": args.lbfgs_iters, "seed": args.seed, "threads": args.threads, **final},
        "max_error_vs_exact_pct": {"note": "cross block rel. / self block over |M0| / squeeze mode G = xa11 - xa12",
                                   **error_table(model)},
        "gpu": "NNMobTorch two_body_backend 'mlp' (default for this model): trunk evaluated in the warp pair kernel",
        "run": str(out), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "model.json").write_text(json.dumps(side, indent=1))
    print(f"[saved] {out}/model.wt, model.pt, model.json")
    print(json.dumps(side["max_error_vs_exact_pct"], indent=1))
    if args.publish:
        for ext in ("pt", "wt"):
            shutil.copy(out / f"model.{ext}", Path("data/models") / f"{name}.{ext}")
        (Path("data/models") / f"{name}.json").write_text(json.dumps(side, indent=1))
        print(f"[published] data/models/{name}.{{pt,wt,json}}")


if __name__ == "__main__":
    main()
