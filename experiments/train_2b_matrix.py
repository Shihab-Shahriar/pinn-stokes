"""Train the two-body net (TwoBodyCombined) on full 6x6 mobility blocks of isolated pairs.

The published model (data/models/two_body_combined_model.pt, experiments/2body_combined.ipynb) was fit to
6-D velocities, U_1 = (M0 + K_s) F_1 + K_t F_2 under random unit forces/torques on both spheres. Here
the labels are the blocks themselves, from the two-sphere grand matrices of src/create_dataset_2b_matrix.py:

    K_s(c) = M_11 - M0          (self correction, M0 = diag(1/6pi, 1/8pi), mu = 1)
    K_t(c) = M_12               (cross block: velocity of sphere 1 per unit force/torque on sphere 2)

with c = x_2 - x_1 (= +s_vec, source - target, the operators' convention). M is symmetrised first, and
each configuration gives two rows (target 1 at +c, target 2 at -c). The architecture, the 4 distance
features [d, (d-5.01)^2, (d-5.01)^4, d-2] and the block assembly are unchanged, so the result is a drop-in
for NNMob / Mob_Op_Nbody* / the GPU LUT. The features use the operators' constant 5.01 (the notebook
trained with the midrange 5.0083 and the operators evaluate with 5.01).

Losses (--loss):
  abs   L1 over the 72 block entries x 6pi (the notebook's velocity L1, without the random forces)
  rel   the same entries, each 3x3 sub-block (TT, TR, RT, RR of K_s and K_t) divided by the Frobenius
        norm of the label's cross sub-block of the same kind at that pair, so the r^-3 RR coupling at
        d ~ 8 weighs as much as the r^-1 TT coupling (K_s is measured against the cross scale too)
  mix   abs + --rel-weight x rel

    # the published data/models/two_body_matrix_xfine.* (artifacts/two_body_matrix_report.md), ~5 min:
    python experiments/train_2b_matrix.py --data data/2b_matrix/Xfine_seed0 --loss abs --seed 1 --device cpu \
        --eval-data data/2b_matrix/Xfine_seed0 data/2b_matrix/fine_seed0 --name m2b_xfine_abs_s1
    python experiments/train_2b_matrix.py --eval experiments/runs_2b/m2b_xfine_abs_s1/model.wt

Validation split: configuration-level, config index % 10 == 0. The evaluation (also run after training)
compares the new and the published model on (1) the held-out blocks, per coefficient and per distance band,
(2) the Fig-1 test set data/sphere_2body_28k.csv (fine MFS, force on the source only, L >= 2.04; also against its
    Xfine re-solve data/sphere_2body_28k_Xfine.csv when present), and
(3) Wilson's exact two-sphere mobility functions (Lamb's method, d = 2.025..4.5, in
$SD_ROOT/find_resistance_scalars/scalars_general_mobility_midfield.txt), next to fine/Xfine MFS at the
same distances.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path = [p for p in sys.path if p != str(ROOT)]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "src"))
os.chdir(ROOT)

from src.model_archs import TwoBodyCombined  # noqa: E402
from src.nbody_features import MEDIAN_2B_OPERATOR, two_body_blocks  # noqa: E402

SIX_PI = 6.0 * np.pi
PUBLISHED = "data/models/two_body_combined_model.pt"
M0 = np.diag([1 / SIX_PI] * 3 + [1 / (8 * np.pi)] * 3)
COEF_NAMES = ["TT_par", "TT_perp", "TR", "RR_par", "RR_perp"]
D_BANDS = [2.0, 2.1, 2.3, 2.6, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 8.5]
SD_ROOT = Path(os.environ.get("SD_ROOT", Path.home() / "throwaway/stokesian-dynamics"))
WILSON = SD_ROOT / "find_resistance_scalars/scalars_general_mobility_midfield.txt"


# --------------------------------------------------------------------------- data
def load_pairs(data_dir: str):
    """Rows (2 per configuration): s_vec (source - target), K_s, K_t (6x6, mu = 1), config id."""
    files = sorted(Path(data_dir).glob("part_*.npz"))
    assert files, f"no shards in {data_dir}"
    c = np.concatenate([np.load(f)["c"] for f in files])
    M = np.concatenate([np.load(f)["M"] for f in files])
    symm = np.concatenate([np.load(f)["symm_err"] for f in files])
    M = 0.5 * (M + M.transpose(0, 2, 1))
    s_vec = np.concatenate([c, -c])
    K_s = np.concatenate([M[:, :6, :6], M[:, 6:, 6:]]) - M0
    K_t = np.concatenate([M[:, :6, 6:], M[:, 6:, :6]])
    cfg = np.concatenate([np.arange(len(c))] * 2)
    print(f"{data_dir}: {len(c)} configurations, d {np.linalg.norm(c, axis=1).min():.3f}.."
          f"{np.linalg.norm(c, axis=1).max():.3f}, symm_err median {np.median(symm):.1e} max {symm.max():.1e}")
    return s_vec, K_s, K_t, cfg


def features(s_vec: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(s_vec, axis=1)
    r2 = (d - MEDIAN_2B_OPERATOR) ** 2
    return np.column_stack([s_vec, d, r2, r2 * r2, d - 2.0]).astype(np.float32)


# --------------------------------------------------------------------------- coefficients
_EPS = np.zeros((3, 3, 3))
_EPS[0, 1, 2] = _EPS[1, 2, 0] = _EPS[2, 0, 1] = 1.0
_EPS[0, 2, 1] = _EPS[2, 1, 0] = _EPS[1, 0, 2] = -1.0


def coefficients(K: np.ndarray, s_vec: np.ndarray) -> np.ndarray:
    """(n, 5) [TT_par, TT_perp, TR, RR_par, RR_perp] x 6pi of blocks K in the model's frame
    (e = -s_vec/|s_vec|, TT = x e e + y (I - e e), bottom-left TR = c L3(e)); exact for model blocks."""
    e = -s_vec / np.linalg.norm(s_vec, axis=1, keepdims=True)
    out = np.empty((len(K), 5))
    for k, (r0, c0) in enumerate([(0, 0), (3, 3)]):
        B = K[:, r0:r0 + 3, c0:c0 + 3]
        par = np.einsum("ni,nij,nj->n", e, B, e)
        out[:, 3 * k] = par
        out[:, 3 * k + 1] = 0.5 * (np.einsum("nii->n", B) - par)
    out[:, 2] = 0.5 * np.einsum("ijk,nij,nk->n", _EPS, K[:, 3:, :3], e)
    return out * SIX_PI


def model_blocks(model, s_vec: np.ndarray, device: str, chunk: int = 65536):
    out_s, out_t = [], []
    with torch.no_grad():
        for i in range(0, len(s_vec), chunk):
            X = torch.as_tensor(features(s_vec[i:i + chunk]), device=device)
            K_s, K_t = model.predict_mobility(X)
            out_s.append(K_s.double().cpu().numpy())
            out_t.append(K_t.double().cpu().numpy())
    return np.concatenate(out_s), np.concatenate(out_t)


# --------------------------------------------------------------------------- training
def block_loss(Ps, Pt, Ys, Yt, kind: str, scale=None, rel_weight: float = 0.1):
    if kind == "mix":
        return block_loss(Ps, Pt, Ys, Yt, "abs") + rel_weight * block_loss(Ps, Pt, Ys, Yt, "rel", scale)
    if kind == "abs":
        return 0.5 * ((Ps - Ys).abs().mean() + (Pt - Yt).abs().mean())
    # rel: each 3x3 sub-block over the cross label's sub-block norm (precomputed, (B, 4))
    tot = 0.0
    for b, (r, c) in enumerate([(0, 0), (3, 0), (0, 3), (3, 3)]):
        sl = (slice(None), slice(r, r + 3), slice(c, c + 3))
        w = 1.0 / scale[:, b, None, None]
        tot = tot + ((Ps[sl] - Ys[sl]).abs() * w).mean() + ((Pt[sl] - Yt[sl]).abs() * w).mean()
    return tot / 8.0


def train(args):
    torch.manual_seed(args.seed)
    dev = args.device
    s_vec, K_s, K_t, cfg = load_pairs(args.data)
    keep = np.linalg.norm(s_vec, axis=1) <= args.d_max_train
    s_vec, K_s, K_t, cfg = s_vec[keep], K_s[keep], K_t[keep], cfg[keep]
    is_val = cfg % 10 == 0
    X = torch.as_tensor(features(s_vec), device=dev)
    Ys = torch.as_tensor(K_s * SIX_PI, dtype=torch.float32, device=dev)
    Yt = torch.as_tensor(K_t * SIX_PI, dtype=torch.float32, device=dev)
    scale = torch.stack([torch.linalg.norm(Yt[:, r:r + 3, c:c + 3], dim=(1, 2))
                         for r, c in [(0, 0), (3, 0), (0, 3), (3, 3)]], 1)
    tr = torch.as_tensor(np.flatnonzero(~is_val), device=dev)
    va = torch.as_tensor(np.flatnonzero(is_val), device=dev)
    print(f"rows: train {len(tr)}, val {len(va)} (configuration-level split)")

    model = TwoBodyCombined(4).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    out = Path("experiments/runs_2b") / args.name
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train.log", "w")
    n_it = len(tr) // args.batch
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), device=dev)]
        tot = 0.0
        for it in range(n_it):
            idx = perm[it * args.batch:(it + 1) * args.batch]
            Ps, Pt = model.predict_mobility(X[idx])
            loss = block_loss(Ps * SIX_PI, Pt * SIX_PI, Ys[idx], Yt[idx], args.loss, scale[idx], args.rel_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        sched.step()
        if ep % 10 == 0 or ep == args.epochs - 1:
            model.eval()
            with torch.no_grad():
                Ps, Pt = model.predict_mobility(X[va])
                vl = block_loss(Ps * SIX_PI, Pt * SIX_PI, Ys[va], Yt[va], args.loss, scale[va], args.rel_weight).item()
                vabs = block_loss(Ps * SIX_PI, Pt * SIX_PI, Ys[va], Yt[va], "abs").item()
            msg = (f"epoch {ep:4d}  train {tot / n_it:.3e}  val {vl:.3e}  val_abs {vabs:.3e}  "
                   f"lr {sched.get_last_lr()[0]:.1e}  {time.time() - t0:.0f}s")
            print(msg, flush=True)
            log.write(msg + "\n")
    log.close()
    torch.save(model.state_dict(), out / "model.wt")
    (out / "model.json").write_text(json.dumps(dict(vars(args), median_2b=MEDIAN_2B_OPERATOR,
                                                    n_train=len(tr), n_val=len(va)), indent=1))
    print(f"saved {out / 'model.wt'}")
    return out / "model.wt"


# --------------------------------------------------------------------------- evaluation
def load_model(path: str, dev: str):
    if path.endswith(".pt"):
        return torch.jit.load(path, map_location=dev).eval()
    m = TwoBodyCombined(4).to(dev)
    m.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
    return m.eval()


def rel_err(P, T):
    return float(np.linalg.norm(P - T) / np.linalg.norm(T))


def eval_val_blocks(models: dict, data_dir: str, dev: str) -> dict:
    s_vec, K_s, K_t, cfg = load_pairs(data_dir)
    keep = cfg % 10 == 0
    s_vec, K_s, K_t = s_vec[keep], K_s[keep], K_t[keep]
    d = np.linalg.norm(s_vec, axis=1)
    cs_true, ct_true = coefficients(K_s, s_vec), coefficients(K_t, s_vec)
    res = {}
    print(f"\n== held-out blocks of {data_dir} ({len(d)} rows) ==")
    print("relative Frobenius error of the stacked blocks (%), K_t = cross, K_s = self correction")
    print(f"{'model':>10s} {'K_t all':>8s} {'K_t TT':>7s} {'K_t TR':>7s} {'K_t RR':>7s} {'K_s all':>8s}")
    for name, m in models.items():
        Ps, Pt = model_blocks(m, s_vec, dev)
        r = dict(Kt=rel_err(Pt, K_t), Kt_TT=rel_err(Pt[:, :3, :3], K_t[:, :3, :3]),
                 Kt_TR=rel_err(Pt[:, 3:, :3], K_t[:, 3:, :3]), Kt_RR=rel_err(Pt[:, 3:, 3:], K_t[:, 3:, 3:]),
                 Ks=rel_err(Ps, K_s))
        print(f"{name:>10s} " + " ".join(f"{100 * r[k]:7.3f}" for k in ("Kt", "Kt_TT", "Kt_TR", "Kt_RR", "Ks")))
        # per-coefficient median |rel err| by distance band
        cp_s, cp_t = coefficients(Ps, s_vec), coefficients(Pt, s_vec)
        band = np.digitize(d, D_BANDS) - 1
        tab = {}
        for blk, cp, ctrue in (("cross", cp_t, ct_true), ("self", cp_s, cs_true)):
            e = np.abs(cp - ctrue) / np.maximum(np.abs(ctrue), 1e-12)
            tab[blk] = [[float(np.median(e[band == b, k])) if (band == b).any() else np.nan for k in range(5)]
                        for b in range(len(D_BANDS) - 1)]
        r["coef_median_rel"] = tab
        res[name] = r
    for blk in ("cross", "self"):
        print(f"\nmedian |rel err| (%) of the {blk} coefficients by distance band")
        print(f"{'band':>12s} " + " ".join(f"{n + ':' + c:>16s}" for c in COEF_NAMES for n in models))
        for b in range(len(D_BANDS) - 1):
            row = " ".join(f"{100 * res[n]['coef_median_rel'][blk][b][k]:16.4f}" for k in range(5) for n in models)
            print(f"{D_BANDS[b]:5.2f}-{D_BANDS[b + 1]:5.2f} {row}")
    return res


FIG1_TRUTH = {"fine": Path("data/sphere_2body_28k.csv"), "Xfine": Path("data/sphere_2body_28k_Xfine.csv")}


def eval_fig1(models: dict, dev: str, d_min: float = 2.04, truth: str = "fine") -> dict:
    import pandas as pd
    df = pd.read_csv(FIG1_TRUTH[truth])
    df = df[df["dist"] >= d_min]
    s_vec = df[["center_x", "center_y", "center_z"]].values.astype(np.float64)
    F = df[["force_x", "force_y", "force_z", "torque_x", "torque_y", "torque_z"]].values
    U = df[["vel_x", "vel_y", "vel_z", "angvel_x", "angvel_y", "angvel_z"]].values
    d = df["dist"].values
    res = {}
    print(f"\n== Fig 1 test set ({FIG1_TRUTH[truth]}, {truth} MFS, L >= {d_min}: {len(df)} rows) ==")
    print(f"{'model':>10s} {'lin %':>8s} {'ang %':>8s}   lin/ang block PRMSE for L < 2.3 | 2.3-4 | 4-8")
    for name, m in models.items():
        _, Pt = model_blocks(m, s_vec, dev)
        P = np.einsum("nij,nj->ni", Pt, F)
        out = {}
        for tag, sel in (("all", d > 0), ("<2.3", d < 2.3), ("2.3-4", (d >= 2.3) & (d < 4)), ("4-8", d >= 4)):
            out[tag] = (100 * rel_err(P[sel, :3], U[sel, :3]), 100 * rel_err(P[sel, 3:], U[sel, 3:]))
        res[name] = out
        print(f"{name:>10s} {out['all'][0]:8.4f} {out['all'][1]:8.4f}   " +
              " | ".join(f"{out[t][0]:.4f}/{out[t][1]:.4f}" for t in ("<2.3", "2.3-4", "4-8")))
    return res


def wilson_coefficients():
    """d (n,), self-correction and cross coefficients (n, 5) x 6pi in the model's frame, from Wilson's
    lambda = 1 table (Kim & Karrila non-dimensionalisation: a x 1/6pi, b x 1/4pi, c x 1/8pi)."""
    A = np.loadtxt(WILSON, skiprows=2)
    A = A[np.isclose(A[:, 1], 1.0)]
    out = {}
    for g in (0.0, 1.0):
        B = A[np.isclose(A[:, 2], g)]
        B = B[np.argsort(B[:, 0])]
        xa, ya, yb, xc, yc = B[:, 3], B[:, 4], B[:, 5], B[:, 6], B[:, 7]
        coef = np.column_stack([xa, ya, 1.5 * yb, 0.75 * xc, 0.75 * yc])
        if g == 0.0:
            coef -= np.array([1.0, 1.0, 0.0, 0.75, 0.75])
        out["self" if g == 0.0 else "cross"] = coef
        out["d"] = B[:, 0]
    return out


def eval_wilson(models: dict, dev: str) -> dict:
    if not WILSON.exists():
        print(f"\n(skipping the exact comparison: {WILSON} not found; set SD_ROOT)")
        return {}
    from src.mfs_batched import BatchedMFS
    W = wilson_coefficients()
    d = W["d"]
    rng = np.random.default_rng(1)
    u = rng.normal(size=(len(d), 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    c = d[:, None] * u
    rows = {}
    for acc in ("fine", "Xfine"):
        mfs = BatchedMFS(acc=acc, backend="torch64", mem_budget_gb=2.0)
        Ms, _ = mfs.solve_mobility_matrix_batch([np.stack([np.zeros(3), ci]) for ci in c])
        M = torch.stack(Ms).cpu().numpy()
        M = 0.5 * (M + M.transpose(0, 2, 1))
        rows[f"MFS_{acc}"] = (coefficients(M[:, :6, :6] - M0, c), coefficients(M[:, :6, 6:], c))
    for name, m in models.items():
        Ps, Pt = model_blocks(m, c, dev)
        rows[name] = (coefficients(Ps, c), coefficients(Pt, c))
    # Wilson's b sign relative to the model frame: fix it on the Xfine MFS at d >= 3 (both blocks)
    far = d >= 3.0
    sgn = {}
    for k, blk in enumerate(("self", "cross")):
        ratio = rows["MFS_Xfine"][k][far, 2] / W[blk][far, 2]
        sgn[blk] = float(np.sign(np.median(ratio)))
        assert np.all(np.abs(ratio * sgn[blk] - 1) < 2e-2), (blk, ratio)
        W[blk][:, 2] *= sgn[blk]
    res = {"d": d.tolist(), "tr_sign": sgn}
    for k, blk in enumerate(("self", "cross")):
        print(f"\n== exact two-sphere {blk} coefficients (Wilson, x 6pi): |rel err| (%) ==")
        hdr = " ".join(f"{n[:9]:>9s}" for n in rows)
        print(f"{'d':>6s} {'coef':>8s} {'exact':>10s} {hdr}")
        res[blk] = {}
        for j, cn in enumerate(COEF_NAMES):
            ex = W[blk][:, j]
            errs = {n: 100 * np.abs(rows[n][k][:, j] - ex) / np.maximum(np.abs(ex), 1e-12) for n in rows}
            res[blk][cn] = {n: e.tolist() for n, e in errs.items()}
            for i in np.flatnonzero(np.isin(np.round(d, 3), [2.025, 2.05, 2.1, 2.2, 2.3, 2.5, 3.0, 4.0, 4.5])):
                print(f"{d[i]:6.3f} {cn:>8s} {ex[i]:10.3e} " + " ".join(f"{errs[n][i]:9.3f}" for n in rows))
    return res


def evaluate(paths: list, data_dirs: list, dev: str, out_json: Path | None):
    models = {"published": load_model(PUBLISHED, dev)}
    for p in paths:
        models[Path(p).parent.name if Path(p).name == "model.wt" else Path(p).stem] = load_model(p, dev)
    res = {"blocks": {dd: eval_val_blocks(models, dd, dev) for dd in data_dirs},
           "fig1": eval_fig1(models, dev), "wilson": eval_wilson(models, dev)}
    if FIG1_TRUTH["Xfine"].exists():  # src/resolve_2body_testset.py
        res["fig1_Xfine"] = eval_fig1(models, dev, truth="Xfine")
    if out_json is not None:
        out_json.write_text(json.dumps(res, indent=1, default=float))
        print(f"\nwrote {out_json}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/2b_matrix/Xfine_seed0")
    ap.add_argument("--loss", default="abs", choices=["abs", "rel", "mix"])
    ap.add_argument("--rel-weight", type=float, default=0.1, help="weight of the rel term in --loss mix")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--d-max-train", type=float, default=np.inf, help="train on pairs with d <= this only")
    ap.add_argument("--name", default=None, help="run name under experiments/runs_2b/")
    ap.add_argument("--eval", nargs="*", default=None, help="evaluate these .wt/.pt models (no training)")
    ap.add_argument("--eval-data", nargs="*", default=None, help="held-out sets (default: --data)")
    ap.add_argument("--publish-name", default=None, help="also save TorchScript to data/models/<name>.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="training/eval device (cpu is ~5x faster than a GPU busy with MFS solves)")
    args = ap.parse_args()
    dev = args.device
    eval_data = args.eval_data or [args.data]
    if args.eval is not None:
        evaluate(args.eval, eval_data, dev, None)
        return
    assert args.name, "--name is required for training"
    wt = train(args)
    evaluate([str(wt)], eval_data, dev, wt.parent / "eval.json")
    if args.publish_name:
        m = load_model(str(wt), "cpu")
        torch.jit.script(m).save(f"data/models/{args.publish_name}.pt")
        print(f"saved data/models/{args.publish_name}.pt")


if __name__ == "__main__":
    main()
