#!/usr/bin/env python3
"""Figure 1 refresh: accuracy of the learned two-body cross-mobility m_t^(2) against RPY on the
held-out pair test set, in the house style of Figures 3/5/10 (replaces the seaborn/EPS
figs/rpy_4.eps drawn by experiments/2body_sphere.ipynb).

Data: data/sphere_2body_28k.csv (28,000 pairs: the source sphere at `center_xyz` relative to the
target at the origin, a random force/torque on the source, the target's rigid-body velocity from
MFS). The whole dataset is evaluated. Truth (--truth, default exact since 2026-11-15): `exact` keeps each row's
geometry and wrench and replaces its velocity by the exact two-sphere answer (the exact cross block of
src/exact_two_sphere.py applied to the source's wrench, float64), which the current 2b net was fitted to and which
MFS cannot match near contact; `Xfine` is the same rows re-solved on the Xfine MFS cloud
(data/sphere_2body_28k_Xfine.csv, src/resolve_2body_testset.py; off the exact answer by ~1 % in the cross block and
~5 % in the squeeze mode at gap 0.05); `fine` is the original CSV, off by up to tens of % in the squeeze mode near
contact (artifacts/two_body_matrix_report.md). The notebooks' 80/20 split (torch.manual_seed(42) +
torch.randperm on a CUDA default device) is NOT recoverable: neither the CPU nor the CUDA
generator of torch 2.6 reproduces the recorded validation row (notebook cell 23, dataset row
24,203 at val index 203), so a "held-out" subset cannot be claimed; `load_split` keeps the check
(--check-split) for the record. At this accuracy (median 0.02 %) the distinction is immaterial.

Model (--model, default t32 since 2026-11-15): the current stack's two-body net, the exact-label MLP
(data/models/two_body_mlp32_exact.pt, experiments/train_2b_mlp.py); `2bx` is the previous one, trained on full 6x6
Xfine mobility blocks (data/models/two_body_matrix_xfine.pt, experiments/train_2b_matrix.py; the default
2026-11-07..15, scored against Xfine); `published` is the original net (data/models/two_body_combined_model.pt,
trained on fine-MFS 6-D velocities). The M_t block is evaluated exactly as the operators do
(nbody_features.two_body_blocks, +s_vec);
RPY: the full 6x6 cross block of grpy_tensors.mu (the notebook's compute_rpy_mobility).

    python figures/fig1_two_body_acc.py              # eval + figure (~1 min on CPU), exact truth, current net
    python figures/fig1_two_body_acc.py --plot-only  # re-render from the CSV
    python figures/fig1_two_body_acc.py --model 2bx --truth Xfine --out figures/fig1_two_body_acc_2bx
    python figures/fig1_two_body_acc.py --truth fine --out figures/fig1_two_body_acc_finetruth
    python figures/fig1_two_body_acc.py --model published --out figures/fig1_two_body_acc_published

The figure (both panels) shows pairs with L >= D_MIN = 2.04, inside every net's training range (the MLP's starts at
2.02, the matrix-trained nets' at 2.02, the published net's at 2.04); (a) has a
linear axis like the published rpy_4.eps (a log axis turns the ~1e-2 % fit residual into a wavy band).
The CSV keeps every row.

Outputs: figures/fig1_two_body_acc.{pdf,csv}.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path = [p for p in sys.path if p != str(ROOT)]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "src"))  # grpy_tensors is imported bare by mob_op_2b_combined
os.chdir(ROOT)
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

DATA = Path("data/sphere_2body_28k.csv")
TRUTH = {"exact": DATA, "Xfine": Path("data/sphere_2body_28k_Xfine.csv"), "fine": DATA}  # exact: DATA's geometry
MODELS = {"t32": "data/models/two_body_mlp32_exact.pt", "2bx": "data/models/two_body_matrix_xfine.pt",
          "published": "data/models/two_body_combined_model.pt"}
VEL = ["vel_x", "vel_y", "vel_z", "angvel_x", "angvel_y", "angvel_z"]
# experiments/2body_sphere.ipynb cell 6: a Wilson-style test row appended before the split
CUSTOM_ROW = [1.5, 0.0, 2.5981, 3.0, 1.0, 0.0, 0.0, -18.8496, 0.0, 0.0, 0.0, -0.0782, 0.0, -0.41694, 0.0,
              0.035022, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
NB_VAL_ROW_203 = np.array([-0.106208, -0.045200, -0.036712, 0.007044, -0.011528, -0.002374])  # cell 23 output
NB_VAL_SIZE = 5601  # cell 33 output
X_MAX = 4.0  # the published panel's range (notebook cell 44: tdf[dist < 4])
# The figure shows the model's training range only: the two-body net was trained on L >= 2.04
# (data/2b_both); the 41 test rows below it are extrapolation.
D_MIN = 2.04
ZOOM_X = 2.2  # (a)'s zoom inset (linear axis, learned model only) covers D_MIN..ZOOM_X

# colours as in fig3_phi_acc.py: NeMO 2-body = orange, RPY = blue
C_NN, C_RPY = "#DD8452", "#4C72B0"


def load_split():
    import torch
    df = pd.read_csv(DATA).drop(columns=["Unnamed: 0"])
    assert list(df.columns)[:5] == ["center_x", "center_y", "center_z", "dist", "min_dist"], df.columns
    df.loc[len(df)] = CUSTOM_ROW
    n = len(df)
    torch.manual_seed(42)
    np.random.seed(41)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    idx = torch.randperm(n, device=device).cpu().numpy()  # the notebook ran with the default device = cuda
    split = int(0.8 * n)
    val = df.iloc[idx[split:]].reset_index(drop=True)
    custom_in_train = (idx[:split] == n - 1).any()
    v203 = val[["vel_x", "vel_y", "vel_z", "angvel_x", "angvel_y", "angvel_z"]].values[203]
    exact = len(val) == NB_VAL_SIZE and custom_in_train and np.allclose(v203, NB_VAL_ROW_203, atol=2e-6)
    print(f"split: n={n} val={len(val)} custom row in train={custom_in_train} "
          f"val[203]={np.round(v203, 6).tolist()} -> {'matches the notebook' if exact else 'DIFFERS from the notebook'}")
    return val, exact


def exact_velocities(df: pd.DataFrame) -> np.ndarray:
    """The target's exact velocity: the exact cross block at each row's separation, assembled as the two-body nets'
    make_mobility does it (d = -s_vec / |s_vec|; TT = c0 dd + c1 (I - dd), RT = TR = c2 E(d), RR = c3 dd + c4 (I - dd),
    E_ab = eps_abc d_c), applied to the source's wrench; float64."""
    from src.exact_two_sphere import network_coefficients
    s_vec = df[["center_x", "center_y", "center_z"]].values.astype(np.float64)
    r = np.linalg.norm(s_vec, axis=1)
    c = network_coefficients(r)[:, :5]                       # cross coefficients c0..c4
    d = -s_vec / r[:, None]
    dd = np.einsum("ni,nj->nij", d, d)
    pp = np.eye(3)[None] - dd
    eps = np.zeros((3, 3, 3))
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
    eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
    E = np.einsum("ijk,nk->nij", eps, d)
    K = np.zeros((len(df), 6, 6))
    K[:, :3, :3] = c[:, 0, None, None] * dd + c[:, 1, None, None] * pp
    K[:, 3:, :3] = K[:, :3, 3:] = c[:, 2, None, None] * E
    K[:, 3:, 3:] = c[:, 3, None, None] * dd + c[:, 4, None, None] * pp
    F = df[["force_x", "force_y", "force_z", "torque_x", "torque_y", "torque_z"]].values.astype(np.float64)
    return np.einsum("nij,nj->ni", K, F)


def load_all(truth: str = "exact") -> pd.DataFrame:
    df = pd.read_csv(TRUTH[truth]).drop(columns=["Unnamed: 0"])
    assert list(df.columns)[:5] == ["center_x", "center_y", "center_z", "dist", "min_dist"], df.columns
    assert len(df) == 28_000, len(df)
    if truth == "exact":
        U_mfs = df[VEL].values.copy()
        df[VEL] = exact_velocities(df)
        e = np.linalg.norm(df[VEL].values - U_mfs, axis=1) / np.linalg.norm(df[VEL].values, axis=1)
        print(f"exact truth: fine MFS off it by median {np.median(e):.2e}, max {e.max():.2e} (relative)")
    if truth == "Xfine":  # same geometry and wrench as the original rows, only the velocities re-solved
        ref = pd.read_csv(DATA).drop(columns=["Unnamed: 0"])
        geo = ["center_x", "center_y", "center_z", "force_x", "force_y", "force_z", "torque_x", "torque_y", "torque_z"]
        assert np.allclose(df[geo].values, ref[geo].values, rtol=1e-14, atol=0)  # CSV round trip: last-ulp only
    return df


def evaluate(val: pd.DataFrame, model: str = "t32") -> pd.DataFrame:
    import torch
    from src.nbody_features import two_body_blocks
    from grpy_tensors import mu

    s_vec = val[["center_x", "center_y", "center_z"]].values.astype(np.float64)
    dist = val["dist"].values.astype(np.float64)
    F = val[["force_x", "force_y", "force_z", "torque_x", "torque_y", "torque_z"]].values
    U = val[["vel_x", "vel_y", "vel_z", "angvel_x", "angvel_y", "angvel_z"]].values
    assert np.allclose(np.linalg.norm(s_vec, axis=1), dist, atol=1e-6)

    two_nn = torch.jit.load(MODELS[model], map_location="cpu").eval()
    M_t = two_body_blocks(two_nn, s_vec, dist)                 # (n, 6, 6), +s_vec = source - target
    M_t_flip = two_body_blocks(two_nn, -s_vec, dist)
    U_nn = np.einsum("nij,nj->ni", M_t, F)
    U_flip = np.einsum("nij,nj->ni", M_t_flip, F)
    e_nn = np.linalg.norm(U_nn - U, axis=1) / np.linalg.norm(U, axis=1)
    e_flip = np.linalg.norm(U_flip - U, axis=1) / np.linalg.norm(U, axis=1)
    print(f"sign check: median rel err +s_vec {np.median(e_nn):.2e}, -s_vec {np.median(e_flip):.2e}")
    assert np.median(e_nn) < np.median(e_flip), "the dataset's center vector is not source - target"

    def rpy_cross(c2):
        M = mu(np.array([[0.0, 0.0, 0.0], c2]), np.array([1.0, 1.0]), blockmatrix=True)  # mu = 1
        res = M[:, :, 0, 1, :, :]  # M_ji block (notebook's compute_rpy_mobility)
        K = np.zeros((6, 6))
        K[:3, :3], K[:3, 3:], K[3:, :3], K[3:, 3:] = res[0, 0], res[0, 1], res[1, 0], res[1, 1]
        return K

    U_rpy = np.stack([rpy_cross(s) @ f for s, f in zip(s_vec, F)])
    out = val[["dist"]].copy()
    out["prmse_nn"] = 100 * np.linalg.norm(U_nn - U, axis=1) / np.linalg.norm(U, axis=1)
    out["prmse_rpy"] = 100 * np.linalg.norm(U_rpy - U, axis=1) / np.linalg.norm(U, axis=1)
    for k, name in enumerate(["ux", "uy", "uz", "wx", "wy", "wz"]):
        out[f"true_{name}"], out[f"nn_{name}"], out[f"rpy_{name}"] = U[:, k], U_nn[:, k], U_rpy[:, k]
    return out


def block_prmse(df: pd.DataFrame, pred: str):
    """Test-set PRMSE (%) of the translational / rotational blocks: ||err||_2 / ||true||_2 over all rows x 3 components."""
    cols = ["ux", "uy", "uz", "wx", "wy", "wz"]
    T = df[[f"true_{c}" for c in cols]].values
    P = df[[f"{pred}_{c}" for c in cols]].values
    lin = 100 * np.linalg.norm(P[:, :3] - T[:, :3]) / np.linalg.norm(T[:, :3])
    ang = 100 * np.linalg.norm(P[:, 3:] - T[:, 3:]) / np.linalg.norm(T[:, 3:])
    return lin, ang


def report(df: pd.DataFrame) -> None:
    print(f"\nrows: {len(df)}, separation {df['dist'].min():.2f}..{df['dist'].max():.2f}")
    for pred, label in (("nn", "m_t^(2) learned"), ("rpy", "RPY")):
        lin, ang = block_prmse(df, pred)
        lin_t, ang_t = block_prmse(df[df["dist"] >= D_MIN], pred)
        print(f"{label:18s} block PRMSE lin {lin:6.3f} %  ang {ang:6.3f} %  (L >= {D_MIN}: {lin_t:6.3f} / {ang_t:6.3f} %)  "
              f"sample-wise median {df[f'prmse_{pred}'].median():6.2f} %  p90 {df[f'prmse_{pred}'].quantile(0.9):6.2f} %")
    edges = [2.0, 2.25, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
    b = pd.cut(df["dist"], edges)
    g = df.groupby(b, observed=True)[["prmse_nn", "prmse_rpy"]].median()
    g["n"] = df.groupby(b, observed=True).size()
    print("\nmedian sample-wise PRMSE (%) by separation:\n" + g.round(3).to_string())


def plot(df: pd.DataFrame, out_stem: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    df = df[df["dist"] >= D_MIN]
    d = df[df["dist"] < X_MAX]
    fig, (ax, ins) = plt.subplots(1, 2, figsize=(8.6, 4.6), gridspec_kw=dict(width_ratios=[3.1, 1.0], wspace=0.28))
    ax.scatter(d["dist"], d["prmse_rpy"], s=12, color=C_RPY, alpha=0.3, linewidths=0, label="RPY (analytic)", zorder=1,
               rasterized=True)
    ax.scatter(d["dist"], d["prmse_nn"], s=12, color=C_NN, alpha=0.45, linewidths=0, label=r"$m_t^{(2)}$ (learned)",
               zorder=2, rasterized=True)
    ax.set_xlabel(r"Center-to-center distance $L_{ij}$ (sphere radii)", fontsize=12)
    ax.set_ylabel("Sample-wise PRMSE (%)", fontsize=12)
    # Linear axis, as the published rpy_4.eps: on a log axis the learned model's ~1e-2 % fit residual
    # (a smooth function of L alone) shows as a wavy band with cusps at its sign changes.
    ax.set_xlim(2.0, X_MAX + 0.05)
    ax.set_ylim(-0.3, 16)
    ax.grid(True, color="#e3e3e3", lw=0.8, which="major")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10)
    leg = ax.legend(loc="upper right", fontsize=11, frameon=True, framealpha=0.95, markerscale=2.2)
    for h in leg.legend_handles:
        h.set_alpha(1.0)

    # Zoom inset of (a): the learned model alone over the near-contact range L <= ZOOM_X, on a linear
    # axis scaled to its own error, which the main axis flattens to zero. In this window (2.04..2.2, exact
    # truth) the exact-label MLP spans 0.008..0.068 % (median 0.026 %, flat in L); against the same truth the
    # previous 2bx net reached 0.56 %, and 0.2 % against Xfine, for which the old range 0..0.22 was set. RPY
    # spans 1.1..16.5 %, entirely above the inset's range. The inset sits in the empty upper middle.
    # Re-check the y-range when the default model or truth changes.
    z = d[d["dist"] <= ZOOM_X]
    zm = ax.inset_axes([0.50, 0.37, 0.46, 0.36])
    zm.scatter(z["dist"], z["prmse_nn"], s=8, color=C_NN, alpha=0.55, linewidths=0, zorder=2, rasterized=True)
    zm.set_xlim(D_MIN - 0.003, ZOOM_X + 0.003)
    zm.set_ylim(0, 0.085)
    zm.set_xticks([2.05, 2.10, 2.15, 2.20])
    zm.set_yticks([0, 0.02, 0.04, 0.06, 0.08])
    zm.tick_params(labelsize=8)
    zm.set_xlabel(r"$L_{ij}$", fontsize=9, labelpad=1)
    zm.set_ylabel("PRMSE (%)", fontsize=9, labelpad=1)
    zm.grid(True, color="#e3e3e3", lw=0.6, which="major")
    zm.set_axisbelow(True)
    zm.set_facecolor("white")
    # mark the zoomed window on the main axis
    ax.axvspan(D_MIN, ZOOM_X, color="#888888", alpha=0.12, lw=0, zorder=0)
    zm.text(0.97, 0.95, rf"$L_{{ij}} \leq {ZOOM_X}$, $m_t^{{(2)}}$ only",
            transform=zm.transAxes, ha="right", va="top", fontsize=8.5, color="#333333")

    # (b): block PRMSE over all separations in the training range (L >= D_MIN, up to 8 radii)
    lin, ang = block_prmse(df, "nn")
    bars = ins.bar([0, 1], [lin, ang], width=0.6, color=C_NN, edgecolor="none")
    for bar, v in zip(bars, (lin, ang)):
        ins.text(bar.get_x() + bar.get_width() / 2, v * 1.03, f"{v:.3f}%", ha="center", va="bottom", fontsize=10)
    ins.set_xticks([0, 1]); ins.set_xticklabels(["transl.", "rot."], fontsize=10)
    ins.set_xlim(-0.6, 1.6)
    ins.set_ylim(0, max(lin, ang) * 1.25)
    ins.set_ylabel(r"PRMSE of $m_t^{(2)}$ (%)", fontsize=11)
    ins.tick_params(axis="y", labelsize=10)
    ins.grid(True, axis="y", color="#e3e3e3", lw=0.8)
    ins.set_axisbelow(True)
    for sp in ("top", "right"):
        ins.spines[sp].set_visible(False)
    for a, tag in ((ax, "(a)"), (ins, "(b)")):
        a.text(0.0, 1.02, tag, transform=a.transAxes, ha="left", va="bottom", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_stem.with_suffix(".pdf"))
    print(f"-> {out_stem}.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("figures/fig1_two_body_acc"))
    ap.add_argument("--truth", default="exact", choices=list(TRUTH),
                    help="reference velocities: exact two-sphere functions, or MFS at Xfine / fine resolution")
    ap.add_argument("--model", default="t32", choices=list(MODELS), help="two-body net (t32 = the current stack's)")
    ap.add_argument("--plot-only", action="store_true", help="re-render from the existing CSV")
    ap.add_argument("--check-split", action="store_true", help="only try to reproduce the notebook's split and report")
    args = ap.parse_args()
    if args.check_split:
        load_split()
        return
    csv = args.out.with_suffix(".csv")
    if args.plot_only:
        df = pd.read_csv(csv)
    else:
        df = evaluate(load_all(args.truth), args.model)
        df.to_csv(csv, index=False, float_format="%.8g")
        print(f"-> {csv}")
    report(df)
    plot(df, args.out)


if __name__ == "__main__":
    main()
