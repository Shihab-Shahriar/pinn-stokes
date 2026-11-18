#!/usr/bin/env python3
"""Paper Figure 1 (since 2026-11-15): accuracy of the two-body terms against the exact two-sphere mobility functions,
as a function of separation. Replaces fig1_two_body_acc.py's figure (sample-wise PRMSE on the 28k MFS pair set),
which stays as the record of that evaluation.

Panels: (a) the cross block m_t^(2) (velocity of sphere i from the force/torque on sphere j), (b) the self
correction m_s^(2) (velocity of sphere i from its own force/torque), scored against the full exact self mobility
m^(1) + m_s^(2) (RPY has no two-body self term, so its curves there are the relative size of the exact correction).

Metric: for a 6x6 block K and its exact value K_ref, ||(K - K_ref)[rows]||_F / ||K_ref[rows]||_F, which is the
paper's PRMSE pooled over randomly oriented unit forces and torques (E[f f^T] is a multiple of I). Rows: all six
(solid), translational TT|TR (dashed), rotational RT|RR (dotted). The table is drawn with all six rows only.

Curves:
  RPY                       closed-form RPY functions of two equal spheres
  m^(2) (learned)           the current stack's net, data/models/two_body_mlp32_exact.pt (TwoBodyMLP, width 32),
                            evaluated through its TorchScript `coefficients` in float32, as the operators run it
  tabulated exact functions the exact functions on the GPU operator's table layout (NNMobTorch.TWO_BODY_LUT_N/DMAX:
                            16,384 intervals over [0, 8.01] on a float32 linspace grid, stored and linearly
                            interpolated in float32; nodes at s <= 2 hold the first node above contact), as built by
                            the paper checkout's tmps/two_body_series/build_exact_lut.py
Truth: src/exact_two_sphere.network_coefficients (float64). Blocks are assembled from the ten coefficients as
model_archs.TwoBodyCombined.make_mobility does (pair axis along z; the metric is rotation invariant).
Ported from the paper checkout's tmps/two_body_series/plot_velocity_error.py; the one change is panel (b)'s
all-rows curve, normalised here by the full exact self mobility (there by |m^(1)|), so that all three are PRMSE.

    python figures/fig1_two_body_exact.py     # ~1 min on CPU

Outputs: figures/fig1_two_body_exact.{pdf,csv}; the paper includes it as figs/fig1_two_body_exact.pdf.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path = [p for p in sys.path if p != str(ROOT)]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.exact_two_sphere import network_coefficients, to_network_coefficients  # noqa: E402

OUT = Path("figures/fig1_two_body_exact")
MODEL = Path("data/models/two_body_mlp32_exact.pt")
MEDIAN, CONTACT = 5.01, 2.0          # the two-body nets' distance features [d, (d-5.01)^2, (d-5.01)^4, d-2]
N_LUT, DMAX = 16384, 8.01            # src/gpu_mob_2b.py NNMobTorch.TWO_BODY_LUT_N / TWO_BODY_LUT_DMAX
GAP_TRAIN = 0.02                     # the two-body training data start at L = 2.02
GAP = np.geomspace(0.01, 6.0, 400)   # surface gap L - 2
L = 2.0 + GAP

# colours as in fig1_two_body_acc.py / fig3_phi_acc.py: learned two-body = orange, RPY = blue; the table muted
C_NN, C_RPY, C_LUT = "#DD8452", "#4C72B0", "#A8A8A8"
ROWS = [("all", slice(0, 6), "-", "all components"), ("trans", slice(0, 3), "--", "translational"),
        ("rot", slice(3, 6), ":", "rotational")]


def learned_coeffs(d: np.ndarray) -> np.ndarray:
    import torch
    net = torch.jit.load(str(MODEL), map_location="cpu").eval()
    x = torch.tensor(d, dtype=torch.float32)[:, None]
    rs = x - MEDIAN
    X4 = torch.cat([x, rs**2, rs**4, x - CONTACT], 1)
    with torch.no_grad():
        return net.coefficients(X4).double().numpy()


def rpy_coeffs(s: np.ndarray) -> np.ndarray:
    o, z = np.ones_like(s), np.zeros_like(s)
    return to_network_coefficients({"xa11": o, "ya11": o, "yb11": z, "xc11": o, "yc11": o,
                                    "xa12": 1.5 / s - s**-3, "ya12": 0.75 / s + 0.5 * s**-3, "yb12": -0.5 * s**-2,
                                    "xc12": s**-3, "yc12": -0.5 * s**-3})


def table_coeffs(d: np.ndarray) -> np.ndarray:
    import torch
    grid = torch.linspace(0.0, DMAX, N_LUT + 1).numpy().astype(np.float64)   # float32 nodes, as in the operator
    above = grid > CONTACT
    tab = np.empty((N_LUT + 1, 10))
    tab[above] = network_coefficients(grid[above])
    tab[~above] = tab[np.argmax(above)]
    tab = tab.astype(np.float32)
    r = np.asarray(d, np.float32)
    t = np.clip(r * np.float32(N_LUT / DMAX), np.float32(0), np.float32(N_LUT))
    i0 = np.minimum(np.floor(t).astype(int), N_LUT - 1)
    f = (t - i0.astype(np.float32))[:, None]
    return (tab[i0] + f * (tab[i0 + 1] - tab[i0])).astype(np.float64)


D = np.array([0.0, 0.0, 1.0])
DD, PP = np.outer(D, D), np.eye(3) - np.outer(D, D)
E = np.array([[0.0, D[2], -D[1]], [-D[2], 0.0, D[0]], [D[1], -D[0], 0.0]])   # E_ab = eps_abc d_c
M1 = np.diag([1 / (6 * np.pi)] * 3 + [1 / (8 * np.pi)] * 3)                    # isolated-sphere mobility m^(1)


def blocks(c: np.ndarray):
    """(P, 10) coefficients -> cross block K_t and self correction K_s, (P, 6, 6) each (make_mobility)."""
    def mk(sc, self_block):
        K = np.zeros((len(sc), 6, 6))
        K[:, :3, :3] = sc[:, 0, None, None] * DD + sc[:, 1, None, None] * PP
        RT = sc[:, 2, None, None] * E
        K[:, 3:, :3] = RT
        K[:, :3, 3:] = np.transpose(RT, (0, 2, 1)) if self_block else RT
        K[:, 3:, 3:] = sc[:, 3, None, None] * DD + sc[:, 4, None, None] * PP
        return K
    return mk(c[:, :5], False), mk(c[:, 5:], True)


def prmse(c: np.ndarray, c_ex: np.ndarray) -> dict:
    """{(panel, rows): PRMSE in %} for randomly oriented unit forces and torques."""
    Kt, Ks = blocks(c)
    Kt_e, Ks_e = blocks(c_ex)
    ref = {"cross": (Kt - Kt_e, Kt_e), "self": (Ks - Ks_e, M1[None] + Ks_e)}
    fro = lambda A: np.sqrt(np.sum(A**2, axis=(-2, -1)))
    return {(p, k): 100 * fro(dK[:, r]) / fro(Kr[:, r]) for p, (dK, Kr) in ref.items() for k, r, _, _ in ROWS}


def plot(res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.5), sharey=True)
    learned = {"cross": r"$m_t^{(2)}$ (learned)", "self": r"$m_s^{(2)}$ (learned)"}
    titles = {"cross": r"Cross term $m_t^{(2)}$", "self": r"Self term $m_s^{(2)}$"}
    for ax, panel, tag in zip(axs, ("cross", "self"), ("(a)", "(b)")):
        ax.axvspan(GAP[0], GAP_TRAIN, color="#888888", alpha=0.12, lw=0, zorder=0)
        ax.plot(GAP, res["lut"][panel, "all"], color=C_LUT, lw=1.0, ls="-", zorder=1)
        for name, color, lw in (("rpy", C_RPY, 1.7), ("nn", C_NN, 1.9)):
            for k, _, ls, _ in ROWS:
                ax.plot(GAP, res[name][panel, k], color=color, lw=lw if ls == "-" else 0.85 * lw, ls=ls, zorder=2)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(GAP[0], GAP[-1])
        major = [2.01, 2.02, 2.05, 2.1, 2.2, 2.5, 3.0, 4.0, 8.0]
        minor = [2.03, 2.04, 2.06, 2.07, 2.08, 2.09, 2.3, 2.4, 2.6, 2.7, 2.8, 2.9, 3.5, 5.0, 6.0, 7.0]
        ax.set_xticks([x - 2 for x in major])
        ax.set_xticklabels([f"{x:.2f}" if x < 2.1 else f"{x:g}" for x in major])
        ax.set_xticks([x - 2 for x in minor], minor=True)
        ax.set_xticklabels([], minor=True)
        ax.set_xlabel(r"Center-to-center distance $L_{ij}$ (sphere radii)", fontsize=12)
        ax.tick_params(labelsize=10)
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(True, color="#e3e3e3", lw=0.8, which="major")
        ax.set_axisbelow(True)
        ax.text(0.0, 1.02, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=11, fontweight="bold")
        ax.annotate(titles[panel], (0.0, 1.02), xycoords="axes fraction", xytext=(24, 0), textcoords="offset points",
                    ha="left", va="bottom", fontsize=11)
        ax.text(0.0107, YLIM[0] * 2.2, "below\ntraining\nrange", fontsize=8, color="#555555", va="bottom")
        # direct labels, each in the empty band above its curves (a legend box covers data wherever it goes)
        for text, color, y in (("RPY", C_RPY, 30.0), (learned[panel], C_NN, 0.25),
                               ("tabulated exact functions", C_LUT, 1.2e-4)):
            ax.text(0.33, y, text, color="#7a7a7a" if color == C_LUT else color, fontsize=10.5, ha="center",
                    va="bottom")
    axs[0].set_ylim(*YLIM)
    axs[0].set_ylabel("PRMSE (%)", fontsize=12)
    decades = [10.0**e for e in range(int(np.log10(YLIM[0])), int(np.log10(YLIM[1])) + 1)]
    axs[0].set_yticks(decades)
    axs[0].set_yticklabels([""] + [f"{v:.{max(0, -int(round(np.log10(v))))}f}" for v in decades[1:]])  # 100 ... 0.000001;
    # the bottom decade (the axis floor) is left unlabelled
    axs[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    hs = [Line2D([], [], color="#444444", lw=1.8, ls=ls) for _, _, ls, _ in ROWS]
    fig.legend(hs, [lab for _, _, _, lab in ROWS], loc="lower center", ncol=3, fontsize=10, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.6)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.5)
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=150)
    print(f"-> {OUT}.pdf (+ .png preview)")


YLIM = (1e-7, 100.0)


def main():
    c_ex = network_coefficients(L)
    res = {"rpy": prmse(rpy_coeffs(L), c_ex), "nn": prmse(learned_coeffs(L), c_ex),
           "lut": prmse(table_coeffs(L), c_ex)}
    import pandas as pd
    df = pd.DataFrame({"gap": GAP, "L": L})
    for name, r in res.items():
        for (panel, k), v in r.items():
            df[f"{name}_{panel}_{k}"] = v
    df.to_csv(OUT.with_suffix(".csv"), index=False, float_format="%.6g")
    print(f"-> {OUT}.csv")
    print("max PRMSE (%) per gap range, all / translational / rotational:")
    for name in res:
        for panel in ("cross", "self"):
            row = []
            for lo, hi in ((0.01, 0.02), (0.02, 0.1), (0.1, 0.5), (0.5, 6.01)):
                m = (GAP >= lo) & (GAP < hi)
                row.append(f"[{lo},{hi}): " + "/".join(f"{res[name][panel, k][m].max():.2g}" for k, _, _, _ in ROWS))
            print(f"  {name:4s} {panel:5s} " + "  ".join(row))
    print("min over all curves:", min(v.min() for r in res.values() for v in r.values()))
    plot(res)


if __name__ == "__main__":
    main()
