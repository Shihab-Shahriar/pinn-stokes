#!/usr/bin/env python3
"""Paper figure, unequal spheres, panel (a): accuracy of the size-aware two-body net against the exact mobility
of two unequal spheres, as a function of the surface gap, for several size ratios.  The unequal-sphere counterpart
of fig1_two_body_exact.py, with the same metric, so its ratio-1 curves can be read against that figure.

Pair: sphere 1 (radius 1, at the origin) and sphere 2 (radius lambda >= 1, on +z), mu = 1.  The x axis is the
surface gap in units of the smaller radius; every curve stops at the two-body cutoff, a centre distance of 8 mean
radii (gap 3 (1 + lambda)).

Metric: PRMSE for randomly oriented unit forces and torques, evaluated exactly from the mobility blocks, with
each sphere's quantities non-dimensionalised by its own radius: K -> S_t K S_s, S_i = diag(a_i^1/2 I, a_i^3/2 I).
In these units the isolated-sphere mobility is diag(1/(6 pi), 1/(8 pi)) for every sphere, and at lambda = 1 the
metric is exactly that of fig1_two_body_exact.py (all six components).
  cross  || S_1 (K_12 - K_12^ex) S_2 ||_F / || S_1 K_12^ex S_2 ||_F      (the same for the transposed block K_21)
  self   error of the two self corrections against the full exact self blocks, pooled over both spheres
         (self_small / self_large in the csv: each sphere separately)
  pair   the whole 12x12, i.e. the N = 2 case of the many-body metric
RPY has no two-body self term, so its self curves give the relative size of the exact correction.
The figure draws `pair` by default (one curve per size ratio and operator: the error in the velocities of both
spheres); --terms cross self draws the two terms separately, as fig1_two_body_exact.py does.  The csv and the
printed table hold all of them.

Curves:
  learned  src/poly/models.TwoBodyPoly from --model (default: the paper-sized net, two hidden layers of width 32,
           1,610 parameters, experiments/poly/train_2b_poly.py --lam-max 10 --hidden 32 --depth 2), evaluated in
           float32.  It is trained to ratio 10 so that the largest ratio drawn, 8, is inside the training range:
           the same net trained to ratio 8 (2b_L8_h32x2) is three times worse at ratio 8 (median 0.11 % against
           0.04 %) and the same elsewhere.  Ratios above the net's training range are drawn dashed (extrapolation).
  RPY      Rotne-Prager-Yamakawa for unequal spheres (src/poly/models.rpy_cross)
Truth: src/poly/exact_two_sphere_poly.pair_mobility (twin-multipole series, K = 400, float64).  Its own
truncation error, estimated from K = 200 / 300 / 400, is largest for the self term at ratio 8 near contact
(about 0.03 % at a gap of 0.02, 0.002 % at 0.1) and below 0.002 % for the cross term everywhere plotted.

    python figures/fig_unequal_two_body.py                      # ~1 min on CPU
    python figures/fig_unequal_two_body.py --model experiments/runs_poly/2b_L4_h32x2 --ratios 1 2 4
    python figures/fig_unequal_two_body.py --terms cross self   # solid / dashed

Outputs: figures/fig_unequal_two_body.{pdf,png,csv}.  `draw(ax, res, gap_train)` is the panel, for the combined
figure.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path = [p for p in sys.path if p != str(ROOT)]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

OUT = Path("figures/fig_unequal_two_body")
MODEL = Path("experiments/runs_poly/2b_L10_h32x2")
RATIOS = (1.0, 2.0, 4.0, 8.0)
S_CUT = 8.0                          # two-body cutoff, centre distance in mean radii
GAP_MIN = 0.01                       # left edge of the plot, small-sphere radii
N_GAP = 240

# one hue per operator (as in fig1_two_body_exact.py: learned = orange, RPY = blue), light -> dark with the ratio
C_NN = ("#EDA677", "#DD8452", "#B5612F", "#7A3D17")
C_RPY = ("#96B0D9", "#6C8FC7", "#4C72B0", "#2B4A80")
YLIM = (1e-3, 100.0)


def gaps(lam: float) -> np.ndarray:
    return np.geomspace(GAP_MIN, 0.5 * (S_CUT - 2.0) * (1.0 + lam), N_GAP)


def load_model(run: Path):
    import torch
    from src.poly.models import TwoBodyPoly
    meta = json.loads((run / "model.json").read_text())
    net = TwoBodyPoly(meta["hidden"], meta["depth"])
    net.load_state_dict(torch.load(run / "model.wt", map_location="cpu"))
    return net.eval(), meta


def learned_matrix(net, lam: float, gap: np.ndarray, dtype) -> np.ndarray:
    """(n, 12, 12) pair mobility from the net; sphere 1 is the target of the first ordering, e points 1 -> 2."""
    import torch
    from src.poly.models import self_mobility
    net = net.to(dtype)
    n = len(gap)
    a1 = torch.ones(n, dtype=dtype)
    a2 = torch.full((n,), lam, dtype=dtype)
    r = torch.as_tensor(1.0 + lam + gap, dtype=dtype)
    e = torch.zeros((n, 3), dtype=dtype)
    e[:, 2] = 1.0
    with torch.no_grad():
        Ks1, K12, Ks2, K21 = net.blocks(e, r, a1, a2)
        M = torch.cat([torch.cat([self_mobility(a1) + Ks1, K12], 2), torch.cat([K21, self_mobility(a2) + Ks2], 2)], 1)
    return M.double().numpy()


def rpy_matrix(lam: float, gap: np.ndarray) -> np.ndarray:
    import torch
    from src.poly.models import rpy_cross, self_mobility
    n = len(gap)
    a1 = torch.ones(n, dtype=torch.float64)
    a2 = torch.full((n,), lam, dtype=torch.float64)
    rvec = torch.zeros((n, 3), dtype=torch.float64)
    rvec[:, 2] = -torch.as_tensor(1.0 + lam + gap)              # x_1 - x_2
    K12 = rpy_cross(rvec, a1, a2)
    M = torch.cat([torch.cat([self_mobility(a1), K12], 2), torch.cat([K12.transpose(1, 2), self_mobility(a2)], 2)], 1)
    return M.numpy()


def prmse(M: np.ndarray, Mex: np.ndarray, lam: float) -> dict:
    """PRMSE (%) of the cross block, the self blocks (pooled and per sphere) and the whole pair."""
    S = np.concatenate([np.ones(6), np.full(3, math.sqrt(lam)), np.full(3, lam**1.5)])
    E = S[:, None] * (M - Mex) * S[None, :]
    T = S[:, None] * Mex * S[None, :]
    fro = lambda A: np.sqrt(np.sum(A**2, axis=(-2, -1)))  # noqa: E731
    e11, e22, t11, t22 = fro(E[:, :6, :6]), fro(E[:, 6:, 6:]), fro(T[:, :6, :6]), fro(T[:, 6:, 6:])
    return {"cross": 100 * fro(E[:, :6, 6:]) / fro(T[:, :6, 6:]),
            "self": 100 * np.sqrt((e11**2 + e22**2) / (t11**2 + t22**2)),
            "self_small": 100 * e11 / t11, "self_large": 100 * e22 / t22, "pair": 100 * fro(E) / fro(T)}


def compute(net, ratios, dtype) -> dict:
    """{lam: {"gap": ..., "nn": {...}, "rpy": {...}}}."""
    from src.poly.exact_two_sphere_poly import pair_mobility
    res = {}
    for lam in ratios:
        g = gaps(lam)
        Mex = pair_mobility(1.0, lam, 1.0 + lam + g)
        Mnn = learned_matrix(net, lam, g, dtype)
        assert np.abs(Mnn - np.transpose(Mnn, (0, 2, 1))).max() < 1e-6, "the pair matrix must be symmetric"
        res[lam] = {"gap": g, "nn": prmse(Mnn, Mex, lam), "rpy": prmse(rpy_matrix(lam, g), Mex, lam)}
    return res


def check_against_fig1(res: dict) -> None:
    """At lambda = 1 the RPY curves must reproduce fig1_two_body_exact.csv (other exact code, same metric)."""
    ref = Path("figures/fig1_two_body_exact.csv")
    if 1.0 not in res or not ref.exists():
        return
    import pandas as pd
    df = pd.read_csv(ref)
    g = res[1.0]["gap"]
    m = (g >= df["gap"].min()) & (g <= df["gap"].max())
    for key, col in (("cross", "rpy_cross_all"), ("self", "rpy_self_all")):
        want = np.exp(np.interp(np.log(g[m]), np.log(df["gap"]), np.log(df[col])))
        rel = np.abs(res[1.0]["rpy"][key][m] / want - 1).max()
        print(f"check, ratio 1 vs fig1_two_body_exact.csv, RPY {key}: max relative difference {rel:.1e}")
        assert rel < 2e-2, (key, rel)


TERM_LABEL = {"pair": "both spheres", "cross": "cross term", "self": "self term"}
STYLES = ("-", (0, (4, 2)))          # first / second term


def draw(ax, res: dict, gap_train: float, terms=("pair",), tag: str = "", title: str = "Two isolated spheres",
         legend: bool = True, learned: str = "NeMO 2-body", train_max: float | None = None) -> None:
    """`train_max`: the largest size ratio of the net's training data; its curves at larger ratios are dashed."""
    from matplotlib.lines import Line2D
    ratios = sorted(res)
    assert len(ratios) <= len(C_NN) and 1 <= len(terms) <= len(STYLES)
    beyond = [train_max is not None and lam > train_max * 1.0001 for lam in ratios]
    assert not (any(beyond) and len(terms) > 1), "dashes mark either the second term or the ratios beyond training"
    ax.axvspan(GAP_MIN, gap_train, color="#888888", alpha=0.12, lw=0, zorder=0)
    for k, lam in enumerate(ratios):
        g = res[lam]["gap"]
        for term, ls in zip(terms, STYLES):
            thin = 1.0 if ls == "-" else 0.87
            ax.plot(g, res[lam]["rpy"][term], color=C_RPY[k], lw=1.5 * thin, ls=ls, zorder=2)
            ax.plot(g, res[lam]["nn"][term], color=C_NN[k], lw=1.7 * thin, ls=STYLES[1] if beyond[k] else ls, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(GAP_MIN, max(res[lam]["gap"][-1] for lam in ratios))
    ax.set_ylim(*YLIM)
    ax.set_xlabel("Surface gap (radii of the smaller sphere)", fontsize=12)
    ax.set_ylabel("PRMSE (%)", fontsize=12)
    ax.set_xticks([0.01, 0.1, 1, 10])                    # labelled decades; 2 and 5 as unlabelled minor ticks
    ax.set_xticklabels(["0.01", "0.1", "1", "10"])
    ax.set_xticks([0.02, 0.05, 0.2, 0.5, 2, 5, 20], minor=True)
    ax.xaxis.set_minor_formatter(__import__("matplotlib").ticker.NullFormatter())
    decades = [10.0**e for e in range(int(round(np.log10(YLIM[0]))), int(round(np.log10(YLIM[1]))) + 1)]
    ax.set_yticks(decades)
    ax.set_yticklabels([f"{v:.{max(0, -int(round(np.log10(v))))}f}" for v in decades])
    ax.yaxis.set_minor_formatter(__import__("matplotlib").ticker.NullFormatter())
    ax.tick_params(labelsize=10)
    ax.grid(True, color="#e3e3e3", lw=0.8, which="major")
    ax.grid(True, color="#efefef", lw=0.5, which="minor", axis="x")
    ax.set_axisbelow(True)
    ax.text(GAP_MIN * 1.07, YLIM[0] * 1.5, "below\ntraining\nrange", fontsize=8, color="#555555", va="bottom")
    if tag:
        ax.text(0.0, 1.02, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=11, fontweight="bold")
        ax.annotate(title, (0.0, 1.02), xycoords="axes fraction", xytext=(24, 0),
                    textcoords="offset points", ha="left", va="bottom", fontsize=11)
    if legend:
        ink = "#444444"
        hs = [Line2D([], [], color=C_NN[k], lw=2.2, ls=STYLES[1] if beyond[k] else "-") for k in range(len(ratios))]
        hr = [Line2D([], [], color=C_RPY[k], lw=2.2) for k in range(len(ratios))]
        lab = [f"{lam:g}" for lam in ratios]
        l1 = ax.legend(hr, lab, title="RPY, size ratio", loc="upper right", fontsize=9, title_fontsize=9, ncol=len(ratios),
                       frameon=False, handlelength=1.2, columnspacing=0.9, handletextpad=0.4, labelcolor=ink)
        ax.add_artist(l1)
        two = len(terms) == 2
        l2 = ax.legend(hs, lab, title=f"{learned}, size ratio", loc="lower right", fontsize=9, title_fontsize=9,
                       ncol=len(ratios), frameon=False, handlelength=1.6 if any(beyond) else 1.2, columnspacing=0.9,
                       handletextpad=0.4, labelcolor=ink, bbox_to_anchor=(1.0, 0.085 if two else 0.0))
        if two:
            ax.add_artist(l2)
            ax.legend([Line2D([], [], color=ink, lw=1.7, ls=STYLES[0]), Line2D([], [], color=ink, lw=1.45, ls=STYLES[1])],
                      [TERM_LABEL[t] for t in terms], loc="lower right", fontsize=9, ncol=2, frameon=False,
                      handlelength=2.4, columnspacing=1.2, labelcolor=ink)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--ratios", type=float, nargs="+", default=list(RATIOS))
    ap.add_argument("--terms", nargs="+", default=["pair"], choices=sorted(TERM_LABEL))
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    import torch
    net, meta = load_model(args.model)
    res = compute(net, args.ratios, torch.float32)
    res64 = compute(net, args.ratios, torch.float64)
    print(f"model {args.model}: {meta['parameters']} parameters, trained to ratio {meta['lam_max']:g}, "
          f"gap >= {meta['gap_min']:g}")
    print("float32 vs float64 evaluation, largest change of a plotted PRMSE (percentage points):",
          f"{max(np.abs(res[l]['nn'][k] - res64[l]['nn'][k]).max() for l in res for k in ('cross', 'self')):.1e}")
    check_against_fig1(res)

    import pandas as pd
    rows = []
    for lam, r in res.items():
        d = {"ratio": lam, "gap": r["gap"], "s": 2.0 + 2.0 * r["gap"] / (1.0 + lam)}
        d.update({f"{name}_{k}": v for name in ("nn", "rpy") for k, v in r[name].items()})
        rows.append(pd.DataFrame(d))
    pd.concat(rows).to_csv(args.out.with_suffix(".csv"), index=False, float_format="%.6g")
    print(f"-> {args.out}.csv")
    print("max PRMSE (%) per gap range (smaller radii), cross / self / pair:")
    for name in ("nn", "rpy"):
        for lam, r in res.items():
            row = []
            for lo, hi in ((0.01, 0.02), (0.02, 0.1), (0.1, 0.5), (0.5, 1e9)):
                m = (r["gap"] >= lo) & (r["gap"] < hi)
                row.append(f"[{lo:g},{'cut' if hi > 1e8 else f'{hi:g}'}): "
                           + "/".join(f"{r[name][k][m].max():.2g}" for k in ("cross", "self", "pair")))
            print(f"  {name:3s} ratio {lam:g}  " + "  ".join(row))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    draw(ax, res, meta["gap_min"], terms=tuple(args.terms), tag="(a)",
         title="Two isolated spheres" if args.terms == ["pair"] else "Two-body terms", train_max=meta["lam_max"])
    fig.tight_layout()
    fig.savefig(args.out.with_suffix(".pdf"))
    fig.savefig(args.out.with_suffix(".png"), dpi=150)
    print(f"-> {args.out}.pdf (+ .png preview)")


if __name__ == "__main__":
    main()
