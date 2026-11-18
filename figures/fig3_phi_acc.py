#!/usr/bin/env python3
"""Figure 3: grand mobility accuracy vs volume fraction at N = 200, for the current NeMO stack with every learned
term cut off at 8 radii (RPY beyond), and a reduced variant of it (pair correction cut off at 6).

Render-only: the rows come from the paper-accuracy harness. If an op is missing from the CSV:

    python experiments/train_3body_cross.py      # once: data/models/3body_cross_t32.pt (M_3b_sw8_t32's triplet net)
    TORCH_COMPILE_DISABLE=1 python benchmarks/paper_accuracy_v2.py --exp fig3 --N 200 \
        --ops M_rpy M_2b_sw8_t32 M_3b_sw8_t32 M_mom_v3_t32_diag_pc6 M_mom_v3_t32 M_mom_v3_t32_diag --workers 8 --skip-done

    python figures/fig3_phi_acc.py               # --stack 2bx / v3: the figure 2026-11-07..15 / before 2026-11-07

Series (harness op -> label), --stack t32 (default since 2026-11-15: the exact-label 2b MLP with the v3 pair +
diagonal and the triplet net retrained on residuals relative to it):
  M_rpy                   RPY                 pairwise RPY, all pairs
  M_2b_sw8_t32            NeMO 2-body         self + 2-body NN within 8, RPY beyond
  M_3b_sw8_t32            NeMO 3-body         ... + summed triplet corrections (triplets within 8; the triplet net
                                              retrained on residuals relative to the 2b MLP,
                                              experiments/train_3body_cross.py)
  M_mom_v3_t32_diag_pc6   NeMO, cutoff 6      NeMO with the pair correction on pairs d <= 6 only
                                              (2b NN, neighbours and diagonal still to 8; the
                                              two_suspensions_1M.py --near-op moments-v3-pc6 variant)
  M_mom_v3_t32_diag       NeMO                ... + moments v3 pair correction + learned diagonal (8)
  (M_mom_v3_t32, "no diagonal", stays in the harness command: evaluated, not drawn, see DRAW_LAST)
--stack 2bx swaps in the same ops on the Xfine matrix-trained 2b net (M_*_2bx); --stack v3 the published 2b net:
M_2b_sw8, M_3b_sw8 (the old triplet net, triplets within 6), M_mom_v3_nb8lin_tr2_pc8c_diag_pc6 and
M_mom_v3_nb8lin_tr2_pc8c_diag.
The reduced variant is dashed with its own marker (green/orange fail protan on the seaborn palette). The 3-body
series is Tol's wine #882255 (CVD dE >= 15 against each of the other four) with a triangle marker.
Plotted value: rel_rmse (%) averaged over the 10 seeds per volume fraction (the statistic the original
Figure 3 plotted), band = +-1 std across seeds (as in Fig 4). Output: figures/fig3_phi_acc.pdf.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

MAIN_CSV = Path("data/paper_accuracy_v2.csv")
# (2-body, 3-body summations, cutoff-6 variant, full NeMO) per stack
STACKS = {"t32": ("M_2b_sw8_t32", "M_3b_sw8_t32", "M_mom_v3_t32_diag_pc6", "M_mom_v3_t32_diag"),
          "2bx": ("M_2b_sw8_2bx", "M_3b_sw8_2bx", "M_mom_v3_2bx_diag_pc6", "M_mom_v3_2bx_diag"),
          "v3": ("M_2b_sw8", "M_3b_sw8", "M_mom_v3_nb8lin_tr2_pc8c_diag_pc6", "M_mom_v3_nb8lin_tr2_pc8c_diag")}


def series(stack: str) -> list[tuple[str, str, str]]:
    two_b, three_b, pc6, nemo = STACKS[stack]
    return [("M_rpy", "RPY", "#4C72B0"),  # seaborn "deep", as in the original figure; legend order = curve order
            (two_b, "NeMO 2-body", "#DD8452"),
            (three_b, "NeMO 3-body", "#882255"),  # Tol wine: not a seaborn-deep hue (its purple fails CVD vs the blue)
            (pc6, "NeMO, cutoff 6", "#55A868"),
            (nemo, "NeMO", "#C44E52")]


SERIES = series("t32")
STYLE = {s[2]: dict(ls="--", marker="s") for s in STACKS.values()}  # reduced variant: dashed, own marker
STYLE.update({s[1]: dict(ls="-", marker="^") for s in STACKS.values()})  # 3-body: solid, triangle
# "no diagonal" (M_mom_v3_nb8lin_tr2_pc8c / M_mom_v3_2bx) was drawn until 2026-10-15 and dropped: it lies within the line
# width of NeMO at N = 200 (0.01-0.14 points below it); the caption says so instead.
DRAW_LAST = None
N_SEEDS = 10


def load(N: int) -> pd.DataFrame:
    df = pd.read_csv(MAIN_CSV)
    d = df[(df["exp"] == "fig3") & (df["N"] == N) & df["op"].isin([s[0] for s in SERIES])]
    g = d.groupby(["op", "phi"])["rel_rmse"]
    a = pd.DataFrame({"mean": g.mean(), "std": g.std(ddof=0), "n": g.count()}).reset_index()
    for op, _, _ in SERIES:
        assert (a["op"] == op).any(), f"no fig3 N={N} rows for {op!r} (run the harness command in the docstring)"
    assert (a["n"] == N_SEEDS).all(), f"incomplete cells:\n{a[a['n'] != N_SEEDS].to_string(index=False)}"
    return a


def plot(a: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(8, 5))
    for op, label, color in sorted(SERIES, key=lambda s: s[0] == DRAW_LAST):
        r = a[a["op"] == op].sort_values("phi")
        st = STYLE.get(op, dict(ls="-", marker="o"))
        ax.fill_between(r["phi"], r["mean"] - r["std"], r["mean"] + r["std"], color=color, alpha=0.15, lw=0)
        ax.plot(r["phi"], r["mean"], color=color, lw=2, ms=6, mec="white", mew=1.0, label=label, **st)
    phis = sorted(a["phi"].unique())
    ax.set_xticks(phis)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{100 * x:g}%"))
    ax.set_xlabel(r"Volume fraction $\phi$", fontsize=12)
    ax.set_ylabel("PRMSE (%)", fontsize=12)
    ax.set_ylim(bottom=0)
    ax.grid(True, color="#e3e3e3", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10)
    handles = [Line2D([], [], color=c, lw=2, ms=6, **STYLE.get(op, dict(ls="-", marker="o")))  # no white ring:
               for op, _, c in SERIES]                                                       # reads as a gap
    ax.legend(handles, [label for _, label, _ in SERIES], title="Mobility operator", fontsize=10, title_fontsize=10,
              loc="upper left")
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, default=200)
    ap.add_argument("--out", type=Path, default=Path("figures/fig3_phi_acc"))
    ap.add_argument("--stack", default="t32", choices=list(STACKS),
                    help="t32 = current NeMO, 2bx = 2026-11-07..15, v3 = before 2026-11-07")
    args = ap.parse_args()
    global SERIES
    SERIES = series(args.stack)

    a = load(args.N)
    labels = {op: label for op, label, _ in SERIES}
    for stat in ("mean", "std"):
        p = a.pivot(index="phi", columns="op", values=stat)[[s[0] for s in SERIES]].rename(columns=labels)
        print(f"rel_rmse (%) vs phi at N={args.N}, {stat} over {N_SEEDS} seeds:")
        print(p.round(2).to_string())

    fig = plot(a)
    fig.savefig(args.out.with_suffix(".pdf"))
    print(f"-> {args.out}.pdf")


if __name__ == "__main__":
    main()
