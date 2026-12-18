#!/usr/bin/env python3
"""NeMO against the three baselines (RPY, HIGNN, Stokesian Dynamics with and without lubrication), two panels:
translational PRMSE vs volume fraction at N = 200 torque-free spheres, (a) random forcing (exp fig4f: Fig 4's random
forces with the torques zeroed) and (b) uniform gravity (exp fig4g: F = (0, 0, -9.81), T = 0); both panels use the same
80 configurations. Panel (a) was added 2026-11-25; the chart was gravity only before.

Render-only from data/paper_accuracy_v2.csv. Both loadings are torque-free because HIGNN
predicts translational velocities only (no torques in, no angular velocities out), so the metric is prmse_lin,
100 ||U_pred - U_true||_F / ||U_true||_F over the translational components (benchmarks/compare_nbody_moments.py).

Series (harness op -> label):
  M_mom_v3_t32_diag              NeMO                 the current stack (Fig 3's NeMO): exact-label 2b MLP +
                                                       moments v3 pair correction + learned diagonal retrained on it
                                                       (M_mom_v3_2bx_diag 2026-11-07..15, M_mom_v3_nb8lin_tr2_pc8c_diag
                                                       before; --nemo-op)
  M_mom_v3_t32_diag_pc7          NeMO, cutoff 7       the same, with the many-body pair correction on pairs d <= 7 only
                                                       (as Fig 3's "NeMO, cutoff 6"), matched to HIGNN's cutoff 7
  HIGNN (per panel, HIGNN_OP)    HIGNN                their 2-body + 3-body + self networks at the most accurate of the
                                                       weight-set x cutoff settings swept for that loading
                                                       (tmp/hignn_audit_2026-11-23/sweep.csv, sweep_rforce_all.csv):
                                                       (a) HIGNN_full = Unbounded_try1 set, cutoff 5 (their default);
                                                       (b) HIGNN_full_u7 = Saved_Model/Unbounded/ set at
                                                       cutoff 7 (src/hignn_ops.py; since 2026-11-25, HIGNN_full = the
                                                       Unbounded_try1 set at cutoff 5 before; tmp/hignn_audit_2026-11-23/)
  M_rpy                          RPY                  pairwise RPY, all pairs
  SD                             Stokesian Dynamics   Townsend's SD as shipped: FTS far field + pairwise lubrication
  SD_Minf                        ..., no lubrication  the same SD solve with the lubrication term (R2Bexact) dropped:
                                                       its FTS far-field mobility alone (src/sd_ops.py minfinity_only)
Rows (all 8 phi x 10 seeds per op; HIGNN is registered as a GPU op):
  TORCH_COMPILE_DISABLE=1 python benchmarks/sd_gravity_truth.py           # gravity truths for phi 0.075/0.125/0.175/0.2
  python -u benchmarks/sd_gravity_truth.py --forcing rforce --clouds fine --validate \
      --phis 0.025 0.05 0.075 0.1 0.125 0.15 0.175 0.2                    # panel (a) truths, ~5 min on the 4060
  TORCH_COMPILE_DISABLE=1 python benchmarks/paper_accuracy_v2.py --exp fig4f fig4g --N 200 \
      --ops M_rpy SD SD_Minf M_mom_v3_t32_diag M_mom_v3_t32_diag_pc7 --workers 0 --skip-done
  TORCH_COMPILE_DISABLE=1 python benchmarks/paper_accuracy_v2.py --exp fig4f fig4g --N 200 --ops HIGNN_full HIGNN_full_u7 --gpu-ops --skip-done

    python figures/fig_baselines_gravity.py        # -> figures/fig_baselines_gravity.pdf
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

MAIN_CSV = Path("data/paper_accuracy_v2.csv")
PANELS = [("fig4f", "(a) Random forcing"), ("fig4g", "(b) Uniform gravity")]
METRIC = "prmse_lin"
PHIS = [0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2]
N_SEEDS = 10
# Drawn bottom to top in reverse list order (so the curve stack and z-order agree); the legend sits above the axes in
# columns, LEGEND_COLUMNS (the lubrication-off SD under SD). Linear y axis capped at YMAX (was log until 2026-10-11):
# SD reaches 25 % at phi = 0.2, so it is drawn only up to PHI_MAX and leaves the top of the axes between phi = 0.075
# (8.8 %) and 0.1 (11.9 %); its trend is clear by then and the cap gives the low curves room.
# NeMO red and RPY blue are Figs 3/4's; aqua and amber pass the CVD checks against both (dataviz validator, all pairs).
# Marker and dash carry identity alongside colour; the two SD curves share SD's amber (one method, lubrication on/off),
# and the two NeMO curves share NeMO's red (cutoff 8 solid, cutoff 7 dashed with hollow diamonds).
SERIES = [("SD", "Stokesian Dynamics", "#c98500", dict(ls="-.", marker="^", ms=6.5)),
          ("M_rpy", "RPY", "#4C72B0", dict(ls="--", marker="o", ms=5.5, mfc="white")),
          ("HIGNN", "HIGNN", "#1baf7a", dict(ls="-", marker="s", ms=5.5)),
          ("M_mom_v3_t32_diag_pc7", "NeMO, cutoff 7", "#C44E52", dict(ls="--", marker="D", ms=5, mfc="white")),
          ("M_mom_v3_t32_diag", "NeMO", "#C44E52", dict(ls="-", marker="o", ms=6.5, lw=2.4)),
          ("SD_Minf", "Stokesian Dynamics, no lubrication", "#c98500", dict(ls=":", marker="^", ms=6.5, mfc="white"))]
LEGEND_COLUMNS = [["M_mom_v3_t32_diag", "M_mom_v3_t32_diag_pc7"], ["HIGNN"], ["M_rpy"], ["SD", "SD_Minf"]]
YMAX = {"fig4f": None, "fig4g": 10}          # None: fit every curve
PHI_MAX = {("fig4g", "SD"): 0.1}
# Both panels: median over seeds, no bands (2026-11-25; random loads give a wide seed-to-seed spread that buried
# panel (a)'s curves in overlapping bands, and (b) follows (a)). Mean + one-std bands before.
STAT = {"fig4f": "median", "fig4g": "median"}
BANDS = {"fig4f": False, "fig4g": False}


# HIGNN's harness op per panel: no single setting is fair to both loadings (each panel's is the best of the sweep for
# that loading, and poor under the other), so the series "HIGNN" maps to a different op in each panel.
HIGNN_OP = {"fig4f": "HIGNN_full", "fig4g": "HIGNN_full_u7"}


def load(N: int, exp: str) -> pd.DataFrame:
    df = pd.read_csv(MAIN_CSV)
    df = df[df["op"] != "HIGNN"].replace({"op": {HIGNN_OP[exp]: "HIGNN"}})
    d = df[(df["exp"] == exp) & (df["N"] == N) & df["op"].isin([s[0] for s in SERIES])]
    g = d.groupby(["op", "phi"])[METRIC]
    a = pd.DataFrame({"mean": g.mean(), "median": g.median(), "std": g.std(ddof=0), "n": g.count()}).reset_index()
    for op, *_ in SERIES:
        got = sorted(a.loc[a["op"] == op, "phi"].round(4))
        assert got == PHIS, f"{op}: {exp} N={N} rows at phi {got}, need {PHIS} (run the commands in the docstring)"
    assert (a["n"] == N_SEEDS).all(), f"incomplete cells:\n{a[a['n'] != N_SEEDS].to_string(index=False)}"
    return a


def plot(panels: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    fig, axes = plt.subplots(1, len(PANELS), figsize=(10, 4.6))
    for ax, (exp, title) in zip(axes, PANELS):
        a = panels[exp]
        for z, (op, label, color, style) in enumerate(SERIES):
            r = a[(a["op"] == op) & (a["phi"] <= PHI_MAX.get((exp, op), 1) + 1e-9)].sort_values("phi")
            kw = dict(lw=2.0, mew=1.2, mec=color if style.get("mfc") == "white" else "white")
            kw.update(style)
            if BANDS[exp]:
                ax.fill_between(r["phi"], r["mean"] - r["std"], r["mean"] + r["std"], color=color, alpha=0.15, lw=0,
                                zorder=2 + z)
            ax.plot(r["phi"], r[STAT[exp]], color=color, label=label, zorder=10 + z, **kw)
        ax.set_xticks(PHIS[1::2])                        # label every other phi; the rest as minor ticks
        ax.set_xticks(PHIS[0::2], minor=True)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{100 * x:g}%"))
        ax.set_xlim(0.015, 0.21)
        ax.set_ylim(0, YMAX[exp])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.grid(True, which="major", color="#e3e3e3", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=14)
        ax.set_xlabel(r"Volume fraction $\phi$", fontsize=14.5)
        ax.tick_params(labelsize=12)
    axes[0].set_ylabel("Translational PRMSE (%)", fontsize=14.5)
    ax = axes[0]
    # fig.legend fills column by column; pad the short columns with invisible entries
    by_op = dict(zip([s[0] for s in SERIES], zip(*ax.get_legend_handles_labels())))
    blank = (Line2D([], [], ls="none"), "")
    nrow = max(len(col) for col in LEGEND_COLUMNS)
    entries = [by_op[col[r]] if r < len(col) else blank for col in LEGEND_COLUMNS for r in range(nrow)]
    fig.legend(*zip(*entries), loc="upper center", ncol=len(LEGEND_COLUMNS), frameon=False, fontsize=12.5,
               handlelength=2.8, columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.85), w_pad=1.5)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, default=200)
    ap.add_argument("--out", type=Path, default=Path("figures/fig_baselines_gravity"))
    ap.add_argument("--nemo-op", default="M_mom_v3_t32_diag",
                    help="NeMO's harness op (M_mom_v3_2bx_diag = 2026-11-07..15, M_mom_v3_nb8lin_tr2_pc8c_diag = before)")
    args = ap.parse_args()
    global SERIES, LEGEND_COLUMNS
    swap = lambda op: args.nemo_op if op == "M_mom_v3_t32_diag" else op  # noqa: E731
    SERIES = [(swap(op), *rest) for op, *rest in SERIES]
    LEGEND_COLUMNS = [[swap(op) for op in col] for col in LEGEND_COLUMNS]

    panels = {exp: load(args.N, exp) for exp, _ in PANELS}
    labels = {op: label for op, label, *_ in SERIES}
    for exp, title in PANELS:
        p = panels[exp].pivot(index="phi", columns="op", values=STAT[exp])[[s[0] for s in SERIES]].rename(columns=labels)
        print(f"{title}: {METRIC} (%) vs phi at N={args.N}, {exp}, {STAT[exp]} over {N_SEEDS} seeds:")
        print(p.round(2).to_string())
        print("ratio to NeMO:")
        print(p.drop(columns="NeMO").div(p["NeMO"], axis=0).round(2).to_string())

    fig = plot(panels)
    fig.savefig(args.out.with_suffix(".pdf"))
    print(f"-> {args.out}.pdf")


if __name__ == "__main__":
    main()
