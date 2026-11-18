"""Figure 10: performance of NeMO's individual components.

Two SEPARATE figures, meant to be placed side by side in LaTeX (subfigure /
minipage), which is why neither carries an "(a)"/"(b)" prefix and neither states
the treecode parameters in its title -- both belong to the caption:

  figures/component_pair_kernel.pdf
      Two-body pair-kernel throughput, analytic RPY vs the learned m_t^(2),
      against batch size -- the published Figure 10, now driven from measured
      data.
  figures/component_far_field.pdf
      The far-field treecode of current NeMO (v3 moments + diagonal, near
      cutoff 8, fp32 level 3) against particle count N: throughput on the left
      axis, and on a log right axis the far-field error against a sampled fp64
      direct sum together with the grand operator's relative asymmetry
      (Hutchinson estimate, with its standard error). Both of the latter are
      flat in N. The error is `rel_total`: divided by the sampled targets'
      self + far-field velocity, so it shares a denominator (up to the near
      field) with the operator's PRMSE, which a grey line marks: NeMO n-body's
      translational PRMSE vs MFS at the same phi (Fig 3 protocol, N = 200,
      read from the accuracy harness CSV).

Data is produced by benchmarks/figure10_components.py; this script only renders.

    sbatch slurm/h200_v3/fig10b.sbatch     # panel (b), v3 at fp32 level 3
    python benchmarks/figure10_components.py --panel left
    python figures/component_performance.py
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

# Must precede the matplotlib import: the cluster home has no writable config
# dir, so redirect the caches into the repo (same preamble as figures/drop_1m.py).
REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib_cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(REPO_ROOT / ".cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 8,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

FIGDIR = REPO_ROOT / "figures"
PAIR_CSV = REPO_ROOT / "data" / "fig10_pair_kernels.csv"
# H200 job 18190792 (nfh-002, sha 11288e6), raw logs in
# artifacts/logs/h200_v3_f32l3/. data/fig10_far_field_h200_v3_f32l3.csv is its
# repeat (job 18192683, nfh-000): accuracy columns identical to 4 digits, timings
# ~5 % lower, but its N = 100k far field is a hiccup (19.1 +- 7.7 ms against
# 12.0 ms in that node's own Fig 11 breakdown), which reads as a throughput dip.
# data/fig10_far_field.csv is the baseline operator (cutoff 6, fp64).
FAR_CSV = REPO_ROOT / "data" / "fig10_far_field_h200_v3_f32l3_run18190792.csv"
FAR_CUTOFF, FAR_FP32_LEVEL = 8.0, 3
# Reference line: NeMO n-body's translational PRMSE vs MFS, Fig 3 protocol.
ACC_CSV = REPO_ROOT / "data" / "paper_accuracy_v2.csv"
ACC_OP, ACC_EXP, ACC_N, ACC_SEEDS = "M_mom_v3_t32_diag", "fig3", 200, 10
FAR_PHI = 0.1  # the uniform_large_0.1_<N> clouds of the far-field runs

# Each figure occupies roughly half a text width once the two are set side by
# side, so they are sized for that rather than for a 1x2 subplot grid.
FIGSIZE = (3.7, 3.0)

# Okabe-Ito, as used across figures/grand_M_perf.py.
C_RPY = "#0072B2"
C_FT = "#E69F00"
C_THRU = "#0072B2"
# Fig 11(b) colours by axis: everything read off the left axis is blue (C_THRU),
# everything read off the right axis is a shade of vermilion (C_RIGHT).
C_RIGHT = "#D55E00"
C_RELL2 = C_RIGHT
C_ASYM = "#8F3A0A"


def _load(path: Path, keep, producer: str):
    if not path.exists():
        raise SystemExit(f"missing {path}; run\n  {producer}")
    with path.open() as fh:
        rows = [r for r in csv.DictReader(fh) if keep(r)]
    if not rows:
        raise SystemExit(f"no matching rows in {path}; run\n  {producer}")
    return rows


def _load_pair_kernels(kernel, mode="compile", protocol="matched",
                       lo=2**15, hi=2**22):
    rows = _load(
        PAIR_CSV,
        lambda r: (r["kernel"] == kernel and r["mode"] == mode
                   and r["protocol"] == protocol
                   and lo <= int(r["batch"]) <= hi
                   # powers of two only: the CSV carries the producer's full
                   # list, the paper's axis is 2^15..2^22.
                   and int(r["batch"]) & (int(r["batch"]) - 1) == 0),
        "python benchmarks/figure10_components.py --panel left")
    rows.sort(key=lambda r: int(r["batch"]))
    return (np.array([int(r["batch"]) for r in rows]),
            np.array([float(r["throughput_per_sec"]) for r in rows]))


def _load_far_field(backend="widebvh", min_n=10_000):
    """Rows with N strictly greater than `min_n`.

    N <= 10k is dropped from the figure (the rows stay in the CSV): with
    max_leaf=1024 a 5-10k cloud is only a handful of buckets, so the far field
    is pinned by its ~7 ms fixed build cost and few nodes pass the MAC. Those
    points measure tree construction, not the asymptotic regime the figure is
    about, and they compress the throughput curve against the x-axis.
    """
    rows = _load(FAR_CSV,
                 lambda r: r["backend"] == backend and int(r["n"]) > min_n,
                 "sbatch slurm/h200_v3/fig10b.sbatch")
    for r in rows:
        assert (float(r["near_cutoff"]) == FAR_CUTOFF and int(r["fp32_level"]) == FAR_FP32_LEVEL
                and r["near_op"] == "moments-v3"), f"{FAR_CSV.name}: unexpected row {r['n']}"
    rows.sort(key=lambda r: int(r["n"]))
    col = lambda k: np.array([float(r[k]) for r in rows])
    return (np.array([int(r["n"]) for r in rows]), col("far_updates_per_sec"),
            col("rel_total"), col("rel_asym"), col("rel_asym_stderr"))


def _nemo_translational_prmse():
    """Mean translational PRMSE (fraction) of NeMO n-body over the Fig 3 seeds at FAR_PHI."""
    rows = _load(ACC_CSV,
                 lambda r: (r["op"] == ACC_OP and r["exp"] == ACC_EXP and int(r["N"]) == ACC_N
                            and abs(float(r["phi"]) - FAR_PHI) < 1e-9),
                 f"python benchmarks/paper_accuracy_v2.py --exp fig3 --N {ACC_N} --ops {ACC_OP}")
    assert len(rows) == ACC_SEEDS, f"{len(rows)} seeds for {ACC_OP} at phi={FAR_PHI}"
    return float(np.mean([float(r["prmse_lin"]) for r in rows])) / 100


def _save(fig, stem):
    fig.savefig(FIGDIR / f"{stem}.pdf", bbox_inches="tight")
    print(f"wrote figures/{stem}.pdf")


def pair_kernel_figure(save=True, protocol="matched", mode="compile"):
    """Left figure: analytic RPY vs the learned two-body cross kernel."""
    fig, ax = plt.subplots(figsize=FIGSIZE, constrained_layout=True)

    b_rpy, t_rpy = _load_pair_kernels("rpy", mode, protocol)
    # "mlp32": the current two-body MLP (4 -> 32 -> 32 -> 10); "ft" is the previous benchmark network (3 x 64 -> 5).
    b_ft, t_ft = _load_pair_kernels("mlp32", mode, protocol)

    ax.plot(b_rpy, t_rpy / 1e9, marker="s", ms=4, lw=1.4, color=C_RPY,
            label="RPY (analytic)")
    ax.plot(b_ft, t_ft / 1e9, marker="o", ms=4, lw=1.4, color=C_FT,
            label=r"$m_t^{(2)}$ (learned)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(b_rpy)
    ax.set_xticklabels([rf"$2^{{{int(np.log2(b))}}}$" for b in b_rpy])
    ax.set_xlabel("Batch size")
    # Explicit label rather than matplotlib's offset text, which is easy to
    # crop away with bbox_inches="tight".
    ax.set_ylabel(r"Throughput ($10^9$ pair evals/s)")
    ax.set_ylim(bottom=0)
    ax.set_title("Two-body pair kernel", loc="left")
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    if save:
        _save(fig, "component_pair_kernel")
    return fig


def far_field_figure(save=True, prmse_ref=True):
    """Right figure: far-field treecode throughput and accuracy vs N."""
    fig, ax = plt.subplots(figsize=FIGSIZE, constrained_layout=True)

    n, thru, rel_far, rel_asym, asym_err = _load_far_field()
    if prmse_ref:
        prmse_ref = _nemo_translational_prmse()
        print(f"reference line: {ACC_OP} translational PRMSE {100 * prmse_ref:.2f} % "
              f"(phi={FAR_PHI}, N={ACC_N}); far-field error {rel_far.min():.2e}..{rel_far.max():.2e}")
        prmse_ref *= 100
    # The right axis is in percent, the unit the PRMSE line is quoted in everywhere else.
    rel_far, rel_asym, asym_err = 100 * rel_far, 100 * rel_asym, 100 * asym_err

    ax.plot(n, thru / 1e6, marker="o", ms=4, lw=1.4, color=C_THRU,
            label="throughput (left)")
    ax.set_xscale("log")
    ax.set_xlabel("Number of particles $N$")
    # Each axis (spine, ticks, label) takes the colour of the curves read off it;
    # the "(left)" / "(right)" legend suffixes keep the binding in greyscale.
    ax.set_ylabel("Far-field throughput (M updates/s)", color=C_THRU)
    ax.tick_params(axis="y", colors=C_THRU)
    ax.spines["left"].set_color(C_THRU)
    # Headroom, deliberately: the two series live on different axes, so any
    # apparent crossing is an artifact. Keeping throughput in the lower half
    # stops it from running through the right axis' reference line.
    ax.set_ylim(0, 1.3 * float(thru.max()) / 1e6)
    ax.set_title("Far-field treecode", loc="left")
    # Grid on the base axes only; gridding both halves of a twin pair is
    # unreadable.
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.set_axisbelow(True)
    ax.set_xticks([5e4, 1e5, 1e6, 4e6])
    ax.set_xticklabels(["50k", "100k", "1M", "4M"])
    ax.set_xticks(n, minor=True)
    ax.set_xticklabels([], minor=True)

    ax2 = ax.twinx()
    ax2.set_yscale("log")
    ax2.plot(n, rel_far, marker="s", ms=4, lw=1.4, ls="-", color=C_RELL2,
             mfc="none", label=r"far-field rel. $L_2$ error (right)")
    # The error bars are substantive, not decoration: the Hutchinson estimator's
    # own stderr is ~13% of the value while the spread across N is ~+-10%, so the
    # bars are what turn "looks flat" into "flat to within the uncertainty".
    # Open markers and a dashed line keep this distinguishable from rel_far,
    # which it nearly coincides with -- that near-coincidence is the point.
    ax2.errorbar(n, rel_asym, yerr=asym_err, marker="^", ms=4, lw=1.4, ls="--",
                 color=C_ASYM, capsize=2, mfc="none",
                 label="NeMO asymmetry (right)")
    ax2.set_ylabel("Relative error / asymmetry (%)", color=C_RIGHT)
    ax2.tick_params(axis="y", which="both", colors=C_RIGHT)
    ax2.spines["right"].set_color(C_RIGHT)
    # The twin's own left spine is drawn over the base axes' blue one.
    ax2.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:g}"))

    if prmse_ref:
        ax2.axhline(prmse_ref, color=C_RIGHT, alpha=0.7, lw=1.0, ls=(0, (4, 3)))
        ax2.text(n[-1] * 1.35, prmse_ref * 1.3, f"NeMO vs MFS, translational ($N={ACC_N}$)",
                 fontsize=6, color=C_RIGHT, va="bottom", ha="right")
        # Pinned, not autoscaled: a 0.023..0.047 % spread left to fill the axis
        # reads as a rising trend, which is the opposite of the message.
        ax2.set_ylim(1e-3, 30)
    else:
        ax2.set_ylim(1e-3, 1)

    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    # Last, and on the shared axis: the twin's own autoscale fires when it is
    # plotted on and would otherwise stretch x out to the largest major tick.
    # Margins so the end markers are not clipped by the spines.
    ax.set_xlim(n[0] * 0.7, n[-1] * 1.45)

    # A second legend() call replaces the first, so merge the two axes' handles
    # and draw once -- on the twin, so it sits above its lines.
    # Lower left is the one region all three series stay out of: the two error
    # curves sit at ~4e-4 (about a third of the way up the log axis) and the
    # throughput curve only climbs from there.
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6, frameon=False,
               labelspacing=0.35, handlelength=2.0, borderaxespad=0.5)

    if save:
        _save(fig, "component_far_field")
    return fig


def component_performance(save=True, show=False, protocol="matched",
                          mode="compile", prmse_ref=True):
    figs = (pair_kernel_figure(save=save, protocol=protocol, mode=mode),
            far_field_figure(save=save, prmse_ref=prmse_ref))
    if show:
        plt.show()
    return figs


if __name__ == "__main__":
    component_performance()
