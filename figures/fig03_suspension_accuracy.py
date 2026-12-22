#!/usr/bin/env python3
"""Paper Figure 3, three panels: velocity PRMSE of the assembled operators in random suspensions.

(a) equal spheres, all operators against volume fraction at N = 200;
(b) equal spheres, NeMO against N at four volume fractions;
(c) unequal spheres, the full NeMO operator (two-body + many-body cross + many-body self corrections, RPY
    beyond the cutoff) against size ratio at N = 200, one curve per volume fraction (those of (b)).
All three: one random forcing per configuration, mean +- one standard deviation over the configurations of a
cell (10 per cell; 5 at N = 1000 in (b), 9 at size ratio 6 in (c)).  In (c) every sphere's force, torque and velocity are scaled by its
radius (F = a^1/2 f, T = a^3/2 t with unit f and t; error and norm weighted by a^1/2 and a^3/2), which for
equal spheres is exactly the PRMSE of (a): the ratio-1 curve of (c) is the unequal-sphere operator on the
configurations of (a).  The other ratios: 200 spheres in a random box, minimum surface gap 0.1 of the smaller
radius, half the configurations of a cell bidisperse (two radii, 1 and the ratio) and half with radii
log-uniform between 1 and the ratio (src/poly/dataset.py --plan paper200; truth: HetMFS).

The drawing is the paper pipeline's own script with panel (c) redrawn, figures/paper_style/
fig03_suspension_accuracy.py (figstyle.py and nemo.mplstyle there are that pipeline's, unchanged).  This
script writes the three tables it reads, figures/fig03_data/suspension_accuracy/{phi,n,unequal_suspension}_prmse.csv
(the pipeline's column names; the unequal table has the mean and its +-1 std limits next to the median), then
runs it.  For the paper: its script and unequal_suspension_prmse.csv replace the pipeline's two files.

    python experiments/poly/eval_n200.py --mono-truth --data data/poly_n200_test --lam-min 1.5 \
        --pair experiments/runs_poly/nb_v2p64_s0 --diag experiments/runs_poly/diag_v2p64 --out figures/fig_unequal_n200.csv
    python figures/fig03_suspension_accuracy.py

The operator of (c): the size-aware two-body net 2b_L10_h32x2 + pair model nb_v2p64_s0 + diagonal model diag_v2p64
(experiments/runs_poly/), the many-body models trained on configurations of at most 64 spheres, as the
equal-sphere models of (a) and (b) are: every 10th (pair) / 6th (diagonal) configuration of data/multibody_v2 as
size ratio 1, data/poly_v1 + data/poly_v1_hi_train (at most 32 spheres, ratios to 8) and the 32- and 64-sphere
boxes of data/poly_v2_train (ratios 1.5-8):
    C=<cache dir>; TB=experiments/runs_poly/2b_L10_h32x2
    python experiments/poly/nbody_poly.py cache --data data/poly_v1 data/poly_v1_hi_train --two-body $TB --out $C/pair_small.npz
    python experiments/poly/nbody_poly.py cache --data --mono-v2 data/multibody_v2 --mono-stride 10 --two-body $TB --out $C/pair_mono.npz
    python experiments/poly/nbody_poly.py cache --data data/poly_v2_train --two-body $TB --out $C/pair_big.npz
    python experiments/poly/nbody_poly.py train --cache $C/pair_small.npz $C/pair_mono.npz $C/pair_big.npz --p-max 64 --name v2p64_s0
    (diag_poly.py cache / train the same way, --mono-stride 6, --name v2p64)
Without --p-max 64 the 128- and 200-sphere boxes of data/poly_v2_train are trained on too, which lowers the PRMSE
by 0.1-0.3 points at phi = 10 % and 0.6-1.2 at 20 %, at every ratio including 1.  Not the paper's: its ratio-1
point would no longer be the operator of (a).

Sources: (a), (b) data/paper_accuracy_v2.csv (benchmarks/paper_accuracy_v2.py; exp fig3 at N = 200 and exp fig4
with M_mom_gpu_v3_t32_diag); (c) figures/fig_unequal_n200.csv, operator "all".
Output: figures/fig03_suspension_accuracy.pdf.
"""
from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
STYLE = ROOT / "figures" / "paper_style"
sys.path.insert(0, str(STYLE))
import figstyle as fs  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

DATA = Path("figures/fig03_data")
OUT = Path("figures/fig03_suspension_accuracy.pdf")
OPS_A = {"rpy": "M_rpy", "nemo_2body": "M_2b_sw8_t32", "nemo_3body": "M_3b_sw8_t32",
         "nemo_cutoff6": "M_mom_v3_t32_diag_pc6", "nemo": "M_mom_v3_t32_diag"}
OP_B = "M_mom_gpu_v3_t32_diag"
RATIOS_C = (1, 1.5, 2, 3, 4, 6, 8)      # SIZE_RATIOS of the drawing script; the table keeps every ratio evaluated
PHIS_C = (2.5, 5, 10, 15)               # its PHI_VALUES, the volume fractions of (b)


def stats(g) -> pd.Series:
    m, s = g.mean(), g.std(ddof=0)
    return pd.Series({"prmse_mean_percent": m, "prmse_minus_std_percent": m - s, "prmse_plus_std_percent": m + s,
                      "prmse_median_percent": g.median(), "n_configurations": len(g)})


def write_tables(unequal_csv: Path, op_c: str) -> None:
    d = DATA / "suspension_accuracy"
    d.mkdir(parents=True, exist_ok=True)
    h = pd.read_csv("data/paper_accuracy_v2.csv")
    a = h[(h.exp == "fig3") & (h.N == 200)]
    rows = []
    for key, op in OPS_A.items():
        t = a[a.op == op].groupby("phi").rel_rmse.apply(stats).unstack().reset_index()
        t.insert(0, "operator", key)
        rows.append(t)
    t = pd.concat(rows)
    t.insert(1, "phi_percent", 100 * t.pop("phi"))
    t.to_csv(d / "phi_prmse.csv", index=False, float_format="%.6g")
    b = h[(h.exp == "fig4") & (h.op == OP_B) & (h.N <= 1000)]
    t = b.groupby(["phi", "N"]).rel_rmse.apply(stats).unstack().reset_index()
    t.insert(0, "phi_percent", 100 * t.pop("phi"))
    t.to_csv(d / "n_prmse.csv", index=False, float_format="%.6g")
    u = pd.read_csv(unequal_csv)
    u = u[u.op == op_c]
    t = u.groupby(["ratio", "phi"]).prmse.apply(stats).unstack().reset_index()
    t.insert(0, "size_ratio", t.pop("ratio"))
    t.insert(1, "phi_percent", 100 * t.pop("phi"))
    for r in RATIOS_C:
        n = t[(t.size_ratio == r) & t.phi_percent.isin(PHIS_C)]
        if len(n) < len(PHIS_C):                  # the drawing script draws the ratios the table has
            print(f"size ratio {r:g}: {len(n)} of {len(PHIS_C)} volume fractions in {unequal_csv}, NOT DRAWN")
            t = t[t.size_ratio != r]
            continue
        print(f"size ratio {r:g}: {int(n.n_configurations.min())}-{int(n.n_configurations.max())} configurations per cell, "
              "PRMSE " + " ".join(f"{v:.2f}" for v in n.prmse_mean_percent) + " % at phi = " + " ".join(f"{v:g}" for v in PHIS_C) + " %")
    with open(d / "unequal_suspension_prmse.csv", "w") as fh:
        fh.write(f"# NeMO for unequal spheres, N = 200: operator '{op_c}' of {unequal_csv} (experiments/poly/eval_n200.py)\n"
                 "# PRMSE in percent, every sphere's force, torque and velocity scaled by its radius; mean, mean -+ one\n"
                 "# standard deviation and median over the configurations of a (size ratio, volume fraction) cell\n")
        t.to_csv(fh, index=False, float_format="%.6g")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unequal-csv", type=Path, default=Path("figures/fig_unequal_n200.csv"))
    ap.add_argument("--op", default="all", help="operator of panel (c): all, pair, 2b or rpy")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    write_tables(args.unequal_csv, args.op)

    def save(fig, name):                 # the pipeline writes eps/ and pdf/ next to its scripts; here one PDF
        fig.savefig(args.out)
        plt.close(fig)

    fs.DATA, fs.save = ROOT / DATA, save
    runpy.run_path(str(STYLE / "fig03_suspension_accuracy.py"), run_name="__main__")
    print(f"wrote {args.out} and the tables under {DATA}/suspension_accuracy/")


if __name__ == "__main__":
    main()
