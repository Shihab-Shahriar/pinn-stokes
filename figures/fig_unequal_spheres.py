#!/usr/bin/env python3
"""Paper figure, unequal spheres: (a) the size-aware two-body net against the exact two-sphere mobility
(figures/fig_unequal_two_body.py), (b) NeMO on held-out configurations of unequal spheres, against the volume
fraction, one curve per size ratio (the ratios of panel (a)).

Panel (b).  Operators, as dense matrices (src/poly/nbody.py): RPY for every pair; "NeMO" = the two-body net
inside a centre distance of 8 mean radii, RPY beyond, plus the moments pair (cross) correction.  There is no
per-particle (diagonal) many-body correction for unequal spheres, so this is the paper's NeMO without that
term.  Only NeMO is drawn; RPY and the two-body-only operator are evaluated too (csv, printed table).
Reference: the stored MFS grand mobility matrix of each configuration (src/poly/dataset.py), symmetrised.
Metric: PRMSE for randomly oriented unit forces and torques on every sphere, each sphere's quantities
non-dimensionalised by its own radius, || S (M_op - M) S ||_F / || S M S ||_F with
S_i = diag(a_i^1/2 I, a_i^3/2 I) -- the metric of panel (a) for N spheres; all six velocity components
(translational and rotational rows separately in the csv).  A point is the median over the configurations of a
(size ratio, volume fraction) cell, bidisperse and continuous radius distributions together.  NeMO curves of
ratios above those of the many-body training data (--train-max) are dashed.

    python figures/fig_unequal_spheres.py           # 2b_L10_h32x2 + nb_sat13_L10h32x2_r8 on data/poly_paper_test
                                                    # (the paper's set: python src/poly/dataset.py --plan paper)

The many-body model must have been trained on the residual of the same two-body net (nbody_poly.py cache/train).
The paper's, with ratios up to 8 in training (data/poly_v1: ratios 1-4; data/poly_v1_hi_train: 4, 6, 8):
    python experiments/poly/nbody_poly.py cache --data data/poly_v1 data/poly_v1_hi_train \
        --two-body experiments/runs_poly/2b_L10_h32x2 --out data/poly_v1_cache_L10h32x2_r8.npz
    python experiments/poly/nbody_poly.py train --cache data/poly_v1_cache_L10h32x2_r8.npz --name sat13_L10h32x2_r8
Outputs: figures/fig_unequal_spheres.{pdf,png}, figures/fig_unequal_spheres_nbody.csv (one row per configuration
and operator).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path = [p for p in sys.path if p != str(ROOT)]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

OUT = Path("figures/fig_unequal_spheres")
# one hue, light -> dark with the size ratio, as in panel (a) (RPY blue, NeMO 2-body orange there); NeMO is the
# red of fig3_phi_acc.py
C_NEMO = ("#E8A3A5", "#D46A6E", "#B33C41", "#7A2226")
DASH = (0, (4, 2))


def prmse(Mop, M, a) -> dict:
    import torch
    S = torch.cat([a.sqrt()[:, None].expand(-1, 3), (a**1.5)[:, None].expand(-1, 3)], 1).reshape(-1)
    E = S[:, None] * (Mop - M) * S[None, :]
    T = S[:, None] * M * S[None, :]
    tr = (torch.arange(len(S), device=S.device) % 6) < 3
    r = lambda x, y: 100 * float(x.norm() / y.norm())  # noqa: E731
    return {"all": r(E, T), "trans": r(E[tr], T[tr]), "rot": r(E[~tr], T[~tr])}


def evaluate(data: Path, two_body: Path, nbody: str):
    """One row per configuration and operator."""
    import pandas as pd
    import torch
    from experiments.poly.nbody_poly import iter_configs, load_nbody, load_two_body
    from src.poly import nbody as nb
    dev = "cuda"
    tb, model = load_two_body(two_body), load_nbody(nbody)
    rows = []
    for c, (meta, pos, a, M) in enumerate(iter_configs(data)):
        pos = torch.as_tensor(pos, dtype=torch.float64, device=dev)
        a = torch.as_tensor(a, dtype=torch.float64, device=dev)
        Mt = torch.as_tensor(M, dtype=torch.float64, device=dev)
        Mt = 0.5 * (Mt + Mt.T)
        P = len(a)
        with torch.no_grad():
            ops = {"rpy": nb.two_body_matrix(pos, a, None)[0]}
            M2, ni, nj, _ = nb.two_body_matrix(pos, a, tb)
            ops["2b"] = M2
            X = nb.pair_rows(pos, a, ni, nj)
            D = model(X) * nb.block_scale(X[:, 5])
            Mn = M2.reshape(P, 6, P, 6).clone()
            Mn[ni, :, nj, :] += D
            Mn[nj, :, ni, :] += D.transpose(1, 2)
            ops["nb"] = Mn.reshape(6 * P, 6 * P)
        for op, Mop in ops.items():
            rows.append(dict(config=c, ratio=meta["lam"], dist=meta["dist"], phi=meta["param"], P=meta["P"],
                             n0=meta.get("n0"), gap=meta.get("gap"), op=op, **prmse(Mop, Mt, a)))
    return pd.DataFrame(rows)


def draw_many_body(ax, df, ratios, train_max: float, tag: str = "(b)") -> None:
    from matplotlib.lines import Line2D
    assert len(ratios) <= len(C_NEMO)
    df = df[df["ratio"].isin(ratios)]
    med = df.groupby(["op", "ratio", "phi"])["all"].median()
    phis = sorted(df["phi"].unique())
    for k, lam in enumerate(ratios):
        y = med["nb", lam]
        ax.plot(100 * y.index, y.values, color=C_NEMO[k], lw=1.7, ls=DASH if lam > train_max else "-", marker="o",
                ms=4.5, mec="white", mew=0.8, zorder=3)
    ax.set_xlim(0.0, 100 * phis[-1] + 1.0)             # from zero: the corner above the curves holds the legends
    ax.set_xticks([100 * p for p in phis])
    ax.set_xticklabels([f"{100 * p:g}" for p in phis])
    ax.set_ylim(0, 1.12 * float(med["nb"].max()))
    ax.set_xlabel(r"Volume fraction $\phi$ (%)", fontsize=12)
    ax.set_ylabel("PRMSE (%)", fontsize=12)
    ax.tick_params(labelsize=10)
    ax.grid(True, color="#e3e3e3", lw=0.8, which="major")
    ax.set_axisbelow(True)
    ax.text(0.0, 1.02, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=11, fontweight="bold")
    ax.annotate("Held-out suspensions", (0.0, 1.02), xycoords="axes fraction", xytext=(24, 0),
                textcoords="offset points", ha="left", va="bottom", fontsize=11)
    ink = "#444444"
    lab = [f"{lam:g}" for lam in ratios]
    kw = dict(fontsize=9, title_fontsize=9, ncol=len(ratios), frameon=False, handlelength=1.6, columnspacing=0.9,
              handletextpad=0.4, labelcolor=ink, alignment="left")
    hn = [Line2D([], [], color=C_NEMO[k], lw=2.2, ls=DASH if lam > train_max else "-") for k, lam in enumerate(ratios)]
    ax.legend(hn, lab, title="NeMO, size ratio", loc="upper left", **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--two-body", type=Path, default=Path("experiments/runs_poly/2b_L10_h32x2"))
    ap.add_argument("--nbody", default="sat13_L10h32x2_r8", help="run name under experiments/runs_poly/nb_<name>")
    ap.add_argument("--data", type=Path, default=Path("data/poly_paper_test"))
    ap.add_argument("--ratios", type=float, nargs="+", default=[1.0, 2.0, 4.0, 8.0], help="size ratios of both panels")
    ap.add_argument("--train-max", type=float, default=8.0, help="largest ratio in the many-body training data")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    import torch
    from figures.fig_unequal_two_body import compute, draw, load_model

    net, meta = load_model(args.two_body)
    ratios = list(args.ratios)                            # panel (a) dashes the ratios beyond the two-body training range
    res = compute(net, ratios, torch.float32)
    df = evaluate(args.data, args.two_body, args.nbody)
    csv = args.out.with_name(args.out.name + "_nbody.csv")
    df.to_csv(csv, index=False, float_format="%.6g")
    print(f"-> {csv}")
    cells = df[df.op == "rpy"].groupby(["ratio", "phi"])
    print("configurations per (ratio, phi):", dict(cells.size()))
    for col in ("gap", "n0", "P"):
        print(f"  {col} per ratio:", {r: sorted(g[col].dropna().unique().tolist()) for r, g in df.groupby("ratio")})
    print("median PRMSE (%), all components:")
    print(df.pivot_table(index=["phi", "ratio"], columns="op", values="all", aggfunc="median")[["rpy", "2b", "nb"]]
          .round(2).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.5))    # the size of fig1_two_body_exact.py: same type size in print
    draw(axs[0], res, meta["gap_min"], tag="(a)", train_max=meta["lam_max"])
    draw_many_body(axs[1], df, ratios, args.train_max)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(args.out.with_suffix(".pdf"))
    fig.savefig(args.out.with_suffix(".png"), dpi=150)
    print(f"-> {args.out}.pdf (+ .png preview)")


if __name__ == "__main__":
    main()
