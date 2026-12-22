"""Shared conventions for the NeMO figures: style, widths, colours, I/O helpers.

Formatting parameters live in nemo.mplstyle; this module holds the visual
encodings that must be identical across figures (one colour, marker and line
style per method) and a few small helpers.
"""
import csv
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
DATA = ROOT / "data"

plt.style.use(SCRIPTS / "nemo.mplstyle")
# The Computer Modern TrueType files carry odd timestamps that fontTools reports
# while embedding them; the warning is harmless.
logging.getLogger("fontTools").setLevel(logging.ERROR)

# Printed widths in inches: compact (Elsevier single column) and the full text
# width of the elsarticle 3p layout (466.25 pt), so figures are inserted unscaled.
SINGLE_COLUMN = 90 / 25.4
DOUBLE_COLUMN = 466.25 / 72

# One encoding per method, used in every figure. `marker_face` "none" marks
# open (unfilled) markers; filled markers use the line colour for their edge.
REFERENCE_COLOR = "#333333"  # published reference data (open markers)
MFS_COLOR = "#4D4D4D"        # MFS / exact reference curves, dotted
REFERENCE_LINEWIDTH = 0.75   # reference and guide curves
METHOD = {
    "nemo":        dict(color="#C1272D", marker="o", linestyle="-",  label="NeMO"),
    "nemo_cutoff": dict(color="#C1272D", marker="o", linestyle="--", label="NeMO, reduced cutoff", marker_face="none"),
    "nemo_2body":  dict(color="#B86112", marker="s", linestyle="-.", label="NeMO 2-body"),
    "nemo_3body":  dict(color="#7B3294", marker="^", linestyle="-",  label="NeMO 3-body"),
    "rpy":         dict(color="#2166AC", marker="D", linestyle="--", label="RPY"),
    "hignn":       dict(color="#1B7837", marker="v", linestyle="-",  label="HIGNN"),
    "sd":          dict(color="#8C6D1F", marker="P", linestyle="-",  label="Stokesian Dynamics"),
    "sd_nolub":    dict(color="#8C6D1F", marker="P", linestyle=":",  label="Stokesian Dynamics, no lubrication", marker_face="none"),
    "reference":   dict(color=REFERENCE_COLOR, marker="o", linestyle=":", label="Reference", marker_face="none"),
}
TABULATED_COLOR = "0.6"
SHADE_COLOR = "0.95"  # opaque light grey for shaded ranges (no transparency in EPS)

# Hardware, used only in the performance figures. H200 carries the NeMO red as
# the anchor for the NeMO results; the other GPUs are distinct in colour and in
# greyscale, and keep their own markers and line styles.
GPU = {
    "H200":            dict(color="#C1272D", marker="o", linestyle="-",  label="H200"),
    "RTX 5090":        dict(color="#333B46", marker="s", linestyle="--", label="RTX 5090"),
    "RTX 4060 Laptop": dict(color="#477A78", marker="^", linestyle="-.", label="RTX 4060 Laptop"),
}

# Ordered parameter encodings, kept separate from the categorical method colours.
RATIO = {  # size ratios 1, 2, 4, 8, light to dark
    "rpy":        ["#88A8C8", "#6593C2", "#427FBA", "#2166AC"],
    "nemo_2body": ["#D2A675", "#C88B4C", "#C17A2B", "#B86112"],
    "nemo":       ["#D08A8C", "#C86669", "#CC4F53", "#C1272D"],
}
VOLUME_FRACTION = ["#471365", "#355E8D", "#1F998A", "#408D43"]  # phi = 2.5, 5, 10, 15 %
STACK = {  # opaque runtime-share fills, bottom to top
    "far_field": "#E0E0E0",
    "self_and_two_body": "#E9C8A3",
    "many_body_corrections": "#EEC8C9",
    "neighbor_search": "#666666",
}
FAR_FIELD_COLOR = "#486E73"  # isolated far-field (treecode) component


def sequential(n, cmap="viridis", start=0.05, stop=0.78):
    """n colours from a perceptually uniform map, avoiding its lightest end."""
    return [matplotlib.colormaps[cmap](v) for v in np.linspace(start, stop, n)]


def shades(color, n, lightest=0.6):
    """n shades of one colour, from light (mixed with white) to the colour itself."""
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return [tuple(rgb + (1 - rgb) * w) for w in np.linspace(lightest, 0.0, n)]


def method_kwargs(key, markers=True, **overrides):
    """Line2D keyword arguments for a method (see METHOD)."""
    style = METHOD[key]
    kw = dict(color=style["color"], linestyle=style["linestyle"], label=style["label"])
    if markers:
        kw.update(marker=style["marker"], markeredgecolor=style["color"],
                  markerfacecolor=style.get("marker_face", style["color"]))
    kw.update(overrides)
    return kw


def read_csv(relative_path):
    """Read data/<relative_path>, skipping '#' provenance lines, as a dict of columns.

    Numeric columns are returned as float arrays, other columns as string arrays.
    """
    with open(DATA / relative_path, newline="") as f:
        rows = list(csv.reader(line for line in f if not line.startswith("#")))
    header, body = rows[0], rows[1:]
    columns = {}
    for j, name in enumerate(header):
        values = [r[j] for r in body]
        try:
            columns[name] = np.array(values, dtype=float)
        except ValueError:
            columns[name] = np.array(values)
    return columns


def select(table, **conditions):
    """Rows of a column dict for which every column equals the given value."""
    mask = np.ones(len(next(iter(table.values()))), bool)
    for name, value in conditions.items():
        mask &= table[name] == value
    return {name: column[mask] for name, column in table.items()}


def panel_label(ax, letter, x=0.03, y=0.96, descriptor=None, **kwargs):
    """'(a)'-style label in the upper-left corner, inside the axes, optionally
    followed by a short descriptor of what the panel shows, e.g. '(a) $m_t^{(2)}$'."""
    text = f"({letter})" if descriptor is None else f"({letter}) {descriptor}"
    kwargs = {"ha": "left", "va": "top", **kwargs}
    ax.text(x, y, text, transform=ax.transAxes, **kwargs)


def save(fig, name):
    """Write eps/<name>.eps and pdf/<name>.pdf next to the scripts directory."""
    for ext in ("eps", "pdf"):
        out = ROOT / ext / f"{name}.{ext}"
        out.parent.mkdir(exist_ok=True)
        fig.savefig(out)
    plt.close(fig)
    print(f"wrote eps/{name}.eps and pdf/{name}.pdf")
