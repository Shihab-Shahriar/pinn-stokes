"""Figure 3: PRMSE of the assembled mobility operators in uniform random suspensions.

(a) versus volume fraction, all operators (N = 200, mean +/- one standard deviation);
(b) NeMO versus particle number at four volume fractions (mean +/- one standard deviation);
(c) NeMO for unequal spheres versus size ratio at the volume fractions of (b) (N = 200, mean +/- one standard
    deviation); the forces, torques and velocities of each sphere are scaled by its radius, which at size
    ratio 1 is the PRMSE of (a).
(b) and (c) share the volume-fraction encoding and the PRMSE axis.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter

import figstyle as fs

# ----------------------------------------------------------------------------- data
by_phi = fs.read_csv("suspension_accuracy/phi_prmse.csv")
by_n = fs.read_csv("suspension_accuracy/n_prmse.csv")
unequal = fs.read_csv("suspension_accuracy/unequal_suspension_prmse.csv")

OPERATORS = ["rpy", "nemo_2body", "nemo_3body", "nemo_cutoff6", "nemo"]
PHI_VALUES = [2.5, 5, 10, 15]
SIZE_RATIOS = [1, 1.5, 2, 3, 4, 6, 8]
SERIES_MARKERS = ["o", "s", "^", "D"]  # marker per volume fraction / size ratio


def mean_and_errors(rows, mean="prmse_mean_percent"):
    """Mean and asymmetric error-bar lengths (to the -/+ one-standard-deviation limits)."""
    centre = rows[mean]
    return centre, np.vstack([centre - rows["prmse_minus_std_percent"], rows["prmse_plus_std_percent"] - centre])


# ----------------------------------------------------------------------------- figure
fig, (ax_phi, ax_n, ax_ratio) = plt.subplots(1, 3, figsize=(fs.DOUBLE_COLUMN, 2.1))
errorbar_style = dict(elinewidth=0.5, capthick=0.5)

# (a) All operators versus volume fraction.
for key in OPERATORS:
    rows = fs.select(by_phi, operator=key)
    centre, errors = mean_and_errors(rows)
    style = fs.method_kwargs("nemo_cutoff" if key == "nemo_cutoff6" else key)
    if key == "nemo_cutoff6":
        style["label"] = r"NeMO, cutoff $6a$"
    style["linestyle"] = "--" if key == "nemo_cutoff6" else "-"  # solid lines with markers
    ax_phi.errorbar(rows["phi_percent"], centre, yerr=errors, **style, **errorbar_style)
ax_phi.set_ylim(0, 32)
ax_phi.set_ylabel("PRMSE [%]")
handles, labels = ax_phi.get_legend_handles_labels()
handles = [h[0] for h in handles]  # data line only, without the error-bar artists
order = [4, 3, 2, 1, 0]  # legend from the most to the least accurate operator
ax_phi.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left",
              bbox_to_anchor=(0.0, 0.9))

# (b) NeMO versus particle number, one series per volume fraction.
for phi, color, marker in zip(PHI_VALUES, fs.VOLUME_FRACTION, SERIES_MARKERS):
    rows = fs.select(by_n, phi_percent=phi)
    centre, errors = mean_and_errors(rows)
    ax_n.errorbar(rows["N"], centre, yerr=errors, color=color, marker=marker,
                  label=f"{phi:g}", **errorbar_style)
ax_n.set_xscale("log")
ax_n.set_xlim(15, 1300)
ax_n.xaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500, 1000]))
ax_n.xaxis.set_major_formatter(lambda value, _: f"{value:g}")
ax_n.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
ax_n.xaxis.set_minor_formatter(NullFormatter())
ax_n.set_ylim(0, 14)
ax_n.set_xlabel(r"$N$")
handles, labels = ax_n.get_legend_handles_labels()
ax_n.legend([h[0] for h in handles], labels, title=r"$\phi$ [%]", alignment="left", loc="upper left", bbox_to_anchor=(0.02, 0.9))

# (c) NeMO for unequal spheres versus size ratio, one series per volume fraction (the encoding of (b)).
for phi, color, marker in zip(PHI_VALUES, fs.VOLUME_FRACTION, SERIES_MARKERS):
    rows = fs.select(unequal, phi_percent=phi)
    rows = {name: column[np.isin(rows["size_ratio"], SIZE_RATIOS)] for name, column in rows.items()}
    centre, errors = mean_and_errors(rows)
    ax_ratio.errorbar(rows["size_ratio"], centre, yerr=errors, color=color, marker=marker,
                      label=f"{phi:g}", **errorbar_style)
ax_ratio.set_xscale("log")
ax_ratio.set_xlim(0.85, 9.4)
ax_ratio.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8]))
ax_ratio.xaxis.set_major_formatter(lambda value, _: f"{value:g}")
ax_ratio.xaxis.set_minor_locator(FixedLocator([1.5, 3, 6]))
ax_ratio.xaxis.set_minor_formatter(NullFormatter())
ax_ratio.set_ylim(0, 14)
ax_ratio.set_xlabel("Size ratio")
handles, labels = ax_ratio.get_legend_handles_labels()
ax_ratio.legend([h[0] for h in handles], labels, title=r"$\phi$ [%]", alignment="left", loc="upper left",
                bbox_to_anchor=(0.02, 0.9))

# Volume-fraction axis of (a).
ax_phi.set_xlim(0, 22)
ax_phi.set_xticks([0, 5, 10, 15, 20])
ax_phi.set_xticks(np.arange(0, 22.5, 2.5), minor=True)
ax_phi.set_xlabel(r"$\phi$ [%]")
for ax, letter in zip((ax_phi, ax_n, ax_ratio), "abc"):
    fs.panel_label(ax, letter)

fs.save(fig, "fig03_suspension_accuracy")
