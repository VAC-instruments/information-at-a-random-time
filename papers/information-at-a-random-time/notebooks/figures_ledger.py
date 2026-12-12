# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # The ledger figures
#
# This notebook draws three figures of the paper. The first, `figures/instance_ledger.pdf`,
# shows the ledger of five enumerated times; the other two show the same ledger for a
# betting protocol and for the argmax time. It is a **replay**: every value every figure
# draws is read from the stored runs in `../results/`, and nothing here re-enumerates an
# instance, re-solves a program or re-runs an experiment.
#
# | Output | Content |
# |---|---|
# | `figures/instance_ledger.pdf` | the ledger and the distance of the five random times of the three-step instance |
# | `figures/reporting_rules.pdf` | the ledger, the distance and the reported wealth of the five reporting rules of the horizon-8 betting protocol |
# | `figures/argmax_horizon_scaling.pdf` | the ledger terms and the distance of the argmax time against the horizon |
#
# Each of the first two figures stacks the three ledger terms to the mutual information, in
# the order the anticipation debt, the post-time revision and the clock alignment, and marks
# the anticipation distance with a pentagon. The debt and the alignment are available when
# the time arrives; the revision arrives after.
# In the stored runs every probability is exact rational arithmetic up to the final
# logarithm; each distance is the value of a convex program over pseudo-stopping
# recouplings, recorded to solver precision. A distance recorded a hair below zero by the
# solver is clipped to zero where it is drawn.
#
# It needs only `numpy` and `matplotlib`, runs on a CPU in seconds, and touches no network.

# %%
from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figure_style as ps  # the shared visual system: type sizes, mathtext, halo, print-size checks
import figure_common as fc  # the names of the instance's five times, shared with the animations

try:  # the folder root, one level above this notebook
    ROOT = Path(__file__).parents[1]
except NameError:  # a notebook kernel defines no __file__; its working directory is notebooks/
    ROOT = Path.cwd().parent

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
logging.getLogger("fontTools").setLevel(logging.ERROR)  # embedding a font logs a line otherwise

# The shared visual system (`figure_style`): the ledger terms are one brown in a lightness
# series with the revision hatched, and the distance is yellow with a black edge and a pentagon
# marker. No family colour appears here, so no colour has two meanings across the figures.
COLORS = {**ps.LEDGER_COLOR, "D": ps.DISTANCE_COLOR}
HATCH = ps.LEDGER_HATCH
D_MARKER = ps.DISTANCE_MARKER
MI_COLOR = "#000000"

# PDFs are written without a creation timestamp so a rerun writes the same bytes.
SAVE = {"metadata": {"CreationDate": None}}
# Every canvas is authored at its width on the page, so the placement scale is 1.000 and a size
# set here is the size printed (`figure_style`): two at the text width, two at 0.72 of it.
FULL_IN, NARROW_IN = ps.TEXT_WIDTH_IN, 0.72 * ps.TEXT_WIDTH_IN


def finish(fig, out, include_width_in):
    """Halo every text mark, run the shared print-size checks, and save the PDF at its include width."""
    w, _ = fig.get_size_inches()
    assert abs(w - include_width_in) < 1e-9, (w, include_width_in)
    ps.halo_everything(fig)
    problems = ps.check_figure(fig)
    assert not problems, "print-size check failed:\n  " + "\n  ".join(problems)
    fig.savefig(out, **SAVE)
    plt.close(fig)


def read(name):
    return json.loads((RESULTS / name).read_text())


def said(path):
    """Report an output by its path inside the folder."""
    print("wrote", path.relative_to(ROOT).as_posix())


# %% [markdown]
# ## The stacked-bar panel shared by the first two figures
#
# One horizontal bar per random time, the three ledger terms stacked left to right (debt,
# revision, alignment), the distance a pentagon above the bar, and the printed value column
# to the right of the axis. The type, the halo and the print-size checks are those of every
# other figure (`figure_style`); each canvas is authored at its include width.

# %%
def bars(ax, labels, rows, annotate, text_x):
    y = np.arange(len(rows))[::-1]
    for yi, row in zip(y, rows):
        left = 0.0
        for key in ("debt", "revision", "alignment"):
            ax.barh(yi, row[key], left=left, height=0.56, color=COLORS[key], edgecolor=ps.CANVAS, linewidth=0.6,
                    hatch=HATCH[key] or None)
            left += row[key]
        ax.plot([row["D"]], [yi + 0.40], marker=D_MARKER, ms=6.0, color=COLORS["D"], markeredgecolor=ps.INK,
                markeredgewidth=0.5, zorder=5, clip_on=False, label="_D")
        ps.text(ax, text_x, yi, annotate(row), va="center", ha="left")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.55, len(rows) - 0.35)
    ax.set_xlabel("nats")


def legend(fig):
    handles = [Patch(facecolor=COLORS[key], edgecolor=ps.CANVAS, hatch=HATCH[key] or None, label=name)
               for key, name in (("debt", "anticipation debt"), ("revision", "post-time revision"),
                                 ("alignment", "clock alignment"))]
    handles.append(Line2D([], [], marker=D_MARKER, ms=6.0, ls="", color=COLORS["D"], markeredgecolor=ps.INK,
                          markeredgewidth=0.5, label=r"anticipation distance $\mathcal{D}(\tau)$"))
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.02),
               columnspacing=1.6, borderaxespad=0.0)


# %% [markdown]
# ## The five random times of the three-step instance
#
# Three fair signs generate the filtration and an independent uniform supplies outside
# randomness, for 32 atoms in all. The five times are read from the stored run. The inset
# magnifies the positive-field time, whose whole ledger is 0.042 nats, 6 to 24 times smaller than
# the others.

# %%
INSTANCE_TIMES = fc.INSTANCE_TIMES  # the labels and keys, shared with the animations


def instance_figure():
    stored = read("worked_instance_ledger.json")["times"]
    rows = []
    for _, key in INSTANCE_TIMES:
        row = {k: stored[key][k] for k in ("debt", "revision", "alignment", "mi")}
        row["D"] = max(stored[key]["D"], 0.0)
        rows.append(row)
    ps.use_style()
    W, H = FULL_IN, 3.40
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([1.20 / W, 0.98 / H, 5.25 / W, 2.30 / H])
    bars(ax, [name for name, _ in INSTANCE_TIMES], rows,
         lambda r: (f"{r['debt']:.3f} + {r['revision']:.3f} + {r['alignment']:.3f} = {r['mi']:.3f},  "
                    rf"$\mathcal{{D}}$ = {r['D']:.3f}"), text_x=1.12)
    ax.set_xlim(0, 2.19)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.spines["bottom"].set_bounds(0, 1.05)
    ax.xaxis.set_label_coords(1.05 / 2.19 / 2, -0.12)
    # The positive-field time magnified beside its own row: the inset spans that row's band, in the
    # free block right of the short bars, and the frame on the row's bar and its two connectors lead to it.
    k_pf = [key for _, key in INSTANCE_TIMES].index("positive-field")
    pf, y_pf = rows[k_pf], len(rows) - 1 - k_pf
    inset = ax.inset_axes([0.45, y_pf - 0.28, 0.47, 0.56], transform=ax.transData)
    left = 0.0
    for key in ("debt", "revision", "alignment"):
        inset.barh(y_pf, pf[key], left=left, height=0.5, color=COLORS[key], edgecolor=ps.CANVAS, linewidth=0.6,
                   hatch=HATCH[key] or None)
        left += pf[key]
    inset.plot([pf["D"]], [y_pf + 0.36], marker=D_MARKER, ms=5.4, color=COLORS["D"], markeredgecolor=ps.INK,
               markeredgewidth=0.5, label="_D")
    inset.set_xlim(0, 0.05)
    inset.set_ylim(y_pf - 0.42, y_pf + 0.58)
    inset.set_yticks([])
    inset.set_xticks([0.0, 0.025, 0.05])
    inset.set_xticklabels(["0", "0.025", "0.05"])
    inset.tick_params(axis="x", length=2.0, pad=1.5)
    for sp in inset.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
    ax.indicate_inset_zoom(inset, edgecolor=ps.GREY, linewidth=0.6, alpha=1.0)
    legend(fig)
    out = FIGURES / "instance_ledger.pdf"
    finish(fig, out, FULL_IN)
    return rows, out


instance_rows, instance_out = instance_figure()
for (name, _), row in zip(INSTANCE_TIMES, instance_rows):
    print(name.replace("\n", " "), {k: round(v, 6) for k, v in row.items()})
said(instance_out)

# %% [markdown]
# ## The five reporting rules of the betting protocol
#
# Eight rounds of fair signs with the wealth e-process, read from the stored run. The
# printed column gives the reported-wealth mean as well as the ledger and the distance:
# only the argmax rules inflate it.

# %%
RULE_ORDER = [("fixed-time", "fixed"),
              ("threshold\n(stopping)", "threshold"),
              ("oblivious", "oblivious"),
              ("full argmax", "argmax"),
              ("windowed\nargmax", "half-argmax")]


def rules_figure():
    data = read("reporting_rule_ledger.json")["rules"]
    rows = []
    for _, key in RULE_ORDER:
        r = data[key]
        rows.append({"debt": r["debt"], "alignment": r["alignment"], "revision": r["revision"],
                     "mi": r["mi"], "D": max(r["D"], 0.0), "wealth": r["wealth"]})
    ps.use_style()
    W, H = FULL_IN, 3.40
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.95 / W, 0.98 / H, 5.50 / W, 2.30 / H])
    bars(ax, [name for name, _ in RULE_ORDER], rows,
         lambda r: (f"{r['debt']:.3f} + {r['revision']:.3f} + {r['alignment']:.3f} = {r['mi']:.3f},  "
                    rf"$\mathcal{{D}}$ = {r['D']:.3f},  $\mathbb{{E}}[E_\tau]$ = {r['wealth']:.3f}"),
         text_x=2.0)
    ax.set_xlim(0, 5.24)
    ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.set_xticklabels(["0", "0.5", "1", "1.5"])
    ax.spines["bottom"].set_bounds(0, 1.9)
    ax.xaxis.set_label_coords(1.9 / 5.24 / 2, -0.12)
    legend(fig)
    out = FIGURES / "reporting_rules.pdf"
    finish(fig, out, FULL_IN)
    return rows, out


rule_rows, rules_out = rules_figure()
for row in rule_rows:
    print({k: round(v, 6) for k, v in row.items()})
said(rules_out)

# %% [markdown]
# ## The ledger of the argmax time against the horizon
#
# The stored sweep runs horizons 2 through 12, and solves the distance through horizon
# 9, so the distance's curve is the shorter one. The grey dotted curve is the lower bound on
# the debt.

# %%
def horizon_scaling_figure():
    rows = read("horizon_scaling.json")
    ps.use_style()
    W, H = NARROW_IN, 3.70
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.42 / W, 1.12 / H, 4.16 / W, 2.30 / H])
    Ts = [r["T"] for r in rows]
    for key, color, label in [
        ("mi", MI_COLOR, "mutual information $I(\\tau;\\mathcal{F}_T)$"),
        ("revision", COLORS["revision"], "post-time revision"),
        ("debt", COLORS["debt"], "anticipation debt $\\mathrm{\\mathbb{E}}[\\log M_\\tau]$"),
        ("alignment", COLORS["alignment"], "clock alignment"),
    ]:
        ax.plot(Ts, [r[key] for r in rows], "-", marker="o", ms=3.5, lw=1.4, color=color, mec=ps.INK, mew=0.4,
                label=label)
    # A bound on the debt is a reference line: grey and dotted, as in every other figure.
    ax.plot(Ts, [r["floor"] for r in rows], ls=ps.LS_REFERENCE, marker="o", ms=3.5, lw=1.4, color=ps.GREY,
            label="lower bound $-\\log \\mathrm{\\mathbb{E}}[F_T]$ on the debt")
    Td = [r["T"] for r in rows if "D" in r]
    Dv = [r["D"] for r in rows if "D" in r]
    # Yellow alone is too light to read on white, so a black casing runs under the curve.
    casing = ax.plot(Td, Dv, "-", lw=2.6, color=ps.INK, solid_capstyle="round", label="_D_casing")[0]
    ax.plot(Td, Dv, "-", marker=D_MARKER, ms=4.8, lw=1.4, color=COLORS["D"], mec=ps.INK, mew=0.5,
            label="anticipation distance $\\mathcal{D}(\\tau)$")
    ax.set_xlabel("horizon $T$")
    ax.set_xticks([2, 4, 6, 8, 10, 12])
    ps.heading(ax, "", "", "nats")   # the axis quantity set horizontally above the axis
    handles, labels = ax.get_legend_handles_labels()
    k = labels.index("anticipation distance $\\mathcal{D}(\\tau)$")
    handles[k] = (casing, handles[k])  # the legend draws the casing under the yellow line
    fig.legend(handles, labels, frameon=False, ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, 0.03), handlelength=1.6, handletextpad=0.4, columnspacing=0.9,
               borderaxespad=0.0, labelspacing=0.3)
    out = FIGURES / "argmax_horizon_scaling.pdf"
    finish(fig, out, NARROW_IN)
    return rows, out


scaling_rows, scaling_out = horizon_scaling_figure()
for r in scaling_rows:
    line = (f"T={r['T']:2d} debt={r['debt']:.6f} rev={r['revision']:.6f} "
            f"align={r['alignment']:.6f} MI={r['mi']:.6f} floor={r['floor']:.6f}")
    if "D" in r:
        line += f" D={r['D']:.6f}"
    print(line)
said(scaling_out)

# %% [markdown]
# ## The written files

# %%
for out in (instance_out, rules_out, scaling_out):
    print(f"{out.relative_to(ROOT).as_posix()}  {out.stat().st_size} bytes")
