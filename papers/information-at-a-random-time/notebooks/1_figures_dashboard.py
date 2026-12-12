# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Four figures of the paper: the peeking dichotomy, the best-arm budget, the search debt on two corpora, and a declared tree
#
# This notebook draws four figures of the paper: `peeking-dichotomy.pdf`,
# `best-arm-budget.pdf`, `structured-search-debt.pdf` and `real-corpus-deployment.pdf`.
# It reads only the stored run summaries under `../results/` and writes only into
# `../figures/` and `../results/`. It runs no experiment.
#
# | figure | what it shows | stored input |
# |---|---|---|
# | `peeking-dichotomy.pdf` | realized type-I error against the Ville bound | `peeking_dichotomy_type_i` |
# | `best-arm-budget.pdf` | a predicted sample size against the measured median | `best_arm_budget` |
# | `structured-search-debt.pdf` | the debt a declared hypothesis tree assigns, path by path | `structured_search_debt_tree` |
# | `real-corpus-deployment.pdf` | the search debt on a trial registry and on leaderboards | two corpus summaries and the per-board slopes |
#
# Every panel plots values read verbatim from a stored summary, with one exception. The
# structured-search-debt histogram needs the debt of each of the 2448 paths, and the
# stored summary stores the span and the two walk means but not the whole array. The
# tree is a deterministic enumeration at a recorded seed, so the notebook re-enumerates
# it and asserts that it reproduces the summary's leaf count, depth, flat debt, span and
# two walk means before drawing.
#
# Every confidence interval drawn is a 95 percent interval. The best-arm figure draws the
# order-statistic intervals of its medians, and of their ratios to the sizing, as recorded
# in the sizing summary. Panel (a) of the real-corpus figure prints a percentile-bootstrap
# interval, as recorded in the registry summary. The notebook forms one kind of interval
# itself, the Wilson score interval of a type-I rate (`wilson_interval` below says why
# Wilson). Panel (b) of the real-corpus figure draws its two leaderboard summaries as
# lines, with no interval.
#
# Each figure is drawn inside its own `rc_context`, so the styling one figure sets never
# reaches the next, and PDFs are saved with no creation date, so a rerun writes the same
# bytes.

# %%
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# Okabe-Ito, the categorical palette of this folder's figures.
OI_BLUE = "#0072B2"
OI_VERM = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_GREY = "#666666"
OI_LGREY = "#BBBBBB"
GREY = "#4D4D4D"
LGREY = "#8C8C8C"
FAINT = "#E4E4E4"
REF = "#555555"

PDF_NO_DATE = {"CreationDate": None}

# The width, in inches, at which each figure goes on the page. The text block of the paper
# is 469.755 TeX pt = 6.5 in wide, and it includes real-corpus-deployment at that width.
TEXTWIDTH_IN = 6.5
SHIP_IN = {
    "peeking-dichotomy": 1.00 * TEXTWIDTH_IN,       # width=\textwidth
    "real-corpus-deployment": 1.00 * TEXTWIDTH_IN,  # width=\textwidth
    "best-arm-budget": 0.98 * TEXTWIDTH_IN,         # width=0.98\linewidth
    "structured-search-debt": 0.78 * TEXTWIDTH_IN,  # width=0.78\linewidth
}

# Readability floors, in points on the printed page. Each figure is drawn at the width
# it ships at, so it is placed at scale 1 and a size written below is the size the
# reader sees: no conversion stands between the two.
PT_FLOOR = 8.0   # tick labels, axis titles, legend entries, annotations, value labels
PT_PANEL = 9.0   # panel labels
LW_TREND = 2.0   # a curve that shows a trend, at the 0.7 mm floor (0.7/25.4*72 = 1.98 pt)

_MEDIABOX = re.compile(rb"/MediaBox\s*\[([^\]]*)\]")


def load(stem: str) -> dict:
    """Read one stored run summary."""
    return json.loads((RESULTS / f"{stem}.json").read_text())


def save(fig, name: str, **kw) -> None:
    """Write a figure as a PDF at the width it takes on the page.

    Three invariants are asserted rather than assumed, because each one fails silently.

    The canvas has the width of the figure on the page, so the figure is placed at scale 1.
    ``bbox_inches="tight"`` breaks that: it saves the bounding box of the drawn content,
    which is wider than the figure whenever a title or a tick label overhangs the axes,
    and the PDF is then shrunk by an unintended factor that no size written here knows
    about. So it is refused, and the width of the written file is read back.

    The layout is checked too: a figure whose content does not fit its canvas fails here
    instead of losing a label on the page.
    """
    assert "bbox_inches" not in kw, (
        f"{name}: bbox_inches saves the content's bounding box, not the canvas, "
        "so the figure would be placed at an unintended scale"
    )
    want = SHIP_IN[name]
    w_in, h_in = fig.get_size_inches()
    assert abs(w_in - want) < 1e-9, f"{name}: drawn {w_in:.4f} in, ships at {want:.4f} in"

    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    over = (max(0.0, -bb.x0), max(0.0, -bb.y0),
            max(0.0, bb.x1 - w_in), max(0.0, bb.y1 - h_in))
    assert max(over) < 0.01, (
        f"{name}: content overhangs the canvas by (left {over[0]:.3f}, bottom "
        f"{over[1]:.3f}, right {over[2]:.3f}, top {over[3]:.3f}) in and would be clipped"
    )

    path = FIGURES / f"{name}.pdf"
    fig.savefig(path, metadata=PDF_NO_DATE, **kw)
    plt.close(fig)

    box = _MEDIABOX.search(path.read_bytes())
    x0, _, x1, _ = (float(v) for v in box.group(1).split())
    saved_in = (x1 - x0) / 72.0
    assert abs(saved_in - want) < 0.01, (
        f"{name}: saved {saved_in:.4f} in but ships at {want:.4f} in, so every size "
        f"in it prints at {want / saved_in:.3f} of its stated value"
    )
    print(f"wrote figures/{name}.pdf  ({saved_in:.3f} in wide, placed at scale "
          f"{want / saved_in:.3f}, margin to the canvas {0.01 - max(over):.3f} in)")


Z95 = 1.96  # the normal quantile of the Wilson intervals below


def wilson_interval(p: float, n: int, z: float = Z95) -> tuple[float, float]:
    """The Wilson score interval for a binomial rate p observed over n trials.

    Chosen over the normal-approximation interval because the certified rates sit near
    zero (one rejection in 20,000 trials at the smallest), where that interval runs
    below zero and its stated coverage fails.
    """
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z / denom * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return centre - half, centre + half


print(f"matplotlib {matplotlib.__version__}, numpy {np.__version__}")

# %% [markdown]
# ## The stored inputs
#
# Each file is a run summary: the type-I curves across look budgets, the best-arm
# sizing cells with their null control, the two corpus deployments, and the per-board
# slopes behind the leaderboard deployment's summaries.

# %%
peek = load("peeking_dichotomy_type_i")
budget = load("best_arm_budget")
registry = load("full_scale_search_debt_ledger")
boards = load("leaderboard_depth_debt_inflation")
board_rows = load("leaderboard_per_benchmark_slopes")

for label, obj in [
    ("type-I curves", peek["by_alpha"]["0.05"]["look_budgets"]),
    ("sizing cells", len(budget["cells"])),
    ("registry trials", registry["provenance"]["n_usable_orig_and_posted"]),
    ("leaderboards", boards["H4_pooled_random_effects_dersimonian_laird"]["k_benchmarks"]),
    ("per-board slope rows", board_rows["n_leaderboards"]),
]:
    print(f"{label}: {obj}")

# %% [markdown]
# ## Figure: the peeking dichotomy in realized type-I error
#
# Under the null, the realized type-I error of the naive any-look test climbs
# monotonically with the number of looks, while the mixture e-process stays at or below
# the nominal level uniformly in the look budget. Two panels for the two nominal levels.
# The curves are read verbatim from the stored type-I summary; the shaded bands are
# 95 percent Wilson score intervals over the null trials, formed from the stored
# rates and the stored trial count (`wilson_interval` above says why Wilson).

# %%
with plt.rc_context({"font.size": PT_PANEL, "axes.linewidth": 0.8,
                     "xtick.labelsize": PT_FLOOR + 0.5,
                     "ytick.labelsize": PT_FLOOR + 0.5}):
    n_trials = peek["grid"]["n_trials"]
    by_alpha = peek["by_alpha"]
    alphas = ["0.05", "0.01"]

    FIG_W = SHIP_IN["peeking-dichotomy"]
    KEY_IN = 0.36  # the band the shared key sits in, added to the height
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, FIG_W * 3.0 / 7.2 + KEY_IN),
                             sharey=False)

    for ax, akey in zip(axes, alphas):
        cell = by_alpha[akey]
        alpha = float(akey)
        K = cell["look_budgets"]
        naive = cell["naive_type_I_curve"]
        eproc = cell["eproc_type_I_curve"]
        ville = cell.get("ville_bound", alpha)

        naive_lo, naive_hi = zip(*(wilson_interval(p, n_trials) for p in naive))
        eproc_lo, eproc_hi = zip(*(wilson_interval(p, n_trials) for p in eproc))

        # Naive any-look test: climbs with the look budget.
        ax.fill_between(K, naive_lo, naive_hi, color=OI_VERM, alpha=0.18, linewidth=0)
        ax.plot(K, naive, "-o", color=OI_VERM, markersize=4,
                linewidth=LW_TREND, label="Naive any-look $z$-test")

        # Mixture e-process: stays under the Ville bound.
        ax.fill_between(K, eproc_lo, eproc_hi, color=OI_BLUE, alpha=0.18, linewidth=0)
        ax.plot(K, eproc, "-s", color=OI_BLUE, markersize=4,
                linewidth=LW_TREND, label="Mixture e-process")

        # Reference line: the exact Ville bound, which equals the nominal level.
        ax.axhline(ville, color=REF, linestyle="--", linewidth=1.2,
                   label=r"Ville bound $=\alpha$")

        ax.set_xscale("log")
        ax.set_xticks(K)
        ax.set_xticklabels([str(k) for k in K])
        ax.minorticks_off()
        ax.set_xlabel("Number of looks $k$ (log scale)")
        ax.set_ylabel("Realized type-I error rate")
        ax.set_title(rf"$\alpha = {alpha:g}$")
        ax.set_ylim(bottom=-0.01)
        # The reader reads rates off this axis, so its tick density is named rather
        # than left to a locator that thins the labels as the type size rises.
        ax.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
        ax.grid(True, which="major", axis="y", color="0.9", linewidth=0.6)
        ax.set_axisbelow(True)

    # One key for both panels, below the data rather than on it. Inside the left panel
    # the naive curve climbs into the upper left, which is the only corner the three
    # entries fit in, and the right panel draws the same three series with no key.
    _band = KEY_IN / fig.get_size_inches()[1]
    fig.tight_layout(rect=(0.0, _band, 1.0, 1.0))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               fontsize=PT_FLOOR, frameon=False, handlelength=1.8,
               handletextpad=0.5, columnspacing=1.6, borderaxespad=0.0,
               bbox_to_anchor=(0.5, 0.25 * _band))
    save(fig, "peeking-dichotomy")

# %% [markdown]
# ## Figure: the predicted sample size of a best-arm search is a floor
#
# A practitioner choosing the best of several arms and reporting it faces three costs the
# dashboard displays separately: the assay sets a rate, compute sets the sample count,
# and reporting the argmax is a data-dependent branch choice. The left panel sets the
# measured median samples to certify against the predicted sample size, the sum of
# $\log(1/\alpha)$ and $\log K$ over the assay's rate $r$ (below, the sizing). The right panel is
# their ratio, beside the same ratio for a control that sets the best arm against one
# fixed null arm in place of the runner-up, with the same threshold and on the same paths.
#
# The procedure tests a difference of two estimated means, so its statistic gains r/2
# nats per sample, half the assay's rate, and its noise-free crossing sits at twice the
# sizing at every arm count. The control keeps that factor and drops the selection of the
# runner-up, so the distance between the two curves on the log axis is the selection.
#
# Every value is read from the stored sizing cells, including the per-cell assay rate,
# which the summary records rather than leaving to be recomputed from the gap. The cells
# look after every sample, so no median sits on a look grid, and each median has the
# distribution-free 95 percent interval the summary records. The arm grid and the rate grid
# are recovered from the cells in their recorded order.

# %%
with plt.rc_context({"font.size": PT_PANEL, "axes.labelsize": PT_FLOOR + 0.5,
                     "xtick.labelsize": PT_FLOOR + 0.5,
                     "ytick.labelsize": PT_FLOOR + 0.5, "figure.dpi": 200,
                     "pdf.fonttype": 42, "savefig.dpi": 200, "axes.grid": False}):
    cells = budget["cells"]
    assert budget["look_schedule"] == "every sample", budget["look_schedule"]
    # The cells are recorded in the order the grid was walked: gap outer, arms inner.
    ks = list(dict.fromkeys(c["k"] for c in cells))
    gaps = list(dict.fromkeys(c["gap"] for c in cells))
    rate_of = {c["gap"]: c["rate_nats_per_sample"] for c in cells}
    palette = [OI_BLUE, OI_ORANGE, OI_GREEN, "#CC79A7"]

    def bars(sub, key):
        # Error-bar half-lengths from a recorded interval around a recorded value.
        val = np.array([c[key] for c in sub])
        ci = np.array([c[key + "_ci95"] for c in sub])
        assert np.all(ci[:, 0] <= val) and np.all(val <= ci[:, 1]), key
        return val, np.vstack([val - ci[:, 0], ci[:, 1] - val])

    FIG_W = SHIP_IN["best-arm-budget"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(FIG_W, FIG_W * 3.9 / 8.6),
                                  gridspec_kw={"width_ratios": [1.3, 1.0]})
    for i, g in enumerate(gaps):
        sub = [c for c in cells if c["gap"] == g]
        kk = [c["k"] for c in sub]
        col = palette[i % len(palette)]
        med, err = bars(sub, "median_n")
        ax.errorbar(kk, med, yerr=err, marker="o", ms=4, color=col, lw=LW_TREND,
                    elinewidth=1.0, capsize=2.0, label=f"$r={rate_of[g]:.3f}$ nats/sample")
        ax.plot(kk, [c["predicted_n"] for c in sub], ls=(0, (5, 2.5)), lw=LW_TREND,
                color=col, alpha=0.8)
        rat, err = bars(sub, "ratio")
        ax2.errorbar(kk, rat, yerr=err, marker="o", ms=4, color=col, lw=LW_TREND,
                     elinewidth=1.0, capsize=2.0)
        ctl, err = bars(sub, "control_ratio")
        ax2.errorbar(kk, ctl, yerr=err, marker="o", ms=4, mfc="white", color=col,
                     ls=(0, (1, 1.5)), lw=LW_TREND, elinewidth=1.0, capsize=2.0)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(list(ks))
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("arms $K$")
    ax.set_ylabel("samples to certify")
    ax.set_title(r"solid: measured median; dashed: $(\log\frac{1}{\alpha}+\log K)/r$",
                 fontsize=PT_FLOOR)

    # The ratio is a product of factors, so it is drawn on a log axis: the sizing sits at
    # 1, the noise-free crossing of the statistic at 2, and the selection of the
    # runner-up is the distance from a dotted curve to the solid one above it.
    ratio = [c["median_n"] / c["predicted_n"] for c in cells]
    for y in (1.0, 2.0):
        ax2.axhline(y, ls="--", lw=1.2, color=REF, zorder=0)
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(list(ks))
    ax2.set_xticklabels([str(k) for k in ks])
    ax2.set_yticks([1, 2, 3, 4])
    ax2.set_yticklabels(["1", "2", "3", "4"])
    ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_ylim(0.9, max(c["ratio_ci95"][1] for c in cells) * 1.15)
    ax2.set_xlabel("arms $K$")
    ax2.set_ylabel("measured / predicted")
    ax2.set_title("solid: runner-up; dotted: one fixed rival", fontsize=PT_FLOOR)

    # One key for both panels, below the data: inside the left panel it would cross the
    # topmost curve, and the right panel draws the same four colours.
    fig.tight_layout(rect=(0.0, 0.115, 1.0, 1.0))
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4,
               fontsize=PT_FLOOR, frameon=False, handlelength=1.6,
               handletextpad=0.5, columnspacing=1.2, borderaxespad=0.0,
               bbox_to_anchor=(0.5, 0.012))
    # The canvas has the width of the figure on the page, so a size here is the printed size.
    small = sorted({round(t.get_fontsize(), 2) for t in fig.findobj(matplotlib.text.Text)
                    if t.get_visible() and t.get_text().strip()})
    assert small[0] >= PT_FLOOR, f"best-arm-budget: text at {small[0]} pt"
    # Every interval bar is shorter than a marker. Check it at the printed size, where a
    # point of the canvas is a point on the page.
    fig.canvas.draw()
    bar_pt = 0.0
    for axis, keys in ((ax, ("median_n",)), (ax2, ("ratio", "control_ratio"))):
        for c in cells:
            for key in keys:
                lo, hi = c[key + "_ci95"]
                (_, y0), (_, y1) = axis.transData.transform([(c["k"], lo), (c["k"], hi)])
                bar_pt = max(bar_pt, abs(y1 - y0) * 72.0 / fig.dpi)
    MARKER_PT = 4.0  # ms=4 in the errorbar calls above
    assert bar_pt < MARKER_PT, f"best-arm-budget: an interval bar is {bar_pt:.2f} pt long"
    save(fig, "best-arm-budget")

    print(f"type sizes {small} pt; longest interval bar {bar_pt:.2f} pt, markers {MARKER_PT} pt")
    print(f"ratio spans [{min(ratio):.4f}, {max(ratio):.4f}], "
          f"recorded [{budget['ratio_min']:.4f}, {budget['ratio_max']:.4f}]; "
          f"control [{budget['control_ratio_min']:.4f}, {budget['control_ratio_max']:.4f}]")
    for k in ks:
        bk = budget["by_k"][str(k)]
        sel, chg, chg_ci = (bk["selection_factor"], bk["ratio_change_over_rates"],
                            bk["ratio_change_over_rates_ci95"])
        print(f"K={k}: selection factor {sel[0]:.3f} to {sel[1]:.3f}; ratio change across "
              f"rates {chg:.4f} [{chg_ci[0]:.4f}, {chg_ci[1]:.4f}]")
    g4 = budget["ratio_change_over_rates_at_k_ge_4"]
    print(f"K>=4: largest change across rates {g4['max']:.4f}, "
          f"largest upper interval end {g4['max_ci95_upper']:.4f}")
    null_es = {c["k"]: {h["n_max"]: h for h in c["by_horizon"]}
               for c in budget["null_every_sample"]}
    for k, by_h in null_es.items():
        for h, row in by_h.items():
            lo, hi = row["ci95"]
            print(f"null, every sample, K={k}, by n={h}: false certification "
                  f"{row['certified_frac']:.5f} [{lo:.5f}, {hi:.5f}]")

# %% [markdown]
# ## Figure: the search debt on two real corpora
#
# Both panels read only stored summaries: the registered clinical trials with posted
# results and the machine-learning leaderboards, and the per-board slopes behind the
# leaderboard summaries, a saved table checked against the leaderboard run before use.
# No quantity is recomputed from raw data.
# The one derived quantity is the submission count in the title of panel (b). The
# count is summed over the boards that admit a slope, the boards the panel's estimates
# cover; the run's own submission total also counts the two admitted boards that admit
# none. A board admits a slope when at least five of its submissions beat an earlier one
# and these submissions are spread over more than a quarter of a year.
#
# The search debt is in nats, and a larger value means more debt. The leaderboard slope is
# in nats per year, and a positive slope means that the debt grows with the submission date.
#
# Panel (b) draws the per-board slopes as a histogram, in bins of 0.05 nats per year with
# zero as a bin edge, and the two summaries as lines, with no interval. The boards are not
# independent: boards of one task, and tasks that share a corpus, move together, so an
# interval computed as if they were independent would be too narrow. The per-board rows are
# checked against the leaderboard run before use: they reproduce its median to 1e-12 and its
# board count and submission total exactly, and their extremes are the run's own exhibit
# extremes. Every board is in the histogram, and the bins left of zero count the boards with
# a negative slope; the cell asserts both.

# %%
with plt.rc_context():
    h1 = registry["H1_debt_and_switch_flag"]
    pooled = boards["H4_pooled_random_effects_dersimonian_laird"]
    cons = boards["H4_cross_benchmark_consistency"]
    top = boards["exhibit_top15_climbing_benchmarks"]
    bot = boards["exhibit_bottom8_benchmarks"]

    # The per-board slopes, checked against the leaderboard run before they are used.
    slope = np.array([r["slope_nats_per_year"] for r in board_rows["rows"]
                      if r["slope_nats_per_year"] is not None])
    assert len(slope) == pooled["k_benchmarks"] == cons["n_benchmarks_with_slope"]
    assert abs(float(np.median(slope)) - cons["median_slope_nats_per_year"]) < 1e-12
    assert abs(float(slope.min()) - min(b["slope"] for b in bot)) < 1e-12
    assert abs(float(slope.max()) - max(t["slope"] for t in top)) < 1e-12

    # The title pairs the boards that admit a slope with their own submissions. The rows
    # reproduce the run's board count and submission total first; the count printed is
    # then summed over the rows that have a slope.
    assert len(board_rows["rows"]) == boards["achieved_scale"]["n_benchmarks"]
    assert (sum(r["n_submissions"] for r in board_rows["rows"])
            == boards["achieved_scale"]["total_submissions"])
    n_sub_sloped = sum(r["n_submissions"] for r in board_rows["rows"]
                       if r["slope_nats_per_year"] is not None)

    # The two summaries that panel (b) draws as lines (see above).
    pooled_v = pooled["pooled_slope_nats_per_year"]
    med_v = cons["median_slope_nats_per_year"]

    FIG_W = SHIP_IN["real-corpus-deployment"]
    FIG_H = FIG_W * 4.45 / 10.6  # the 10.6 by 4.0 proportions, plus a line for the titles

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(FIG_W, FIG_H))

    # --------------------------------------------------------------- panel (a)
    # Counts are set as text after the math italic n: mathtext spaces a comma inside
    # math as punctuation and would print "16, 769".
    labels = [f"switched\nprimaries\n$n$ = {h1['n_switched']:,}",
              f"concordant\nprimaries\n$n$ = {h1['n_concordant']:,}"]
    vals = [h1["median_k_switched"], h1["median_k_concordant"]]
    ax_a.barh([1, 0], vals, height=0.5, color=[OI_VERM, OI_BLUE])
    for y, v in zip((1, 0), vals):
        ax_a.text(v + 0.045, y, f"{v:.2f}", va="center", fontsize=9.5, fontweight="bold")

    ax_a.set_yticks([1, 0])
    ax_a.set_yticklabels(labels, fontsize=8.5)
    ax_a.set_xlim(0, max(vals) * 1.42)
    ax_a.set_xlabel(r"median search debt $\hat{K}$ (nats)", fontsize=9.5)
    title_a = ax_a.set_title(
        "(a) Clinical-trial registry\n"
        f"($n$ = {registry['provenance']['n_usable_orig_and_posted']:,} trials)",
        fontsize=PT_PANEL + 0.5, loc="left")
    lo, hi = h1["ci95"]
    ax_a.annotate(f"median gap {h1['obs_median_diff']:.2f} nats\n95% CI [{lo:.2f}, {hi:.2f}]\n"
                  f"rank-biserial {h1['rank_biserial_effect']:.2f}",
                  xy=(0.97, 0.30), xycoords="axes fraction", ha="right", va="center",
                  fontsize=8, color=OI_GREY,
                  bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=OI_GREY, lw=0.6))
    ax_a.tick_params(labelsize=8.5)
    for s in ("top", "right"):
        ax_a.spines[s].set_visible(False)

    # --------------------------------------------------------------- panel (b)
    # The histogram has one count per board. Zero is a bin edge, so no bin mixes the two signs.
    BIN = 0.05  # nats per year
    obs_lo, obs_hi = float(slope.min()), float(slope.max())
    edges = BIN * np.arange(math.floor(obs_lo / BIN), math.ceil(obs_hi / BIN) + 1)
    counts, _, _ = ax_b.hist(slope, bins=edges, color=OI_LGREY, edgecolor="white", linewidth=0.4)
    assert int(counts.sum()) == pooled["k_benchmarks"]  # every board is drawn
    assert int(counts[edges[:-1] < -1e-12].sum()) == int((slope < 0).sum())  # the bins left of zero

    # One colour for both estimates: in panel (a) vermillion and blue name the
    # switched and concordant groups, so here they would name nothing.
    ax_b.axvline(0, color="black", lw=0.9)
    ax_b.axvline(pooled_v, color=GREY, lw=1.8, label=f"pooled {pooled_v:.2f}")
    ax_b.axvline(med_v, color=GREY, lw=1.2, ls=(0, (3, 2)), label=f"median {med_v:.2f}")
    ax_b.legend(loc="upper right", frameon=False, fontsize=8.5, handlelength=1.6)

    ax_b.set_xlim(edges[0] - BIN, edges[-1] + BIN)
    ax_b.set_xticks([0.0, 0.5, 1.0, 1.5])
    ax_b.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax_b.set_xlabel("search-debt growth (nats/year)", fontsize=9.5)
    ax_b.set_ylabel("number of boards", fontsize=9.5)
    title_b = ax_b.set_title(
        f"(b) ML leaderboards\n({pooled['k_benchmarks']} boards, {n_sub_sloped:,} submissions)",
        fontsize=PT_PANEL + 0.5, loc="left")
    n_pos = round(cons["frac_positive_slope"] * pooled["k_benchmarks"])
    assert n_pos == int((slope > 0).sum())
    ax_b.tick_params(labelsize=8.5)
    for s in ("top", "right"):
        ax_b.spines[s].set_visible(False)

    fig.tight_layout()

    # Each panel title starts at the left end of the panel's tick labels, so it stands over
    # the whole panel and not over the data area alone.
    fig.canvas.draw()
    _rend = fig.canvas.get_renderer()
    for _ax, _title in ((ax_a, title_a), (ax_b, title_b)):
        _labs = [t for t in _ax.get_yticklabels() if t.get_text()]
        _inset = max((t.get_window_extent(_rend).width for t in _labs), default=0.0)
        _title.set_position((-_inset / _ax.get_window_extent(_rend).width, 1.0))

    save(fig, "real-corpus-deployment")

    print(f"(a) switched {vals[0]:.4f} vs concordant {vals[1]:.4f} nats; "
          f"gap {h1['obs_median_diff']:.4f}")
    print(f"(b) boards with a positive slope: {n_pos}; pooled "
          f"{pooled['pooled_slope_nats_per_year']:.4f}; median {med_v:.4f}; "
          f"observed [{obs_lo:.3f}, {obs_hi:.3f}]")
    print(f"(b) title: {len(slope)} boards with a slope, {n_sub_sloped:,} submissions; "
          f"the run's {boards['achieved_scale']['n_benchmarks']} admitted boards have "
          f"{boards['achieved_scale']['total_submissions']:,}")

# %% [markdown]
# ## Structured search debt: what a declared hypothesis tree assigns, path by path
#
# A flat audit prior over the $L$ leaves assigns $\log L$ to every report. A structured
# prior, uniform over the branches available at each level, assigns the realized path
# $\sum_j \log b_j$. The histogram shows the realized-path debt under two analyst path
# laws, against the flat debt. One walk is filled and the other outlined, so their
# overlap shows no blended colour. An arrow runs from the flat debt to each walk's mean,
# so the excess of each walk shows as the arrow's length. Ticks below the bars mark
# every distinct path debt, so the printed span shows at both ends. At the lower end the
# bar has two of the 2448 leaves and does not show; the upper end has 168 leaves and
# the tallest bar of the width-seeking walk.
#
# The stored summary stores the leaf count, the depth, the flat debt, the span and
# the two walk means, but not the per-path array the histogram needs. The tree is a
# deterministic enumeration at seed 21922 from a fixed branching menu, so it is
# re-enumerated here and checked against every value the stored run reports. The
# branch widths and the seed are the recorded run's own; nothing is re-sampled.

# %%
tree = load("structured_search_debt_tree")

TREE_SEED = 21922
TREE_LEVEL_MENUS = {
    "resolution": [3],
    "cluster": [4, 6, 9, 12],
    "cell_type": [1, 1, 2, 3, 5],
    "de_gene": [2, 4, 8, 15, 30],
    "pathway": [1, 2, 3, 6],
}


def _build_tree(rng):
    """Branching factors level by level: widths[j] has one width per node at level j."""
    levels = list(TREE_LEVEL_MENUS)
    widths = [[TREE_LEVEL_MENUS[levels[0]][0]]]
    for lvl in levels[1:]:
        widths.append(list(rng.choice(TREE_LEVEL_MENUS[lvl], size=sum(widths[-1]))))
    return widths


def _enumerate_paths(widths):
    """Every root-to-leaf path, as the branching faced at each level."""
    frontier = [(0, [])]
    for level_widths in widths:
        children = []
        for node_idx, faced in frontier:
            width = int(level_widths[node_idx])
            children.extend((0, [*faced, width]) for _ in range(width))
        frontier = [(i, faced) for i, (_, faced) in enumerate(children)]
    return np.array([faced for _, faced in frontier], dtype=float)


tree_paths = _enumerate_paths(_build_tree(np.random.default_rng(TREE_SEED)))
k_struct = np.log(tree_paths).sum(axis=1)
n_leaves = tree_paths.shape[0]
k_flat = float(np.log(n_leaves))

# A width-seeking analyst follows the wider branch, so each leaf has weight proportional to
# the product of the widths on its path. The product is taken in log space, as the run takes
# it; on this tree the largest is 32,400, far inside float64's range.
p_width = np.exp(k_struct - k_struct.max())
p_width /= p_width.sum()
p_uniform = np.full(n_leaves, 1.0 / n_leaves)

# The enumeration is checked against the stored run before anything is drawn. The leaf
# count, the depth, the flat debt and the two ends of the span are compared exactly. The two
# walk means are sums over 2448 terms, whose last bit depends on the order of summation, and
# are compared to 1e-12.
assert n_leaves == tree["n_leaves"], (n_leaves, tree["n_leaves"])
assert tree_paths.shape[1] == tree["depth"]
assert k_flat == tree["k_flat_nats"]
assert float(k_struct.min()) == tree["k_structured_min_nats"]
assert float(k_struct.max()) == tree["k_structured_max_nats"]
assert abs(float(p_uniform @ k_struct) - tree["k_structured_mean_uniform_walk_nats"]) < 1e-12
_width_mean_gap = abs(
    float(p_width @ k_struct) - tree["k_structured_mean_width_seeking_walk_nats"]
)
assert _width_mean_gap < 1e-12, _width_mean_gap
print(f"tree re-enumerated: {n_leaves} leaves at depth {tree_paths.shape[1]}, "
      f"flat {k_flat:.6f} nats, span [{k_struct.min():.6f}, {k_struct.max():.6f}]")
print(f"width-seeking mean reproduced to {_width_mean_gap:.3e} nats")

# %%
# This one takes 0.78 of the text width, so it is drawn at that width and placed at scale 1
# like the others.
with plt.rc_context({"font.size": PT_PANEL, "axes.labelsize": PT_FLOOR + 0.5,
                     "xtick.labelsize": PT_FLOOR + 0.5,
                     "ytick.labelsize": PT_FLOOR + 0.5, "figure.dpi": 200,
                     "pdf.fonttype": 42, "savefig.dpi": 200, "axes.grid": False}):
    FIG_W = SHIP_IN["structured-search-debt"]
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_W * 3.4 / 6.2))
    bins = np.linspace(k_struct.min() - 0.2, k_struct.max() + 0.2, 40)
    # The uniform walk is filled and the width-seeking walk outlined, so where the two
    # overlap no blended third colour appears that the legend does not name.
    ax.hist(k_struct, bins=bins, weights=p_uniform, color=OI_SKY,
            label="uniform walk over leaves")
    ax.hist(k_struct, bins=bins, weights=p_width, histtype="step", color=OI_ORANGE,
            lw=1.8, label="width-seeking walk")
    ax.axvline(k_flat, color=REF, ls="--", lw=1.4)

    # Each walk's mean, drawn as an arrow from the flat debt to the mean and labelled
    # with its excess. Arrows sit where no bar reaches them; a vertical line at the
    # width-seeking mean would fall on a bin edge of its outline.
    exc = tree["excess_identity"]
    y_top = ax.get_ylim()[1]
    walk_means = [
        (tree["k_structured_mean_uniform_walk_nats"],
         exc["uniform_walk"]["lhs_mean_excess_nats"], OI_BLUE, "uniform-walk mean",
         0.62 * y_top),
        (tree["k_structured_mean_width_seeking_walk_nats"],
         exc["width_seeking_walk"]["lhs_mean_excess_nats"], OI_VERM, "width-seeking mean",
         0.90 * y_top),
    ]
    heights = np.maximum(np.histogram(k_struct, bins=bins, weights=p_uniform)[0],
                         np.histogram(k_struct, bins=bins, weights=p_width)[0])
    for m, excess, col, lab, y_arrow in walk_means:
        assert abs(m - k_flat - excess) < 1e-12
        spanned = heights[np.searchsorted(bins, k_flat, "right") - 1:
                          np.searchsorted(bins, m, "left")]
        assert spanned.max() < y_arrow - 0.04 * y_top, f"{lab} arrow meets a bar"
        ax.annotate("", xy=(m, y_arrow), xytext=(k_flat, y_arrow),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6,
                                    shrinkA=0, shrinkB=0, mutation_scale=9))
        ax.text(0.5 * (k_flat + m), y_arrow + 0.012 * y_top, f"+{excess:.2f}",
                ha="center", va="bottom", fontsize=PT_FLOOR, color=col,
                fontweight="bold")
        ax.plot([], [], color=col, lw=1.6, marker=">", ms=4.5,
                label=lab)

    # Every distinct path debt, as ticks under the bars. The lower end of the printed
    # span has two leaves of 2448, too few for a visible bar; the upper end has 168
    # leaves and the tallest width-seeking bar. The ticks and the two end labels mark
    # both ends. Debts are rounded to 1e-9 nats before the distinct
    # values are taken, so one product of widths summed in two orders counts once.
    rug_lo, rug_hi = -0.075 * y_top, -0.02 * y_top
    distinct = np.unique(np.round(k_struct, 9))
    ax.vlines(distinct, rug_lo, rug_hi, color=GREY, lw=0.8)
    ax.axhline(0.0, color="0.55", lw=0.6)
    rug_mid = 0.5 * (rug_lo + rug_hi)
    ax.text(distinct[0] - 0.08, rug_mid, f"{distinct[0]:.2f}", ha="right", va="center",
            fontsize=PT_FLOOR, color=GREY)
    ax.text(distinct[-1] + 0.08, rug_mid, f"{distinct[-1]:.2f}", ha="left", va="center",
            fontsize=PT_FLOOR, color=GREY)
    ax.set_ylim(-0.095 * y_top, y_top)
    ax.set_xlim(distinct[0] - 0.75, distinct[-1] + 0.75)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.set_yticks([t for t in ax.get_yticks() if 0.0 <= t <= y_top])

    # Below the legend band, so the reference label and the legend never overlap.
    ax.annotate(f"flat prior assigns {k_flat:.2f} nats\nto every path",
                xy=(k_flat, y_top * 0.42), xytext=(-8, 0), ha="right",
                textcoords="offset points", fontsize=PT_FLOOR, color=REF)
    ax.set_xlabel("search debt assigned to the realized path (nats)")
    ax.set_ylabel("probability")
    ax.legend(loc="upper left", fontsize=PT_FLOOR, frameon=True, framealpha=1.0,
              facecolor="white", edgecolor="0.8", borderpad=0.5, handlelength=1.6)
    fig.tight_layout()
    save(fig, "structured-search-debt")
    print(f"structured tree: {len(distinct)} distinct path debts; walk means "
          + ", ".join(f"{m:.4f}" for m, *_ in walk_means))

# %% [markdown]
# ## The numbers these figures report
#
# Every value below is read from a stored summary, at full precision. The derived
# quantities are the measured-over-predicted ratio of the sizing cells and the widest
# reach of the type-I Wilson intervals; both are formed from recorded values, and the
# ratio is checked against its recorded span. The keys `_at` and `_in` in the file serve a
# comparison of a text with the file: `_at` gives words that stand just before a number,
# and `_in` names a section, figure or table of a text by its label.

# %%
a05 = peek["by_alpha"]["0.05"]
a01 = peek["by_alpha"]["0.01"]
cells = budget["cells"]
ratio = [c["median_n"] / c["predicted_n"] for c in cells]
null_by_k = {c["k"]: c for c in budget["null_control"]}
h1 = registry["H1_debt_and_switch_flag"]
pooled = boards["H4_pooled_random_effects_dersimonian_laird"]
cons = boards["H4_cross_benchmark_consistency"]
# The farthest any 95 percent Wilson interval of the alpha = 0.05 type-I rates reaches
# from its rate, over both readings.
type_i_reach = max(
    max(p - lo, hi - p)
    for curve in ("naive_type_I_curve", "eproc_type_I_curve")
    for p in a05[curve]
    for lo, hi in [wilson_interval(p, peek["grid"]["n_trials"])]
)

assert abs(min(ratio) - budget["ratio_min"]) < 1e-12
assert abs(max(ratio) - budget["ratio_max"]) < 1e-12

# The best-arm values count in the paper's appendix on best-arm selection.
BEST_ARM_SCOPE = {"_in": ["app:app-best-arm"]}
STRUCT_SCOPE = {"_in": ["app:b-deferred-branch", "fig:structured-search-debt"]}
PEEK_SCOPE = {"_in": ["sec:defects", "fig:peeking-dichotomy"]}

numbers = {
    "structured_tree_flat_charge_nats": {
        "_in": STRUCT_SCOPE["_in"],
        "_at": ["the flat prior assigns", "the flat debt is"],
        "value": tree["k_flat_nats"],
    },
    "structured_tree_realized_span_nats": {
        "_in": STRUCT_SCOPE["_in"],
        "_at": ["spanning", "ranges over", "path-dependent debt between"],
        "min": tree["k_structured_min_nats"],
        "max": tree["k_structured_max_nats"],
    },
    "structured_tree_leaf_averaged_debt_nats": {
        "_in": STRUCT_SCOPE["_in"],
        "_at": ["leaf-averaged structured debt is", "uniform walk over leaves and"],
        "uniform_walk": tree["k_structured_mean_uniform_walk_nats"],
        "width_seeking_walk": tree["k_structured_mean_width_seeking_walk_nats"],
    },
    "structured_tree_excess_identity_residual_nats": {
        "_in": STRUCT_SCOPE["_in"],
        "_at": "differ by at most",
        "value": max(tree["excess_identity"][w]["abs_residual"]
                     for w in ("uniform_walk", "width_seeking_walk")),
    },
    "structured_tree_leaf_averaged_excess_nats": {
        "_in": STRUCT_SCOPE["_in"],
        "_at": ["leaf-averaged excess is", "uniform walk over leaves and"],
        "uniform_walk": tree["excess_identity"]["uniform_walk"]["lhs_mean_excess_nats"],
        "width_seeking_walk":
            tree["excess_identity"]["width_seeking_walk"]["lhs_mean_excess_nats"],
    },

    "best_arm_test_level": {
        "_in": BEST_ARM_SCOPE["_in"],
        "_at": ["gaussian arms", "against a nominal", "with $\\alpha="],
        "value": budget["alpha"],
    },
    "best_arm_gaps": {
        "_in": BEST_ARM_SCOPE["_in"],
        "_at": "with $g\\in",
        "values": sorted({c["gap"] for c in cells}),
    },
    "best_arm_assay_rates_nats_per_sample": {
        "_in": BEST_ARM_SCOPE["_in"],
        "_at": "assay rate",
        "values": sorted({c["rate_nats_per_sample"] for c in cells}),
    },
    "best_arm_measured_over_predicted": {
        "_in": BEST_ARM_SCOPE["_in"],
        "_at": "realized median runs",
        "min": budget["ratio_min"],
        "max": budget["ratio_max"],
        "median": budget["ratio_median"],
    },
    "best_arm_fixed_rival_over_predicted": {
        "_in": BEST_ARM_SCOPE["_in"],
        "_at": ["give a median of", "which runs from"],
        "min": budget["control_ratio_min"],
        "max": budget["control_ratio_max"],
    },
    "best_arm_selection_factor": {
        "_in": BEST_ARM_SCOPE["_in"],
        "_at": ["multiplies the samples by", "at $k=4$ and by"],
        "four_arms": budget["by_k"]["4"]["selection_factor"],
        "thirty_two_arms": budget["by_k"]["32"]["selection_factor"],
    },
    "best_arm_ratio_change_over_rates_two_arms": {
        "_in": BEST_ARM_SCOPE["_in"],
        "_at": "the ratio changes by",
        "value": budget["by_k"]["2"]["ratio_change_over_rates"],
        "ci": budget["by_k"]["2"]["ratio_change_over_rates_ci95"],
    },
    "best_arm_ratio_change_over_rates_four_arms_up": {
        "_in": BEST_ARM_SCOPE["_in"],
        "_at": "range of rates is $",
        "value": budget["ratio_change_over_rates_at_k_ge_4"]["max"],
    },
    "best_arm_ratio_change_over_rates_four_arms_up_upper_end": {
        "_in": BEST_ARM_SCOPE["_in"],
        "_at": "upper interval ends at most",
        "value": budget["ratio_change_over_rates_at_k_ge_4"]["max_ci95_upper"],
    },
    "best_arm_interval_level": {
        "_in": BEST_ARM_SCOPE["_in"],
        "_at": ["shorter than a marker, are", "distribution-free"],
        "value": 0.95,
    },
    "best_arm_null_rate_interval_level": {
        "_in": BEST_ARM_SCOPE["_in"],
        "_at": "the wilson",
        "value": 0.95,
    },
    "best_arm_null_every_sample": {
        "_in": BEST_ARM_SCOPE["_in"],
        "_at": ["falsely at", "every-sample rate is"],
        "two_arms": null_es[2][budget["n_max"]]["certified_frac"],
        "two_arms_ci": null_es[2][budget["n_max"]]["ci95"],
        "four_arms": null_es[4][budget["n_max"]]["certified_frac"],
        "four_arms_ci": null_es[4][budget["n_max"]]["ci95"],
    },
    "best_arm_null_geometric_looks": {
        "_in": BEST_ARM_SCOPE["_in"],
        "_at": ["false-certification rates are", "at $k=2$ and"],
        "two_arms": null_by_k[2]["certified_frac"],
        "two_arms_ci": null_by_k[2]["ci95"],
        "four_arms": null_by_k[4]["certified_frac"],
    },

    "naive_reading_type_i_across_look_budgets": {
        "_in": PEEK_SCOPE["_in"],
        "_at": ["the naive rejection rate is", "it climbs to"],
        "at_one_look": a05["naive_type_I_at_K1"],
        "at_largest_budget": a05["naive_type_I_at_Kmax"],
    },
    "peeking_nominal_levels": {
        "_in": PEEK_SCOPE["_in"],
        "_at": ["the two nominal levels", "against the bounds"],
        "high": a05["ville_bound"],
        "low": a01["ville_bound"],
    },
    "certified_reading_type_i_at_largest_budget": {
        "_in": PEEK_SCOPE["_in"],
        "_at": "e-process realized rates are",
        "high_level": a05["eproc_type_I_at_Kmax"],
        "low_level": a01["eproc_type_I_at_Kmax"],
    },
    "binomial_band_confidence_level": {
        "_in": PEEK_SCOPE["_in"],
        "_at": ["shaded bands are", "error bars are"],
        "value": 0.95,
    },
    "type_i_wilson_bands": {
        "_in": PEEK_SCOPE["_in"],
        "_at": ["intervals over the", "trials, at most"],
        "null_trials": peek["grid"]["n_trials"],
        "widest_reach": type_i_reach,
    },

    "registry_median_search_debt_gap_nats": {
        "_in": ["sec:exp-registries", "fig:real-corpus-deployment", "app:b-exp-registry"],
        "_at": ["a switched trial primary owes", "the median switched trial owes"],
        "value": h1["obs_median_diff"],
    },
    "registry_median_search_debt_by_group_nats": {
        "_in": ["sec:exp-registries", "app:b-exp-registry"],
        "switched": h1["median_k_switched"],
        "concordant": h1["median_k_concordant"],
        "gap_ci": h1["ci95"],
        "rank_biserial": h1["rank_biserial_effect"],
    },
    "leaderboard_pooled_debt_growth_nats_per_year": {
        "_in": ["sec:exp-registries", "fig:real-corpus-deployment", "app:b-exp-leaderboards"],
        "_at": ["leaderboard debt inflates by", "leaderboard debt climbs by a pooled"],
        "value": pooled["pooled_slope_nats_per_year"],
    },
    "leaderboard_debt_growth_summaries_nats_per_year": {
        "_in": ["app:b-exp-leaderboards"],
        "median_board": cons["median_slope_nats_per_year"],
        "fraction_positive": cons["frac_positive_slope"],
    },
}

out = RESULTS / "numbers_1_figures_dashboard.json"
out.write_text(json.dumps(numbers, indent=2, sort_keys=False) + "\n")
print(f"wrote results/{out.name} with {len(numbers)} scoped records")
