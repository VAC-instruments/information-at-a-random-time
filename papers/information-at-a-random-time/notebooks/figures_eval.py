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
# # Two figures of the paper
#
# This notebook draws two figures, each written to `figures/` as a PDF and a PNG: the anticipation
# debt of a model search and its score gap, and an e-process ledger on an enumerated walk.
#
# Every value comes from the stored results in `results/`, and no experiment is run. The cells list
# the main values also as the strings a reader sees, and the notebook stops if a stored value no
# longer rounds to its string.

# %%
import hashlib
import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerLine2D
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

import figure_common as C
import figure_style as ps

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd().parent
FIGURES = ROOT / "figures"
C.use_results(ROOT / "results")

logging.getLogger("fontTools").setLevel(logging.ERROR)  # embedding a font logs a line otherwise

# %% [markdown]
# ## The anticipation debt of a model search and the score gap
#
# Writes `figures/eval_model_search.pdf`. Panels (a) and (b) read `results/model_search_debt.json`;
# panel (c) reads the block `results.summary` of `results/data_snooping_scaling_summary.json`.
#
# The search draws K of 512 scores without replacement and reports the index tau of the first
# maximum. Its anticipation debt is E[log M_tau], with M_t the running product over s <= t of
# P(tau >= s | F_s) / P(tau >= s | F_{s-1}) and F_t the first t scores. The debt is exact for this
# sampling design, ties among the scores included (`reproduce/model_search_debt.py`).
#
# * (a) The least-squares slope of the debt against log K over K = 8, 16, ..., 256, for five
#   model-selection tasks and for a reference pool of 512 scores without ties, whose debt depends on
#   K and the pool size alone. The debts are exact, so the panel prints the slope alone, to four
#   decimals. The dotted line is the slope 1 of a log K law.
# * (b) The debt at each K = 8, ..., 256 (small dots) and its range, the two ends printed rounded
#   outward. The dotted line is the limit, as K grows, of the debt of K independent scores with a
#   common continuous law, about 0.457.
# * (c) For the five tasks, the least-squares slope of the score gap against sqrt(log K) over the six
#   values of K (filled) and the independent-candidate prediction sqrt(2) sigma (ring).
#
# The prediction in (c) has no key of its own in the results file. It is sqrt(2) times the
# mean over K of the stored per-K score standard deviation, which reproduces the five
# printed values. The results file of (c) also stores a single-ratio statistic, log Q at the
# selected index with Q_t = P(tau >= t | F_{t-1}) / P(tau >= t), under `closed_form_log_ratio`.
# It is not the debt: at a stopping time it equals -log P(tau >= t) at t = tau, whose mean is
# positive unless the time is constant, while the debt of a stopping time is zero. This figure
# does not read it. Tasks and the reference pool are not constructions of the taxonomy and are drawn in ink.

# %%
DEBT_FILE = "model_search_debt.json"
SEARCH_FILE = "data_snooping_scaling_summary.json"
KS = ["8", "16", "32", "64", "128", "256"]
# results key, row name, printed slope, range low, range high, gap slope, sqrt(2) sigma
TASKS = [
    ("adult", "adult", "-0.0077", "0.24", "0.36", "0.0011", "0.019"),
    ("covertype", "covertype", "-0.0255", "0.30", "0.44", "0.0273", "0.089"),
    ("higgs", "higgs", "-0.0250", "0.30", "0.43", "0.0100", "0.038"),
    ("electricity", "electricity", "-0.0257", "0.30", "0.44", "0.0319", "0.035"),
    ("MiniBooNE", "MiniBooNE", "-0.0286", "0.29", "0.43", "0.0070", "0.039"),
]
# the reference pool of 512 scores without ties: key, row name, printed slope, range low, range high
REFERENCE = ("reference", "512, no ties", "-0.0258", "0.30", "0.44")
# the limit of the i.i.d. debt as K grows: (b) draws a line at it, and the text gives it as about 0.457
IID_LIMIT = "0.457"


def model_search_values() -> C.Values:
    c = C.Collector("eval_model_search")

    def debt(block, key, p_slope, p_min, p_max):
        c.stored(f"{key}.slope", DEBT_FILE, block + ("debt_vs_logK", "slope"), printed=p_slope)
        levels = [c.stored(f"{key}.level.K{k}", DEBT_FILE, block + ("per_K", k, "debt")) for k in KS]
        c.derived(f"{key}.level_min", min(levels), "min over K of per_K.debt", printed=p_min, rule="floor")
        c.derived(f"{key}.level_max", max(levels), "max over K of per_K.debt", printed=p_max, rule="ceil")
        # the stored range is the same minimum and maximum
        assert C.lookup(DEBT_FILE, block + ("range", "min")) == min(levels)
        assert C.lookup(DEBT_FILE, block + ("range", "max")) == max(levels)

    for key, _name, p_slope, p_min, p_max, p_gap, p_pred in TASKS:
        debt(("tasks", key), key, p_slope, p_min, p_max)
        b = ("results", "summary", "per_dataset", key)
        c.stored(f"{key}.gap_slope", SEARCH_FILE, b + ("gap_vs_sqrt_logK", "slope"), printed=p_gap)
        sig = [C.lookup(SEARCH_FILE, b + ("per_K", k, "sigma_V")) for k in KS]
        c.derived(f"{key}.prediction", math.sqrt(2.0) * sum(sig) / len(sig), "sqrt(2) * mean over K of per_K.sigma_V",
                  printed=p_pred)
    key, _name, p_slope, p_min, p_max = REFERENCE
    debt(("reference_tie_free",), key, p_slope, p_min, p_max)
    c.stored("iid_limit", DEBT_FILE, ("iid", "limit"), printed=IID_LIMIT)
    # both files describe the same pools: the debt file records the hash of the summary it read
    read = C.lookup(DEBT_FILE, ("config", "input"))
    assert read["file"] == SEARCH_FILE
    assert read["sha256"] == hashlib.sha256((ROOT / "results" / SEARCH_FILE).read_bytes()).hexdigest()
    return c.finish()


model_search = model_search_values()


# %%
def draw_model_search(v: C.Values) -> None:
    ps.use_style()
    y_task = [1.0, 2.0, 3.0, 4.0, 5.0]
    y_ref = 7.1
    ys = [*y_task, y_ref]
    ylim = (7.72, -0.55)
    unit = 2.98 / 10.27                               # inches per row
    y0, ah = 0.70, (ylim[0] - ylim[1]) * unit
    W, H = ps.TEXT_WIDTH_IN, y0 + ah + 0.32
    fig = plt.figure(figsize=(W, H))
    xa, wa = 0.88, 2.34
    ax_a = C.axes_in(fig, xa, y0, wa, ah)
    ax_b = C.axes_in(fig, 3.44, y0, 1.28, ah)
    hc = (5.55 - ylim[1]) * unit                      # (c) has the five task rows only
    ax_c = C.axes_in(fig, 4.94, y0 + ah - hc, 1.42, hc)
    keys = [t[0] for t in TASKS] + [REFERENCE[0]]
    names = [t[1] for t in TASKS] + [REFERENCE[1]]
    xlim_a, xlim_b = (-0.22, 1.08), (-0.03, 0.66)
    C.rows(ax_a, ys, names, xlim=xlim_a, ylim=ylim, guides=False)
    C.rows(ax_b, ys, None, xlim=xlim_b, ylim=ylim)
    C.rows(ax_c, y_task, None, xlim=(6.0e-6, 0.62), ylim=(5.55, ylim[1]))
    up = -0.14
    y_top = 0.0                                       # the row above the first task, for the line labels

    # ---------------- (a) slope of the debt in log K ----------------
    ax = ax_a
    for seg in ((0.45, 5.55), (6.55, 7.65)):
        ax.plot([1.0, 1.0], seg, color=ps.GREY, lw=ps.LW_CONTEXT, ls=ps.LS_REFERENCE, zorder=1, label="_law")
        ax.plot([0.0, 0.0], seg, color=ps.LIGHT_GREY, lw=0.6, zorder=1, label="_zero")
    ps.text(ax, 1.05, y_top, r"slope 1, a $\log K$ law", ha="right", va="center", color=ps.GREY)
    for y, key in zip(ys, keys, strict=True):
        sl = v(f"{key}.slope")
        ax.plot([xlim_a[0], 0.155], [y, y], color=ps.ROW_GUIDE, lw=0.6, zorder=0, label="_row")
        ax.plot([sl], [y], ls="", marker="o", ms=4.4, mfc=ps.INK, mec=ps.INK, zorder=4, label="_slope")
        ps.text(ax, 0.175, y, v.s(f"{key}.slope"), ha="left", va="center")
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel(r"slope of $\mathbb{E}[\log M_{\hat\tau}]$ in $\log K$")
    tr = ax.get_yaxis_transform()
    x_names = (0.10 - xa) / wa
    ps.text(ax, x_names, y_top, "model-selection tasks", transform=tr, ha="left", va="center", color=ps.GREY)
    ps.text(ax, x_names, 6.1, "reference pool", transform=tr, ha="left", va="center", color=ps.GREY)

    # ---------------- (b) the debt over the sweep ----------------
    ax = ax_b
    lim = v("iid_limit")
    ax.plot([lim, lim], [0.45, 7.65], color=ps.GREY, lw=ps.LW_CONTEXT, ls=ps.LS_REFERENCE, zorder=1, label="_iid")
    ps.text(ax, lim, y_top, "i.i.d. limit", ha="center", va="center", color=ps.GREY)
    for y, key in zip(ys, keys, strict=True):
        lv = [v(f"{key}.level.K{k}") for k in KS]
        lo, hi = v(f"{key}.level_min"), v(f"{key}.level_max")
        assert abs(lo - min(lv)) < 1e-15 and abs(hi - max(lv)) < 1e-15
        ax.plot([lo, hi], [y, y], color=ps.INK, lw=1.2, zorder=2, label="_range")
        ax.plot(lv, [y] * len(lv), ls="", marker="o", ms=2.6, mfc=ps.LIGHT_GREY, mec=ps.INK, mew=0.4, zorder=3,
                label="_level")
        ps.text(ax, lo - 0.02, y + up, v.s(f"{key}.level_min"), ha="right", va="bottom")
        # the upper end is printed right of the dotted line when it would otherwise cross it
        ps.text(ax, max(hi + 0.02, lim + 0.012), y + up, v.s(f"{key}.level_max"), ha="left", va="bottom")
    ax.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax.set_xticklabels(["0", "0.2", "0.4", "0.6"])
    ax.set_xlabel(r"$\mathbb{E}[\log M_{\hat\tau}]$ over the sweep" + "\n" + r"$K=8,\dots,256$ (nats)")

    # ---------------- (c) the score gap against the independent-candidate prediction ----------------
    ax = ax_c
    for y, (key, *_r) in zip(y_task, TASKS, strict=True):
        g, pred = v(f"{key}.gap_slope"), v(f"{key}.prediction")
        ax.plot([pred], [y], ls="", marker="o", ms=6.4, mfc="none", mec=ps.INK, mew=1.0, zorder=3.5, label="_pred")
        ax.plot([g], [y], ls="", marker="o", ms=3.8, mfc=ps.INK, mec=ps.INK, zorder=4, label="_gap")
        ps.text(ax, g / 1.20, y + up, v.s(f"{key}.gap_slope"), ha="right", va="bottom")
        ps.text(ax, pred * 1.28, y + up, v.s(f"{key}.prediction"), ha="left", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(6.0e-6, 0.62)
    ax.xaxis.set_major_locator(FixedLocator([1e-5, 1e-3, 1e-1]))
    ax.set_xticklabels([r"$10^{-5}$", r"$10^{-3}$", r"$10^{-1}$"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("slope of the score gap\n" + r"in $\sqrt{\log K}$")

    ps.heading(ax_a, "a", "", "", x=x_names)
    ps.heading(ax_b, "b", "", "")
    ps.heading(ax_c, "c", "", "")

    handles = [
        Line2D([], [], color=ps.INK, lw=1.2, marker="o", ms=2.6, mfc=ps.LIGHT_GREY, mec=ps.INK, mew=0.4,
               label=r"in (b): debt at each $K$" + "\nand its range"),
        Line2D([], [], ls="", marker="o", ms=6.4, mfc="none", mec=ps.INK, mew=1.0,
               label="in (c): benchmark\n√2 " + r"$\hat\sigma$"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(4.86 / W, (y0 + ah - hc - 0.64) / H), ncol=1,
               frameon=False, handlelength=1.6, handletextpad=0.5, borderaxespad=0.0, labelspacing=0.5)
    C.finish(fig, FIGURES, "eval_model_search", ps.TEXT_WIDTH_IN)


draw_model_search(model_search)

# %% [markdown]
# ## The e-process ledger at six times of the enumerated walk
#
# Writes `figures/eval_e_process_ledger.pdf`. Every value is read from the exhaustive
# enumeration at T = 7 in `results/e_inflation_ledger_summary.json`, the block
# `arm_a_enumerated_exact`.
#
# * (a) The realized E[E_tau] at each time: the oracle witness E = M (diamond, upper track),
#   19 e-processes that are built without the time (ticks) and their range from infimum to
#   supremum (lower track), against the bound 1 on E[E_tau] (dotted), which holds for every
#   e-process at every pseudo-stopping time.
# * (b) The anticipation debt E[log M_tau] in nats, against the one-nat ceiling (dotted).
# * (c) The largest deviation of the factor from one over every time and path, max_{t,omega} |M_t - 1|.
#
# Rows are the six constructions in the family colours of every figure, with a rule between the
# rows where M is identically 1 and the rows where it is not.

# %%
LEDGER_FILE = "e_inflation_ledger_summary.json"
BASE = ("arm_a_enumerated_exact", "per_time")
# results key, family, row name, printed: max dev, E[M_tau], debt, family sup, family inf
LEDGER_TIMES = [
    ("stopping_first_passage_2", "stopping", "first passage to 2", "0.0", "1.000", "0.000", "1.000", "0.667"),
    ("pseudo_stopping_hidden_coin", "pseudo_stopping", "hidden coin", "2e-15", "1.000", "0.000", "1.000", "0.740"),
    ("honest_last_visit_nbhd", "honest", "last visit to 0", "31.6", "2.469", "0.621", "0.957", "0.400"),
    ("last_passage_above_0", "last_passage", "last time at or above 0", "4.39", "1.528", "0.353", "1.191", "0.320"),
    ("anticipatory_interval_argmin", "anticipatory", "interval argmin", "19.5", "2.479", "0.587", "2.209", "0.436"),
    ("clairvoyant_argmax", "clairvoyant", "first argmax", "57.8", "2.740", "0.600", "2.677", "0.561"),
]
COIN_AS_ZERO = True  # True prints the hidden coin's deviation, about 2e-15, as 0


def e_process_values() -> C.Values:
    c = C.Collector("eval_e_process_ledger")
    for key, _fam, _name, p_dev, p_em, p_debt, p_sup, p_inf in LEDGER_TIMES:
        t = BASE + (key,)
        c.stored(f"{key}.max_dev", LEDGER_FILE, t + ("diagnostics", "max_abs_M_minus_1"), printed=p_dev)
        c.stored(f"{key}.oracle", LEDGER_FILE, t + ("diagnostics", "E_M_tau"), printed=p_em)
        c.stored(f"{key}.debt", LEDGER_FILE, t + ("diagnostics", "E_log_M_tau_debt"), printed=p_debt)
        c.stored(f"{key}.family_sup", LEDGER_FILE, t + ("family_sup_E_E_tau",), printed=p_sup)
        c.stored(f"{key}.family_inf", LEDGER_FILE, t + ("family_inf_E_E_tau",), printed=p_inf)
        members = sorted(C.lookup(LEDGER_FILE, t + ("by_eprocess",)))
        assert len(members) == 19, len(members)
        for m in members:
            c.stored(f"{key}.member.{m}", LEDGER_FILE, t + ("by_eprocess", m, "E_E_tau"))
        # the oracle witness is the factor itself: its realized value is E[M_tau]
        assert abs(C.lookup(LEDGER_FILE, t + ("oracle_witness", "E_E_tau"))
                   - C.lookup(LEDGER_FILE, t + ("diagnostics", "E_M_tau"))) < 1e-12
    return c.finish()


e_process = e_process_values()


# %%
def draw_e_process(v: C.Values) -> None:
    ps.use_style()
    W, H = ps.TEXT_WIDTH_IN, 3.90
    fig = plt.figure(figsize=(W, H))
    ys = [0.0, 1.0, 2.6, 3.6, 4.6, 5.6]          # room between the two branches for their names
    ylim = (6.36, -0.60)
    y0, ah = 0.66, 2.58
    ax_a = C.axes_in(fig, 1.74, y0, 2.40, ah)
    ax_b = C.axes_in(fig, 4.34, y0, 0.90, ah)
    ax_c = C.axes_in(fig, 5.44, y0, 0.90, ah)
    names = [t[2] for t in LEDGER_TIMES]
    xa = (-0.24, 3.24)
    C.rows(ax_a, ys, names, xlim=xa, ylim=ylim, guides=False)
    C.rows(ax_b, ys, None, xlim=(-0.10, 1.14), ylim=ylim)
    C.rows(ax_c, ys, None, xlim=(-5.0, 69.0), ylim=ylim)
    y_or, y_fam, y_lab = -0.21, 0.05, 0.44  # within a row: the oracle, the family, the supremum's value
    up = -0.12                               # a value printed above a row guide

    # ---------------- (a) realized E[E_tau] ----------------
    ax = ax_a
    ax.axvline(1.0, color=ps.GREY, lw=ps.LW_CONTEXT, ls=ps.LS_REFERENCE, zorder=1, label="_one")
    for y, (key, fam, *_rest) in zip(ys, LEDGER_TIMES, strict=True):
        col = ps.FAMILY_COLOR[fam]
        lo, hi, orc = v(f"{key}.family_inf"), v(f"{key}.family_sup"), v(f"{key}.oracle")
        mem = [v(k) for k in v.ids() if k.startswith(f"{key}.member.")]
        assert len(mem) == 19 and abs(min(mem) - lo) < 1e-12 and abs(max(mem) - hi) < 1e-12
        ax.plot([lo, hi], [y + y_fam] * 2, color=col, lw=ps.LW_FOCAL, zorder=2, solid_capstyle="butt",
                label="_range")
        ax.plot(mem, [y + y_fam] * len(mem), ls="", marker="|", ms=5.0, mew=0.7, color=col, zorder=3,
                label="_member")
        ax.plot([lo, hi], [y + y_fam] * 2, ls="", marker="|", ms=7.5, mew=1.3, color=col, zorder=3.5,
                label="_cap")
        ax.plot([orc], [y + y_or], ls="", marker="D", ms=5.0, mfc=col, mec=ps.INK, mew=0.5, zorder=4,
                label="_oracle")
        ps.text(ax, orc + 0.075, y + y_or, v.s(f"{key}.oracle"), ha="left", va="center")
        ps.text(ax, lo - 0.085, y + y_fam, v.s(f"{key}.family_inf"), ha="right", va="center")
        # the supremum's value sits under the right end of the range, on the side clear of the dotted line
        if hi < 1.05:      # at or left of the dotted line: the value ends left of the line
            x_sup, ha_sup = min(hi, 0.985) - 0.03, "right"
        elif hi < 1.45:    # just right of it: the value starts at the range's end
            x_sup, ha_sup = hi + 0.01, "left"
        else:
            x_sup, ha_sup = hi - 0.03, "right"
        ps.text(ax, x_sup, y + y_lab, v.s(f"{key}.family_sup"), ha=ha_sup, va="center")
    ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax.set_xticklabels(["0", "0.5", "1", "1.5", "2", "2.5", "3"])
    ax.set_xlabel(r"realized $\mathbb{E}[E_\tau]$")

    # ---------------- (b) the debt ----------------
    ax = ax_b
    ax.axvline(1.0, color=ps.GREY, lw=ps.LW_CONTEXT, ls=ps.LS_REFERENCE, zorder=1, label="_ceiling")
    for y, (key, fam, *_rest) in zip(ys, LEDGER_TIMES, strict=True):
        d = v(f"{key}.debt")
        ax.plot([d], [y], ls="", marker="o", ms=5.5, mfc=ps.FAMILY_COLOR[fam], mec=ps.INK, mew=0.5, zorder=3,
                label="_debt")
        if d > 0.5:
            ps.text(ax, d - 0.07, y + up, v.s(f"{key}.debt"), ha="right", va="bottom")
        else:
            ps.text(ax, d + 0.07, y + up, v.s(f"{key}.debt"), ha="left", va="bottom")
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("debt\n" + r"$\mathbb{E}[\log M_\tau]$ (nats)")

    # ---------------- (c) the largest deviation of the factor ----------------
    ax = ax_c
    for y, (key, fam, *_rest) in zip(ys, LEDGER_TIMES, strict=True):
        d = v(f"{key}.max_dev")
        ax.plot([d], [y], ls="", marker="o", ms=5.5, mfc=ps.FAMILY_COLOR[fam], mec=ps.INK, mew=0.5, zorder=3,
                label="_dev")
        s = v.s(f"{key}.max_dev")
        if "e" in s:  # the hidden coin: 2e-15 in double arithmetic
            mant, exp = s.split("e")
            s = "0" if COIN_AS_ZERO else rf"${mant}\times10^{{{exp.replace(C.MINUS, '-')}}}$"
        elif d == 0:
            s = "0"
        if d > 50:
            ps.text(ax, d - 4.0, y + up, s, ha="right", va="bottom")
        else:
            ps.text(ax, d + 4.0, y + up, s, ha="left", va="bottom")
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("largest deviation\n" + r"$\max_{t,\omega}|M_t-1|$")

    # ---------------- the two branches ----------------
    y_div = 1.74
    for ax in (ax_a, ax_b, ax_c):
        ax.axhline(y_div, color=ps.GREY, lw=ps.LW_CONTEXT, zorder=1, label="_divider")
    ps.text(ax_a, xa[1] - 0.02, y_div - 0.07, r"$M\equiv 1$", ha="right", va="bottom")
    ps.text(ax_a, xa[1] - 0.02, y_div + 0.07, r"$M\nequiv 1$", ha="right", va="top")

    ps.heading(ax_a, "a", "", "", x=-1.64 / 2.40)
    ps.heading(ax_b, "b", "", "")
    ps.heading(ax_c, "c", "", "")

    grey = ps.GREY
    handles = [
        Line2D([], [], ls="", marker="D", ms=5.0, mfc=grey, mec=ps.INK, mew=0.5, label=r"oracle witness $E=M$"),
        Line2D([], [], color=grey, lw=ps.LW_FOCAL, marker="|", ms=7.5, mew=1.3,
               label="19 e-processes, infimum to supremum"),
        Line2D([], [], ls="", marker="|", ms=5.0, mew=0.7, color=grey, label="one of the 19"),
        Line2D([], [], color=grey, lw=ps.LW_CONTEXT, ls=ps.LS_REFERENCE,
               label=r"bound $1$ on $\mathbb{E}[E_\tau]$ in (a), one-nat ceiling in (b)"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.10 / W, (H - 0.04) / H), ncol=2, frameon=False,
               handlelength=2.0, handletextpad=0.5, columnspacing=1.4, borderaxespad=0.0, labelspacing=0.35,
               handler_map={handles[1]: HandlerLine2D(numpoints=2)})
    C.finish(fig, FIGURES, "eval_e_process_ledger", ps.TEXT_WIDTH_IN)


draw_e_process(e_process)
