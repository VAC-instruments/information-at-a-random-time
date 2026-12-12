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
# # Three figures of the paper
#
# This notebook draws three computed figures: the typology of random times, the hot-hand rate
# and the overlap staircase. It reads the stored results in `results/`.
# Each figure goes to `figures/` as a PDF and a PNG.

# %%
import json
import logging
import math
import sys
from pathlib import Path

import figure_style as ps  # the shared visual system of the figures; it selects the Agg backend

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.lines import Line2D
from matplotlib.patches import (
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

import figure_common as fc  # the enumerated fair walk, shared with the animations

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # a notebook kernel runs in notebooks/ and has no __file__
    ROOT = Path.cwd().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

logging.getLogger("fontTools").setLevel(logging.ERROR)  # embedding a font logs a line otherwise


def read_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def check_print_size(fig) -> None:
    """Give every text mark its halo, then run the print-size checks on the drawn figure."""
    ps.halo_everything(fig)
    problems = ps.check_figure(fig)
    assert not problems, "print-size check failed:\n  " + "\n  ".join(problems)


# %% [markdown]
# ## The two-branch typology of random times
#
# A schematic with no results file. The horizontal coordinate is the anticipation debt
# $\mathbb{E}[\log M_\tau]$. The whole non-anticipatory branch sits at the single value 0; the
# anticipatory branch spans the interval up to the one-nat ceiling, which the paper proves for every
# random time. The named instances are drawn at their debts on a fair walk at horizon 8. The cell
# below measures those debts by exhaustive enumeration of the 256 paths and rounds them to three decimals.
#
# Like the other two figures of this notebook, this one calls `figure_style.use_style`, and every label has the
# shared halo, which keeps its glyphs as text in the PDF. A last passage time $\lambda_y$ is the
# last time at which a nonnegative martingale that tends to 0 is at or above the level $y$. The last
# passage region spans the open interval of debts $(0,1)$ that its members fill, and fades out at
# both ends.

# %%
C_STOP = ps.FAMILY_COLOR["stopping"]
C_PSEUDO = ps.FAMILY_COLOR["pseudo_stopping"]
C_HONEST = ps.FAMILY_COLOR["honest"]
C_LAST = ps.FAMILY_COLOR["last_passage"]
C_LOOK = ps.FAMILY_COLOR["anticipatory"]
C_CLAIR = ps.FAMILY_COLOR["clairvoyant"]

# the debt coordinate
LEDGE, DIV, REDGE = 0.28, 3.55, 9.72  # box left edge, the dichotomy, the debt-1 coordinate
# The box needs a right margin past debt 1: with the border at REDGE the
# clairvoyant leader would print on top of it and read as part of the frame.
BOX_R = 9.98
AXIS_Y = 0.92  # the debt axis
BOX_LO, BOX_HI = 1.92, 6.28  # the Euler box


def xd(debt: float) -> float:
    """Map an anticipation debt in [0, 1] nats to the horizontal coordinate."""
    return DIV + (REDGE - DIV) * debt


# Measured at horizon 8 on a fair walk, every instance read in the standing domain
# {1,...,8}: the argmax is the last maximizer over those times, and the honest instance
# beside it is the last visit to the origin, the horizon on the paths that never return.
# A last visit read over {0,...,8} instead is a different time: it vanishes on 27.3% of
# paths and its debt is 0.579, not 0.347.
# The star sits at the ceiling: in continuous time, when all martingales are continuous,
# an honest time that avoids stopping times has a debt of exactly one nat, and the
# clairvoyant time is one.
WALK_HORIZON = 8


def walk_debts(horizon: int) -> dict[str, float]:
    """The debt E[log M_tau] of each drawn instance, by enumeration of all sign paths.

    The enumeration and the factor are `figure_common.walk_factor`, the code the animations run too:
    paths in lexicographic order make each cell of F_t a block, so conditioning on F_t is a block
    mean, and M_t is the product over s <= t of P(tau >= s | F_s) / P(tau >= s | F_{s-1}).
    """
    def debt(rule) -> float:
        _, tau, factor = fc.walk_factor(horizon, rule)
        return float(np.mean(np.log(factor[tau, np.arange(tau.size)])))

    # first passage to +1, the horizon on the paths that never reach it
    def first_passage(walk):
        return np.where((walk == 1).any(axis=1), (walk == 1).argmax(axis=1) + 1, walk.shape[1])

    # last visit to the origin in {1, ..., horizon}, the horizon on the paths that never return
    def last_visit(walk):
        times = np.arange(1, walk.shape[1] + 1)
        return np.where((walk == 0).any(axis=1), (times * (walk == 0)).max(axis=1), walk.shape[1])

    # the last maximizer over {1, ..., horizon}
    def argmax(walk):
        return walk.shape[1] - np.argmax(walk[:, ::-1], axis=1)

    return {
        "one_step_early": debt(lambda w: np.maximum(1, first_passage(w) - 1)),
        "four_steps_early": debt(lambda w: np.maximum(1, first_passage(w) - 4)),
        "last_visit": debt(last_visit),
        "argmax": debt(argmax),
    }


WALK_DEBTS = walk_debts(WALK_HORIZON)
D_EARLY1 = round(WALK_DEBTS["one_step_early"], 3)
D_LOOKAHEAD = round(WALK_DEBTS["four_steps_early"], 3)
D_LASTP = round(WALK_DEBTS["last_visit"], 3)
D_ARGMAX = round(WALK_DEBTS["argmax"], 3)
assert (D_EARLY1, D_LOOKAHEAD, D_LASTP, D_ARGMAX) == (0.157, 0.106, 0.347, 0.619), WALK_DEBTS
print(WALK_DEBTS)


def draw_taxonomy_typology() -> plt.Figure:
    # (name, x, y) for every point mark, and (name, artist, referent) for every
    # label that names one of them. `check_proximity` below turns "each label is
    # nearest to the thing it labels" into an assertion.
    marks: list[tuple[str, float, float]] = []
    point_labels: list[tuple[str, object, str]] = []
    ps.use_style()  # the shared rcParams: Computer Modern mathtext, the type sizes of every figure
    canvas = ps.CANVAS
    ink = ps.INK
    context = ps.GREY
    left_fill = (*ps.rgb(C_STOP), 0.07)
    right_fill = (*ps.rgb(C_LAST), 0.07)

    fig = plt.figure(figsize=(ps.TEXT_WIDTH_IN, 4.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.45)
    ax.set_aspect("auto")
    ax.axis("off")

    def label(x, y, s, size=ps.FS, ha="center", va="center", color=ink, weight="normal", boxed=False):
        # `boxed` is for a label that rides a stroke it must interrupt: the
        # per-glyph halo leaves the inter-word space transparent, so the curve
        # would reappear between the words. `ps.halo` keeps the glyphs as text in the PDF.
        return ps.halo(
            ax.text(
                x,
                y,
                s,
                ha=ha,
                va=va,
                fontsize=size,
                color=color,
                fontweight=weight,
                bbox={"fc": canvas, "ec": "none", "pad": 1.0} if boxed else None,
                zorder=10,
            )
        )

    stop_ink_b = "#4a4a4a"

    # the universe of random times, split by the dichotomy
    h = BOX_HI - BOX_LO
    outer = FancyBboxPatch(
        (LEDGE, BOX_LO),
        BOX_R - LEDGE,
        h,
        boxstyle="round,pad=0,rounding_size=0.3",
        fc="none",
        ec=ink,
        lw=1.0,
        zorder=3,
    )
    left = Rectangle((LEDGE, BOX_LO), DIV - LEDGE - 0.02, h, fc=left_fill, ec="none", zorder=1)
    right = Rectangle((DIV + 0.02, BOX_LO), BOX_R - DIV, h, fc=right_fill, ec="none", zorder=1)
    for p in (left, right):
        ax.add_patch(p)
        p.set_clip_path(outer)
    ax.add_patch(outer)
    ax.plot([DIV, DIV], [BOX_LO, BOX_HI], color=ink, lw=1.2, zorder=3)

    label((LEDGE + DIV) / 2, BOX_HI - 0.26, r"$M\equiv 1$: non-anticipatory", weight="bold")
    label((DIV + BOX_R) / 2, BOX_HI - 0.26, r"$M\nequiv 1$: anticipatory", weight="bold")
    # The left branch is exactly one of the named families, since a time is pseudo-stopping
    # exactly when M == 1, so it has a family label. The right branch is not a named family
    # and has none.
    label(
        (LEDGE + DIV) / 2,
        BOX_HI - 0.56,
        r"anticipation index $\equiv 1$",
        size=8,
    )
    label(
        (DIV + BOX_R) / 2,
        BOX_HI - 0.56,
        r"anticipation index $\nequiv 1$",
        size=8,
    )
    label(
        (LEDGE + DIV) / 2,
        BOX_HI - 0.82,
        "pseudo-stopping times",
        size=8,
        color=stop_ink_b,
    )
    label(LEDGE + 0.17, BOX_LO + 0.18, r"all random times $\tau$", size=8, ha="left")

    # the honest class, straddling the divider
    hc, hy, hw, hh = 5.44, 3.55, 8.56, 2.60
    honest = Ellipse(
        (hc, hy), hw, hh, fc=(*ps.rgb(C_HONEST), 0.08), ec=C_HONEST, lw=1.4, zorder=4
    )
    ax.add_patch(honest)
    # its non-anticipatory part is exactly the stopping times
    stop = Ellipse((hc, hy), hw, hh, fc=C_STOP, alpha=0.30, ec="none", zorder=2)
    ax.add_patch(stop)
    stop.set_clip_path(Rectangle((LEDGE, BOX_LO), DIV - LEDGE, h, transform=ax.transData))
    label(5.44, 4.85, "honest times", color=C_HONEST, boxed=True)
    stop_ink = ps.darken(C_STOP, 0.29)
    # right of the honest ellipse's left stroke
    label(2.12, 3.88, "stopping times", color=stop_ink)
    label(2.12, 3.58, "(degenerate clock)", size=8, color=context)

    # members, placed at their measured debts
    def guide(x, top, col):
        """Drop a dotted leader from a member to its own tick on the debt axis."""
        ax.plot(
            [x, x],
            [AXIS_Y + 0.09, top - 0.13],
            color=col,
            lw=0.8,
            ls=(0, (1, 2.0)),
            alpha=0.9,
            zorder=6,
        )
        ax.plot([x], [AXIS_Y], marker="v", ms=3.6, color=col, zorder=8, ls="none")

    def member(x, y, s, col, marker="o", dx=0.15, size=8, ha="left", name=None):
        # `dx` is signed: a right-aligned label sits to the left of its marker.
        name = name or (s or "mark")
        marks.append((name, x, y))
        ax.plot(
            [x],
            [y],
            marker=marker,
            ms={"o": 5, "s": 6}.get(marker, 10),
            color=col,
            mec=canvas,
            mew=0.6,
            zorder=8,
            ls="none",
        )
        if s:
            point_labels.append((s, label(x + dx, y, s, size=size, ha=ha), name))

    # left of the divider with its whole label: the branch at M = 1 is drawn left of DIV
    member(1.92, 3.10, "first passage", C_STOP)

    # the two non-honest pseudo-stopping members, above the oval and clearly
    # separated from the universe label at the bottom-left corner
    member(0.90, 5.20, "oblivious time", C_PSEUDO, marker="s")
    member(0.90, 4.90, "randomized-hazard time", C_PSEUDO, marker="s")

    # The last passage region spans the band: a last passage time is never bounded (a
    # nonnegative martingale driven to 0 cannot stay below y after a fixed time), so no
    # horizon-8 instance is one, and the family lambda_1 = one step before the absorption
    # of a martingale whose debts approach the ceiling has debts log r/(r-1) filling
    # (0, 1). The last visit to the origin is honest and anticipatory but not a last passage
    # time lambda_y (no nonnegative martingale on the walk tree has it as its last passage),
    # so it is drawn as an honest-band instance, outside the last passage region.
    # The region spans the open interval (0, 1) of debts: it runs from debt 0 to debt 1 along
    # the honest band's long axis, whose right vertex is the ceiling, and its fill fades to
    # nothing at both ends, which no last passage time attains. Its outline is the clip of a
    # horizontal gradient, so it stays inside the honest band at every debt.
    d_y, d_half = 3.55, 0.18
    x_lo, x_hi = xd(0.0), xd(1.0)
    lastp = Ellipse(((x_lo + x_hi) / 2, d_y), x_hi - x_lo, 2 * d_half, fc="none", ec="none", zorder=5)
    ax.add_patch(lastp)
    debts = np.linspace(0.0, 1.0, 501)
    fade = 0.30 * np.clip(np.minimum(debts / 0.22, (1.0 - debts) / 0.28), 0.0, 1.0)
    ramp = np.zeros((1, debts.size, 4))
    ramp[..., :3] = ps.rgb(C_LAST)
    ramp[..., 3] = fade
    band = ax.imshow(ramp, extent=(x_lo, x_hi, d_y - d_half, d_y + d_half), aspect="auto",
                     interpolation="bilinear", zorder=5)
    band.set_clip_path(lastp)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.45)
    marks.append(("last passage", (x_lo + x_hi) / 2, d_y))
    # between the leaders of sigma-1 and of the argmax, where the fill is full
    point_labels.append(
        ("last passage", label(5.95, d_y, "last passage $\\lambda_y$", size=8), "last passage")
    )

    # on two lines, clear of the argmax's leader at xd(D_ARGMAX)
    member(xd(D_LASTP), 2.75, "last visit\nto the origin", C_HONEST, name="last visit to the origin")
    guide(xd(D_LASTP), 2.75, C_HONEST)

    member(xd(D_EARLY1), 4.32, r"$(\sigma-1)\vee 1$, one step early", C_HONEST)
    guide(xd(D_EARLY1), 4.32, C_HONEST)
    member(xd(D_ARGMAX), 4.10, "argmax of a walk", C_CLAIR)
    guide(xd(D_ARGMAX), 4.10, C_CLAIR)

    # the ceiling is exact in the continuum: the honest band's right vertex
    # touches it, and the clairvoyant time sits there
    member(REDGE, 3.55, "", C_CLAIR, marker="*", name="clairvoyant")
    clair_ink = C_CLAIR
    # Right-aligned just under the last passage region's faded right end, so the block's
    # near corner is the star. Kept inside the honest ellipse: the clairvoyant time is honest.
    for _y, _t in ((3.25, "clairvoyant,"), (3.05, "in continuous time")):
        point_labels.append(
            (_t, label(9.20, _y, _t, size=8, ha="right", color=clair_ink), "clairvoyant")
        )
    guide(REDGE, 3.49, C_CLAIR)

    # The class heading sits directly above the one instance drawn for it.
    point_labels.append(
        (
            "look-ahead times",
            label(xd(D_LOOKAHEAD) + 0.15, BOX_HI - 0.82, "look-ahead times", ha="left", color=context),
            "look-ahead",
        )
    )
    member(xd(D_LOOKAHEAD), 5.12, "", C_LOOK, name="look-ahead")
    point_labels.append(
        (
            "sigma-4",
            label(xd(D_LOOKAHEAD) + 0.15, 5.12, r"$(\sigma-4)\vee 1$, four steps early", size=8, ha="left"),
            "look-ahead",
        )
    )
    guide(xd(D_LOOKAHEAD), 5.12, C_LOOK)

    # the debt axis
    ax.add_patch(
        FancyArrowPatch(
            (DIV, AXIS_Y),
            (REDGE + 0.12, AXIS_Y),
            arrowstyle="-|>",
            mutation_scale=13,
            lw=1.1,
            color=ink,
            shrinkA=0,
            shrinkB=0,
            zorder=6,
        )
    )
    # the whole non-anticipatory branch collapses to the single value 0
    ax.add_patch(
        Polygon(
            [(LEDGE, BOX_LO - 0.08), (DIV, BOX_LO - 0.08), (DIV, AXIS_Y + 0.10)],
            closed=True,
            fc=context,
            alpha=0.16,
            ec=context,
            lw=0.7,
            ls=(0, (1, 2.0)),
            zorder=5,
        )
    )
    for d, lab in ((0.0, "$0$"), (0.25, "$0.25$"), (0.5, "$0.5$"), (0.75, "$0.75$"), (1.0, "$1$")):
        x = xd(d)
        ax.plot([x, x], [AXIS_Y - 0.11, AXIS_Y + 0.11], color=ink, lw=1.0, zorder=7)
        label(x, AXIS_Y - 0.32, lab, size=8)
    # right-aligned inside the funnel, clear of its dotted slanted edge
    label(
        DIV - 0.12,
        AXIS_Y + 0.40,
        "the whole branch\nsits at $0$",
        size=8,
        ha="right",
        color=context,
        va="bottom",
    )
    label(
        (DIV + REDGE) / 2,
        AXIS_Y - 0.64,
        r"anticipation debt $\mathbb{E}[\log M_\tau]$ (nats)",
    )
    ax.plot([REDGE, REDGE], [AXIS_Y - 0.11, AXIS_Y + 0.36], color=ink, lw=1.0, zorder=7)
    label(
        REDGE - 0.14,
        AXIS_Y + 0.38,
        "the one-nat ceiling",
        size=8,
        ha="right",
        va="bottom",
    )
    fig._marks, fig._point_labels = marks, point_labels
    return fig


def check_proximity(fig: plt.Figure, *, margin: float = 1.25) -> list[str]:
    """Every label naming one mark must be nearest to that mark.

    Without this, only a label's colour might tie it to the right thing. Distance is
    measured from the label's rendered bounding box, not its anchor, because a
    right-aligned block and a left-aligned one at the same anchor point reach opposite
    ways. `margin` is how much closer the referent must be than the nearest rival, so a
    near-tie also fails.
    """
    fig.canvas.draw()
    inv = fig.axes[0].transData.inverted()
    problems: list[str] = []
    for text, artist, referent in fig._point_labels:
        bb = artist.get_window_extent(fig.canvas.get_renderer())
        (x0, y0), (x1, y1) = inv.transform(((bb.x0, bb.y0), (bb.x1, bb.y1)))

        def gap(mx: float, my: float) -> float:
            dx = max(x0 - mx, 0.0, mx - x1)
            dy = max(y0 - my, 0.0, my - y1)
            return float(np.hypot(dx, dy))

        ranked = sorted((gap(mx, my), n) for n, mx, my in fig._marks)
        own = next(d for d, n in ranked if n == referent)
        rival_d, rival_n = next((d, n) for d, n in ranked if n != referent)
        if own * margin > rival_d:
            problems.append(
                f"{text!r} -> {referent!r} at {own:.2f}, but {rival_n!r} is at {rival_d:.2f}"
            )
    return problems


fig = draw_taxonomy_typology()

# %%
# Check: each label is nearest to the mark it names, and no label prints below the 8 pt floor.
problems = check_proximity(fig)
assert not problems, "label proximity:\n  " + "\n  ".join(problems)
small = [t.get_text() for t in ps.all_texts(fig) if t.get_fontsize() < ps.MIN_PT]
assert not small, f"labels below {ps.MIN_PT} pt: {small}"

# %%
ps.save(fig, FIGURES / "taxonomy_typology.pdf", include_width_in=ps.TEXT_WIDTH_IN)
plt.close(fig)

# %% [markdown]
# ## The hot-hand rate
#
# The exact expected post-streak hit rate $\mathbb{E}[\hat p_k]$ against the sequence length $n$ for
# $k=1,\dots,5$ and $n \le 200$. The cell computes the exact rate with
# `reproduce/hot_hand_rate.py`: a forward recursion over the run of hits capped at $k$, the streak positions so far
# and the hits among them, in which each flip sends half of each state's mass to its hit successor and half to its
# miss successor. One pass to $n = 200$ gives every horizon.

# %%
if str(ROOT / "reproduce") not in sys.path:
    sys.path.insert(0, str(ROOT / "reproduce"))
from hot_hand_rate import post_streak_rate  # noqa: E402

HOT_HAND_N = 200  # the longest sequence the figure draws
exact_rate = {"k": [1, 2, 3, 4, 5], "n": list(range(2, HOT_HAND_N + 1)), "rate": {}}
for k in exact_rate["k"]:
    curve = post_streak_rate(k, HOT_HAND_N)
    exact_rate["rate"][str(k)] = {str(n): curve.get(n) for n in exact_rate["n"]}  # None below n = k + 1
HOT_HAND_YLIM = (0.31, 0.515)

# %%
# Check against the computed rates: exactly 1/2 at n = k+1 and 5/12 at n = k+2, for every k.
for k in (1, 2, 3, 4, 5):
    r = exact_rate["rate"][str(k)]
    ns = [n for n in exact_rate["n"] if n >= k + 1 and r[str(n)] is not None]
    assert ns[0] == k + 1 and abs(r[str(ns[0])] - 0.5) < 1e-12 and abs(r[str(k + 2)] - 5 / 12) < 1e-12


# %%
def draw_hot_hand_exact(ex) -> tuple[plt.Figure, list[float]]:
    ps.use_style()
    W, H = 0.8 * ps.TEXT_WIDTH_IN, 3.35
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.52 / W, 0.44 / H, (W - 0.64) / W, 1.98 / H])
    ks = [1, 2, 3, 4, 5]
    # one sequential scale for the streak length
    cmap, lo, hi = colormaps["viridis"], 0.0, 0.76
    kcol = {k: cmap(v) for k, v in zip(ks, np.linspace(lo, hi, len(ks)), strict=True)}
    ax.axhline(0.5, color=ps.GREY, lw=ps.LW_CONTEXT, ls=ps.LS_REFERENCE, zorder=1, label="_half")
    plotted = []
    for k in ks:
        r = ex["rate"][str(k)]
        ns = np.array([n for n in ex["n"] if n >= k + 1 and r[str(n)] is not None], float)
        ys = np.array([r[str(int(n))] for n in ns])
        ax.plot(ns, ys, color=kcol[k], lw=ps.LW_FOCAL, zorder=3, label=f"_k{k}")
        ax.plot([k + 1], [0.5], ls="", marker="o", ms=4.6, mfc=ps.CANVAS, mec=kcol[k], mew=1.2, zorder=5,
                label="_start")
        ax.plot([k + 2], [5 / 12], ls="", marker="D", ms=4.2, mfc=kcol[k], mec=ps.INK, mew=0.5, zorder=5,
                label="_pseudo")
        plotted += ys.tolist()
    ax.set_xscale("log")
    ax.set_xlim(1.8, 230)
    ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100, 200]))
    ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "200"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(*HOT_HAND_YLIM)
    ax.set_yticks([0.35, 0.40, 0.45, 0.50])
    ax.set_xlabel(r"sequence length $n$ (flips)")
    ps.heading(ax, "", "", r"expected post-streak hit rate $\mathbb{E}[\hat p_k]$")
    k_handles = [Line2D([], [], color=kcol[k], lw=ps.LW_FOCAL, label=f"$k={k}$") for k in ks]
    mark_handles = [
        Line2D([], [], ls="", marker="o", ms=4.6, mfc=ps.CANVAS, mec=ps.INK, mew=1.2, label=r"$n=k+1$: exactly $1/2$"),
        Line2D([], [], ls="", marker="D", ms=4.2, mfc=ps.INK, mec=ps.INK, mew=0.5,
               label=r"$n=k+2$: $5/12$ for every $k$"),
        Line2D([], [], ls=ps.LS_REFERENCE, color=ps.GREY, lw=ps.LW_CONTEXT, label="no bias, $1/2$"),
    ]
    kw = dict(frameon=False, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.0)
    fig.legend(handles=k_handles, loc="upper left", bbox_to_anchor=(0.10 / W, (H - 0.04) / H), ncol=5,
               handlelength=1.6, **kw)
    fig.legend(handles=mark_handles, loc="upper left", bbox_to_anchor=(0.10 / W, (H - 0.21) / H), ncol=2,
               handlelength=1.4, **kw)
    return fig, plotted


fig, plotted = draw_hot_hand_exact(exact_rate)
print("smallest and largest plotted rate:", min(plotted), max(plotted))

# %%
# Check: no plotted value is clipped by the vertical axis.
assert HOT_HAND_YLIM[0] < min(plotted) and max(plotted) < HOT_HAND_YLIM[1], (min(plotted), max(plotted))

# %%
# Print-size check.
check_print_size(fig)

# %%
ps.save(fig, FIGURES / "hot_hand_exact.pdf", include_width_in=0.8 * ps.TEXT_WIDTH_IN)
plt.close(fig)

# %% [markdown]
# ## The overlap staircase
#
# Reads the expectations from the Gaussian arm of `results/overlap_staircase_summary.json`;
# nothing is recomputed. Panel (a) is the Wald e-process at $\lambda=0.1$ and panel (b) its mixture
# over $\lambda\sim\mathcal{N}(0,0.1^2)$. Each shows the log-inflation $\log\mathbb{E}[E_{\tau^\star}]$ from
# choosing the reported time among a class of $k$ stopping times, against $k$, for the disjoint
# looks and the nested first passages, with 95% bootstrap bands, and the $\log k$ a union bound
# would charge (dotted). Every member of both classes is a stopping time, so both take the
# stopping-time blue and are told apart by a filled against an open marker.

# %%
CLASSES = (  # (key, marker, filled?, label)
    ("disjoint_looks", "o", True, "disjoint looks (spread)"),
    ("nested_first_passage", "s", False, "nested levels (redundant)"),
)

overlap = read_json("overlap_staircase_summary.json")


# %%
def draw_overlap_staircase(res) -> plt.Figure:
    ps.use_style()
    b = res["arm_b_gaussian_mc"]
    W, H = ps.TEXT_WIDTH_IN, 2.86
    fig = plt.figure(figsize=(W, H))
    aw, ah = 2.62, 1.72
    axes = [fig.add_axes([0.50 / W, 0.44 / H, aw / W, ah / H]),
            fig.add_axes([3.72 / W, 0.44 / H, aw / W, ah / H])]
    blue = ps.FAMILY_COLOR["stopping"]
    for ax, ename, letter, what in (
        (axes[0], "wald_lam+0.10", "a", r"Wald e-process, $\lambda=0.1$"),
        (axes[1], "normal_mixture_rho0.10", "b", r"mixture over $\lambda\sim\mathcal{N}(0,\,0.1^2)$"),
    ):
        ks_all = sorted({r["k"] for r in b["rows"] if r["k"] >= 2})
        ax.plot(ks_all, [math.log(k) for k in ks_all], ls=ps.LS_REFERENCE, color=ps.GREY, lw=ps.LW_FOCAL,
                zorder=1, label="_union")
        for fam, marker, filled, _lab in CLASSES:
            face = blue if filled else ps.CANVAS
            rows = sorted((r for r in b["rows"] if r["eprocess"] == ename and r["family"] == fam and r["k"] >= 2),
                          key=lambda r: r["k"])
            ks = [r["k"] for r in rows]
            pr = [r["price_log_E_E_taustar"] for r in rows]
            lo = [r["price_ci95"][0] for r in rows]
            hi = [r["price_ci95"][1] for r in rows]
            ax.fill_between(ks, lo, hi, color=blue, alpha=0.25, lw=0, zorder=2)
            ax.plot(ks, pr, marker=marker, ms=4.2, mfc=face, mec=blue, mew=1.0, color=blue, lw=ps.LW_FOCAL,
                    zorder=3, label=f"_{fam}")
        ax.set_xscale("log", base=2)
        ax.set_xlim(1.7, 76)
        ax.xaxis.set_major_locator(FixedLocator(ks_all))
        ax.set_xticklabels([str(k) for k in ks_all])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(-0.08, 4.4)
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_xlabel(r"class size $k$")
        # the star is set beside tau at the first subscript level (5.6 pt on the page); as a
        # subscript of a subscript it would print at 3.9 pt
        ps.heading(ax, letter, what, r"log-inflation $\log\mathbb{E}[E_{\tau{\star}}]$ (nats)")
    # one legend, above both panels, so that nothing plotted sits under it
    handles = [Line2D([], [], marker=m, ms=4.2, mfc=blue if f else ps.CANVAS, mec=blue, mew=1.0, color=blue,
                      lw=ps.LW_FOCAL, label=lab) for _, m, f, lab in CLASSES]
    handles.append(Line2D([], [], ls=ps.LS_REFERENCE, color=ps.GREY, lw=ps.LW_FOCAL, label=r"union bound, $\log k$"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.10 / W, (H - 0.04) / H), ncol=3,
               frameon=False, handlelength=2.2, handletextpad=0.4, columnspacing=1.4, borderaxespad=0.0)
    return fig


fig = draw_overlap_staircase(overlap)

# %%
# Print-size check.
check_print_size(fig)

# %%
ps.save(fig, FIGURES / "overlap_staircase.pdf", include_width_in=ps.TEXT_WIDTH_IN)
plt.close(fig)
