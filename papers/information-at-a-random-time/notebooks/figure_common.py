"""Helpers shared by the figure notebooks, above all by `figures_eval.py`.

Each figure there is drawn in two steps.

  1. A `Collector` reads every value the figure draws from the stored result files in
     `results/`.  The notebook gives the main values also as printed strings, and the
     collector checks that the stored value rounds to its string at the printed precision.
     A printed string that no longer equals its stored value stops the notebook.
  2. The drawing code reads those values through `Values`.

A value derived from stored values by arithmetic (a minimum over a sweep, a ratio to a stored
constant) is listed with its formula.

The visual system is `figure_style`.  The helpers here are the row layout of a dot plot with printed values, which that module does not have, the
enumerated fair walk with a random time's martingale factor, shared by the typology figure and
the animations, and the names of the worked instance's five times, shared by the ledger figure
and the animations.
"""

from __future__ import annotations

import json
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import figure_style as ps

SEP = " > "
MINUS = "−"

_RESULTS: Path | None = None
_CACHE: dict[str, object] = {}


# ------------------------------------------------------------------ stored results
def use_results(folder: Path) -> None:
    """Name the folder of the stored results.  The notebook calls this once."""
    global _RESULTS
    _RESULTS = Path(folder)
    _CACHE.clear()


def artifact(name: str):
    """A stored result file, by its name in `results/`."""
    if name not in _CACHE:
        _CACHE[name] = json.loads((_RESULTS / name).read_text(encoding="utf-8"))
    return _CACHE[name]


def lookup(name: str, key: tuple):
    """The value at a key path inside a stored result file."""
    node = artifact(name)
    for seg in key:
        node = node[seg]
    return node


# ------------------------------------------------------------------ printed precision
def _decimals(printed: str) -> int:
    body = printed.lstrip("+-")
    return len(body.split(".")[1]) if "." in body else 0


def show(value: float, decimals: int, *, plus: bool = False, rule: str = "nearest") -> str:
    """The value at `decimals` places in ASCII ('-0.410', '+0.217').  `nearest` rounds
    half up after removing binary noise at the 12th significant digit, so a stored
    0.06124999999999999 reads 0.0613 as its exact value 0.06125 does; `floor` and
    `ceil` round toward minus and plus infinity (the outward rounding of a range)."""
    d = Decimal(repr(float(f"{value:.12g}")))
    q = Decimal(1).scaleb(-decimals)
    mode = {"nearest": ROUND_HALF_UP, "floor": ROUND_FLOOR, "ceil": ROUND_CEILING}[rule]
    r = d.quantize(q, rounding=mode)
    if r == 0:
        r = abs(r)  # no negative zero
    s = f"{r:.{decimals}f}"
    return ("+" + s) if (plus and not s.startswith("-")) else s


def pretty(s: str) -> str:
    """ASCII number string to the string drawn in a figure (a true minus sign)."""
    return s.replace("-", MINUS)


class Values:
    """Read access to the collected values: v(id) is the number, v.s(id) the string drawn."""

    def __init__(self, values: dict):
        self._v = values

    def __call__(self, vid: str):
        return self._v[vid]["value"]

    def s(self, vid: str) -> str:
        return pretty(self._v[vid]["shown"])

    def ids(self) -> list[str]:
        return list(self._v)


class Collector:
    """Collects the values of one figure, each with its source and the printed cross-check."""

    def __init__(self, figure: str):
        self.figure = figure
        self.values: dict[str, dict] = {}

    def _add(self, vid: str, entry: dict, printed, rule):
        assert vid not in self.values, f"duplicate value id {vid}"
        if printed is not None:
            plus = printed.startswith("+")
            if rule == "integer":  # a count
                shown = str(int(entry["value"]))
                assert shown == f"{entry['value']:g}" or float(entry["value"]).is_integer()
            elif "e" in printed:  # one significant figure in scientific notation, as printed
                mant, exp = f"{entry['value']:.0e}".split("e")
                shown = f"{mant}e{int(exp)}"
            else:
                shown = show(entry["value"], _decimals(printed), plus=plus, rule=rule)
            entry.update({"printed": printed, "shown": shown, "rounding": rule, "match": shown == printed})
        self.values[vid] = entry
        return entry["value"]

    def stored(self, vid: str, name: str, key: tuple, *, printed: str | None = None, rule: str = "nearest"):
        """A value read from a results file, with its printed string, if one is given."""
        v = lookup(name, key)
        return self._add(vid, {"value": v, "source": f"{name} {SEP.join(str(k) for k in key)}"}, printed, rule)

    def derived(self, vid: str, value, formula: str, *, printed: str | None = None, rule: str = "nearest"):
        """A value computed from stored values by the arithmetic that `formula` names."""
        return self._add(vid, {"value": value, "source": formula}, printed, rule)

    def mark_shown(self, vid: str, decimals: int, *, plus: bool = False, rule: str = "nearest") -> None:
        """A value the figure prints without a given string: record the string drawn."""
        e = self.values[vid]
        assert "printed" not in e, vid
        e.update({"shown": show(e["value"], decimals, plus=plus, rule=rule), "rounding": rule, "figure_only": True})

    def finish(self) -> Values:
        """Report the cross-check and stop if a printed string no longer equals its stored value."""
        vals = self.values
        checked = [k for k, e in vals.items() if "printed" in e]
        bad = [k for k in checked if not vals[k]["match"]]
        only = [k for k, e in vals.items() if e.get("figure_only")]
        print(f"{self.figure}: {len(vals)} values, {len(checked)} with a printed value, "
              f"{len(bad)} mismatch(es), {len(only)} printed in the figure only")
        lines = [f"{k}: stored {vals[k]['value']!r} shows {vals[k]['shown']}; printed {vals[k]['printed']} "
                 f"({vals[k]['source']})" for k in bad]
        assert not bad, f"{self.figure}: printed values no longer equal the stored values:\n  " + "\n  ".join(lines)
        return Values(vals)


# ------------------------------------------------------------------ the worked three-step instance
# Its five random times as (label drawn, key of the stored run); the ledger figure and the
# animations draw them under these labels.
INSTANCE_TIMES = [("first-success\n(stopping)", "first-success"),
                  ("argmax", "argmax"),
                  ("randomized\nlook-ahead", "randomized look-ahead"),
                  ("positive-field", "positive-field"),
                  ("late-information\npseudo-stopping", "late-information")]


# ------------------------------------------------------------------ the enumerated fair walk
def walk_factor(horizon: int, rule) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every sign path of the fair walk to `horizon`, a random time on the walk, and the time's
    martingale factor on every path, by exhaustive enumeration.

    `rule` maps the walk (one row per path; column t-1 is the walk at t) to the time on
    each path.  Paths in lexicographic order make each cell of F_t a block, so conditioning
    on F_t is a block mean.  M_t is the product over s <= t of
    P(tau >= s | F_s) / P(tau >= s | F_{s-1}), a factor whose numerator and denominator both
    vanish read as 1.  Returns (walk, tau, factor) with factor[t, i] = M_t on path i,
    t = 0, ..., horizon; every path has probability 2**-horizon.
    """
    n = 1 << horizon
    bits = (np.arange(n)[:, None] >> np.arange(horizon - 1, -1, -1)) & 1
    walk = np.cumsum(np.where(bits == 1, 1, -1), axis=1)
    tau = np.asarray(rule(walk))

    def block_mean(values: np.ndarray, t: int) -> np.ndarray:
        size = 1 << (horizon - t)
        return np.repeat(values.reshape(-1, size).mean(axis=1), size)

    factor = np.ones((horizon + 1, n))
    for t in range(1, horizon + 1):
        survive = (tau >= t).astype(float)
        now, before = block_mean(survive, t), block_mean(survive, t - 1)
        ratio = np.ones(n)
        ratio[before > 0] = now[before > 0] / before[before > 0]
        factor[t] = factor[t - 1] * ratio
    return walk, tau, factor


# ------------------------------------------------------------------ layout helpers
def axes_in(fig, x0: float, y0: float, w: float, h: float):
    """Axes placed in inches from the lower-left corner of the canvas."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


def rows(ax, ys: list[float], labels: list[str] | None, *, xlim: tuple[float, float],
         ylim: tuple[float, float], guides: bool = True):
    """A dot plot's row layout: one row at each y of `ys`, the first on top (`ylim` is
    given bottom first), no y-axis line, and a light guide along each row.  Tick labels
    (the row names) only when `labels`.  A value printed beside a mark on a guided row
    sits above the guide, never on it."""
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels if labels is not None else [""] * len(ys))
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    if guides:
        for y in ys:
            ax.plot([xlim[0], xlim[1]], [y, y], color=ps.ROW_GUIDE, lw=0.6, zorder=0, label="_row")


def section_heading(ax, x_axes: float, y: float, letter: str, what: str = ""):
    """A section heading inside a forest of rows: the bold panel letter, then the content of the rows."""
    tr = ax.get_yaxis_transform()
    let = ps.halo(ax.text(x_axes, y, f"({letter})", transform=tr, ha="left", va="center", fontsize=ps.FS,
                          fontweight="bold", zorder=20))
    if what:
        ps.halo(ax.annotate(what, xy=(1, 0.5), xycoords=let, xytext=(4.0, 0), textcoords="offset points", ha="left",
                            va="center", fontsize=ps.FS_SMALL, annotation_clip=False, zorder=20))


def finish(fig, outdir: Path, name: str, include_width_in: float, **check_kw) -> None:
    """Halo every text mark, run the print-size checks of `figure_style`, save PDF and PNG.
    A failed check stops the notebook."""
    ps.halo_everything(fig)
    problems = ps.check_figure(fig, **check_kw)
    outdir.mkdir(parents=True, exist_ok=True)
    ps.save(fig, outdir / f"{name}.pdf", include_width_in=include_width_in)
    plt.close(fig)
    assert not problems, "print-size check failed:\n  " + "\n  ".join(problems)
    print(f"wrote figures/{name}.pdf and figures/{name}.png")
