"""One visual system for the figures.

The notebooks `figures_main`, `figures_eval`, `figures_ledger` and `webpage_animations`
import their colours, marker shapes, line styles, type sizes and checks from here, so a
colour cannot drift between these figures.

Family colours (Okabe-Ito), used identically in every figure:
    stopping time, first passage        blue        #0072B2
    pseudo-stopping (coin, hazard)      sky blue    #56B4E9
    honest, last visit                  green       #009E73
    last passage                        orange      #E69F00
    look-ahead / interval argmin        purple      #CC79A7
    clairvoyant / argmax                vermillion  #D55E00
The ledger figures take no family colour.  The three ledger terms are one brown in a
lightness series, dark to light in the order the bars stack them, and the post-time
revision is also hatched, so the series survives grayscale and colour-vision deficiency:
    anticipation debt                   dark brown  #613F27
    post-time revision                  mid brown   #9B7459, hatched
    clock alignment                     light brown #D9AD90
The anticipation distance takes yellow #F0E442, the one Okabe-Ito hue no family uses,
always with a black edge, and the pentagon, a marker drawn in no other figure.  A bound
on the debt is a grey dotted reference line, like every reference line.  An import
fails if two meanings share a colour.
Line styles: solid = a reading that converges to the exact value (sufficient grouping,
or a measured quantity); dashed = a reading under a grouping that is not sufficient for
the time; dotted = an exact value or a reference (diagonal, 1/N slope, 1/2 line).

Type: every text mark is at least 8 pt on the page.  Every canvas is authored at its
width on the page, with no tight bounding box, so the placement scale is 1.000 and a size
set here is the size printed.  Axis labels are horizontal, set above
the top of the y-axis (no vertical text).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import re

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

TEXT_WIDTH_IN = 6.5  # article class, one-inch margins on US letter

OI = {
    "blue": "#0072B2", "sky": "#56B4E9", "green": "#009E73", "orange": "#E69F00",
    "purple": "#CC79A7", "vermillion": "#D55E00", "yellow": "#F0E442", "black": "#000000",
}
# Chrome colours.  use_style(theme) resets them; scripts read them at call time as
# ps.INK, ps.CANVAS, ps.GREY, ps.LIGHT_GREY.
INK = "#000000"        # text, axes, marker edges
CANVAS = "#FFFFFF"     # page; also the fill of an open marker and the halo colour
GREY = "#6E6E6E"       # context strokes and reference lines
LIGHT_GREY = "#B8B8B8"
ROW_GUIDE = "#E6E6E6"
THEME = "light"

FAMILY_COLOR = {
    "stopping": OI["blue"],
    "pseudo_stopping": OI["sky"],
    "honest": OI["green"],
    "last_passage": OI["orange"],
    "anticipatory": OI["purple"],
    "clairvoyant": OI["vermillion"],
}
FAMILY_ORDER = ["stopping", "pseudo_stopping", "honest", "last_passage", "anticipatory", "clairvoyant"]

# The ledger figures (figures_ledger.py).  No family colour appears among them, so a colour
# keeps one meaning across the whole figure set.
LEDGER_COLOR = {"debt": "#613F27", "revision": "#9B7459", "alignment": "#D9AD90"}
LEDGER_HATCH = {"debt": "", "revision": "////", "alignment": ""}
DISTANCE_COLOR = OI["yellow"]  # the anticipation distance; drawn only with a black edge
DISTANCE_MARKER = "p"  # the pentagon, drawn in no other figure
_MEANING_INKS = [*FAMILY_COLOR.values(), *LEDGER_COLOR.values(), DISTANCE_COLOR]
assert len({c.upper() for c in _MEANING_INKS}) == len(_MEANING_INKS), "two meanings share a colour"

def rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def lighten(hex_color: str, amount: float) -> str:
    """Mix a colour with white; used only for text inks and fills on a dark canvas."""
    r, g, b = (c + (1.0 - c) * amount for c in rgb(hex_color))
    return "#{:02x}{:02x}{:02x}".format(*(round(255 * v) for v in (r, g, b)))


def darken(hex_color: str, amount: float) -> str:
    """Scale a colour toward black; used only for text inks on a pale tint of the colour."""
    r, g, b = (c * (1.0 - amount) for c in rgb(hex_color))
    return "#{:02x}{:02x}{:02x}".format(*(round(255 * v) for v in (r, g, b)))


LS_SUFFICIENT, LS_INSUFFICIENT, LS_REFERENCE = "-", (0, (4.0, 2.2)), (0, (1.0, 1.8))
LW_FOCAL, LW_CONTEXT = 1.25, 0.8

FS = 8.5  # body text of a figure
FS_SMALL = 8.0  # the smallest size set; subscripts print smaller
MIN_PT = 8.0

HALO_PT = 2.6  # width of the glyph-hugging halo of every text mark


class _HaloStroke(pe.Stroke):
    """The halo alone: the glyph outlines stroked in the canvas colour, not filled."""

    def draw_path(self, renderer, gc, tpath, affine, rgbFace):
        super().draw_path(renderer, gc, tpath, affine, None)


def halo(t: Text) -> Text:
    """Give one text mark its halo, and keep the glyphs REAL TEXT in the PDF.

    matplotlib draws any text with a path effect as outlines, so the usual
    `withStroke` halo leaves nothing for a text extractor to read and no size for a
    text check to measure.  Here the mark is drawn twice by its own draw call:
    first the halo (a canvas-coloured stroke of the outlines), then the text itself
    with no path effect, which the backend writes as text.  A count printed on a
    heatmap cell opts out with `t._no_halo = True` (its contrast colour is enough).
    """
    if getattr(t, "_haloed", False) or getattr(t, "_no_halo", False):
        return t
    t._haloed = True
    cls_draw = type(t).draw
    stroke = [_HaloStroke(linewidth=HALO_PT, foreground=CANVAS)]

    def draw(renderer, _t=t):
        if _t.get_visible() and _t.get_text().strip():
            _t.set_path_effects(stroke)
            cls_draw(_t, renderer)
            _t.set_path_effects([])
        cls_draw(_t, renderer)

    t.draw = draw
    return t

# Text that does not belong in a figure: file names, palette names and run settings.
NOT_FOR_READERS = re.compile(r"\.jsonl?\b|\.py\b|Okabe|viridis|inferno|\bseed\b|replicate", re.IGNORECASE)


def use_style(theme: str = "light") -> None:
    """Set the shared rcParams.  `light` is a white canvas; `dark` is the
    twin for a dark web page: only the chrome flips,
    the family colours are the same on both canvases."""
    global INK, CANVAS, GREY, LIGHT_GREY, ROW_GUIDE, THEME
    dark = theme == "dark"
    THEME = theme
    INK = "#e8e8e8" if dark else "#000000"
    CANVAS = "#0a0a0f" if dark else "#FFFFFF"
    GREY = "#9a9a9a" if dark else "#6E6E6E"
    LIGHT_GREY = "#5a5a5a" if dark else "#B8B8B8"
    ROW_GUIDE = "#2a2a30" if dark else "#E6E6E6"
    plt.rcParams.update({
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK,
        "ytick.color": INK, "figure.facecolor": CANVAS, "axes.facecolor": CANVAS,
        "savefig.facecolor": CANVAS, "legend.facecolor": CANVAS,
        "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
        "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL, "legend.fontsize": FS_SMALL,
        "legend.title_fontsize": FS_SMALL,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "lines.linewidth": LW_FOCAL, "mathtext.fontset": "cm",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": None, "savefig.dpi": 200,
        "figure.dpi": 100, "axes.unicode_minus": True, "legend.framealpha": 1.0,
        "legend.edgecolor": "none", "legend.fancybox": False,
        "svg.fonttype": "none",
    })


def text(ax, x, y, s, *, transform=None, size=FS_SMALL, **kw):
    """A text mark with the glyph-hugging halo of every text mark."""
    kw.setdefault("zorder", 20)
    return halo(ax.text(x, y, s, fontsize=size, transform=transform or ax.transData, **kw))


def heading(ax, letter: str, what: str = "", ylabel: str = "", *, gap_pt: float = 2.5,
            x: float = 0.0) -> list[Text]:
    """Panel heading above the axes, left-aligned at the y-axis: the y-axis quantity set
    horizontally just above the top of the axis (line 2), and above it the bold panel
    letter followed by what the panel shows (line 1)."""
    out = []
    ax_h_in = ax.get_position().height * ax.figure.get_size_inches()[1]
    y0 = 1.0 + gap_pt / 72.0 / ax_h_in
    if ylabel:
        lab = halo(ax.text(x, y0, ylabel, transform=ax.transAxes, ha="left", va="bottom",
                           fontsize=FS_SMALL, zorder=20))
        out.append(lab)
        if not letter and not what:  # a single-panel figure: the axis label alone
            return out
        let = halo(ax.annotate(f"({letter})", xy=(0, 1), xycoords=lab, xytext=(0, 2.0),
                               textcoords="offset points", ha="left", va="bottom", fontsize=FS,
                               fontweight="bold", annotation_clip=False, zorder=20))
    else:
        let = halo(ax.text(x, y0, f"({letter})", transform=ax.transAxes, ha="left", va="bottom", fontsize=FS,
                           fontweight="bold", zorder=20))
    out.append(let)
    if what:
        out.append(halo(ax.annotate(what, xy=(1, 0), xycoords=let, xytext=(4.0, 0), textcoords="offset points",
                                    ha="left", va="bottom", fontsize=FS, annotation_clip=False, zorder=20)))
    return out


def all_texts(fig) -> list[Text]:
    return [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()
            and t.get_figure() is fig]


def halo_everything(fig) -> None:
    """Give every text mark in the figure its halo, tick labels and legend entries
    included.  The figure is drawn once first, so that every tick label exists."""
    fig.canvas.draw()
    for t in all_texts(fig):
        halo(t)


def _bbox(t, renderer):
    return t.get_window_extent(renderer)


def check_figure(fig, *, allow_overlap: tuple[tuple[str, str], ...] = (),
                 lines_may_cross: tuple[str, ...] = (), ignore_line_labels: tuple[str, ...] = ()) -> list[str]:
    """Mechanical print-size checks, run on the drawn figure before saving.

    1. every text mark is at least MIN_PT points (the size printed, scale 1.0);
    2. every text mark lies inside the canvas (nothing clipped at the edge);
    3. no two text marks overlap;
    4. no plotted line, marker, error bar or axis spine touches a text mark;
    5. no bar sits under a text mark, and no framed legend sits on a plotted line;
    6. no text mark shows a file name, a palette name or a run setting.
    Returns a list of problems; an empty list is a pass.  No check here sees a mark that
    hides another mark.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    texts = all_texts(fig)
    problems = []
    for t in texts:
        if t.get_fontsize() < MIN_PT - 1e-9:
            problems.append(f"font {t.get_fontsize():.2f} pt < {MIN_PT}: {t.get_text()!r}")
        b = _bbox(t, r)
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > W + 0.5 or b.y1 > H + 0.5:
            problems.append(f"outside canvas: {t.get_text()!r} {b}")
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = texts[i], texts[j]
            pair = (a.get_text(), b.get_text())
            if pair in allow_overlap or pair[::-1] in allow_overlap:
                continue
            ba, bb = _bbox(a, r), _bbox(b, r)
            ox = min(ba.x1, bb.x1) - max(ba.x0, bb.x0)
            oy = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)
            if ox > 0.5 and oy > 0.5:
                problems.append(f"text overlap: {a.get_text()!r} x {b.get_text()!r}")
    for t in texts:
        if NOT_FOR_READERS.search(t.get_text()):
            problems.append(f"file name, palette name or run setting in a figure: {t.get_text()!r}")
    px_per_pt = fig.dpi / 72.0
    # lines through text: sample every Line2D (and collection segments) densely in display space;
    # each sampled point has the half-width of its stroke or marker
    paths = []
    legends = [leg for axx in fig.axes for leg in [axx.get_legend()] if leg] + list(fig.legends)
    in_legend = {id(a) for leg in legends for a in leg.findobj(Line2D)}  # a legend's own handles
    for ln in fig.findobj(Line2D):
        if not ln.get_visible() or ln.get_label() in lines_may_cross or id(ln) in in_legend:
            continue
        ax = ln.axes
        if ax is None:
            continue
        xy = ln.get_xydata()
        if xy is None or len(xy) == 0:
            continue
        disp = ln.get_transform().transform(np.asarray(xy, float))
        disp = disp[np.all(np.isfinite(disp), axis=1)]
        if len(disp) == 0:
            continue
        clip = ax.bbox
        has_marker = ln.get_marker() not in (None, "None", "none", "", " ")
        if len(disp) == 1 or ln.get_linestyle() in ("None", "none", "", " "):
            pts = disp
        else:
            pts = np.concatenate([np.linspace(disp[k], disp[k + 1], 60) for k in range(len(disp) - 1)])
        inside = (pts[:, 0] >= clip.x0 - 1) & (pts[:, 0] <= clip.x1 + 1) & (pts[:, 1] >= clip.y0 - 1) & (pts[:, 1] <= clip.y1 + 1)
        if not ln.get_clip_on():
            inside[:] = True
        paths.append((ln, pts[inside], 0.5 * ln.get_linewidth() * px_per_pt))
        if has_marker:  # the marker is a disc of radius ms/2 around each data point
            mk = disp[(disp[:, 0] >= clip.x0 - 1) & (disp[:, 0] <= clip.x1 + 1) & (disp[:, 1] >= clip.y0 - 1) & (disp[:, 1] <= clip.y1 + 1)] if ln.get_clip_on() else disp
            paths.append((ln, mk, 0.5 * ln.get_markersize() * px_per_pt))
    for axx in fig.axes:  # the axis spines count as strokes a label must not sit on
        for name, sp in axx.spines.items():
            if not sp.get_visible():
                continue
            verts = sp.get_transform().transform(np.asarray(sp.get_path().vertices, float))
            verts = verts[np.all(np.isfinite(verts), axis=1)]
            if len(verts) >= 2:
                pts = np.concatenate([np.linspace(verts[k], verts[k + 1], 200) for k in range(len(verts) - 1)])
                sp.set_label(f"spine:{name}")
                paths.append((sp, pts, 0.5 * sp.get_linewidth() * px_per_pt))
    from matplotlib.collections import LineCollection
    for lc in fig.findobj(LineCollection):
        if not lc.get_visible() or lc.axes is None or lc.get_label() in lines_may_cross:
            continue
        for seg in lc.get_segments():
            seg = np.asarray(seg, float)
            if len(seg) < 2:
                continue
            disp = lc.get_transform().transform(seg)
            pts = np.concatenate([np.linspace(disp[k], disp[k + 1], 40) for k in range(len(disp) - 1)])
            paths.append((lc, pts, 0.5 * float(np.max(lc.get_linewidth())) * px_per_pt))
    for t in texts:
        if t.get_text() in ignore_line_labels:
            continue
        b = _bbox(t, r)
        # a legend's own handles sit beside its texts, never on them: skip legend texts
        if any(t in leg.get_texts() for axx in fig.axes for leg in [axx.get_legend()] if leg) or \
           any(t in leg.get_texts() for leg in fig.legends):
            continue
        if getattr(t, "_on_cell", False):  # a count printed on its own heatmap cell
            continue
        for artist, pts, rad in paths:
            if len(pts) == 0:
                continue
            m = rad - 0.8  # the text box has about a pixel of padding around the glyphs
            hit = (pts[:, 0] > b.x0 - m) & (pts[:, 0] < b.x1 + m) & (pts[:, 1] > b.y0 - m) & (pts[:, 1] < b.y1 + m)
            if hit.any():
                lab = artist.get_label() if hasattr(artist, "get_label") else type(artist).__name__
                problems.append(f"stroke or marker {lab!r} touches text {t.get_text()!r}")
                break
        for axx in fig.axes:  # bars under a label
            for patch in axx.patches:
                if not isinstance(patch, Rectangle) or not patch.get_visible():
                    continue
                pb = patch.get_window_extent(r)
                if pb.width < 0.5 or pb.height < 0.5:
                    continue
                if min(pb.x1, b.x1) - max(pb.x0, b.x0) > 0.8 and min(pb.y1, b.y1) - max(pb.y0, b.y0) > 0.8:
                    problems.append(f"bar under text {t.get_text()!r}")
                    break
    for axx in fig.axes:  # a framed (opaque) legend must not sit on a plotted stroke of its axes
        leg = axx.get_legend()
        if leg is None or not leg.get_frame_on():
            continue
        lb = leg.get_window_extent(r)
        for artist, pts, rad in paths:
            if len(pts) == 0 or getattr(artist, "axes", None) is not axx or isinstance(artist, type(axx.spines["left"])):
                continue
            hit = (pts[:, 0] > lb.x0 - rad) & (pts[:, 0] < lb.x1 + rad) & (pts[:, 1] > lb.y0 - rad) & (pts[:, 1] < lb.y1 + rad)
            if hit.any():
                lab = artist.get_label() if hasattr(artist, "get_label") else type(artist).__name__
                problems.append(f"legend frame covers {lab!r}")
                break
    return problems


def save(fig, out: Path, *, include_width_in: float) -> None:
    """Light theme: the vector PDF and a 200-dpi PNG preview.  Dark theme: only
    <name>_dark.png.  The canvas must be exactly the include width, so the placement
    scale on the page is 1.000."""
    w, _ = fig.get_size_inches()
    assert abs(w - include_width_in) < 1e-9, f"canvas {w} in != include width {include_width_in} in"
    if THEME == "dark":
        fig.savefig(out.with_name(out.stem + "_dark.png"), dpi=200, facecolor=CANVAS)
        return
    fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out.with_suffix(".png"), dpi=200)
