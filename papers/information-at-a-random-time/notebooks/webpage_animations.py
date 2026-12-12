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
# # Two animations
#
# This notebook draws two animations for a webpage. Each shows over time the content of a static
# figure of this folder, the typology figure and the ledger of the three-step instance.
#
# | Output | Content |
# |---|---|
# | `figures/martingale_factor_evolution.gif` | the martingale factor $M_t$ of the stopping time $\sigma$ and of the argmax time on the fair walk at horizon 8, two of the instances of the typology figure |
# | `figures/information_at_the_time.gif` | for each of the five times of the three-step instance, the information about the time reached by its arrival and the information added after the time |
#
# The notebook checks each statement of an animation, and a failed check stops the notebook. Every colour is read from the constants of the
# static figures in `figure_style`: the family colours, the reference grey, and the ledger-term
# colours with the hatch of the post-time revision. A change of palette there reaches both
# animations.
#
# The walk is enumerated by `figure_common.walk_factor`, the enumeration behind the typology
# figure's debts. The instance's density field comes from `reproduce/worked_instance_field.py` in
# exact rational arithmetic, and is checked against the stored ledger in
# `results/worked_instance_ledger.json`.
#
# It needs numpy, matplotlib and Pillow, each pinned in `requirements.txt` (the GIF bytes depend on
# Pillow's palette quantizer), runs on a CPU in seconds, and touches no network.

# %%
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import figure_style as ps  # the shared visual system of the figures; it selects the Agg backend

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import same_color
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

import figure_common as fc

try:  # the folder root, one level above this notebook
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # a notebook kernel defines no __file__; its working directory is notebooks/
    ROOT = Path.cwd().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "reproduce"))
from worked_instance_field import T as INSTANCE_T  # noqa: E402
from worked_instance_field import TIMES, fields, joint_law  # noqa: E402

# The canvas is drawn for a webpage embed 640 pixels wide and rendered at twice that width for
# high-density screens. Type sizes are those of `figure_style` on a 5.5-inch canvas, so the
# smallest text is about 13 pixels high at the embed width.
EMBED_PX = 640
CANVAS_IN = 5.5
DPI = 2 * EMBED_PX / CANVAS_IN
MAX_FRAMES, MAX_LOOP_S = 30, 15.0
TOL = 1e-12


def read_json(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def check(ok: bool, what: str) -> None:
    """One build-time check: print the result, and stop the notebook on a failure."""
    print(("pass  " if ok else "FAIL  ") + what)
    if not ok:
        raise AssertionError(what)


def render(fig) -> Image.Image:
    """The drawn canvas as an RGB image, after the print-size checks of `figure_style`."""
    ps.halo_everything(fig)
    problems = ps.check_figure(fig)
    if problems:
        raise AssertionError("print-size check failed:\n  " + "\n  ".join(problems))
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


def rgb255(colour: str) -> tuple[int, int, int]:
    return tuple(round(255 * v) for v in ps.rgb(colour))


def write_gif(frames: list[Image.Image], durations_ms: list[int], path: Path, anchors: list[str]) -> None:
    """One palette for every frame, with no dithering, so a colour is the same pixel value in every
    frame. The palette is the median cut of the last and fullest frame, with the entry nearest to
    each anchor colour (the canvas, the ink and every drawn colour) set to that colour exactly, so
    the canvas stays the canvas and a mark drawn at full opacity keeps its exact colour. The loop
    repeats forever."""
    base = frames[-1].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    pal = np.array(base.getpalette(), dtype=float).reshape(-1, 3)
    taken: set[int] = set()
    for colour in dict.fromkeys(anchors):
        dist = np.sum((pal - np.array(rgb255(colour), dtype=float)) ** 2, axis=1)
        dist[list(taken)] = np.inf
        j = int(np.argmin(dist))
        pal[j] = rgb255(colour)
        taken.add(j)
    quantized = [nearest_in_palette(f, pal) for f in frames]
    quantized[0].save(path, save_all=True, append_images=quantized[1:], duration=durations_ms, loop=0,
                      disposal=1)


def nearest_in_palette(frame: Image.Image, pal: np.ndarray) -> Image.Image:
    """Each pixel mapped to its nearest palette entry, computed exactly (Pillow's own palette
    lookup works on a reduced colour cube, which can move even an exact palette colour)."""
    arr = np.asarray(frame, dtype=np.int64)
    packed = (arr[..., 0] << 16) | (arr[..., 1] << 8) | arr[..., 2]
    unique, inverse = np.unique(packed.ravel(), return_inverse=True)
    rgb = np.stack([(unique >> 16) & 255, (unique >> 8) & 255, unique & 255], axis=1).astype(float)
    index = np.argmin(((rgb[:, None, :] - pal[None, :, :]) ** 2).sum(axis=2), axis=1).astype(np.uint8)
    out = Image.frombytes("P", frame.size, index[inverse.ravel()].tobytes())
    out.putpalette([int(v) for v in pal.ravel()])
    return out


def read_back(path: Path) -> dict:
    """Frame count, loop length, size and the colours of the last frame, as written in the file."""
    with Image.open(path) as im:
        durations = []
        for k in range(im.n_frames):
            im.seek(k)
            durations.append(int(im.info.get("duration", 0)))
        last = im.convert("RGB")
        colours = {c for _, c in last.getcolors(maxcolors=1 << 20)}
        return {"frames": len(durations), "durations_ms": durations, "loop_s": sum(durations) / 1000.0,
                "size_px": list(im.size), "loops_forever": im.info.get("loop") == 0,
                "bytes": path.stat().st_size, "_last_frame_colours": colours}


def embed_text_px(fig) -> float:
    """Height in pixels of the smallest text mark when the canvas is shown at the embed width."""
    smallest = min(t.get_fontsize() for t in ps.all_texts(fig))
    return smallest / 72.0 * EMBED_PX / CANVAS_IN


def check_written(path: Path, n_frames: int, solid: list[str]) -> dict:
    """Read the written file back: its frame count and loop length, and that every colour drawn at
    full opacity (`solid`) is present exactly in its last frame."""
    back = read_back(path)
    check(back["frames"] == n_frames and back["frames"] <= MAX_FRAMES and back["loop_s"] <= MAX_LOOP_S
          and back["loops_forever"],
          f"read back from {path.name}: {back['frames']} frames (drawn {n_frames}, at most {MAX_FRAMES}), "
          f"a loop of {back['loop_s']:.1f} s (at most {MAX_LOOP_S:g} s), {back['size_px'][0]} x {back['size_px'][1]} px")
    present = back.pop("_last_frame_colours")
    missing = [c for c in solid if rgb255(c) not in present]
    check(not missing, f"read back from {path.name}: the colours {', '.join(solid)} are present exactly in the "
                       f"last frame" + (f"; missing {missing}" if missing else ""))
    return back


def suffix(theme: str) -> str:
    return "" if theme == "light" else f"_{theme}"


# %% [markdown]
# ## The martingale factor of a stopping time and of the argmax time
#
# The animation takes two of the times that the typology figure draws on the fair walk at horizon 8,
# with all 256 sign paths enumerated: the stopping time $\sigma$, the first passage to 1 (the horizon on the paths that never
# reach 1), and the argmax time, the last maximizer over $\{1, \dots, 8\}$. It draws the
# martingale factor $M_t$ of each, one line per distinct trajectory, with an opacity that grows with
# the number of paths on the trajectory, and adds one step of $t$ per frame. The factor of $\sigma$ stays
# at 1, as for every pseudo-stopping time. The factor of the argmax time fans out, since the argmax
# depends on the steps after $t$.
#
# The notebook checks six things, the fifth on the written file: (i) $|M_t - 1| < 10^{-12}$ on every path
# and every $t$ for $\sigma$; (ii) the spread of $M$ for the argmax time exceeds 0.5; (iii) $|E[M_t] - 1| < 10^{-12}$
# at every $t$ for both times; (iv) the argmax time's debt $E[\log M_\tau]$ equals the value stored for the
# typology figure within $10^{-12}$; (v) the written file has at most 30 frames and a loop of at most
# 15 seconds, read back from the file; (vi) the drawn line colours are the family colours of the
# stopping time and the argmax.

# %%
WALK_HORIZON = 8  # the fair walk of the typology figure


def sigma_rule(walk: np.ndarray) -> np.ndarray:
    """The first passage to 1, the horizon on the paths that never reach 1."""
    horizon = walk.shape[1]
    return np.where((walk == 1).any(axis=1), (walk == 1).argmax(axis=1) + 1, horizon)


def argmax_rule(walk: np.ndarray) -> np.ndarray:
    """The last maximizer of the walk over {1, ..., horizon}."""
    horizon = walk.shape[1]
    return horizon - np.argmax(walk[:, ::-1], axis=1)


def distinct_trajectories(factor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One row per distinct trajectory of the factor (as computed, from its first path), and the
    number of paths on each."""
    _, first, counts = np.unique(np.round(factor.T, 12), axis=0, return_index=True, return_counts=True)
    return factor.T[first], counts


def animate_martingale_factor(theme: str = "light") -> dict:
    ps.use_style(theme)
    c_stop, c_argmax = ps.FAMILY_COLOR["stopping"], ps.FAMILY_COLOR["clairvoyant"]
    horizon = WALK_HORIZON
    _, tau_s, m_s = fc.walk_factor(horizon, sigma_rule)
    _, tau_a, m_a = fc.walk_factor(horizon, argmax_rule)
    n_paths = tau_a.size

    dev = float(np.max(np.abs(m_s - 1.0)))
    check(dev < TOL, f"(i) sigma: max over paths and t of |M_t - 1| = {dev:.1e} < {TOL:g}")
    spread = float(m_a.max() - m_a.min())
    check(spread > 0.5, f"(ii) argmax time: spread of M over paths and t = {spread:.4f} > 0.5")
    mean_dev = max(float(np.max(np.abs(m.mean(axis=1) - 1.0))) for m in (m_s, m_a))
    check(mean_dev < TOL, f"(iii) both times: max over t of |E[M_t] - 1| = {mean_dev:.1e} < {TOL:g}")
    debt = float(np.mean(np.log(m_a[tau_a, np.arange(n_paths)])))
    stored = read_json("numbers_main.json")["fair_walk_typology"]["argmax"]
    check(abs(debt - stored) < TOL,
          f"(iv) argmax time: debt {debt!r} against the stored {stored!r} (typology figure), "
          f"|difference| = {abs(debt - stored):.1e} < {TOL:g}")

    height = 3.2
    fig = plt.figure(figsize=(CANVAS_IN, height), dpi=DPI)
    ax_s = fc.axes_in(fig, 0.50, 0.52, 2.25, 1.86)
    ax_a = fig.add_axes([3.05 / CANVAS_IN, 0.52 / height, 2.25 / CANVAS_IN, 1.86 / height], sharey=ax_s)
    top = math.ceil(max(float(m_a.max()), 1.0)) + 0.3
    ts = np.arange(horizon + 1)
    panels = []
    for ax, m, colour in ((ax_s, m_s, c_stop), (ax_a, m_a, c_argmax)):
        rows, counts = distinct_trajectories(m)
        lines = []
        for vals, count in zip(rows, counts, strict=True):
            alpha = 0.25 + 0.75 * math.sqrt(count / n_paths)  # a line all paths follow is opaque
            (ln,) = ax.plot([], [], color=colour, lw=ps.LW_CONTEXT, alpha=alpha, solid_capstyle="round",
                            label="_path", zorder=3)
            lines.append((ln, vals))
        ax.axhline(1.0, color=ps.GREY, lw=ps.LW_CONTEXT, ls=ps.LS_REFERENCE, zorder=1, label="_reference")
        ax.plot([0], [1.0], ls="", marker="o", ms=3.5, color=colour, label="_start", zorder=4)  # M_0 = 1
        ax.set_xlim(-0.25, horizon + 0.25)
        ax.set_ylim(-0.3, top)
        ax.set_xticks(range(0, horizon + 1, 2))
        ax.set_xlabel("time $t$")
        panels.append(lines)
    ax_s.set_yticks([0, 1, 2, 4, 6, 8])
    ax_a.tick_params(axis="y", labelleft=False)
    ps.heading(ax_s, "a", r"stopping time $\sigma$:  $M \equiv 1$", ylabel=r"martingale factor $M_t$")
    ps.heading(ax_a, "b", r"argmax time:  $M \nequiv 1$", ylabel=" ")
    caption = ps.halo(fig.text(0.5, 1.0 - 0.10 / height, "", ha="center", va="top", fontsize=ps.FS))

    colours_ok = (all(same_color(ln.get_color(), c_stop) for ln in ax_s.get_lines()
                      if ln.get_label() in ("_path", "_start"))
                  and all(same_color(ln.get_color(), c_argmax) for ln in ax_a.get_lines()
                          if ln.get_label() in ("_path", "_start"))
                  and all(same_color(ln.get_color(), ps.GREY) for ax in (ax_s, ax_a) for ln in ax.get_lines()
                          if ln.get_label() == "_reference"))
    check(colours_ok, f"(vi) drawn colours: sigma {c_stop} = FAMILY_COLOR['stopping'], argmax {c_argmax} = "
                      f"FAMILY_COLOR['clairvoyant'], reference line {ps.GREY} = GREY")

    frames, durations = [], []
    for k in range(horizon + 1):
        for lines in panels:
            for ln, vals in lines:
                ln.set_data(ts[: k + 1], vals[: k + 1])
        if k == 0:
            caption.set_text(r"Both factors start at $M_0 = 1$")
        elif k < horizon:
            caption.set_text(rf"$t = {k}$: the factor of the stopping time is still 1")
        else:
            caption.set_text(r"$M \equiv 1$ at every step on the left; on the right $M$ fans out across the paths")
        frames.append(render(fig))
        durations.append(500 if k < horizon else 4500)
    text_px = embed_text_px(fig)
    plt.close(fig)

    out = FIGURES / f"martingale_factor_evolution{suffix(theme)}.gif"
    write_gif(frames, durations, out, anchors=[ps.CANVAS, ps.INK, ps.GREY, c_stop, c_argmax])
    back = check_written(out, len(frames), solid=[ps.CANVAS, ps.INK, ps.GREY, c_stop])
    print(f"wrote figures/{out.name}: {back['bytes'] / 1024:.0f} KiB; smallest text {text_px:.1f} px at a "
          f"{EMBED_PX}-px embed")
    return {"file": out.name, "argmax_debt": debt, "argmax_spread": spread, "sigma_max_dev": dev,
            "mean_max_dev": mean_dev, "embed_text_px": text_px, **back}


# %%
martingale_factor = animate_martingale_factor()

# %% [markdown]
# ## The information about a time, split at its arrival
#
# The three-step instance of the paper's section "Five enumerated times" (three fair signs, an independent uniform
# draw from $\{0,1,2,3\}$, 32 atoms) has five random times. On every atom with $\tau = \theta$ the density field
# gives the path $t \mapsto \log \alpha_t(\theta)/\alpha_0(\theta)$, $t = 0, \dots, 3$, kept finite by the field's
# positivity on $\{\tau = \theta\}$. At $t = \tau$ the path has reached the part available at the time's
# arrival, and its mean over the atoms is the anticipation debt plus the clock alignment. From $\tau$
# to the horizon the path adds the post-time revision, and its mean at the horizon is the mutual
# information $I(\tau; \mathcal{F}_3)$. Each frame adds one step of $t$. The last two frames fill each time's
# bar, first with the part reached by the time and then with the part added after the time.
#
# The bars and the printed values are the stored ledger, the values of `figures/instance_ledger.pdf`.
# The animation prints the split at the time and the total at the horizon, and no mean of the paths
# at any other step.
#
# The notebook checks, for each of the five times and within $10^{-12}$ of the stored ledger: the mean of the path at $t = \tau$ equals the debt plus the alignment; the mean
# increment from $\tau$ to the horizon equals the revision; the mean at the horizon equals the mutual
# information. In exact arithmetic it checks that the stopping time's part after the time is 0 on
# every atom, and that the late-information time's part by the time is 0 on every atom. It also
# checks that every logarithm is finite, that the drawn colours are the ledger-term colours of
# `figure_style`, and the written file's frames and loop length.

# %%
def ledger_constants() -> dict:
    """The ledger-term colours and hatches, from `figure_style` (`LEDGER_COLOR`, `LEDGER_HATCH`), and the
    labels and keys of the five times, from `figure_common` (`INSTANCE_TIMES`): the constants the ledger
    figures read, so the animation follows any change made there."""
    return {"COLORS": dict(ps.LEDGER_COLOR), "HATCH": dict(ps.LEDGER_HATCH), "INSTANCE_TIMES": list(fc.INSTANCE_TIMES)}


STOPPING_KEY, LATE_KEY = "first-success", "late-information"


def diagonal_paths(tau) -> list[tuple[int, Fraction, list[Fraction]]]:
    """Per atom of positive mass with tau = theta: theta, the atom's probability, and the exact ratios
    alpha_t(theta) / alpha_0(theta) on its path for t = 0, ..., T."""
    law = joint_law(tau)
    fld = fields(law)
    out = []
    for (c, th), w in sorted(law.items()):
        a0 = fld[(0, (), th)]
        out.append((th, w, [fld[(t, c[:t], th)] / a0 for t in range(INSTANCE_T + 1)]))
    return out


def animate_information_at_the_time(theme: str = "light") -> dict:
    ps.use_style(theme)
    consts = ledger_constants()
    colors, names = consts["COLORS"], consts["INSTANCE_TIMES"]
    c_debt, c_align, c_rev = colors["debt"], colors["alignment"], colors["revision"]
    h_rev = consts["HATCH"]["revision"] or None  # the revision is hatched, as in the ledger figures
    stored = read_json("worked_instance_ledger.json")["times"]
    T = INSTANCE_T

    rows = []
    for label, key in names:
        paths = diagonal_paths(TIMES[key])
        check(all(r > 0 for _, _, ratios in paths for r in ratios),
              f"{key}: alpha_t(tau) > 0 on every atom and every t, so every logarithm is finite")
        at_time = sum(float(w) * math.log(ratios[th]) for th, w, ratios in paths)
        after = sum(float(w) * math.log(ratios[T] / ratios[th]) for th, w, ratios in paths)
        total = sum(float(w) * math.log(ratios[T]) for th, w, ratios in paths)
        s = stored[key]
        check(abs(at_time - (s["debt"] + s["alignment"])) < TOL,
              f"{key}: mean at t = tau {at_time:.15f} = debt + alignment {s['debt'] + s['alignment']:.15f}")
        check(abs(after - s["revision"]) < TOL,
              f"{key}: mean increment from tau to T {after:.15f} = revision {s['revision']:.15f}")
        check(abs(total - s["mi"]) < TOL, f"{key}: mean at T {total:.15f} = mutual information {s['mi']:.15f}")
        if key == STOPPING_KEY:
            check(all(ratios[T] == ratios[th] for th, _, ratios in paths),
                  f"{key} (the stopping time): alpha_T(tau) = alpha_tau(tau) exactly on every atom, "
                  "so its part after the time is 0")
        if key == LATE_KEY:
            check(all(ratios[th] == 1 for th, _, ratios in paths),
                  f"{key} (the late-information time): alpha_tau(tau) = alpha_0(tau) exactly on every atom, "
                  "so its part by the time is 0")
        groups: dict[tuple, Fraction] = {}
        for th, w, ratios in paths:
            groups[(th, tuple(ratios))] = groups.get((th, tuple(ratios)), Fraction(0)) + w
        rows.append({"label": label, "key": key, "stored": s,
                     "groups": [(th, float(w), [math.log(r) for r in ratios]) for (th, ratios), w in groups.items()]})

    n_rows = len(rows)
    row_h, top_h, bottom_h = 0.74, 0.62, 0.95
    height = top_h + n_rows * row_h + bottom_h
    fig = plt.figure(figsize=(CANVAS_IN, height), dpi=DPI)
    x_traj, w_traj, x_bar, w_bar = 1.25, 1.45, 3.00, 2.35
    y_lo, y_hi = -0.85, 1.6
    bar_max = 1.12
    casing = 1.6  # points by which a line after the time is wider than a line before it
    drawn = []
    for i, row in enumerate(rows):
        y0 = bottom_h + (n_rows - 1 - i) * row_h
        ax = fc.axes_in(fig, x_traj, y0 + 0.08, w_traj, row_h - 0.20)
        bx = fc.axes_in(fig, x_bar, y0 + 0.08, w_bar, row_h - 0.20)
        ps.halo(fig.text(0.08 / CANVAS_IN, (y0 + 0.08 + (row_h - 0.20) / 2) / height, row["label"], ha="left",
                         va="center", fontsize=ps.FS_SMALL))
        ax.axhline(0.0, color=ps.GREY, lw=ps.LW_CONTEXT, ls=ps.LS_REFERENCE, zorder=1, label="_reference")
        ax.set_xlim(-0.2, T + 0.2)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xticks(range(T + 1))
        ax.set_yticks([0, 1])
        last = i == n_rows - 1
        ax.tick_params(axis="x", labelbottom=last)
        if last:
            ax.set_xlabel("$t$", labelpad=1.0)
        pre, post, marks = [], [], []
        for th, w, logs in row["groups"]:
            lw = 0.6 + 2.4 * w
            # a line after the time is a wider casing drawn under every line before the time, so a segment that
            # both share shows a black core in a brown casing
            (lp,) = ax.plot([], [], color=ps.INK, lw=lw, solid_capstyle="round", label="_before", zorder=4)
            (lq,) = ax.plot([], [], color=c_rev, lw=lw + casing, solid_capstyle="round", label="_after",
                            zorder=3)
            (lm,) = ax.plot([], [], ls="", marker="o", ms=3.0 + 6.0 * w, color=ps.INK,
                            markeredgecolor=ps.CANVAS, markeredgewidth=0.5, label="_time", zorder=5)
            pre.append((lp, th, logs))
            post.append((lq, th, logs))
            marks.append((lm, th, logs))
        bx.set_xlim(0, bar_max)
        bx.set_ylim(-1.0, 1.0)
        bx.spines["left"].set_visible(False)
        bx.set_yticks([])
        if last:
            bx.set_xticks([0, 0.5, 1.0])
            bx.set_xticklabels(["0", "0.5", "1"])
            bx.set_xlabel("nats", labelpad=1.0)
        else:
            bx.spines["bottom"].set_visible(False)
            bx.set_xticks([])
        s = row["stored"]
        y_bar, h_bar = 0.42, 0.62
        split = s["debt"] + s["alignment"]
        segs = {
            "debt": bx.barh(y_bar, s["debt"], left=0.0, height=h_bar, color=c_debt, edgecolor=ps.CANVAS,
                            linewidth=0.5)[0],
            "alignment": bx.barh(y_bar, s["alignment"], left=s["debt"], height=h_bar, color=c_align,
                                 edgecolor=ps.CANVAS, linewidth=0.5)[0],
            "revision": bx.barh(y_bar, s["revision"], left=split, height=h_bar, color=c_rev, edgecolor=ps.CANVAS,
                                linewidth=0.5, hatch=h_rev)[0],
        }
        (tick,) = bx.plot([split, split], [y_bar - 0.48, y_bar + 0.48], color=ps.INK, lw=0.9, label="_split",
                          zorder=6, solid_capstyle="butt")
        value = ps.text(bx, 0.0, -0.52, "", ha="left", va="center", size=ps.FS_SMALL)
        drawn.append({"pre": pre, "post": post, "marks": marks, "segs": segs, "tick": tick, "value": value,
                      "stored": s})

    for ax, head in ((fig.axes[0], r"$\log\,\alpha_t(\tau)/\alpha_0(\tau)$ on each atom"),
                     (fig.axes[1], "by the time, then after the time")):
        ps.halo(ax.annotate(head, xy=(0, 1), xycoords="axes fraction", xytext=(0, 3.0), textcoords="offset points",
                            ha="left", va="bottom", fontsize=ps.FS_SMALL, annotation_clip=False, zorder=20))
    caption = ps.halo(fig.text(0.5, 1.0 - 0.10 / height, "", ha="center", va="top", fontsize=ps.FS))
    handles = [Line2D([], [], color=ps.INK, lw=1.2, label="before the time"),
               Line2D([], [], color=c_rev, lw=1.2 + casing, label="after the time"),
               Line2D([], [], ls="", marker="o", ms=5.0, color=ps.INK, markeredgecolor=ps.CANVAS,
                      label=r"the time $\tau$"),
               Patch(color=c_debt, label="anticipation debt"),
               Patch(color=c_align, label="clock alignment"),
               Patch(facecolor=c_rev, edgecolor=ps.CANVAS, hatch=h_rev, label="post-time revision")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0),
               columnspacing=1.4, handlelength=1.6, borderaxespad=0.15)

    def show(k: int) -> None:
        t_now = min(k, T)
        for d in drawn:
            for ln, th, logs in d["pre"]:
                upto = min(t_now, th)
                ln.set_data(range(upto + 1), logs[: upto + 1])
            for ln, th, logs in d["post"]:
                if t_now > th:
                    ln.set_data(range(th, t_now + 1), logs[th: t_now + 1])
                else:
                    ln.set_data([], [])
            for ln, th, logs in d["marks"]:
                if t_now >= th:
                    ln.set_data([th], [logs[th]])
                else:
                    ln.set_data([], [])
            s = d["stored"]
            d["segs"]["debt"].set_visible(k >= T + 1)
            d["segs"]["alignment"].set_visible(k >= T + 1)
            d["segs"]["revision"].set_visible(k >= T + 2)
            d["tick"].set_visible(k >= T + 1)
            if k == T + 1:
                d["value"].set_text(f"{s['debt']:.3f} + {s['alignment']:.3f}")
            elif k >= T + 2:
                d["value"].set_text(f"{s['debt']:.3f} + {s['alignment']:.3f}, then {s['revision']:.3f}"
                                    f"  =  {s['mi']:.3f}")
            else:
                d["value"].set_text("")
        if k == 0:
            caption.set_text(r"$t = 0$: no sign seen yet, so every line starts at 0")
        elif k < T:
            caption.set_text(rf"$t = {k}$: a circle marks each time at its arrival")
        elif k == T:
            caption.set_text(rf"$t = {T}$: at the horizon every line has its circle")
        elif k == T + 1:
            caption.set_text("Reached by the time: the anticipation debt plus the clock alignment")
        else:
            caption.set_text(r"Added after the time: the post-time revision; the three sum to $I(\tau;\mathcal{F}_3)$")

    colours_ok = all(
        same_color(d["segs"]["debt"].get_facecolor(), c_debt)
        and same_color(d["segs"]["alignment"].get_facecolor(), c_align)
        and same_color(d["segs"]["revision"].get_facecolor(), c_rev)
        and all(same_color(ln.get_color(), c_rev) for ln, _, _ in d["post"])
        and all(same_color(ln.get_color(), ps.INK) for ln, _, _ in d["pre"])
        for d in drawn)
    check(colours_ok, f"drawn colours: debt {c_debt}, alignment {c_align}, revision {c_rev} = figure_style "
                      f"LEDGER_COLOR; the lines after the time in the revision colour, before it in {ps.INK}")

    frames, durations = [], []
    schedule = [900] + [1100] * T + [1800, 5000]
    for k, ms in enumerate(schedule):
        show(k)
        frames.append(render(fig))
        durations.append(ms)
    text_px = embed_text_px(fig)
    plt.close(fig)

    out = FIGURES / f"information_at_the_time{suffix(theme)}.gif"
    write_gif(frames, durations, out, anchors=[ps.CANVAS, ps.INK, ps.GREY, c_debt, c_align, c_rev])
    back = check_written(out, len(frames), solid=[ps.CANVAS, ps.INK, ps.GREY, c_debt, c_align, c_rev])
    print(f"wrote figures/{out.name}: {back['bytes'] / 1024:.0f} KiB; smallest text {text_px:.1f} px at a "
          f"{EMBED_PX}-px embed")
    return {"file": out.name, "embed_text_px": text_px, **back}


# %%
information_at_the_time = animate_information_at_the_time()

# %%
print(json.dumps({"martingale_factor_evolution": martingale_factor,
                  "information_at_the_time": information_at_the_time}, indent=1))
