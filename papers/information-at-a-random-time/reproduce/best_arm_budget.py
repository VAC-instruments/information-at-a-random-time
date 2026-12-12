"""Samples needed to report the best of K arms: the assay's rate, the sample size and the selection.

Choosing the best of K arms and reporting it is a search with a price, and the price has three parts.

  * The assay sets the rate. A measurement that separates the best arm from its nearest rival by a relative
    entropy of r nats per sample gives at most r nats of evidence per sample.
  * The sample size buys evidence. After n samples the evidence against the rival is at most n r nats in
    expectation.
  * The selection is charged separately. Reporting the argmax of K arms after seeing the data is a
    data-dependent choice of branch, so it has the search debt log K nats under a uniform audit prior.

Reaching the threshold log(1/alpha) + log K therefore needs

    n  >=  ( log(1/alpha) + log K ) / r .

Halving r doubles the samples; adding arms or tightening alpha costs logarithmically.

The script measures the samples that reach the threshold against this prediction over a grid of rates r and arm counts
K, and the rate at which equal arms reach it. The statistic is a maximized log-likelihood ratio and no e-process, so
this rate can exceed alpha. The prediction is a sizing from means, so the median requirement lies above it.

Three factors make up the gap. The certifying statistic tests a difference of two estimated means, which has twice
the variance of one mean, so it gains r/2 nats per sample: its noise-free crossing sits at exactly twice the sizing,
at every K. Each path stops at its first crossing, which noise brings forward, so without the selection the median
sits below that noise-free crossing: the fixed-rival control sits at 1.33 to 1.76 times the sizing. The runner-up is
the largest of K - 1 arms, so its mean is biased upward and the statistic gains less still; that selection grows with
K. A control sets the best arm against one fixed null arm, with the same threshold and on the same paths. It keeps
the first two factors and drops the third, so the ratio of the two medians isolates the selection.

The arm cells look after every sample. On a coarse look schedule every median sits on a look value, and the ratio then
steps with the look grid instead of with K or r. Each median has a distribution-free 95% interval from order
statistics, and the ratio of procedure to control a paired bootstrap interval. The change of the ratio across the rates
at one K has a bootstrap interval too: the cells are independent, so their bootstrap draws combine draw by draw.

The null control runs twice. At every K it has 19 geometric looks to n = 4000. At K = 2 and 4 it also runs with a look
after every sample to N_MAX, the arm cells' schedule; more looks certify falsely more often, so this is the rate of
false certifications of the procedure in the figure.

Simulated arms are Gaussian, so the log-likelihood ratio per sample is in closed form, a run is a cumulative sum and
the stopping time a first crossing. The seed is 21923.

Run from the folder of the README:

    python reproduce/best_arm_budget.py [--outdir DIR] [--smoke]

It writes reproduce/best_arm_budget_results.json and the figure best-arm-budget.pdf and .png, in figures/ or in DIR.
--smoke runs a small grid with few replicates and writes the same files.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 21923
ALPHA = 0.05
N_MAX = 20000
N_RUNS = 100000  # paths per arm cell; the record gives each median's 95% interval
NULL_RUNS = 4000
NULL_MAX = 4000
NULL_ES_RUNS = 100000  # null paths per K with a look after every sample, to N_MAX
NULL_ES_K = (2, 4)  # a null path that never certifies runs to N_MAX, so only the two smallest K
NULL_ES_HORIZONS = (4000, N_MAX)  # the geometric null's horizon, and the arm cells'
N_BOOT = 2000
K_GRID = (2, 4, 8, 16, 32)
GAP_GRID = (0.15, 0.25, 0.40, 0.60)  # mean gap between best arm and the rest
SIGMA = 1.0


def rate_nats(gap: float, sigma: float = SIGMA) -> float:
    """Per-sample relative entropy separating the best arm from a rival."""
    return float(gap**2 / (2.0 * sigma**2))


def geometric_schedule(n_max: int) -> list[int]:
    """Looks at 8, then max(n + 8, int(1.4 n)), then n_max."""
    schedule = []
    nn = 8
    while nn < n_max:
        schedule.append(int(nn))
        nn = max(nn + 8, int(nn * 1.4))
    schedule.append(n_max)
    return schedule


def run_cell(k: int, gap: float, n_runs: int, n_max: int,
             rng: np.random.Generator, null: bool = False) -> dict[str, float]:
    """Sample until the leader's evidence against the runner-up passes the threshold."""
    thresh = np.log(1.0 / ALPHA) + np.log(k)
    means = np.zeros(k)
    if not null:
        means[0] = gap
    # Geometric look schedule. A fixed block size cannot resolve a cell that needs
    # fewer samples than one block -- every such cell reports the block size and the
    # measured/predicted ratio becomes an artifact of the granularity rather than a
    # property of the problem. Geometric looks resolve small n and keep the number
    # of looks (and so the optional-stopping surface the null control sees) small.
    # Only the null control uses this schedule: a median under it sits on a look
    # value, so the arm cells look after every sample (every_sample_cell).
    schedule = geometric_schedule(n_max)

    stops, certified, correct = [], 0, 0
    for _ in range(n_runs):
        tot = np.zeros(k)
        n = 0
        hit = False
        for target in schedule:
            block = target - n
            tot += rng.normal(means, SIGMA, size=(block, k)).sum(axis=0)
            n = target
            mu = tot / n
            order = np.argsort(mu)[::-1]
            lead, rival = order[0], order[1]
            # log-likelihood ratio for "lead beats rival", Gaussian, known sigma
            ev = n * (mu[lead] - mu[rival]) ** 2 / (4.0 * SIGMA**2)
            if ev >= thresh:
                stops.append(n)
                certified += 1
                correct += int(lead == 0)
                hit = True
                break
        if not hit:
            stops.append(np.nan)
    r = rate_nats(gap)
    return {
        "k": k, "gap": gap, "rate_nats_per_sample": r,
        "predicted_n": float(thresh / r),
        "median_n": float(np.nanmedian(stops)),
        "certified_frac": certified / n_runs,
        "correct_given_certified": (correct / certified) if certified else float("nan"),
    }


def median_ci(x: np.ndarray, z: float = 1.96) -> tuple[float, list[float]]:
    """Sample median and a distribution-free 95% interval from order statistics.

    The count of draws below the median is Binomial(m, 1/2), so the order
    statistics of 1-based ranks floor(m/2 - z sqrt(m)/2) and ceil(m/2 + z sqrt(m)/2) + 1
    bracket it with probability about 0.95: ranks 4902 and 5099 at m = 10,000
    (coverage 0.9512), 49690 and 50311 at m = 100,000 (coverage 0.9504).
    A path that never certifies counts as +inf.
    """
    s = np.sort(x)
    m = len(s)
    lo = int(np.floor(m / 2 - z * np.sqrt(m) / 2))
    hi = int(np.ceil(m / 2 + z * np.sqrt(m) / 2))
    return float(np.median(s)), [float(s[max(lo - 1, 0)]), float(s[min(hi, m - 1)])]


def every_sample_cell(k: int, gap: float, n_runs: int, n_max: int,
                      rng: np.random.Generator) -> dict:
    """Look after every sample: the procedure and its no-selection control on common paths.

    The procedure stops at the first n at which the leader's evidence against the
    runner-up, n (mu_lead - mu_rival)^2 / (4 sigma^2), reaches log(1/alpha) + log K.
    The control sets arm 0 (the best) against arm 1 (one fixed null arm) with the
    same statistic and threshold, so it has no selection of the rival. At K = 2
    the two coincide. A path is simulated until both have stopped.
    """
    thresh = np.log(1.0 / ALPHA) + np.log(k)
    means = np.zeros(k)
    means[0] = gap
    tot = np.zeros((n_runs, k))
    ids = np.arange(n_runs)
    stop_p = np.full(n_runs, np.inf)
    stop_c = np.full(n_runs, np.inf)
    lead_p = np.zeros(n_runs, dtype=bool)
    lead_c = np.zeros(n_runs, dtype=bool)
    open_p = np.ones(n_runs, dtype=bool)
    open_c = np.ones(n_runs, dtype=bool)
    for n in range(1, n_max + 1):
        tot += rng.normal(means, SIGMA, size=tot.shape)
        top = np.partition(tot, k - 2, axis=1)
        ev_p = (top[:, k - 1] - top[:, k - 2]) ** 2 / (4.0 * n * SIGMA**2)
        ev_c = (tot[:, 0] - tot[:, 1]) ** 2 / (4.0 * n * SIGMA**2)
        hit_p = open_p & (ev_p >= thresh)
        hit_c = open_c & (ev_c >= thresh)
        if hit_p.any():
            stop_p[ids[hit_p]] = n
            lead_p[ids[hit_p]] = tot[hit_p].argmax(axis=1) == 0
            open_p &= ~hit_p
        if hit_c.any():
            stop_c[ids[hit_c]] = n
            lead_c[ids[hit_c]] = tot[hit_c, 0] > tot[hit_c, 1]
            open_c &= ~hit_c
        keep = open_p | open_c
        if not keep.all():
            tot, ids, open_p, open_c = tot[keep], ids[keep], open_p[keep], open_c[keep]
            if ids.size == 0:
                break

    r = rate_nats(gap)
    predicted = float(thresh / r)
    noise_free = float(thresh / (gap**2 / (4.0 * SIGMA**2)))
    med_p, ci_p = median_ci(stop_p)
    med_c, ci_c = median_ci(stop_c)
    boot_p, boot_c = np.empty(N_BOOT), np.empty(N_BOOT)
    for i in range(0, N_BOOT, 100):
        idx = rng.integers(0, n_runs, size=(min(100, N_BOOT - i), n_runs))
        boot_p[i:i + len(idx)] = np.median(stop_p[idx], axis=1)
        boot_c[i:i + len(idx)] = np.median(stop_c[idx], axis=1)
    boot = boot_p / boot_c
    cert_p, cert_c = np.isfinite(stop_p), np.isfinite(stop_c)
    return {
        "k": k, "gap": gap, "rate_nats_per_sample": r,
        "predicted_n": predicted,
        "noise_free_n": noise_free,
        "median_n": med_p,
        "median_n_ci95": ci_p,
        "ratio": med_p / predicted,
        "ratio_ci95": [v / predicted for v in ci_p],
        "certified_frac": float(cert_p.mean()),
        "correct_given_certified": float(lead_p[cert_p].mean()) if cert_p.any() else float("nan"),
        "control_median_n": med_c,
        "control_median_n_ci95": ci_c,
        "control_ratio": med_c / predicted,
        "control_ratio_ci95": [v / predicted for v in ci_c],
        "control_certified_frac": float(cert_c.mean()),
        "control_correct_given_certified":
            float(lead_c[cert_c].mean()) if cert_c.any() else float("nan"),
        "selection_factor": med_p / med_c,
        "selection_factor_ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
        "_boot_ratio": boot_p / predicted,  # for the change across rates; not recorded
    }


def wilson95(p: float, n: int) -> list[float]:
    z = 1.96
    den = 1.0 + z**2 / n
    ctr = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return [float(max(0.0, ctr - half)), float(min(1.0, ctr + half))]


def every_sample_null(k: int, n_runs: int, n_max: int, horizons: tuple[int, ...],
                      rng: np.random.Generator) -> dict:
    """The null with all arms equal, with a look after every sample.

    Same statistic and threshold as every_sample_cell, so this is the null of the
    procedure measured by the arm cells. Every certification is false; the record gives
    the share of paths certified by each horizon, with a Wilson 95% interval.
    """
    thresh = np.log(1.0 / ALPHA) + np.log(k)
    tot = np.zeros((n_runs, k))
    ids = np.arange(n_runs)
    stop = np.full(n_runs, np.inf)
    for n in range(1, n_max + 1):
        tot += rng.normal(0.0, SIGMA, size=tot.shape)
        top = np.partition(tot, k - 2, axis=1)
        ev = (top[:, k - 1] - top[:, k - 2]) ** 2 / (4.0 * n * SIGMA**2)
        hit = ev >= thresh
        if hit.any():
            stop[ids[hit]] = n
            tot, ids = tot[~hit], ids[~hit]
    rows = []
    for h in horizons:
        p = float(np.mean(stop <= h))
        rows.append({"n_max": h, "certified_frac": p, "ci95": wilson95(p, n_runs),
                     "exceeds_alpha": bool(wilson95(p, n_runs)[0] > ALPHA)})
    return {"k": k, "gap": 0.0, "look_schedule": "every sample", "n_runs": n_runs,
            "n_max": n_max, "by_horizon": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    outdir = Path(args.outdir) if args.outdir else here.parent / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n_runs = 400 if args.smoke else N_RUNS
    n_max = 4000 if args.smoke else N_MAX
    ks = K_GRID[:3] if args.smoke else K_GRID
    gaps = GAP_GRID[:2] if args.smoke else GAP_GRID

    cells = [every_sample_cell(k, g, n_runs, n_max, np.random.default_rng([SEED, gi, k]))
             for gi, g in enumerate(gaps) for k in ks]

    # Null control: all arms equal, so any certification is false. Its statistic
    # n(mu_lead - mu_rival)^2/(4 sigma^2) is n-INDEPENDENT in law under the null
    # (the empirical gap shrinks as 1/sqrt(n) exactly fast enough), so the horizon
    # buys looks rather than evidence: a short horizon with many replicates
    # estimates the rate far better than a long horizon with few.
    # It keeps the geometric schedule to NULL_MAX (19 looks); more looks certify
    # falsely more often, so the rate holds for this schedule only.
    null_runs = 200 if args.smoke else NULL_RUNS
    null_max = NULL_MAX
    null_looks = len(geometric_schedule(null_max))
    null_cells = [run_cell(k, 0.0, null_runs, null_max,
                           np.random.default_rng(SEED + 99 + k), null=True) for k in ks]
    # The same null with a look after every sample, the arm cells' schedule, at the
    # two smallest K, with its own seeds.
    null_es_runs = 2000 if args.smoke else NULL_ES_RUNS
    horizons = tuple(sorted({h for h in NULL_ES_HORIZONS if h < n_max} | {n_max}))
    null_es = [every_sample_null(k, null_es_runs, n_max, horizons,
                                 np.random.default_rng([SEED, 999, k]))
               for k in NULL_ES_K if k in ks]
    for c in null_cells:
        n, p = null_runs, c["certified_frac"]
        z = 1.96
        den = 1.0 + z**2 / n
        ctr = (p + z**2 / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
        c["ci95"] = [float(max(0.0, ctr - half)), float(min(1.0, ctr + half))]
        # Anti-conservative means the rate is demonstrably ABOVE the nominal level.
        c["exceeds_alpha"] = bool(max(0.0, ctr - half) > ALPHA)
        c["n_runs"] = n
        c["n_max"] = null_max
        c["n_looks"] = null_looks

    boot_ratio = {(c["k"], c["gap"]): c.pop("_boot_ratio") for c in cells}
    by_k = {}
    for k in ks:
        sub = [c for c in cells if c["k"] == k]
        rat = [c["ratio"] for c in sub]
        # The change of the ratio across the rates: largest over smallest, minus one.
        # The cells are independent, so their bootstrap draws combine draw by draw.
        bstack = np.vstack([boot_ratio[(k, c["gap"])] for c in sub])
        bchange = np.percentile(bstack.max(axis=0) / bstack.min(axis=0), [2.5, 97.5]) - 1.0
        by_k[str(k)] = {
            "ratio": [min(rat), max(rat)],
            "ratio_spread_over_rates": max(rat) / min(rat),
            "ratio_change_over_rates": max(rat) / min(rat) - 1.0,
            "ratio_change_over_rates_ci95": [float(v) for v in bchange],
            "control_ratio": [min(c["control_ratio"] for c in sub),
                              max(c["control_ratio"] for c in sub)],
            "selection_factor": [min(c["selection_factor"] for c in sub),
                                 max(c["selection_factor"] for c in sub)],
        }

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 8.5, "figure.dpi": 200,
                         "pdf.fonttype": 42, "savefig.dpi": 200, "axes.grid": False})
    REF = "#555555"
    palette = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.5),
                                  gridspec_kw={"width_ratios": [1.3, 1.0]})
    for i, g in enumerate(gaps):
        sub = [c for c in cells if c["gap"] == g]
        kk = [c["k"] for c in sub]
        col = palette[i % len(palette)]
        med = np.array([c["median_n"] for c in sub])
        err = np.array([[m - c["median_n_ci95"][0], c["median_n_ci95"][1] - m]
                        for m, c in zip(med, sub)]).T
        ax.errorbar(kk, med, yerr=err, marker="o", ms=4, color=col, lw=1.3, capsize=2,
                    label=f"$r={rate_nats(g):.3f}$ nats/sample")
        ax.plot(kk, [c["predicted_n"] for c in sub], ls="--", lw=1.0, color=col, alpha=0.8)
        for key, ls, mfc in (("ratio", "-", col), ("control_ratio", ":", "white")):
            val = np.array([c[key] for c in sub])
            err = np.array([[v - c[key + "_ci95"][0], c[key + "_ci95"][1] - v]
                            for v, c in zip(val, sub)]).T
            ax2.errorbar(kk, val, yerr=err, marker="o", ms=4, ls=ls, lw=1.1, color=col,
                         mfc=mfc, capsize=2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(list(ks))
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("arms $K$")
    ax.set_ylabel("samples to certify")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_title(r"solid: measured median; dashed: $(\log\frac{1}{\alpha}+\log K)/r$",
                 fontsize=8)

    ratio = [c["ratio"] for c in cells]
    ax2.axhline(1.0, ls="--", lw=1.0, color=REF)
    ax2.axhline(2.0, ls=(0, (1, 2)), lw=1.0, color=REF)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(list(ks))
    ax2.set_xticklabels([str(k) for k in ks])
    ax2.set_ylim(0, max(c["ratio_ci95"][1] for c in cells) * 1.12)
    ax2.set_xlabel("arms $K$")
    ax2.set_ylabel("measured / predicted")
    ax2.set_title("solid: runner-up rival; dotted: one fixed rival", fontsize=8)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"best-arm-budget.{ext}")
    plt.close(fig)

    out = {
        "experiment": "best_arm_budget", "seed": SEED, "alpha": ALPHA, "sigma": SIGMA,
        "look_schedule": "every sample",
        "n_runs_per_cell": n_runs, "n_max": n_max, "n_boot": N_BOOT,
        "cells": cells,
        "by_k": by_k,
        "null_control": null_cells,
        "null_look_schedule": {"rule": "8, then max(n + 8, int(1.4 n)), then n_max",
                               "n_max": null_max, "n_looks": null_looks,
                               "n_runs": null_runs},
        "ratio_median": float(np.nanmedian(ratio)),
        "ratio_min": float(np.nanmin(ratio)),
        "ratio_max": float(np.nanmax(ratio)),
        "control_ratio_min": float(min(c["control_ratio"] for c in cells)),
        "control_ratio_max": float(max(c["control_ratio"] for c in cells)),
        "ratio_change_over_rates_at_k_ge_4": {
            "max": max(v["ratio_change_over_rates"] for k, v in by_k.items() if int(k) >= 4),
            "max_ci95_upper": max(v["ratio_change_over_rates_ci95"][1]
                                  for k, v in by_k.items() if int(k) >= 4),
        },
        "null_every_sample": null_es,
        "numpy": np.__version__,
        "wall_s": time.time() - t0,
    }
    (here / "best_arm_budget_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
