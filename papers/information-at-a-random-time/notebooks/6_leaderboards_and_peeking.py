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
# # Leaderboards at scale and the peeking dichotomy
#
# This notebook reads the stored runs of two studies that the paper reports, the leaderboards
# and the peeking dichotomy, and writes their numbers:
#
# | stored run | what it measures |
# |---|---|
# | `leaderboard_depth_debt_inflation.json` | growth of the search debt with the submission date across archived ML benchmarks |
# | `peeking_dichotomy_type_i.json` | realized type-I error of the e-process against the naive look rule |
# | `leaderboard_per_benchmark_slopes.json` | the leaderboard run's per-leaderboard rows, and two counts over them |
#
# The notebook runs no experiment: every value is read
# from a stored run summary or row file in `../results/`, and every aggregate the notebook adds (a
# maximum, a minimum, a pooling of the rows, a count over the rows) is an exact function of those
# rows, so the notebook is deterministic and needs no seed.
#
# Output
#
# * `../results/numbers_6_leaderboards_and_peeking.json`

# %%
import hashlib
import json
from pathlib import Path

import numpy as np

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # a notebook kernel has no __file__; its cwd is notebooks/
    ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

RESULTS = ROOT / "results"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


leaderboards = load("leaderboard_depth_debt_inflation.json")
peeking = load("peeking_dichotomy_type_i.json")

print("loaded 2 run summaries from results/")

# %% [markdown]
# ## 1. Growth of the search debt with the submission date
#
# The search debt of a submission that beats N strictly earlier ones is log(N + 1), under a uniform
# audit prior over the submission itself and the N submissions that it beats. A library that also
# has the submission's unreported runs gives a larger debt.
#
# The run pools a per-benchmark slope of the pathwise search debt on submission year by a
# DerSimonian--Laird random-effects meta-analysis, and reports the cross-benchmark sign
# consistency. Every value below is read verbatim.

# %%
scale = leaderboards["achieved_scale"]
qc = leaderboards["corpus_qc"]
pooled = leaderboards["H4_pooled_random_effects_dersimonian_laird"]
consistency = leaderboards["H4_cross_benchmark_consistency"]

print(f"benchmarks admitted        {scale['n_benchmarks']}  ({scale['n_benchmarks_with_h4_slope']} fitted)")
print(f"submissions / tasks        {scale['total_submissions']} / {scale['n_tasks_spanned']}")
print(f"random-effects slope       {pooled['pooled_slope_nats_per_year']:.6f} nats/year"
      f"  (SE {pooled['pooled_se']:.6f}, z {pooled['z']:.4f})")
print(f"heterogeneity              tau2 {pooled['tau2_between_benchmark']:.6f}, I2 {pooled['I2_percent']:.4f}%")
print(f"sign consistency           {consistency['frac_positive_slope']:.6f} positive,"
      f" {consistency['frac_positive_sig_0.05']:.6f} positive-significant")
print(f"per-benchmark slope        median {consistency['median_slope_nats_per_year']:.6f},"
      f" mean {consistency['mean_slope_nats_per_year']:.6f}")

# %% [markdown]
# ### The pooling recomputed from the per-leaderboard rows
#
# The pooled slope is computed again here from the per-leaderboard rows in `../results/`, with the
# pooling of the run. Each row gives one admitted leaderboard's slope, standard error and
# submission count. At the admission floor of thirty submissions the rows reproduce the summary,
# the 23 leaderboards that the summary lists match their rows, and a digest fixes the pooled
# inputs.

# %%
per_benchmark = load("leaderboard_per_benchmark_slopes.json")["rows"]


def pool_at_floor(rows: list[dict], floor: int) -> dict:
    kept = [r for r in rows if r["n_submissions"] >= floor]
    slopes = np.array([np.nan if r["slope_nats_per_year"] is None else r["slope_nats_per_year"]
                       for r in kept])
    ses = np.array([np.nan if r["se"] is None else r["se"] for r in kept])
    ok = np.isfinite(slopes) & np.isfinite(ses) & (ses > 0)
    y, s2 = slopes[ok], ses[ok] ** 2
    w = 1.0 / s2
    fixed = np.sum(w * y) / np.sum(w)
    q = np.sum(w * (y - fixed) ** 2)
    c = np.sum(w) - np.sum(w**2) / np.sum(w)
    tau2 = max(0.0, (q - (len(y) - 1)) / c) if c > 0 else 0.0
    w_star = 1.0 / (s2 + tau2)
    return {
        "n_leaderboards": len(kept),
        "n_submissions": sum(r["n_submissions"] for r in kept),
        "n_with_slope": int(ok.sum()),
        "pooled_slope_nats_per_year": float(np.sum(w_star * y) / np.sum(w_star)),
        "frac_positive_slope": float(np.mean(y > 0)),
    }


floor_30 = pool_at_floor(per_benchmark, 30)

# Pooled at their own floor, the rows reproduce the summary.
assert floor_30["n_leaderboards"] == scale["n_benchmarks"]
assert floor_30["n_submissions"] == scale["total_submissions"]
assert floor_30["n_with_slope"] == consistency["n_benchmarks_with_slope"]
assert abs(floor_30["pooled_slope_nats_per_year"] - pooled["pooled_slope_nats_per_year"]) < 1e-12
assert abs(floor_30["frac_positive_slope"] - consistency["frac_positive_slope"]) < 1e-12

# The run summary's two exhibits name 23 leaderboards with their counts and slopes, which must match
# the rows. The digest covers the count, the slope and the standard error of every row, the last two
# at 10 significant digits.
ROWS_DIGEST = "588e8f2e8240ed73ecfd0f403591f45799f1e75d811709dbba38aed4a56dedaf"
exhibits = (leaderboards["exhibit_top15_climbing_benchmarks"]
            + leaderboards["exhibit_bottom8_benchmarks"])
row_of = {(r["dataset"], r["metric"]): r for r in per_benchmark}
assert len(row_of) == len(per_benchmark)
for ex in exhibits:
    row = row_of[(ex["dataset"], ex["metric"])]
    assert row["n_submissions"] == ex["n"], ex["dataset"]
    assert abs(row["slope_nats_per_year"] - ex["slope"]) < 1e-12, ex["dataset"]


def pooling_digest(rows: list[dict]) -> str:
    lines = sorted(
        "\t".join([r["dataset"], r["metric"]]
                  + ["-" if v is None else f"{v:.10g}"
                     for v in (r["n_submissions"], r["slope_nats_per_year"], r["se"])])
        for r in rows
    )
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


rows_digest = pooling_digest(per_benchmark)
assert rows_digest == ROWS_DIGEST, rows_digest
print(f"rows                       {len(exhibits)} exhibits match their rows;"
      f" digest of the pooled inputs {rows_digest[:12]}")

print(f"floor 30 submissions   {floor_30['n_leaderboards']} leaderboards,"
      f" {floor_30['n_submissions']} submissions, pooled slope"
      f" {floor_30['pooled_slope_nats_per_year']:.6f} nats/year, positive share"
      f" {floor_30['frac_positive_slope']:.6f} of {floor_30['n_with_slope']}")

# %% [markdown]
# ### The tasks the leaderboards span, and the submissions behind the slopes
#
# Two counts over the per-leaderboard rows. The first is the number of Papers-with-Code tasks the
# admitted leaderboards span. The run counts 84 task labels, and one of them is the empty label of
# the one leaderboard (Web-Bench) that names no task, so the leaderboards span 83 named tasks. The
# second is the number of submissions on the leaderboards that admit a slope, the ones the
# pooling uses: at least five of their submissions beat an earlier one, and these are spread over
# more than a quarter of a year. The controls: the rows have 84 distinct labels, the run's count;
# exactly one row has the empty label; and the rows with a slope number the run's 376.

# %%
named_tasks = {r["task"] for r in per_benchmark if r["task"]}
unlabelled = [r["dataset"] for r in per_benchmark if not r["task"]]
sloped = [r for r in per_benchmark
          if r["slope_nats_per_year"] is not None and np.isfinite(r["slope_nats_per_year"])]
n_submissions_sloped = sum(r["n_submissions"] for r in sloped)

# The controls: the rows have as many task labels as the run counts, one of them empty, and as
# many leaderboards with a slope as the run pools.
assert len({r["task"] for r in per_benchmark}) == scale["n_tasks_spanned"]
assert len(unlabelled) == 1 and len(named_tasks) == scale["n_tasks_spanned"] - 1
assert len(sloped) == pooled["k_benchmarks"] == floor_30["n_with_slope"]
print(f"named tasks                {len(named_tasks)} (the run's {scale['n_tasks_spanned']} labels"
      f" include the empty label of {unlabelled[0]})")
print(f"submissions with a slope   {n_submissions_sloped} on {len(sloped)} leaderboards"
      f" (of {scale['total_submissions']} on {scale['n_benchmarks']})")

# %% [markdown]
# ## 2. The peeking dichotomy in type-I error
#
# The run scores both reporting rules on the same null data, the same look schedule and the same
# nominal level, each on its native statistic. The e-process rate stays under the exact bound at
# every look budget; the naive rate climbs with the number of looks from the single-look anchor.

# %%
pgrid = peeking["grid"]
K_VALUES = pgrid["look_budgets"]
K_MIN, K_MAX = min(K_VALUES), max(K_VALUES)

print(f"look budgets               {K_VALUES}")
print(f"null trials per cell       {pgrid['n_trials']},"
      f" sample sizes {pgrid['n_min_look']} to {pgrid['n_max']},"
      f" mixture prior variance {pgrid['mixture_c']:g}")

peek = {}
for alpha_key, arm in peeking["by_alpha"].items():
    budgets = arm["look_budgets"]
    naive = dict(zip(budgets, arm["naive_type_I_curve"]))
    eproc = dict(zip(budgets, arm["eproc_type_I_curve"]))
    margin = dict(zip(budgets, arm["margin_curve"]))
    assert arm["eproc_within_ville_all_K"] and arm["naive_inflation_monotone_in_K"]
    assert max(eproc.values()) <= arm["ville_bound"]
    peek[alpha_key] = {
        "level": arm["ville_bound"],
        "naive_at_one_look": naive[K_MIN],
        "naive_at_two_looks": naive[2],
        "naive_at_most_looks": naive[K_MAX],
        "eproc_at_most_looks": eproc[K_MAX],
        "gap_at_one_look": margin[K_MIN],
        "gap_at_most_looks": margin[K_MAX],
    }
    p = peek[alpha_key]
    print(f"level {p['level']:<5g}  naive {p['naive_at_one_look']:.5f} at {K_MIN} look"
          f" -> {p['naive_at_two_looks']:.5f} at 2 -> {p['naive_at_most_looks']:.5f} at {K_MAX};"
          f" e-process {p['eproc_at_most_looks']:.5f};"
          f" gap {p['gap_at_one_look']:.4f} -> {p['gap_at_most_looks']:.4f}")

# %% [markdown]
# ## 3. The numbers
#
# The numbers of the two studies at full precision. The keys `_at` and `_in` in the file serve a
# comparison of a text with the file: `_at` gives words that stand just before a number, and `_in`
# names a section, figure or table of a text by its label.

# %%
numbers = {
    "leaderboard_corpus": {
        "n_benchmarks": scale["n_benchmarks"],
        "n_benchmarks_fitted": scale["n_benchmarks_with_h4_slope"],
        "n_submissions": scale["total_submissions"],
        # The run's count of task labels, the empty label among them (section 1).
        "n_tasks": scale["n_tasks_spanned"],
        "n_named_tasks": {"_at": "$378$ leaderboards spanning", "value": len(named_tasks)},
        "n_submissions_with_slope": {
            "_at": "$378$ leaderboards, holding",
            "value": n_submissions_sloped,
        },
        "largest_leaderboard_n": scale["largest_benchmark_n"],
    },
    "leaderboard_pooled_slope": {
        "random_effects_nats_per_year": {
            "_at": ["meta-analysis gives a pooled slope of", "search debt climbs by a pooled"],
            "value": pooled["pooled_slope_nats_per_year"],
        },
        "between_benchmark_tau2": {
            "_in": "app:b-exp-leaderboards",
            "value": pooled["tau2_between_benchmark"],
        },
        "i_squared_percent": {"_at": "a share $i^2=", "value": pooled["I2_percent"]},
    },
    "leaderboard_sign_consistency": {
        "fraction_positive": {
            "_at": "across leaderboards,",
            "value": consistency["frac_positive_slope"],
        },
        "median_slope_nats_per_year": {
            "_at": "negative one (median slope",
            "value": consistency["median_slope_nats_per_year"],
        },
        "mean_slope_nats_per_year": {
            "_at": "(median slope $0.384$, mean",
            "value": consistency["mean_slope_nats_per_year"],
        },
    },
    "peeking_type_i_at_most_looks": {
        "eproc_at_wider_level": {
            "_at": "the realized rate sits well under $\\alpha$ (e.g.",
            "value": peek["0.05"]["eproc_at_most_looks"],
        },
        "wider_level": {
            "_at": "rate sits well under $\\alpha$ (e.g. $0.018 \\le",
            "value": peek["0.05"]["level"],
        },
        "eproc_at_tighter_level": {
            "_at": "sits well under $\\alpha$ (e.g. $0.018 \\le 0.05$ and",
            "value": peek["0.01"]["eproc_at_most_looks"],
        },
        "tighter_level": {
            "_at": "well under $\\alpha$ (e.g. $0.018 \\le 0.05$ and $0.004 \\le",
            "value": peek["0.01"]["level"],
        },
    },
    "peeking_naive_single_look_anchor": {
        "rate_at_wider_level": {
            "_at": "at $k = 1$ the naive rejection rate is",
            "value": peek["0.05"]["naive_at_one_look"],
        },
        "wider_level": {
            "_at": "at $k = 1$ the naive rejection rate is $0.050$ at $\\alpha =",
            "value": peek["0.05"]["level"],
        },
        "rate_at_tighter_level": {
            "_at": "the naive rejection rate is $0.050$ at $\\alpha = 0.05$ and",
            "value": peek["0.01"]["naive_at_one_look"],
        },
        "tighter_level": {
            "_at": r"and the rate at $\alpha =",
            "value": peek["0.01"]["level"],
        },
    },
    "peeking_naive_inflation": {
        "rate_at_wider_level": {
            "_at": "from there it climbs to",
            "value": peek["0.05"]["naive_at_most_looks"],
        },
        "rate_at_tighter_level": {
            "_at": r"the rate at $\alpha = 0.01$ reaches",
            "value": peek["0.01"]["naive_at_most_looks"],
        },
        "rate_at_two_looks": {
            "_at": "already at two looks the naive type-i is",
            "value": peek["0.05"]["naive_at_two_looks"],
        },
        "nominal_level_at_two_looks": {
            "_at": f"already at two looks the naive type-i is ${peek['0.05']['naive_at_two_looks']:.4f}$ against a nominal",
            "value": peek["0.05"]["level"],
        },
    },
}

# %% [markdown]
# The paper prints the leaderboard study in three places: its introduction, its section on exact
# readings and data, and the appendix section on the leaderboards. Each group below lists the
# values that one of them prints.

# %%
SLOPE_TEST_LEVEL = 0.05  # two-sided, for the p-value of each least-squares slope
n_positive = sum(r["slope_nats_per_year"] > 0 for r in sloped)
n_significantly_negative = sum(r["slope_nats_per_year"] < 0 and r["p_value"] < SLOPE_TEST_LEVEL for r in sloped)
assert n_positive / len(sloped) == consistency["frac_positive_slope"]
assert n_significantly_negative == 0 == consistency["frac_negative_sig_0.05"]

places = {
    "leaderboards_in_the_introduction": {
        "_in": "sec:intro",
        "n_leaderboards_with_slope": len(sloped),
        "pooled_slope_nats_per_year": pooled["pooled_slope_nats_per_year"],
    },
    "leaderboards_in_exact_readings_and_data": {
        "_in": "sec:exp-registries",
        "n_leaderboards_with_slope": len(sloped),
        "n_positive_slopes": n_positive,
        "pooled_slope_nats_per_year": pooled["pooled_slope_nats_per_year"],
    },
    "leaderboards_in_their_appendix": {
        "_in": "app:b-exp-leaderboards",
        "admission_floor_submissions": leaderboards["provenance"]["H4_multi_benchmark"]["min_subs_floor"],
        "n_leaderboards": scale["n_benchmarks"],
        "n_leaderboards_with_direction_from_trend": qc["direction_via_empirical"],
        "n_named_tasks": len(named_tasks),
        "n_submissions": scale["total_submissions"],
        "n_leaderboards_with_slope": len(sloped),
        "n_submissions_with_slope": n_submissions_sloped,
        "pooled_slope_nats_per_year": pooled["pooled_slope_nats_per_year"],
        "i_squared_percent": pooled["I2_percent"],
        "n_positive_slopes": n_positive,
        "n_significantly_negative_slopes": n_significantly_negative,
        "slope_test_level": SLOPE_TEST_LEVEL,
        "fraction_positive": consistency["frac_positive_slope"],
        "median_slope_nats_per_year": consistency["median_slope_nats_per_year"],
        "mean_slope_nats_per_year": consistency["mean_slope_nats_per_year"],
    },
}
for name, group in places.items():
    print(name, {k: v for k, v in group.items() if k != "_in"})

out = RESULTS / "numbers_6_leaderboards_and_peeking.json"
out.write_text(json.dumps({**numbers, **places}, indent=2, sort_keys=True) + "\n")
print(f"wrote results/{out.name}")
