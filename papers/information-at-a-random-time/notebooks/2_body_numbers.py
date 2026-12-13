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
# # Summary numbers of a declared tree, the best-arm budget, the peeking dichotomy and the two corpora
#
# This notebook reads five stored run summaries under `../results/` and records
# the numbers that summarize them: a declared hypothesis tree, best-arm selection,
# the type-I error of peeking, the trial registry and the leaderboards. No
# experiment is re-run.
#
# Derived quantities are computed from the stored rows: the clinical-trial
# corpus size is the sum of the two arms of the switch comparison, and the count of
# positively-sloped leaderboards is the recorded fraction times the recorded board
# count.
#
# The notebook writes one file, `../results/numbers_2_body_numbers.json`. The keys
# `_at` and `_in` in the file serve a comparison of a text with the file: `_at`
# gives words that stand just before a number, and `_in` names a section, figure or
# table of a text by its label.

# %%
import json
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # a notebook kernel has no __file__; it runs in notebooks/
    ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

RESULTS = ROOT / "results"


def load(name: str) -> dict:
    """One stored run summary, by its descriptive name."""
    with (RESULTS / f"{name}.json").open(encoding="utf-8") as fh:
        return json.load(fh)


tree = load("structured_search_debt_tree")
best_arm = load("best_arm_budget")
peeking = load("peeking_dichotomy_type_i")
trials = load("full_scale_search_debt_ledger")
boards = load("leaderboard_depth_debt_inflation")

SUMMARIES = (tree, best_arm, peeking, trials, boards)
print(f"loaded {len(SUMMARIES)} stored run summaries from results/")

# %% [markdown]
# ## Declaring the hypothesis tree redistributes search debt
#
# The flat prior charges the log of the leaf count on every path. The
# structured prior charges the realized path, so the debt spans an interval,
# and the leaf-averaged excess over the flat charge differs between a uniform
# walk over the leaves and a walk that follows the wider branch.

# %%
flat_nats = tree["k_flat_nats"]
span_low = tree["k_structured_min_nats"]
span_high = tree["k_structured_max_nats"]
excess_uniform = tree["excess_identity"]["uniform_walk"]["lhs_mean_excess_nats"]
excess_width = tree["excess_identity"]["width_seeking_walk"]["lhs_mean_excess_nats"]

print(f"leaves {tree['n_leaves']} at depth {tree['depth']}")
print(f"flat debt {flat_nats:.6f} nats; structured span [{span_low:.6f}, {span_high:.6f}]")
print(f"leaf-averaged excess: uniform {excess_uniform:.6f}, width-seeking {excess_width:.6f}")

# %% [markdown]
# ## Best-arm selection: the predicted sample size is a floor
#
# The predicted sample size for $K$ arms is the sum of $\log(1/\alpha)$ and $\log K$
# over the rate $r$ of the assay (below, the sizing). The realized median sample count
# runs between the recorded minimum and maximum multiple of it. The cell also reads the
# false certifications when all arms are equal and the statistic is read at nineteen
# geometric looks: the threshold is reached on 7.1% of the 4,000 paths at two arms, on
# 0.1% at four and on none from eight.

# %%
alpha_best_arm = best_arm["alpha"]
null_by_k = {row["k"]: row for row in best_arm["null_control"]}
false_rate_k2 = null_by_k[2]["certified_frac"]
false_ci_k2 = null_by_k[2]["ci95"]
false_rate_k4 = null_by_k[4]["certified_frac"]

print(f"level {alpha_best_arm}, {best_arm['n_runs_per_cell']} paths per configuration")
print(f"null, 19 geometric looks, two arms: certified falsely {false_rate_k2:.5f} {false_ci_k2}")
print(f"null, 19 geometric looks, four arms: certified falsely {false_rate_k4:.5f}")
print(f"ratio to sizing: min {best_arm['ratio_min']:.6f}, max {best_arm['ratio_max']:.6f}")

# %% [markdown]
# ## The peeking dichotomy in realized type-I error
#
# At the two nominal levels, the mixture e-process stays at or below its exact
# bound uniformly in the look budget, and at the largest budget sits well under
# it. The bands drawn around the realized rates are 95% Wilson intervals, as
# `1_figures_dashboard.py` draws them.

# %%
levels = peeking["grid"]["alphas"]
alpha_high, alpha_low = levels[0], levels[1]
bound_high = peeking["by_alpha"]["0.05"]["ville_bound"]
bound_low = peeking["by_alpha"]["0.01"]["ville_bound"]
eproc_high = peeking["by_alpha"]["0.05"]["eproc_type_I_at_Kmax"]
eproc_low = peeking["by_alpha"]["0.01"]["eproc_type_I_at_Kmax"]
max_looks = peeking["by_alpha"]["0.05"]["look_budgets"][-1]
band_level_percent = 95  # Wilson bands over the null trials, as 1_figures_dashboard.py draws them

print(f"levels {levels}, bounds {bound_high} and {bound_low}")
print(f"at {max_looks} looks the e-process realizes {eproc_high} and {eproc_low}")
print(f"null trials per configuration {peeking['grid']['n_trials']}, seed {peeking['seed']}")

# %% [markdown]
# ## The search debt on two unrelated real corpora
#
# A switched trial primary owes more search debt than a concordant one; the
# corpus size is the two arms of that comparison added together. Leaderboard
# debt inflates per year of climbing at the pooled random-effects slope, and
# the count of positively-sloped boards is the recorded fraction of the
# recorded board count.

# %%
switch = trials["H1_debt_and_switch_flag"]
switch_excess_nats = switch["obs_median_diff"]
n_trials_with_results = switch["n_switched"] + switch["n_concordant"]

pooled = boards["H4_pooled_random_effects_dersimonian_laird"]
board_slope_nats_per_year = pooled["pooled_slope_nats_per_year"]
n_boards = pooled["k_benchmarks"]
consistency = boards["H4_cross_benchmark_consistency"]
n_boards_positive = round(n_boards * consistency["frac_positive_slope"])

print(f"switched minus concordant {switch_excess_nats:.6f} nats over {n_trials_with_results} trials")
print(f"pooled slope {board_slope_nats_per_year:.6f} nats/year over {n_boards} boards")
print(f"boards with a positive slope {n_boards_positive}, significantly negative "
      f"{round(n_boards * consistency['frac_negative_sig_0.05'])}")

# %% [markdown]
# ## The record
#
# The values at full precision, in one group per study.

# %%
NUMBERS = {
    "structured_search_debt": {
        "_in": ["app:b-deferred-branch", "fig:structured-search-debt"],
        "flat_debt_nats": {
            "value": flat_nats,
            "_at": ["flat prior assigns", "flat debt is"],
        },
        "structured_debt_span_nats": {
            "low": span_low,
            "high": span_high,
            "_at": ["ranges over", "path-dependent debt between"],
        },
        "leaf_averaged_excess_uniform_walk_nats": {
            "value": excess_uniform,
            "_at": "leaf-averaged excess is",
        },
        "leaf_averaged_excess_width_seeking_walk_nats": {
            "value": excess_width,
            "_at": ["uniform walk over leaves and"],
        },
        "leaves": {"value": tree["n_leaves"], "_at": "analysis tree with"},
        "depth": {"value": tree["depth"], "_at": "leaves at depth"},
    },
    "best_arm_selection": {
        "_in": "app:app-best-arm",
        "level": {"value": alpha_best_arm, "_at": ["gaussian arms", "against a nominal"]},
        "ratio_to_sizing": {
            "low": best_arm["ratio_min"],
            "high": best_arm["ratio_max"],
            "_at": "realized median runs",
        },
        # The null with nineteen geometric looks, and the paths per configuration.
        "false_certification_two_arms": {
            "_in": "app:app-best-arm",
            "value": false_rate_k2,
            "low": false_ci_k2[0],
            "high": false_ci_k2[1],
            "_at": "false-certification rates are",
        },
        "false_certification_four_arms": {
            "_in": "app:app-best-arm",
            "value": false_rate_k4,
            "_at": "at $k=2$ and",
        },
        "paths_per_configuration": {
            "_in": "app:app-best-arm",
            "value": best_arm["n_runs_per_cell"],
            "_at": "configurations of $k$ and $g$ runs",
        },
    },
    "peeking_dichotomy": {
        "_in": ["sec:defects", "fig:peeking-dichotomy"],
        "nominal_levels": {
            "high": alpha_high,
            "low": alpha_low,
            "_at": ["two nominal levels", "(left) and"],
        },
        "exact_bounds": {
            "high": bound_high,
            "low": bound_low,
            "_at": "against the bounds",
        },
        "eprocess_realized_rates_at_max_looks": {
            "high": eproc_high,
            "low": eproc_low,
            "_at": "e-process realized rates are",
        },
        "binomial_band_level_percent": {
            "value": band_level_percent,
            "_at": "shaded bands are",
        },
        "null_trials": {
            "value": peeking["grid"]["n_trials"],
            "_at": r"$k \in \{1, 2, 5, 10, 20, 50, 100\}$ and",
        },
    },
    "real_corpus_deployment": {
        "_in": ["sec:exp-registries", "fig:real-corpus-deployment"],
        "switch_excess_search_debt_nats": {
            "value": switch_excess_nats,
            "_at": "the median switched trial owes",
        },
        "trials_with_posted_results": {
            "value": n_trials_with_results,
            "_at": "median search debt",
        },
        "leaderboard_debt_nats_per_year": {
            "value": board_slope_nats_per_year,
            "_at": "leaderboard debt climbs by a pooled",
        },
        "boards": {"value": n_boards, "_in": ["fig:real-corpus-deployment"]},
        "boards_with_positive_slope": {"value": n_boards_positive, "_at": "boards,"},
    },
}

out = RESULTS / "numbers_2_body_numbers.json"
with out.open("w", encoding="utf-8") as fh:
    json.dump(NUMBERS, fh, indent=1, sort_keys=True)
    fh.write("\n")

print(f"wrote results/{out.name}")
