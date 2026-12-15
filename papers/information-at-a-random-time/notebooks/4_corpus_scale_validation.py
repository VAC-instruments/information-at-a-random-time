# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.4
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # The COMPare trials
#
# This notebook reads the search debt on the COMPare trials from its stored run summary,
# `results/compare_trials_search_debt.json`, and writes its numbers. The paper reports
# this study.
#
# It reads stored summaries only. It runs no simulation, loads no model and fits
# nothing anew. Every derived quantity that the run also recorded is checked against the
# recorded value.
#
# Output: `results/numbers_4_corpus_scale_validation.json`.

# %%
import json
import math
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # the recorded kernel runs with notebooks/ as its working directory
    ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

RESULTS = ROOT / "results"


def load(name):
    with (RESULTS / f"{name}.json").open(encoding="utf-8") as fh:
        return json.load(fh)


trials = load("compare_trials_search_debt")

CHECKS = []


def check(name, derived, recorded, tol=1e-9):
    """Record a derived quantity beside the value the run stored."""
    CHECKS.append((name, float(derived), float(recorded), abs(float(derived) - float(recorded))))
    assert math.isclose(derived, recorded, rel_tol=0.0, abs_tol=tol), name
    return float(derived)


def reported(value, at):
    """A value with the words that stand just before it in a text that prints it."""
    return {"value": float(value), "_at": at}


# %% [markdown]
# ## 1. The clinical-trial corpus
#
# The search debt of a trial is read off integer outcome counts, for an audit prior uniform
# over the prespecified and the added outcomes and a selection uniform over the correctly
# reported ones. It has two parts, a suppression debt and an undeclared-search debt, and
# the cell below checks that they add up to the total. The results table lists 67 trials
# (its two untitled column-total rows are not trials). The corpus has 65 usable trials.
# COMPare's decision was to require a correction letter for 55 of them and not for 9, and
# the remaining one has a blank entry in the column of final decisions.

# %%
led = trials["debt_summary"]
flag = trials["H1_debt_and_letter_decision"]
prov = trials["provenance"]
# The level of the stored bootstrap interval of the group gap (`ci95`).
CI_LEVEL = 0.95

n_trials = prov["n_usable_trials"]
n_flagged = flag["n_flagged"]
n_unflagged = flag["n_nonflagged"]
n_no_decision = n_trials - n_flagged - n_unflagged

# The usable trials are the table's trials less those without an outcome library.
check(
    "trials: usable trials = trials in the table - trials without an outcome library",
    prov["n_rows"] - prov["n_excluded_no_library"],
    n_trials,
)

# The total debt is the sum of the two costs.
mean_k_total = check(
    "trials: mean total debt = suppression + undeclared search",
    led["mean_k_supp"] + led["mean_k_add"],
    led["mean_k_total"],
)
# The reported group gap is the difference of the two group medians.
median_gap = check(
    "trials: median group gap = flagged median - unflagged median",
    flag["median_k_flagged"] - flag["median_k_nonflagged"],
    flag["obs_median_diff"],
)

print(f"trials: {n_trials} usable ({n_flagged} flagged, {n_unflagged} unflagged, "
      f"{n_no_decision} without a final decision)")
print(f"trials: mean total debt {mean_k_total:.4f} nats, median {led['median_k_total']:.4f}, "
      f"max {led['max_k_total']:.4f}")
print(f"trials: median group gap {median_gap:.4f} nats, "
      f"permutation p {flag['perm_p_value']:.4f}")

# %% [markdown]
# ### The derivation checks
#
# Each row is a quantity this notebook derives from the stored rows beside the value the run
# recorded for it. The notebook stops at a difference above the tolerance of `check`.

# %%
width = max(len(n) for n, *_ in CHECKS)
for name, derived, recorded, diff in CHECKS:
    print(f"{name:<{width}}  derived {derived: .12g}  recorded {recorded: .12g}  diff {diff:.2e}")
print(f"\n{len(CHECKS)} checks, largest difference {max(c[3] for c in CHECKS):.2e}")

# %% [markdown]
# ## 2. The numbers
#
# The numbers of the study at full precision, with the counts and the corpus size
# beside the quantities read off them. The keys `_at` and `_in` in the file serve a
# comparison of a text with the file: `_at` gives words that stand just before a number,
# and `_in` names a section, figure or table of a text by its label.

# %%
numbers = {
    "clinical_trial_corpus": {
        "n_usable_trials": reported(
            n_trials, "the public results table lists compare's $67$ trials; $"),
        "n_records_in_table": reported(prov["n_rows"], "the public results table lists compare's $"),
        "n_excluded_no_outcome_library": {
            "value": float(prov["n_excluded_no_library"]), "_in": "app:b-exp-compare"},
        "mean_total_debt_nats": {
            **reported(mean_k_total, "the corpus the mean total debt is $"), "_in": "app:b-exp-compare"},
        "median_total_debt_nats": {
            **reported(led["median_k_total"], "The median is $"), "_in": "app:b-exp-compare"},
        "mean_suppression_debt_nats": {
            **reported(led["mean_k_supp"], "nats, split $"), "_in": "app:b-exp-compare"},
        "mean_undeclared_search_debt_nats": {
            **reported(led["mean_k_add"], "suppression $+ "), "_in": "app:b-exp-compare"},
        "max_total_debt_nats": reported(led["max_k_total"], "nats and the maximum $"),
        "median_debt_flagged_nats": reported(
            flag["median_k_flagged"], "the two groups: median $\\hat k$ is $"),
        "median_debt_unflagged_nats": reported(
            flag["median_k_nonflagged"], "(letter-required) trials versus $"),
        "median_group_gap_nats": {
            **reported(median_gap, "The median gap of $"), "_in": "app:b-exp-compare"},
        "group_gap_ci_level": {
            **reported(CI_LEVEL, "has a two-sample bootstrap $"), "_in": "app:b-exp-compare"},
        "group_gap_ci_low_nats": {
            **reported(flag["ci95"][0], "confidence interval $["), "_in": "app:b-exp-compare"},
        "group_gap_ci_high_nats": reported(flag["ci95"][1], "interval $[0.29,\\,"),
        "group_gap_permutation_p": reported(
            flag["perm_p_value"], "excludes zero (permutation $p="),
        "n_flagged_trials": reported(n_flagged, "nats on the $"),
        "n_unflagged_trials": reported(n_unflagged, "trials versus $0.18$ on the $"),
        "n_trials_without_final_decision": {
            "value": float(n_no_decision), "_in": "app:b-exp-compare"},
    },
}

# %% [markdown]
# The paper prints the COMPare study in two places, its experiments section
# and the appendix section on the COMPare trials. Each group below lists the values that
# one of them prints.

# %%
places = {
    "compare_in_the_experiments": {
        "_in": "sec:exp-registries",
        "median_debt_flagged_nats": reported(flag["median_k_flagged"], "$\\hat K$ is $"),
        "median_debt_unflagged_nats": reported(flag["median_k_nonflagged"], "letter and $"),
        "median_group_gap_nats": reported(median_gap, "other $9$ (gap $"),
        "group_gap_ci_nats": [
            reported(flag["ci95"][0], "$0.80$, interval $["),
            reported(flag["ci95"][1], "interval $[0.29,"),
        ],
        "n_flagged_trials": n_flagged,
        "n_unflagged_trials": n_unflagged,
    },
    "compare_in_its_appendix": {
        "_in": "app:b-exp-compare",
        "n_records_in_table": prov["n_rows"],
        "n_usable_trials": n_trials,
        "n_trials_with_final_decision": n_flagged + n_unflagged,
        "n_flagged_trials": n_flagged,
        "n_unflagged_trials": n_unflagged,
        "mean_total_debt_nats": reported(mean_k_total, "total debt is $"),
        "median_total_debt_nats": reported(led["median_k_total"], "The median is $"),
        "mean_suppression_debt_nats": reported(led["mean_k_supp"], "nats, split $"),
        "mean_undeclared_search_debt_nats": reported(led["mean_k_add"], "suppression $+"),
        "max_total_debt_nats": reported(led["max_k_total"], "the maximum $"),
        "median_debt_flagged_nats": reported(flag["median_k_flagged"], "$\\hat K$ is $"),
        "median_debt_unflagged_nats": reported(flag["median_k_nonflagged"], "trials versus $"),
        "median_group_gap_nats": reported(median_gap, "median gap of $"),
        "group_gap_ci_level": reported(CI_LEVEL, "two-sample bootstrap $"),
        "group_gap_ci_nats": [
            reported(flag["ci95"][0], "confidence interval $["),
            reported(flag["ci95"][1], "interval $[0.29,"),
        ],
        "group_gap_permutation_p": reported(flag["perm_p_value"], "(permutation $p="),
    },
}
for name, group in places.items():
    print(name, {k: v for k, v in group.items() if k != "_in"})

out = RESULTS / "numbers_4_corpus_scale_validation.json"
with out.open("w", encoding="utf-8") as fh:
    json.dump({**numbers, **places}, fh, indent=1, sort_keys=False)
    fh.write("\n")
n_values = sum(len(group) for group in numbers.values())
print(f"wrote {out.relative_to(ROOT)}: {n_values} values in {len(numbers)} groups, "
      f"and the values printed by {len(places)} parts of the paper")

# %% [markdown]
# ## 3. What was written

# %%
for rel in ("results/numbers_4_corpus_scale_validation.json",):
    path = ROOT / rel
    print(f"{rel:<52s} {path.stat().st_size:>7d} bytes")
