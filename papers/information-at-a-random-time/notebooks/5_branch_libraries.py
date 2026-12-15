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
# # The search debt on the trial registry
#
# This notebook reads the trial registry as a library of analyses through the search
# debt, and writes its numbers from the stored runs: on 16,769 registered clinical trials
# with posted results, the suppression and undeclared-search debts and their matcher
# sensitivity. The paper reports this study.
#
# The notebook reads stored run summaries under `../results/` and nothing else. It runs
# no experiment and draws no figure. Nothing in it is random: every value is read, or
# computed from values that are read, so a rerun in the recorded environment writes the
# same bytes.
#
# **Outputs**
#
# * `results/numbers_5_branch_libraries.json`: the numbers of the registry study, at full
#   precision.
#
# The last cell reads the registry check behind the choice of the version-0 library.

# %%
import json
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # the recorded kernel's working directory is notebooks/
    ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

RESULTS = ROOT / "results"


def load(name: str) -> dict:
    """One stored run summary, read by its descriptive name."""
    with (RESULTS / name).open(encoding="utf-8") as fh:
        return json.load(fh)


registry = load("full_scale_search_debt_ledger.json")
current_record = load("current_record_concordance.json")

for label, run in (
    ("registry-scale search-debt ledger", registry),
    ("current record against posted results", current_record),
):
    print(f"{label:46s}  keys={len(run)}")

# %% [markdown]
# ## The debts and their matcher sensitivity
#
# The search debt of a trial is read off the outcomes as first registered and as posted with
# the results, on 16,769 trials of ClinicalTrials.gov. The audit prior is uniform over the
# registered outcomes and the posted ones that match none of them, and the selection is
# uniform over the registered outcomes that were posted; for any other selection on these the
# mean debt is larger. The study took 17,988 trials
# with a posted primary outcome, in the order in which the registry returns trials with
# results, and kept those whose first registered version was retrieved and lists a primary
# outcome.

# %%
ledger = registry["debt_summary"]
switch = registry["H1_debt_and_switch_flag"]
direction = registry["H1_direction_check"]
sensitivity = registry["matcher_threshold_sensitivity"]
counts = registry["matcher_independent_count_signal"]

print(f"trials pulled with posted primaries: {registry['provenance']['n_pulled_with_posted_primaries']}")
print(f"usable (original and posted primary): {registry['provenance']['n_usable_orig_and_posted']}")
print(f"matcher: {registry['provenance']['matcher']}")
print(f"\nmean total debt      {ledger['mean_k_total']!r}")
print(f"median total debt    {ledger['median_k_total']!r}")
print(f"  suppression (mean) {ledger['mean_k_supp']!r}")
print(f"  undeclared (mean)  {ledger['mean_k_add']!r}")
print(f"90th percentile      {ledger['p90_k_total']!r}")
print(f"maximum              {ledger['max_k_total']!r}")
print(f"switched fraction    {ledger['frac_switched']!r}")

# %%
print(f"{'threshold':>10}  {'median K':>20}  {'switch rate':>20}")
for key in ("thr_0.4", "thr_0.5", "thr_0.6"):
    cell = sensitivity[key]
    print(f"{key.removeprefix('thr_'):>10}  {cell['median_k']!r:>20}  {cell['switch_rate']!r:>20}")

print("\ncount-only signal (no text matching):")
print(f"  post more primaries  {counts['frac_posted_more_primaries']!r}")
print(f"  post fewer primaries {counts['frac_posted_fewer_primaries']!r}")
print(f"  mean expansion       {counts['mean_primary_count_delta']!r}")

print(f"\nswitched {switch['n_switched']} vs concordant {switch['n_concordant']}")
print(f"  median K switched   {switch['median_k_switched']!r}")
print(f"  median K concordant {switch['median_k_concordant']!r}")
print(f"  median gap          {switch['obs_median_diff']!r}")
print(f"  bootstrap 95% CI    {switch['ci95']}")
print(f"  rank-biserial       {switch['rank_biserial_effect']!r}")
print(f"  Spearman rho vs severity {direction['spearman_k_vs_primary_severity']!r}")

# %% [markdown]
# ## The reported numbers
#
# The numbers of the registry study at full precision, with the parameters that a text
# quotes as decimals (a matcher threshold, a confidence level) beside the measurements.
# The keys `_at` and `_in` in the file serve a comparison of a text with the file: `_at`
# gives words that stand just before a number, and `_in` names a section, figure or table
# of a text by its label.

# %%
def at(value: float, anchor) -> dict:
    """One value, with the words that stand just before it in a text that quotes it."""
    return {"value": value, "_at": anchor}


# %%
registry_scale = {
    "current_record_sample_trials": at(
        current_record["page_trials"], "reported ones: on the first $"
    ),
    "mean_total_debt": {
        **at(ledger["mean_k_total"], "the mean total debt is $"), "_in": "app:b-exp-registry"},
    "median_total_debt": {
        **at(ledger["median_k_total"], r"The median is $"), "_in": "app:b-exp-registry"},
    "mean_suppression_debt": {
        **at(ledger["mean_k_supp"], r"nats, split $"), "_in": "app:b-exp-registry"},
    "mean_undeclared_search_debt": {
        **at(ledger["mean_k_add"], r"suppression $+ "), "_in": "app:b-exp-registry"},
    "p90_total_debt": at(ledger["p90_k_total"], "the $90$th percentile $"),
    "max_total_debt": {
        **at(ledger["max_k_total"], "and the maximum $"), "_in": "app:b-exp-registry"},
    "matcher_threshold_default": at(0.5, "reaches the threshold $"),
    "matcher_threshold_low": at(0.4, r"Moving the threshold over $\{"),
    "matcher_threshold_mid": at(0.5, r"the threshold over $\{0.4,"),
    "matcher_threshold_high": at(0.6, r"over $\{0.4,0.5,"),
    "median_debt_threshold_low": at(
        sensitivity["thr_0.4"]["median_k"], r"moves the median debt over $\{"
    ),
    "median_debt_threshold_mid": at(
        sensitivity["thr_0.5"]["median_k"], r"median debt over $\{0.60,"
    ),
    "median_debt_threshold_high": at(
        sensitivity["thr_0.6"]["median_k"], r"debt over $\{0.60,0.79,"
    ),
    "switch_rate_threshold_low": at(
        sensitivity["thr_0.4"]["switch_rate"], r"primary-switch rate over $\{"
    ),
    "switch_rate_threshold_mid": at(
        sensitivity["thr_0.5"]["switch_rate"], r"rate over $\{40.4\%,"
    ),
    "switch_rate_threshold_high": at(
        sensitivity["thr_0.6"]["switch_rate"], r"over $\{40.4\%,45.8\%,"
    ),
    "frac_posting_more_primaries": at(
        counts["frac_posted_more_primaries"], "of primary outcomes, "
    ),
    "frac_posting_fewer_primaries": at(
        counts["frac_posted_fewer_primaries"],
        "primary outcomes than they registered and ",
    ),
    "mean_primary_count_expansion": at(
        counts["mean_primary_count_delta"], "post fewer, a mean expansion of "
    ),
    "switched_fraction": at(ledger["frac_switched"], "By this flag $"),
    "median_debt_switched": at(
        switch["median_k_switched"], r"the groups: median $\hat K$ is $"
    ),
    "median_debt_concordant": at(
        switch["median_k_concordant"], "switched trials versus "
    ),
    "median_debt_gap": at(
        switch["obs_median_diff"],
        ["concordant ones. The median gap of $", "The median switched trial owes ", "switched primary outcomes owes "],
    ),
    "bootstrap_confidence_level": at(0.95, ["$1.72$ nats has a two-sample bootstrap $", "its two-sample bootstrap "]),
    "median_gap_ci_low": {
        **at(switch["ci95"][0], r"$95\%$ confidence interval $["), "_in": "app:b-exp-registry"},
    "median_gap_ci_high": at(switch["ci95"][1], r"interval $[1.66,"),
    "rank_biserial_effect": at(
        switch["rank_biserial_effect"], "rank-biserial effect "
    ),
    "spearman_debt_vs_switch_severity": at(
        direction["spearman_k_vs_primary_severity"],
        r"added primaries) at spearman $\rho=",
    ),
}

# %%
numbers = {
    "registry_scale_search_debt_ledger": registry_scale,
}

# %% [markdown]
# The paper prints the registry study in its abstract and in three sections: its
# introduction, its experiments section, and the appendix section on the registered clinical
# trials. Each group below lists the values that one of the three sections prints.

# %%
places = {
    "registry_in_the_introduction": {
        "_in": "sec:intro",
        "median_debt_gap_nats": switch["obs_median_diff"],
    },
    "registry_in_the_experiments": {
        "_in": "sec:exp-registries",
        "n_trials": registry["provenance"]["n_usable_orig_and_posted"],
        "switched_fraction": at(ledger["frac_switched"], "posted results, $"),
        "median_debt_switched_nats": at(switch["median_k_switched"], "concordant one ($"),
        "median_debt_concordant_nats": at(switch["median_k_concordant"], "($2.01$ against $"),
        "median_debt_gap_nats": at(switch["obs_median_diff"], "trial owes $"),
        "median_debt_gap_ci_level": at(0.95, ["two-sample bootstrap $", "$0.29$; bootstrap $"]),
        "median_debt_gap_ci_nats": [
            at(switch["ci95"][0], "$95\\%$ interval $["),
            at(switch["ci95"][1], "interval $[1.66,"),
        ],
    },
    "registry_in_its_appendix": {
        "_in": "app:b-exp-registry",
        "n_trials": registry["provenance"]["n_usable_orig_and_posted"],
        "n_trials_with_a_posted_primary": registry["provenance"]["n_pulled_with_posted_primaries"],
        "n_switched_trials": switch["n_switched"],
        "n_concordant_trials": switch["n_concordant"],
        "n_trials_on_the_current_record_page": current_record["page_trials"],
        "mean_total_debt_nats": at(ledger["mean_k_total"], "total debt is $"),
        "median_total_debt_nats": at(ledger["median_k_total"], "The median is $"),
        "mean_suppression_debt_nats": at(ledger["mean_k_supp"], "nats, split $"),
        "mean_undeclared_search_debt_nats": at(ledger["mean_k_add"], "suppression $+"),
        "p90_total_debt_nats": at(ledger["p90_k_total"], "percentile $"),
        "max_total_debt_nats": at(ledger["max_k_total"], "the maximum $"),
        "switched_fraction": at(ledger["frac_switched"], "By this flag $"),
        "matcher_thresholds": [
            at(0.4, "threshold over $\\{"),
            at(0.5, ["the threshold $", "over $\\{0.4,"]),
            at(0.6, "over $\\{0.4,0.5,"),
        ],
        "median_debt_by_threshold_nats": [
            at(sensitivity[f"thr_{t}"]["median_k"], anchor)
            for t, anchor in zip((0.4, 0.5, 0.6), ("debt over $\\{", "over $\\{0.60,", "$\\{0.60,0.79,"), strict=True)
        ],
        "switch_rate_by_threshold": [
            at(sensitivity[f"thr_{t}"]["switch_rate"], anchor)
            for t, anchor in zip(
                (0.4, 0.5, 0.6), ("rate over $\\{", "over $\\{40.4\\%,", "$\\{40.4\\%,45.8\\%,"), strict=True
            )
        ],
        "fraction_posting_more_primaries": at(counts["frac_posted_more_primaries"], "primary outcomes, $"),
        "fraction_posting_fewer_primaries": at(counts["frac_posted_fewer_primaries"], "registered and $"),
        "mean_primary_count_expansion": at(counts["mean_primary_count_delta"], "expansion of $+"),
        "median_debt_switched_nats": at(switch["median_k_switched"], "$\\hat K$ is $"),
        "median_debt_concordant_nats": at(switch["median_k_concordant"], "trials versus $"),
        "median_debt_gap_nats": at(switch["obs_median_diff"], "median gap of $"),
        "median_debt_gap_ci_level": at(0.95, "two-sample bootstrap $"),
        "median_debt_gap_ci_nats": [
            at(switch["ci95"][0], "confidence interval $["),
            at(switch["ci95"][1], "interval $[1.66,"),
        ],
        "rank_biserial_effect": at(switch["rank_biserial_effect"], "rank-biserial effect $"),
        "spearman_debt_vs_switch_severity": at(direction["spearman_k_vs_primary_severity"], "Spearman $\\rho="),
    },
}

# The paper prints three p-values as bounds. The permutation test draws 10,000 permutations
# and none reaches the observed gap; the two rank tests underflow in double precision.
assert switch["perm_p_value"] == 0.0
assert switch["mannwhitney_p_greater"] == direction["p_value"] == 0.0

RESULTS.mkdir(exist_ok=True)
(RESULTS / "numbers_5_branch_libraries.json").write_text(
    json.dumps({**numbers, **places}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(f"recorded {sum(len(group) for group in numbers.values())} values in "
      f"{len(numbers)} groups, and the values printed by {len(places)} parts of the paper")
for name, group in numbers.items():
    print(f"   {name:36s} {len(group):>3}")
for name, group in places.items():
    print(name, {k: v for k, v in group.items() if k != "_in"})

# %% [markdown]
# ## The current record against the posted results
#
# The registry study reads each trial's outcome library as it stood at
# version 0 of the change history, because on a $1000$-trial sample the *current*
# registered primaries and the posted primaries almost never differ. That sample is
# one results page of the registry, read by `reproduce/current_record_concordance.py`
# into `results/current_record_concordance.json`. The script compares the two primary
# sets with the matcher that the study applies to the version-0 library. As a positive
# control it pairs each trial's current primaries with the posted primaries of the
# next trial on the page, where nearly every pair should differ. The registry is live,
# so the file also records the registry's data timestamp for the reading. The sample
# size is recorded above with the numbers of the registry study; the cell below reads the
# comparison and checks both claims.

# %%
compared = current_record["compared_trials"]
print(f"registry data timestamp: {current_record['registry_data_timestamp']}")
print(f"trials compared: {compared} of the {current_record['page_trials']} on the page")
print(f"current and posted primaries differ: {current_record['differing_trials']}")
print(f"registered and posted primary counts differ: "
      f"{current_record['count_mismatch_trials']}")
print(f"control, each trial against the next trial's posted primaries: "
      f"{current_record['control_differing_trials']} of {compared} differ")
assert current_record["differing_trials"] <= compared // 100
assert current_record["count_mismatch_trials"] <= compared // 100
assert current_record["control_differing_share"] >= 0.9
