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
# # The timing panel on semi-synthetic click streams
#
# This notebook computes every number the paper reports about the timing panel on the click streams built from the
# Upworthy Research Archive, and the paper's results table. It runs no experiment and draws no random numbers. It writes
# two files:
#
# * `results/numbers_timing_panel.json`, the numbers at full precision;
# * `tables/upworthy_timing_reports.tex`, the paper's table: the three reports that read every trajectory.
#
# It reads the stored summaries of two runs, which `reproduce/upworthy_timing_panel.py` and
# `reproduce/upworthy_anticipation_index.py` repeat from the public archive file:
#
# | summary | content |
# |---|---|
# | `results/upworthy_timing_panel_summary.json` | for each reporting rule and unit model, the estimated debt and its permutation floor under a grouping by percentile bins, and the local dimension of the product-limit clock of each reporting time, which differs from one only through the share of the reports at the first look |
# | `results/upworthy_anticipation_index_summary.json` | the same ensembles under the paper's grouping, with the estimated anticipation index of each trajectory: its mean, spread and percentiles, and a permutation floor for each |
#
# The paper's grouping takes the percentile bins of the current log e-value and of its running maximum before the
# look, with the discovery level as a bin edge in both, and a flag for whether the current value is below the running
# maximum, equal to it, or a new strict maximum. Its cells are the ones whose grouping is `flag_thr`.
#
# The keys `at` and `_in` in the file of numbers serve a comparison of a text with the file. `at` gives words that
# stand just before a number, and `_in` names a section, figure or table of a text by its label.

# %%
import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # a notebook kernel runs in notebooks/ and has no __file__
    ROOT = Path.cwd().parent
RESULTS = ROOT / "results"
TABLES = ROOT / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def read_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def fixed(value: float, digits: int) -> str:
    """The stored value at `digits` decimals, rounding its shortest decimal form half up."""
    return str(Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def scientific(value: float, digits: int = 2) -> str:
    """The stored value as a mantissa with `digits` decimals times a power of ten, in TeX."""
    d = Decimal(repr(float(value)))
    exponent = d.copy_abs().adjusted()
    mantissa = d.scaleb(-exponent).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    if mantissa.copy_abs() >= 10:
        exponent += 1
        mantissa = d.scaleb(-exponent).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return f"{mantissa}\\times10^{{{exponent}}}"


NUMBERS: dict[str, dict] = {}


def record(name: str, anchors: list[str], values: dict) -> None:
    NUMBERS[name] = {"at": anchors, **values}


CHECKS: list[tuple[str, bool]] = []


def check(name: str, holds: bool) -> None:
    CHECKS.append((name, bool(holds)))
    assert holds, name


panel = read_json("upworthy_timing_panel_summary.json")
index = read_json("upworthy_anticipation_index_summary.json")

# %% [markdown]
# ## The run
#
# Both summaries store the run's settings: the archive file and its filters, the number of looks, the replicate
# click streams per arm and the permutations behind each floor. They store the same settings, read from the same
# archive file. Four constants of the run are not stored with them: the quadrature of the mixture over $\eta$, the
# percentile bins of each grouping coordinate, the impression floor on a package and the discovery level. They are
# stated here as parameters.
#
# The archive file is the exploratory one, with 22,666 packages in 4,873 tests. A test is kept when the archive does
# not flag it for a possible failure of the randomization, when at least two of its packages have the impression
# floor, and when its control has clicks. The packages with the impression floor are the kept ones. The control of a
# test is its kept package that was created first, and the other kept packages are its treatment arms. Each treatment
# arm has one trajectory per replicate click stream.

# %%
QUADRATURE_NODES = 64
PERCENTILE_BINS = 20
MIN_IMPRESSIONS = 1_000
DISCOVERY_LEVEL = 20

settings = panel["provenance"]
check(
    "both summaries store the same settings and archive file",
    {k: v for k, v in index["provenance"].items() if k != "ensemble_code"} == settings,
)
archive = settings["build_stats"]
looks = settings["t_looks"]
streams_per_arm = settings["r_reps"]
permutations = settings["n_perm"]
retained_tests = (
    archive["tests_in_file"]
    - archive["tests_problem"]
    - archive["tests_fewer_than_two_packages"]
    - archive["tests_control_zero_clicks"]
)
trajectories = archive["arms"] * streams_per_arm
for unit in ("iid", "wor"):
    ensemble = settings["ensemble"][unit]
    check(f"retained tests = file - flagged - short - no clicks ({unit})", retained_tests == ensemble["n_tests"])
    check(f"trajectories = treatment arms x replicate streams ({unit})", trajectories == ensemble["n_trajectories"])
    check(f"looks per trajectory ({unit})", ensemble["T"] == looks)
print(f"retained tests {retained_tests}, treatment arms {archive['arms']}, trajectories {trajectories}")
print(f"looks {looks}, replicate streams per arm {streams_per_arm}, permutations {permutations}")

# The run's counts and constants print as integers in the paper's appendix on the timing panel.
NUMBERS["run"] = {
    "_in": ["app:b-exp-upworthy"],
    "packages_in_file": archive["packages_in_file"],
    "tests_in_file": archive["tests_in_file"],
    "tests_flagged": archive["tests_problem"],
    "tests_with_fewer_than_two_packages": archive["tests_fewer_than_two_packages"],
    "tests_whose_control_has_no_clicks": archive["tests_control_zero_clicks"],
    "treatment_arms": archive["arms"],
    "retained_tests": retained_tests,
    "months": archive["months"],
    "looks": looks,
    "replicate_streams_per_arm": streams_per_arm,
    "trajectories": trajectories,
    "permutations": permutations,
    "quadrature_nodes": QUADRATURE_NODES,
    "percentile_bins": PERCENTILE_BINS,
    "min_impressions": MIN_IMPRESSIONS,
    "discovery_level": DISCOVERY_LEVEL,
}

# %% [markdown]
# ## The two summaries read the same ensembles
#
# The second summary re-reads the trajectories of the first. As a control, its cells under the first summary's
# groupings must equal the first summary's cells: the same debts bit for bit, on the same number of trajectories.

# %%
first = {c["cell_id"]: c for c in panel["cells"]}
second = {c["cell_id"]: c for c in index["cells"]}
shared = sorted(set(first) & set(second))
check("the second summary has eight of the first summary's cells", len(shared) == 8)
for cid in shared:
    a, b = first[cid], second[cid]
    check(f"{cid}: same rule, grouping and unit model", (a["rule"], a["grouping"], a["unit_model"]) == (b["rule"], b["grouping"], b["unit_model"]))
    check(f"{cid}: debt equal bit for bit", a["debt"] == b["debt"])
    check(f"{cid}: same number of trajectories", a["n_realisations"] == b["n_realisations"])
print(f"{len(shared)} shared cells, every debt equal bit for bit")

# %% [markdown]
# ## The table
#
# One row per reporting rule and unit model, from the paper's grouping. The discovery report is the first look at
# which the e-value reaches the level, or the last look if it never does; the last-maximum and first-maximum reports
# are the last and first looks at which the e-value attains its maximum. These three reports read every trajectory,
# and their six rows are the paper's table.
#
# Each row reads the estimated debt, its permutation floor (mean and standard deviation over the permutations), the
# excess of the debt over the floor, and the spread of the estimated anticipation index across trajectories with the
# mean of its permutation floor. Debts and excesses print in nats at three decimals, or in scientific notation below
# $10^{-3}$, and an exact zero prints as $0$. Floors and their standard deviations print in scientific notation.
#
# Checks: the excess is the debt less the floor; the mean index is one by construction; the discovery report, a
# stopping time the grouping resolves, reads a debt of exactly zero and an index of exactly one on every trajectory;
# each row reads every trajectory; each maximum report's debt exceeds its floor more than eight hundred times.

# %%
REPORTS = [
    ("Discovery (stopping time)", "discovery"),
    ("Last maximum", "lastmax"),
    ("First maximum", "lookahead"),
]
UNITS = [("independent", "iid"), ("without replacement", "wor")]
cells = {
    (c["rule"], c["unit_model"]): c
    for c in index["cells"]
    if c["grouping"] == "flag_thr" and c["rule"] in {rule for _, rule in REPORTS}
}
check("the paper's grouping has one cell per report and unit model", len(cells) == len(REPORTS) * len(UNITS))


def nats(value: float) -> str:
    if value == 0:
        return "$0$"
    return f"${scientific(value)}$" if abs(value) < 1e-3 else f"${fixed(value, 3)}$"


def spread(value: float) -> str:
    return "$0$" if value == 0 else f"${fixed(value, 3)}$"


HEAD = [
    r"\begin{tabular}{@{}llrrrr@{}}",
    r"\toprule",
    r"Report & Unit model & Debt & Floor (sd) & Excess & Index sd (floor) \\",
    r"\midrule",
]
FOOT = [r"\bottomrule", r"\end{tabular}"]
rows: dict[str, list[str]] = {}
ratio = {}
for label, rule in REPORTS:
    rows[rule] = []
    for i, (unit_label, unit) in enumerate(UNITS):
        c = cells[(rule, unit)]
        check(f"{rule} {unit}: excess = debt - floor",
              math.isclose(c["debt_excess_over_floor"], c["debt"] - c["debt_permutation_floor"], rel_tol=1e-12, abs_tol=1e-18))
        check(f"{rule} {unit}: mean index is one", abs(c["index_mean"] - 1.0) <= 1e-12)
        check(f"{rule} {unit}: trajectories read", c["n_realisations"] == trajectories)
        if rule == "discovery":
            check(f"{rule} {unit}: debt exactly zero", c["debt"] == 0.0)
            check(f"{rule} {unit}: index exactly one on every trajectory",
                  c["index_sd"] == 0.0 and c["index_min"] == c["index_max"] == 1.0)
        else:
            ratio[(rule, unit)] = c["debt"] / c["debt_permutation_floor"]
        floor = f"${scientific(c['debt_permutation_floor'])}$ (${scientific(c['debt_permutation_sd'])}$)"
        row = [label if i == 0 else "", unit_label, nats(c["debt"]), floor, nats(c["debt_excess_over_floor"]),
               f"{spread(c['index_sd'])} (${fixed(c['index_sd_floor_mean'], 3)}$)"]
        rows[rule].append(" & ".join(row) + r" \\")
for rule in ("lastmax", "lookahead"):
    for _, unit in UNITS:
        check(f"{rule} {unit}: debt more than 800 times its floor", ratio[(rule, unit)] > 800)


def tabular(rules: list[str]) -> str:
    """The `tabular` of these reports' rows, without caption or label."""
    return "\n".join(HEAD + [line for rule in rules for line in rows[rule]] + FOOT) + "\n"


every_trajectory = ["discovery", "lastmax", "lookahead"]
(TABLES / "upworthy_timing_reports.tex").write_text(tabular(every_trajectory))
print(tabular(every_trajectory))
print("debt over floor:", {f"{r} {u}": round(v, 1) for (r, u), v in ratio.items()})

# %% [markdown]
# ## The numbers
#
# Beside the table's readings, the file gives the share of trajectories that the discovery report places at the last
# look, the percentiles of the index of the last-maximum report, and the covariance of the index with the final log
# e-value, read against its permutation floor as a $z$-score. The reading of a report is its excess over the floor.


# %%
def by_unit(rule: str, key: str) -> list[float]:
    return [cells[(rule, unit)][key] for _, unit in UNITS]


maximum_rules = ("lastmax", "lookahead")
max_index_sd = [cells[(r, u)]["index_sd"] for r in maximum_rules for _, u in UNITS]
max_index_floor = [cells[(r, u)]["index_sd_floor_mean"] for r in maximum_rules for _, u in UNITS]
max_cov_z = [cells[(r, u)]["cov_final_excess_z"] for r in maximum_rules for _, u in UNITS]
discovery_iid_first = next(
    c for c in panel["cells"] if c["rule"] == "discovery" and c["unit_model"] == "iid" and c["cell_id"] in second
)
check("the discovery report's censored share does not depend on the grouping",
      discovery_iid_first["tau_frac_censored"] == cells[("discovery", "iid")]["tau_frac_censored"])

record(
    "headline_reading",
    ["estimator reads a debt of about"],
    {"last_maximum": by_unit("lastmax", "debt_excess_over_floor")},
)
record(
    "maximum_reports_caption",
    ["The maximum reports read"],
    {"last_maximum": by_unit("lastmax", "debt_excess_over_floor"),
     "first_maximum": by_unit("lookahead", "debt_excess_over_floor")},
)
record(
    "discovery_reported_at_last_look",
    ["on a minority of trajectories:", "reported at the last look with independent clicks, and"],
    {"share": by_unit("discovery", "tau_frac_censored")},
)
record(
    "discovery_floors",
    ["under both unit models, against permutation floors of"],
    {"floor": by_unit("discovery", "debt_permutation_floor")},
)
record(
    "last_maximum_reading",
    ["interim look. It reads", "is anticipatory and reads"],
    {"reading": by_unit("lastmax", "debt_excess_over_floor")},
)
record(
    "last_maximum_floor_multiple",
    ["from finite pools, about"],
    {"debt_over_floor": [ratio[("lastmax", u)] for _, u in UNITS]},
)
record(
    "maximum_reports_floor_multiple",
    ["Each reading is more than"],
    {"smallest_debt_over_floor": min(ratio[(r, u)] for r in maximum_rules for _, u in UNITS)},
)
record(
    "first_maximum_reading",
    ["at more than one look, reads", "attains its maximum, reads"],
    {"reading": by_unit("lookahead", "debt_excess_over_floor")},
)
record(
    "maximum_reports_index_spread",
    ["with a standard deviation between", "against permutation floors between"],
    {"index_sd": [min(max_index_sd), max(max_index_sd)], "floor": [min(max_index_floor), max(max_index_floor)]},
)
record(
    "last_maximum_index_spread",
    ["index has standard deviation", "against a floor of"],
    {"index_sd": by_unit("lastmax", "index_sd"), "floor": by_unit("lastmax", "index_sd_floor_mean")},
)
record(
    "last_maximum_index_percentiles",
    ["percentiles are"],
    {"q05": cells[("lastmax", "iid")]["index_q05"], "q95": cells[("lastmax", "iid")]["index_q95"]},
)
record(
    "maximum_reports_covariance_z",
    ["of its permuted values by"],
    {"z": [min(max_cov_z), max(max_cov_z)]},
)
for name in ("headline_reading", "maximum_reports_caption", "discovery_reported_at_last_look", "discovery_floors",
             "last_maximum_reading", "first_maximum_reading", "maximum_reports_index_spread",
             "last_maximum_index_spread", "last_maximum_index_percentiles"):
    print(name, {k: v for k, v in NUMBERS[name].items() if k != "at"})

# %% [markdown]
# ## The values by the place that prints them
#
# The paper prints this study in the introduction, in the experiments section with its table, and in the
# appendix section on the timing panel. Each group below lists values printed in the places named by its `_in`.

# %%
NUMBERS["introduction"] = {
    "_in": "sec:intro",
    "last_maximum_reading": by_unit("lastmax", "debt_excess_over_floor"),
}
NUMBERS["experiments"] = {
    "_in": "sec:exp-click-streams",
    "last_maximum_reading": [
        {"value": v, "at": a}
        for v, a in zip(
            by_unit("lastmax", "debt_excess_over_floor"), ("anticipatory and reads $", "clicks and $"), strict=True
        )
    ],
    "last_maximum_index_sd": [
        {"value": v, "at": a}
        for v, a in zip(by_unit("lastmax", "index_sd"), ("standard deviation $", "$0.800$ and $"), strict=True)
    ],
    "last_maximum_index_sd_floor": [
        {"value": v, "at": a}
        for v, a in zip(by_unit("lastmax", "index_sd_floor_mean"), ("a floor of $", "a floor of $"), strict=True)
    ],
}
NUMBERS["timing_panel_appendix"] = {
    "_in": ["app:b-exp-upworthy", "tab:upworthy-timing"],
    "last_maximum_reading": by_unit("lastmax", "debt_excess_over_floor"),
    "first_maximum_reading": by_unit("lookahead", "debt_excess_over_floor"),
    "discovery_share_reported_at_the_last_look": by_unit("discovery", "tau_frac_censored"),
    "discovery_floor": by_unit("discovery", "debt_permutation_floor"),
    "maximum_reports_index_sd": [min(max_index_sd), max(max_index_sd)],
    "maximum_reports_index_sd_floor": [min(max_index_floor), max(max_index_floor)],
    "last_maximum_index_percentiles_5_95": [
        cells[("lastmax", "iid")]["index_q05"], cells[("lastmax", "iid")]["index_q95"]],
    "maximum_reports_covariance_z": [min(max_cov_z), max(max_cov_z)],
}
for name in ("introduction", "experiments", "timing_panel_appendix"):
    print(name, {k: v for k, v in NUMBERS[name].items() if k != "_in"})

# %% [markdown]
# ## Checks and the file

# %%
width = max(len(name) for name, _ in CHECKS)
for name, holds in CHECKS:
    print(f"{name:<{width}}  {'ok' if holds else 'FAILED'}")
out = RESULTS / "numbers_timing_panel.json"
out.write_text(json.dumps(NUMBERS, indent=1) + "\n")
print(f"{len(CHECKS)} checks hold; wrote {len(NUMBERS)} groups to results/{out.name}")
