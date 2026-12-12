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
# # The numbers of the anticipation ledger
#
# This notebook records the numbers of the paper's ledger at full precision:
# the three terms of a time's mutual information with the path, their sum, and
# the anticipation distance. The terms come from exact enumerations, and the
# distance is the value of a convex program.
#
# 1. **The reporting rules.** Five reporting rules are enumerated exactly at
#    horizon eight on the wealth process `E_t = prod_{s <= t} (1 + xi_s / 2)`.
#    The notebook records the full argmax rule's anticipation debt and the mean
#    of its reported wealth, which the paper prints, and the expected logarithm
#    of wealth at the reported time against the debt, for the full and the
#    windowed argmax rules.
# 2. **The three-step instance.** Five times on three fair signs, with their
#    ledgers in the figure `instance_ledger`. The notebook records the argmax
#    time's debt, debt plus revision, clock alignment, debt floor and the mass
#    of its reciprocal tilt; the positive-field time's debt and distance; and the
#    anticipation index of each of the five times.
# 3. **The argmax time across horizons.** Every ledger quantity of the argmax
#    time of a fair walk is computed exactly at horizons two through twelve,
#    with the anticipation distance solved through nine. The notebook records
#    the share of the debt in the mutual information at the two ends of the
#    horizon range, the revision and the total at the longest horizon, the
#    distance at three horizons, and the two ends of the range of the debt
#    floor's ratio to the debt.
#
# **What it reads.** The stored outputs of the three enumerations in
# `../results/` (`reporting_rule_ledger.json`, `horizon_scaling.json`,
# `worked_instance_ledger.json`), which the scripts `reporting_rules.py`,
# `horizon_scaling.py` and `worked_instance_ledger.py` in `../reproduce/` repeat.
# The derived quantities, sums, ratios and rationals, are computed here from the
# stored rows, and the anticipation indices from the instance's own module
# `../reproduce/worked_instance_field.py`.
#
# **What it writes.** `results/numbers_ledger.json`.
#
# **The check.** Every value is asserted to round to the digits listed beside
# it, so a run that reaches the end has reproduced them all.

# %%
from __future__ import annotations

import json
import math
import sys
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path

try:
    ROOT = Path(__file__).parents[1]
except NameError:  # a kernel has no __file__; the notebook runs in notebooks/
    ROOT = Path.cwd().parent

RESULTS = ROOT / "results"
print("reads: results/reporting_rule_ledger.json, results/horizon_scaling.json, results/worked_instance_ledger.json")

# %% [markdown]
# ## The stored runs
#
# `reporting_rule_ledger.json` has one record per reporting rule at horizon
# eight, each with the three ledger terms (`debt`, `alignment`, `revision`),
# their sum (`mi`), the debt floor (`floor`), the mean reported wealth
# (`wealth`) and its mean logarithm at the reported time (`log_wealth`).
#
# `horizon_scaling.json` has one row per horizon from two through twelve
# with the same ledger fields, and the anticipation distance `D` on the rows
# where the convex program was solved.
#
# `worked_instance_ledger.json` has one record per time of the three-step
# instance, each with the three ledger terms, their sum, the debt floor, the
# distance `D`, the conditional timing entropy `H_cond`, the entropy `H` of the
# time's law, and the exact rationals `E_FT` and `law` as strings. Beside the
# five records it has the diagnostics of the instance's polytope.

# %%
ledger = json.loads((RESULTS / "reporting_rule_ledger.json").read_text(encoding="utf-8"))
horizon = json.loads((RESULTS / "horizon_scaling.json").read_text(encoding="utf-8"))
instance = json.loads((RESULTS / "worked_instance_ledger.json").read_text(encoding="utf-8"))

rules = ledger["rules"]
rows = {int(row["T"]): row for row in horizon}
times = instance["times"]

print(f"horizon of the rule enumeration: {ledger['T']}")
print(f"rules: {', '.join(sorted(rules))}")
print(
    f"horizons: {min(rows)}..{max(rows)}  "
    f"(distance on {sorted(T for T, r in rows.items() if 'D' in r)})"
)
print(f"instance: horizon {instance['T']}, {instance['atoms']} atoms, {len(times)} times")
print(f"times: {', '.join(sorted(times))}")

# %% [markdown]
# ## The derived quantities
#
# Six numbers are sums, ratios or rationals of stored quantities. Each is formed
# here from the rows above and kept at full precision.
#
# * The share of the debt in the mutual information, `debt / mi`, at the
#   shortest and the longest horizon.
# * The two ends of the range of the debt floor's ratio to the debt, `floor /
#   debt`, over the horizons where the debt is positive.
# * The mass `E[F_T]` of the argmax time's reciprocal tilt, which the instance
#   ledger stores as an exact rational string.
# * The instance argmax time's debt plus revision, `debt + revision`. By the
#   ledger it equals the mutual information less the clock alignment; the cell
#   asserts that, and that the time's distance lies below it.


# %%
def debt_share(T: int) -> float:
    """The share of the debt in the time's mutual information."""
    row = rows[T]
    return row["debt"] / row["mi"]


floor_ratio = {T: row["floor"] / row["debt"] for T, row in rows.items() if row["debt"] > 0}
T_ratio_min = min(floor_ratio, key=floor_ratio.__getitem__)
T_ratio_max = max(floor_ratio, key=floor_ratio.__getitem__)

argmax_tilt_mass = float(Fraction(times["argmax"]["E_FT"]))

print(
    f"debt share: {debt_share(min(rows))!r} at T={min(rows)}, "
    f"{debt_share(max(rows))!r} at T={max(rows)}"
)
print(f"floor/debt over {len(floor_ratio)} horizons with positive debt:")
print(f"  lowest  {floor_ratio[T_ratio_min]!r} at T={T_ratio_min}")
print(f"  highest {floor_ratio[T_ratio_max]!r} at T={T_ratio_max}")
print(f"argmax reciprocal-tilt mass: {times['argmax']['E_FT']} = {argmax_tilt_mass!r}")

# The instance's debt floor is the negative logarithm of that mass. The two
# stored quantities agree.
assert math.isclose(
    times["argmax"]["floor"], -math.log(argmax_tilt_mass), rel_tol=0.0, abs_tol=1e-15
), (times["argmax"]["floor"], -math.log(argmax_tilt_mass))
print(f"-log E[F_T] = {-math.log(argmax_tilt_mass)!r} = the stored floor")

instance_argmax_debt_plus_revision = times["argmax"]["debt"] + times["argmax"]["revision"]
assert math.isclose(
    instance_argmax_debt_plus_revision, times["argmax"]["mi"] - times["argmax"]["alignment"], rel_tol=1e-14
), (instance_argmax_debt_plus_revision, times["argmax"]["mi"] - times["argmax"]["alignment"])
assert times["argmax"]["D_status"] == "optimal" and times["argmax"]["D"] < instance_argmax_debt_plus_revision
print(
    f"argmax debt + revision = {instance_argmax_debt_plus_revision!r}, "
    f"alignment {times['argmax']['alignment']!r}, distance {times['argmax']['D']!r}"
)

# %% [markdown]
# ## The anticipation index of the five times
#
# The anticipation index of a time is the sum over $t$ of
# $P(\tau = t \mid \mathcal{F}_t)$, the diagonal of its density field. The field
# of each of the five times comes from the instance's own module in exact
# rationals, so each index is an exact rational on every one of the eight paths.
# Its mean is one for every time. It is identically one for the first-success
# time and the late-information time, the two pseudo-stopping times of the
# instance, and takes the values listed in the cell for the other three.

# %%
sys.path.insert(0, str(ROOT / "reproduce"))
from worked_instance_field import COINS, TIMES, fields, joint_law  # noqa: E402
from worked_instance_field import T as INSTANCE_T  # noqa: E402

assert set(TIMES) == set(times) and INSTANCE_T == instance["T"]
index_values = {}
for name, tau in TIMES.items():
    field = fields(joint_law(tau))
    index = [sum(field[(t, path[:t], t)] for t in range(1, INSTANCE_T + 1)) for path in COINS]
    assert sum(index) == len(COINS), name
    index_values[name] = sorted(set(index))
    print(f"{name:27s} index {', '.join(str(v) for v in index_values[name])}")
assert index_values == {
    "first-success": [1],
    "argmax": [Fraction(1, 4), Fraction(3, 4), Fraction(5, 4), Fraction(7, 4)],
    "randomized look-ahead": [Fraction(1, 2), Fraction(3, 4), Fraction(5, 4), Fraction(3, 2)],
    "positive-field": [Fraction(7, 8), Fraction(9, 8)],
    "late-information": [1],
}

# %% [markdown]
# ## The record
#
# Each value has a `source`, which says what it is. The keys `_at` and `_in`
# serve a comparison of a text with the file. `_at` gives words that stand just
# before a number, and `_in` names the place: a source file, or a section,
# figure or table of a text by its label.
#
# The instance's argmax time and the reporting rule of the same name are
# different times at different horizons, so the instance's keys say so.

# %%
argmax = rules["argmax"]
half_argmax = rules["half-argmax"]
instance_argmax = times["argmax"]
positive_field = times["positive-field"]

reported = {
    "reporting_rule_ledger": {
        "_in": ["sec:ledger", "sec:exact-checks", "sec:taxonomy", "app:b-deferred-ledger", "fig:eval-rules"],
        "argmax_debt": {
            "_at": ["the full argmax report has a debt of", "with debts $0.62$ and"],
            "value": argmax["debt"],
            "source": "the full argmax rule's anticipation debt",
        },
        "argmax_reported_wealth_mean": {
            "_at": "multiplies expected reported wealth by",
            "value": argmax["wealth"],
            "source": "the full argmax rule's mean reported wealth",
        },
        "argmax_log_wealth_at_reported_time": {
            "_at": "at the reported time it is",
            "value": argmax["log_wealth"],
            "source": "the full argmax rule's mean logarithm of wealth at the reported time",
        },
        "argmax_debt_as_the_bound_on_log_wealth": {
            "_at": "against a debt of",
            "value": argmax["debt"],
            "source": "the full argmax rule's anticipation debt, the bound on its mean log-wealth",
        },
        "half_argmax_log_wealth_at_reported_time": {
            "_at": "for the full argmax report and",
            "value": half_argmax["log_wealth"],
            "source": "the windowed argmax rule's mean logarithm of wealth at the reported time",
        },
        "half_argmax_debt_as_the_bound_on_log_wealth": {
            "_at": "$0.226$ against",
            "value": half_argmax["debt"],
            "source": "the windowed argmax rule's anticipation debt, the bound on its mean log-wealth",
        },
    },
    "argmax_horizon_scaling": {
        "_in": ["sec:ledger", "sec:exact-checks", "app:b-deferred-ledger", "fig:horizon-scaling"],
        "debt_share_of_mutual_information_shortest_horizon": {
            "_at": "the mutual information falls from",
            "value": debt_share(2),
            "source": "debt divided by mutual information at the shortest horizon",
        },
        "debt_share_of_mutual_information_longest_horizon": {
            "_at": "at $t=2$ to",
            "value": debt_share(12),
            "source": "debt divided by mutual information at the longest horizon",
        },
        "revision_longest_horizon": {
            "_at": "of the three terms, reaching",
            "value": rows[12]["revision"],
            "source": "the post-time revision at the longest horizon",
        },
        "mutual_information_longest_horizon": {
            "_at": "reaching $1.27$ of the",
            "value": rows[12]["mi"],
            "source": "the total nats, the mutual information, at the longest horizon",
        },
        "distance_at_the_last_solved_horizon": {
            "_at": "$t=2$ and $t=3$ to",
            "value": rows[9]["D"],
            "source": "the anticipation distance at the last horizon the program solved",
        },
        "floor_to_debt_ratio_lowest": {
            "_at": "tracks the debt at a ratio between",
            "value": floor_ratio[T_ratio_min],
            "source": "the lowest ratio of the debt floor to the debt across horizons",
        },
        "floor_to_debt_ratio_highest": {
            "_at": "between $0.796$ and",
            "value": floor_ratio[T_ratio_max],
            "source": "the highest ratio of the debt floor to the debt across horizons",
        },
        "distance_before_the_parity_reversal": {
            "_at": "accordingly lowers it from",
            "value": rows[6]["D"],
            "source": "the anticipation distance at the horizon before the reversal",
        },
        "distance_after_the_parity_reversal": {
            "_at": "lowers it from $0.852$ to",
            "value": rows[7]["D"],
            "source": "the anticipation distance at the horizon after the reversal",
        },
    },
    "anticipation_distance": {
        "_in": "sec:worked",
        "instance_positive_field_distance": {
            "_at": "its distance exceeds its debt,",
            "value": positive_field["D"],
            "source": "the instance positive-field time's anticipation distance",
        },
        "instance_positive_field_debt": {
            "_at": "$0.0338$ against",
            "value": positive_field["debt"],
            "source": "the instance positive-field time's anticipation debt",
        },
    },
    "worked_instance": {
        "_in": ["sec:ledger", "sec:worked"],
        "instance_argmax_reciprocal_tilt_mass": {
            "_at": "the reciprocal tilt has mass only",
            "value": argmax_tilt_mass,
            "source": "the mass $\\E[F_T]$ of the instance argmax time's reciprocal tilt",
        },
        "instance_argmax_debt_floor": {
            "_at": "and the debt floor $",
            "value": instance_argmax["floor"],
            "source": "the instance argmax time's debt floor",
        },
        "instance_argmax_debt": {
            "_at": "the four rungs (figure",
            "value": instance_argmax["debt"],
            "source": "the instance argmax time's anticipation debt",
        },
    },
    "distance_against_ledger": {
        "_in": "sec:ledger",
        "instance_argmax_debt_plus_revision_above_distance": {
            "_at": "debt plus revision $",
            "value": instance_argmax_debt_plus_revision,
            "source": "the instance argmax time's debt plus revision, an upper bound on its distance",
        },
        "instance_argmax_alignment": {
            "_at": "higher by the alignment,",
            "value": instance_argmax["alignment"],
            "source": "the instance argmax time's clock alignment, by which debt plus revision falls short of the mutual information",
        },
    },
}

print(f"{sum(len(group) - 1 for group in reported.values())} values in {len(reported)} groups")

# %% [markdown]
# ## Every value rounds to its listed digits
#
# The precision is read from the listed spelling, and both rounding conventions
# are allowed, so a value exactly half way between two spellings passes on
# either.

# %%
PRINTED = {
    "argmax_debt": "0.703",
    "argmax_reported_wealth_mean": "2.16",
    "argmax_log_wealth_at_reported_time": "0.394",
    "argmax_debt_as_the_bound_on_log_wealth": "0.703",
    "half_argmax_log_wealth_at_reported_time": "0.226",
    "half_argmax_debt_as_the_bound_on_log_wealth": "0.554",
    "debt_share_of_mutual_information_shortest_horizon": "0.500",
    "debt_share_of_mutual_information_longest_horizon": "0.289",
    "revision_longest_horizon": "1.27",
    "mutual_information_longest_horizon": "2.35",
    "distance_at_the_last_solved_horizon": "0.882",
    "floor_to_debt_ratio_lowest": "0.796",
    "floor_to_debt_ratio_highest": "0.849",
    "distance_before_the_parity_reversal": "0.852",
    "distance_after_the_parity_reversal": "0.849",
    "instance_positive_field_distance": "0.0338",
    "instance_positive_field_debt": "0.0212",
    "instance_argmax_reciprocal_tilt_mass": "0.71875",
    "instance_argmax_debt_floor": "0.330",
    "instance_argmax_debt": "0.389",
    "instance_argmax_debt_plus_revision_above_distance": "0.909",
    "instance_argmax_alignment": "0.131",
}


def spellings(value: float, places: int) -> set[str]:
    """How `value` prints at `places` decimals under either rounding convention."""
    step = Decimal(1).scaleb(-places)
    exact = Decimal(repr(float(value)))
    return {str(exact.quantize(step, rounding=rule)) for rule in (ROUND_HALF_EVEN, ROUND_HALF_UP)}


records = {key: rec for group in reported.values() for key, rec in group.items() if key != "_in"}
assert set(records) == set(PRINTED), set(records) ^ set(PRINTED)

print(f"{'key':52s} {'full precision':24s} {'printed':8s}")
for key, printed in PRINTED.items():
    value = records[key]["value"]
    places = len(printed.split(".")[1])
    assert printed in spellings(value, places), (key, value, printed, spellings(value, places))
    print(f"{key:52s} {value!r:24s} {printed:8s} ok")

# %% [markdown]
# ## The values by the place that prints them
#
# Two groups list the values of the three-step instance by the place that
# prints them. The paper's section on the ledger and the ladder gives the argmax
# time's debt, debt plus revision and clock alignment. Its appendix on five
# enumerated times gives the indices of the five times, the argmax time's
# reciprocal-tilt mass and debt floor, and the positive-field time's distance and
# debt.

# %%
places = {
    "ledger_and_ladder": {
        "_in": "sec:ledger",
        "instance_argmax_debt": instance_argmax["debt"],
        "instance_argmax_debt_plus_revision": instance_argmax_debt_plus_revision,
        "instance_argmax_alignment": instance_argmax["alignment"],
    },
    "enumerated_instance": {
        "_in": "sec:worked",
        "instance_argmax_reciprocal_tilt_mass": argmax_tilt_mass,
        "instance_argmax_debt_floor": instance_argmax["floor"],
        "instance_positive_field_distance": positive_field["D"],
        "instance_positive_field_debt": positive_field["debt"],
        "anticipation_index_values": {name: [str(v) for v in values] for name, values in index_values.items()},
    },
}
for name, group in places.items():
    print(name, {k: v for k, v in group.items() if k != "_in"})

# %% [markdown]
# ## Writing the record

# %%
out = RESULTS / "numbers_ledger.json"
out.write_text(json.dumps({**reported, **places}, indent=1) + "\n", encoding="utf-8")
print(f"wrote {out.relative_to(ROOT)}  ({out.stat().st_size} bytes)")
