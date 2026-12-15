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
# # The numbers of the factorization experiments, study by study
#
# This notebook computes the numbers of four studies that the paper reports: the debt of the hot-hand selection, the
# e-inflation ledger, the price of choosing the reported time, and the model search. It reads the stored results in
# `results/` and writes the numbers at full precision to `results/numbers_supplement.json`. It runs no experiment. A
# few values are exact enumerations or short exact sums; the markdown says so where it happens.
#
# Each section reads a study's stored results or computes its values exactly, checks the relations between the values,
# and records them under the name of the study. The keys `at` and `_in` in the file serve a comparison of a text with
# the file: `at` gives words that stand just before a number, and `_in` names a study, or a section, figure or table of
# the paper by its label.

# %%
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # a notebook kernel runs in notebooks/ and has no __file__
    ROOT = Path.cwd().parent
RESULTS = ROOT / "results"


def read_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def read_jsonl(name: str) -> list[dict]:
    return [json.loads(line) for line in (RESULTS / name).read_text().splitlines() if line.strip()]


NUMBERS: dict[str, dict] = {}


def record(section: str, values: dict) -> None:
    """Store a study's values under its name."""
    NUMBERS[section] = {"_in": section, **values}


def close(a: float, b: float, rel: float = 1e-12, abs_: float = 1e-15) -> bool:
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


# %% [markdown]
# ## The debt of the hot-hand selection
#
# The anticipation debt $\mathbb{E}[\log M_\tau]$ of the post-streak selection is computed here exactly, from the
# factor that the paper's proposition on this selection gives. The law is that of $n$ fair flips given that a streak
# occurs, and $\tau$ is uniform on the streak positions. The factor is the product over $s \le t$ of
# $(1 - N_{<s}\,\mathbb{E}[N^{-1} \mid \mathcal{F}_s]) / (1 - N_{<s}\,\mathbb{E}[N^{-1} \mid \mathcal{F}_{s-1}])$, with
# $N$ the number of streak positions and $N_{<s}$ the number before $s$. The conditional expectations follow from the
# law of the number of streak positions still to come, which depends only on the current run of hits and on the
# flips left. A recursion over the run (capped at the streak length) and the streak positions seen so far then gives
# the debt and, by the same weights, the exact rate $\mathbb{E}[X_\tau]$. The cell checks that rate against the rate
# of the forward recursion, which runs over other states, and checks that the debt vanishes at $n = k + 2$, where the
# time is a pseudo-stopping time.

# %%
if str(ROOT / "reproduce") not in sys.path:
    sys.path.insert(0, str(ROOT / "reproduce"))
from hot_hand_rate import post_streak_rate  # noqa: E402

STREAK = 3
RATE_FLIPS = 99  # 100 flips; the count of streaks starts at the second flip
# the exact rate by streak length and number of flips seen
exact_rate = {str(k): {str(n): r for n, r in post_streak_rate(k, RATE_FLIPS).items()} for k in range(1, 6)}


def post_streak_debt(k: int, n: int) -> tuple[float, float]:
    """The debt E[log M_tau] and the rate E[X_tau] of the uniform post-streak selection on n flips, streak length k."""
    # law[r, m, j]: probability that the next m flips, from a run of r hits, make j more streak positions
    law = np.zeros((k + 1, n + 1, n + 1))
    law[:, 0, 0] = 1.0
    for m in range(1, n + 1):
        for r in range(k + 1):
            for x in (0, 1):
                r2 = min(r + 1, k) if x else 0
                hit = int(r2 == k)
                law[r, m, hit:] += 0.5 * law[r2, m - 1, : n + 1 - hit]

    def inverse_count(r: int, c: int, s: int) -> float:
        """E[1/N | F_s] for a run of r hits and c streak positions up to s + 1."""
        m = max(n - 1 - s, 0)
        return float(law[r, m, : m + 1] @ (1.0 / (c + np.arange(m + 1))))

    states = {(0, 0): (1.0, 0.0)}  # (run, streak positions up to t + 1) -> (probability, probability * log M_t)
    debt = rate = 0.0
    for t in range(1, n + 1):
        nxt: dict[tuple[int, int], tuple[float, float]] = {}
        for (r, c), (p, plog) in states.items():
            before = c - int(r == k)  # streak positions before t
            for x in (0, 1):
                r2 = min(r + 1, k) if x else 0
                c2 = c + int(r2 == k and t < n)
                p2, plog2 = p / 2, plog / 2
                if before > 0:
                    num = 1.0 - before * inverse_count(r2, c2, t)
                    den = 1.0 - before * inverse_count(r, c, t - 1)
                    if num > 1e-9:  # a factor that vanishes leaves no streak position after it
                        plog2 += p2 * math.log(num / den)
                if r == k:  # t is a streak position, selected with probability E[1/N | F_t]
                    debt += plog2 * inverse_count(r2, c2, t)
                    rate += p2 * x * inverse_count(r2, c2, t)
                q, qlog = nxt.get((r2, c2), (0.0, 0.0))
                nxt[(r2, c2)] = (q + p2, qlog + plog2)
        states = nxt
    streak = sum(p for (_, c), (p, _) in states.items() if c > 0)
    return debt / streak, rate / streak


for k in (1, 2, 3):
    pseudo_debt, pseudo_rate = post_streak_debt(k, k + 2)
    assert pseudo_debt == 0.0 and close(pseudo_rate, exact_rate[str(k)][str(k + 2)])
post_streak_debt_headline, post_streak_rate_headline = post_streak_debt(STREAK, RATE_FLIPS)
assert close(post_streak_rate_headline, exact_rate[str(STREAK)][str(RATE_FLIPS)], rel=1e-12)

# the debt as the paper prints it in its experiments section
NUMBERS["experiments"] = {
    "_in": "sec:exact-checks",
    "hot_hand_debt_three_heads_99_flips": post_streak_debt_headline,
}
print(json.dumps(NUMBERS["experiments"], indent=1))

# %% [markdown]
# ## The e-process ledger across the taxonomy
#
# The cell reads the block `arm_a_enumerated_exact` of `results/e_inflation_ledger_summary.json`: the exact arm at
# horizon $7$ with a hidden stop-coin ($6^7$ paths). It also checks two of the run's verdicts on that arm. Each time's
# record gives the oracle witness $E = M$, the family's supremum and infimum of $\mathbb{E}[E_\tau]$ with the members
# that attain them, the gap in nats, and the factor's diagnostics.

# %%
from survival_factorization_taxonomy import ALPHABET, PROBS, STOP_HAZARD  # noqa: E402

ledger = read_json("e_inflation_ledger_summary.json")
exact_arm = ledger["arm_a_enumerated_exact"]["per_time"]
ANTICIPATORY = ("honest_last_visit_nbhd", "last_passage_above_0", "anticipatory_interval_argmin", "clairvoyant_argmax")
DAMPED = next(name for name in exact_arm["stopping_first_passage_2"]["by_eprocess"] if name.startswith("damped"))
assert ledger["verdicts"]["P1_identity"]["pass"] and ledger["verdicts"]["P2_guarantee_side"]["pass"]
assert exact_arm["honest_last_visit_nbhd"]["family_sup_E_E_tau"] < 1 < exact_arm["honest_last_visit_nbhd"]["oracle_witness"]["E_E_tau"]

# The exact arm's walk has the step law of `reproduce/survival_factorization_taxonomy.py`. Each tilt check of the
# record stores kappa(theta) = E[exp(theta xi)], and the hidden coin's time, the first step at which the coin shows
# one, capped at the horizon T, has mean (1 - (1 - h)^T) / h, with h the per-step probability of a one.
exact_mechanism = ledger["arm_a_enumerated_exact"]["mechanism"]
for theta, check in exact_mechanism["stopping_first_passage_2"]["tilt_check"].items():
    step_mgf = sum(p * math.exp(float(theta.removeprefix("theta")) * x) for x, p in zip(ALPHABET, PROBS, strict=True))
    assert abs(check["kappa"] - step_mgf) < 1e-12, theta
coin_horizon = ledger["arm_a_enumerated_exact"]["config"]["T"]
coin_mean = (1 - (1 - STOP_HAZARD) ** coin_horizon) / STOP_HAZARD
assert abs(exact_mechanism["pseudo_stopping_hidden_coin"]["E_tau"] - coin_mean) < 1e-12
assert PROBS[ALPHABET.index(1)] == PROBS[ALPHABET.index(-1)]
# The family of 19 e-processes, read from the member names and the configuration the record stores: ten betting
# products, six exponential tilts, the plug-in bet, the uniform mixture of the ten bets, and one damped bet.
family = exact_arm["stopping_first_passage_2"]["by_eprocess"]
exact_config = ledger["arm_a_enumerated_exact"]["config"]
bet_sizes = sorted({abs(lam) for lam in exact_config["lambda_grid"]})
tilt_sizes = sorted({abs(float(name.removeprefix("exptilt_theta"))) for name in family if name.startswith("exptilt_theta")})
damped_bet = float(DAMPED.removeprefix("damped_supermart_lam").split("_g")[0])
assert DAMPED == f"damped_supermart_lam{damped_bet:.2f}_g{exact_config['damp_gamma']:.2f}"
assert sorted(family) == sorted(
    [f"betting_lam{lam:+.2f}" for lam in exact_config["lambda_grid"]]
    + [f"exptilt_theta{s * th:+.2f}" for th in tilt_sizes for s in (1, -1)]
    + ["adaptive_predictable", "mixture_uniform", DAMPED]
)
assert len(family) == exact_config["n_eprocesses"] == 19
# The plug-in member's constants, read from the shipped generator: its first bet is zero, the running variance is
# floored at 1e-3, and the ratio is clipped at the default cap.
import inspect  # noqa: E402
import overlap_staircase  # noqa: E402  (reproduce/ is on the path; the import ships the script with the notebook)

plug_in_source = inspect.getsource(overlap_staircase.adaptive_eprocess)
plug_in_cap = inspect.signature(overlap_staircase.adaptive_eprocess).parameters["cap"].default
assert "lam = np.zeros(N)" in plug_in_source
assert "np.maximum(run_sq / s - mean**2, 1e-3)" in plug_in_source
assert "np.clip(mean / var, -cap, cap)" in plug_in_source
record(
    "e-inflation-family",
    {
        "_in": ["sec:defects"],
        "bets": {"value": bet_sizes, "at": "\\lambda\\in\\{\\pm"},
        "tilts": {"value": tilt_sizes, "at": "\\theta\\in\\{\\pm"},
        "damped_bet": {"value": damped_bet, "at": "product at $\\lambda="},
        "damped_gamma": {"value": exact_config["damp_gamma"], "at": "damped by $"},
        "plug_in_clip": {"value": [-plug_in_cap, plug_in_cap], "at": "clipped to $[-"},
        "plug_in_variance_floor": 1e-3,
    },
)
record(
    "enumerated-walk-step-law",
    {
        "_in": ["sec:defects"],
        "zero_step": {"value": PROBS[ALPHABET.index(0)], "at": "is $0$ with probability"},
        "each_sign": {"value": PROBS[ALPHABET.index(1)], "at": "$\\pm1$ with probability"},
        "coin_shows_one": {"value": STOP_HAZARD, "at": "coin shows $1$ with probability"},
    },
)

record(
    "e-inflation-ledger",
    {
        "_in": ["sec:b-boundary", "sec:defects", "sec:exact-checks"],
        "damped_supermartingale_at_trivial_factor": [
            {"value": exact_arm[t]["by_eprocess"][DAMPED]["E_E_tau"], "at": a}
            for t, a in (
                ("stopping_first_passage_2", "supermartingale returns $"),
                ("pseudo_stopping_hidden_coin", "$0.667$ and $"),
            )
        ],
        "oracle_witness": {
            t: {"value": exact_arm[t]["oracle_witness"]["E_E_tau"], "at": a}
            for t, a in (
                ("last_passage_above_0", ["$\\E[M_\\tau]$ runs from $", "inflated, from $"]),
                ("clairvoyant_argmax", ["$1.528$ to $", "above $0$ to $"]),
            )
        },
        "last_visit_largest_factor_deviation": {
            "value": exact_arm["honest_last_visit_nbhd"]["diagnostics"]["max_abs_M_minus_1"],
            "at": "$\\max_{t,\\omega}|M_t-1|=",
        },
        "last_visit_family_supremum": {
            "value": exact_arm["honest_last_visit_nbhd"]["family_sup_E_E_tau"],
            "at": "$\\E[E_\\tau]$ is $",
        },
        "family_infimum_range": [
            {"value": min(exact_arm[t]["family_inf_E_E_tau"] for t in ANTICIPATORY), "at": "infimum between $"},
            {"value": max(exact_arm[t]["family_inf_E_E_tau"] for t in ANTICIPATORY), "at": "$0.320$ and $"},
        ],
    },
)
print(json.dumps(NUMBERS["e-inflation-ledger"], indent=1))

# %% [markdown]
# ## The price of choosing the reported time
#
# `results/overlap_staircase_summary.json` has one row per class, e-process and class size $k$, for the exact arm
# ($3^9$ paths) and the Gaussian arm ($100{,}000$ walks at $T = 256$): the members' means $a_j$ with their standard
# errors, the price $\log \mathbb{E}[E_{\tau_\star}]$, the overlap ratio and the bound's slack. The e-processes' parameters
# are part of their stored names (`betting_lam+0.60`, `damped_wald_lam+0.10_g0.995`). The Gaussian arm's nested levels
# are read from the line of `reproduce/overlap_staircase.py` that sets them. The cell also records a bound on the
# nested Wald price's largest move after $k = 4$: the move, rounded up at three decimals. Under a damped control the
# smallest member mean is the damping at the horizon, $\gamma^T$, exactly: the cell checks it against the exact arm
# to round-off and against the Gaussian arm's estimate within four standard errors.


# %%
def name_parameter(name: str, tag: str) -> float:
    """The parameter written into a stored e-process name, `wald_lam+0.10` -> 0.1."""
    return float(name.split(tag)[1].split("_")[0])


overlap = read_json("overlap_staircase_summary.json")
exact_rows = overlap["arm_a_enumerated_exact"]["rows"]
gaussian_rows = overlap["arm_b_gaussian_mc"]["rows"]
assert overlap["verdicts"]["Q1_optional_stopping"]["pass"] and overlap["verdicts"]["Q2_bound_equality_when_aj_1"]["pass"]


def overlap_row(rows: list[dict], family: str, eprocess: str, k: int) -> dict:
    (row,) = [r for r in rows if r["family"] == family and r["eprocess"] == eprocess and r["k"] == k]
    return row


def martingale(name: str) -> bool:
    return not name.startswith("damped")


exact_names = overlap["arm_a_enumerated_exact"]["config"]["eprocesses"]
gaussian_names = overlap["arm_b_gaussian_mc"]["config"]["eprocesses"]
BET = next(n for n in exact_names if n.startswith("betting_lam+"))
TILT_NAME = next(n for n in exact_names if n.startswith("exptilt_theta"))
WALD = next(n for n in gaussian_names if n.startswith("wald_lam+"))
MIXTURE = next(n for n in gaussian_names if n.startswith("normal_mixture_rho"))
standard_errors = [(a - 1) / s for r in gaussian_rows if martingale(r["eprocess"]) for a, s in zip(r["a_j"], r["a_j_se"]) if s > 0]
assert close(max(standard_errors), overlap["verdicts"]["Q5_price_positive_on_all_stopping_class"]["arm_b_max_a_j_excess_over_1_in_standard_errors"])
k_values = overlap["arm_b_gaussian_mc"]["config"]["k_values"]
nested_wald = [overlap_row(gaussian_rows, "nested_first_passage", WALD, k)["price_log_E_E_taustar"] for k in k_values]
plateau_move = max(abs(p - nested_wald[k_values.index(4)]) for p in nested_wald[k_values.index(4):])
plateau_bound = math.ceil(plateau_move * 1000) / 1000
assert plateau_move < plateau_bound
largest_k = max(k_values)
union = math.log(largest_k)
damped_rows = {"exact": [r for r in exact_rows if not martingale(r["eprocess"])], "gaussian": [r for r in gaussian_rows if not martingale(r["eprocess"])]}
DAMPED = {"exact": next(n for n in exact_names if not martingale(n)), "gaussian": next(n for n in gaussian_names if not martingale(n))}
horizon = {"exact": overlap["arm_a_enumerated_exact"]["config"]["T"], "gaussian": overlap["arm_b_gaussian_mc"]["config"]["T"]}
damping = {arm: name_parameter(name, "_g") for arm, name in DAMPED.items()}
damped_bet = {arm: name_parameter(name, "lam") for arm, name in DAMPED.items()}
smallest_damped_mean_exact = {arm: damping[arm] ** horizon[arm] for arm in DAMPED}
assert close(min(min(r["a_j"]) for r in damped_rows["exact"]), smallest_damped_mean_exact["exact"], rel=1e-10)
((gaussian_low_mean, gaussian_low_se),) = {
    min(zip(r["a_j"], r["a_j_se"])) for r in damped_rows["gaussian"] if min(r["a_j"]) == min(min(q["a_j"]) for q in damped_rows["gaussian"])
}
assert abs(gaussian_low_mean - smallest_damped_mean_exact["gaussian"]) <= 4 * gaussian_low_se
import overlap_staircase  # noqa: E402  (reproduce/ is on the path; the import ships the script with the notebook)

overlap_script = Path(overlap_staircase.__file__).read_text(encoding="utf-8")
LEVELS_LINE = "levels = np.linspace("
(levels_line,) = [line.strip() for line in overlap_script.splitlines() if line.strip().startswith(LEVELS_LINE)]
gaussian_levels = [float(x) for x in levels_line.removeprefix(LEVELS_LINE).removesuffix(", k)").split(", ")]
assert len(gaussian_levels) == 2 and 0 < gaussian_levels[0] < gaussian_levels[1]

record(
    "overlap-staircase",
    {
        "_in": ["app:b-deferred-selection", "fig:eval-overlap-staircase"],
        "k_grid": {"exact": sorted({r["k"] for r in exact_rows}), "gaussian": sorted({r["k"] for r in gaussian_rows})},
        "betting_parameter": {
            "value": name_parameter(BET, "lam"),
            "at": ["$\\xi_s$ at $\\lambda=\\pm", "betting e-process at $\\lambda="],
        },
        "tilt_parameter": {"value": name_parameter(TILT_NAME, "theta"), "at": "tilt at $\\theta="},
        "wald_parameter": {
            "value": name_parameter(WALD, "lam"),
            "at": ["X_t-\\lambda^2t/2)$ at $\\lambda=\\pm", "Wald e-process at $\\lambda="],
        },
        "mixture_scale": {"value": name_parameter(MIXTURE, "rho"), "at": "$\\lambda\\sim\\mathcal N(0,"},
        "class_of_two_price": {
            f: {"value": overlap_row(exact_rows, f, BET, 2)["price_log_E_E_taustar"], "at": a}
            for f, a in (("nested_first_passage", "already costs $"), ("disjoint_looks", "nested and $"))
        },
        "smallest_price_at_two_or_more": {
            "exact": {
                "value": min(r["price_log_E_E_taustar"] for r in exact_rows if martingale(r["eprocess"]) and r["k"] >= 2),
                "at": "exact arm is $",
            },
        },
        "wald_nested_price": {
            "at_4": {"value": nested_wald[k_values.index(4)], "at": "settles at $"},
            "at_largest": {"value": nested_wald[-1], "at": "doublings, ending at $"},
            "largest_move_after_4_bound": {"value": plateau_bound, "at": "moves by under $"},
        },
        "union_bound_over_price_at_largest": {
            f: {"value": union / overlap_row(gaussian_rows, f, WALD, largest_k)["price_log_E_E_taustar"], "at": a}
            for f, a in (("disjoint_looks", "$\\log k$ is $"), ("nested_first_passage", "disjoint price and $"))
        },
        "damped_control": {
            "exact": {
                "smallest_mean": {"value": min(min(r["a_j"]) for r in damped_rows["exact"]), "at": "$a_j$ is $0.9^9="},
                "largest_slack": {
                    "value": max(r["bound_slack"] for r in damped_rows["exact"]),
                    "at": "$t=9$, and the slack reaches $",
                },
            },
            "gaussian": {
                "largest_slack": {
                    "value": max(r["bound_slack"] for r in damped_rows["gaussian"]),
                    "at": "$t=256$, and the slack reaches $",
                },
            },
        },
        "damped_control_design": {
            "exact": {
                "bet": {"value": damped_bet["exact"], "at": "product at $\\lambda="},
                "damping": {
                    "value": damping["exact"],
                    "at": ["$\\lambda=0.6$ damped by $", "exact arm the smallest $a_j$ is $"],
                },
            },
            "gaussian": {
                "bet": {"value": damped_bet["gaussian"], "at": "martingale at $\\lambda="},
                "damping": {
                    "value": damping["gaussian"],
                    "at": ["$\\lambda=0.1$ damped by $", "Gaussian arm the smallest $a_j$ is $"],
                },
            },
        },
        "gaussian_smallest_damped_mean_exact": {"value": smallest_damped_mean_exact["gaussian"], "at": "$0.995^{256}="},
        "gaussian_nested_levels": [{"value": gaussian_levels[0], "at": "evenly from $"}, gaussian_levels[1]],
    },
)
print(json.dumps(NUMBERS["overlap-staircase"], indent=1))

# %% [markdown]
# ## The debt of best-of-$K$ model search, and its score gap
#
# `results/model_search_debt.json` (`reproduce/model_search_debt.py`): the exact anticipation debt
# $\mathbb{E}[\log M_{\hat\tau}]$ of a search that draws $K$ of $512$ cached configurations without replacement, in
# uniformly random order, and reports the first maximum of their validation scores, at $\hat\tau$. Per task and for a
# pool of $512$ distinct scores: the debt at each $K$, its fitted slope against $\log K$ over $K \ge 8$, the agreement
# of the mean of $\log M_{\hat\tau}$ over the stored sub-pools with the exact debt, and the gaps between the routes of
# the exact computation. The pools are the
# stored ones, `datasets[].pool_correct_counts` of `results/data_snooping_scaling_summary.json`, whose hash the debt
# file records. The cell checks the hash, recomputes three values of the debt with the module's exact routes, checks
# the tie-free debt against the paper's i.i.d. closed form at every $K$, and records: the level over the tasks rounded
# outward, the range of the slopes rounded outward, the tie-free debt at $K = 2$, $32$ and $256$, the number of distinct
# values among each pool's best $32$ scores, the largest gap between the debt of the four tasks other than adult and the
# tie-free debt, rounded up, adult's range rounded outward, and the largest $|z|$ of the Monte Carlo agreement, whose
# standard error comes from the exact variance of $\log M_{\hat\tau}$. It then breaks the ties among adult's best $32$
# scores, raising them so that they stay above every other member, and separately the ties below them, by shifts far
# below one count that never cross another value, and recomputes
# adult's debt with the module's exact route: breaking the top ties brings it within $0.01$ of the tie-free debt at every
# $K \ge 8$, rounded up, and breaking the ties below moves it less than breaking the top ones does.
#
# `results/data_snooping_scaling_summary.json`, block `results.summary`: the score gap of the same searches, the
# reported maximum less the mean of the $K$ scores, averaged over $500$ sub-pools per $K$, with its fitted slope
# against $\sqrt{\log K}$, with a $95\%$ BCa interval from resampling the six values of $K$ whose level the cell reads
# from the script that fits it. The slope is recorded as a share of the benchmark $\sqrt 2\,\hat\sigma$, with
# $\hat\sigma$ the mean over $K$ of the stored score standard deviation, as in the figure. The debt of a best-of-$K$
# selection among i.i.d. continuous scores is the paper's closed form, computed here with the digamma function.
#
# The shape of each task's pool needs its $512$ scores. The per-cell rows,
# `results/data_snooping_scaling_per_cell.jsonl`, determine them, and the cell recovers them. Each sub-pool was drawn with
# `numpy.random.default_rng(seed).choice(512, size=K, replace=False)`, $500$ times per $K$ in the order of the grid,
# with a seed between $42$ and $10{,}041$. Each score is a count of correct validation rows over the $7{,}000$ validation rows.
# For each of the $10{,}000$ possible seeds the cell replays the draws at $K = 2$ and keeps the seeds under which the
# stored maximum, mean and position of the maximum of all $500$ rows give each pool index one count. Exactly one seed
# survives for each task. Its draws at every $K$ give a linear system (the drawn counts sum to $K$ times the stored
# mean, in counts), solved by least squares and rounded. The cell then checks that the position and value of the
# maximum, the mean, the score gap and the standard deviation in every per-cell row, and the stored minimum, maximum
# and standard deviation of each pool, recompute bit for bit.
#
# From the recovered pools: the spread from the 75th to the 99th percentile in units of a Gaussian pool's spread,
# $(z_{0.99} - z_{0.75})\,\hat\sigma$ with the same $\hat\sigma$ as the benchmark, its range over the four tasks whose
# slope falls short of half the benchmark rounded outward, and its value on electricity.

# %%
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal  # noqa: E402

from scipy.special import digamma  # noqa: E402

search = read_json("data_snooping_scaling_summary.json")
search_summary = search["results"]["summary"]
FIT_K = [str(k) for k in search["config"]["k_grid"] if k >= search["config"]["k_min_for_fit"]]
tasks, pools = search["config"]["datasets"], search["config"]["synth_laws"]
task_rows = search_summary["per_dataset"]
pool_rows = search_summary["synthetic_laws"]


def outward(values: list[float], digits: int) -> list[float]:
    step = Decimal(1).scaleb(-digits)
    low = Decimal(repr(min(values))).quantize(step, rounding=ROUND_FLOOR)
    high = Decimal(repr(max(values))).quantize(step, rounding=ROUND_CEILING)
    return [float(low), float(high)]


def per_k(block: dict, key: str) -> list[float]:
    return [block["per_K"][k][key] for k in FIT_K]


def benchmark_share(block: dict) -> float:
    sigma = per_k(block, "sigma_V")
    return block["gap_vs_sqrt_logK"]["slope"] / (math.sqrt(2.0) * sum(sigma) / len(sigma))


def selection_debt(k: int) -> float:
    return float(sum((k - v) / (v * k) * (digamma(2 + v / (k - v)) - digamma(2)) for v in range(1, k)))


assert all(task_rows[t]["gap_vs_sqrt_logK"]["ci_lo"] > 0 for t in tasks)
assert selection_debt(2) == 0.25

POOL = search["config"]["k_pool"]
REPLICATES = search["config"]["n_replicates"]
GRID = search["config"]["k_grid"]
SEEDS = range(search["config"]["base_seed"], search["config"]["base_seed"] + 10_000)
validation_rows = {row["dataset"]: row["n_val"] for row in search["datasets"]}
search_cells = [row for row in read_jsonl("data_snooping_scaling_per_cell.jsonl") if not row.get("aggregate")]


def seed_fits(seed: int, pairs: list[tuple[int, int, int]], depth: int) -> bool:
    """Whether the first `depth` sub-pools of size 2 drawn under `seed` give each pool index one count."""
    rng = np.random.default_rng(seed)
    count_of: dict[int, int] = {}
    for position, high, low in pairs[:depth]:
        first, second = (int(j) for j in rng.choice(POOL, size=2, replace=False))
        if position == 2 and not low < high:
            return False
        for j, c in ((first, high if position == 1 else low), (second, low if position == 1 else high)):
            if count_of.setdefault(j, c) != c:
                return False
    return True


def recover_pool(task: str) -> np.ndarray:
    """The task's pool of validation-row counts, recovered from its per-cell rows and checked against all of them."""
    rows = [row for row in search_cells if row["label"] == task]
    assert [(row["K"], row["replicate"]) for row in rows] == [(k, i) for k in GRID for i in range(REPLICATES)]
    n_val = validation_rows[task]
    pairs = []
    for row in rows[:REPLICATES]:
        high = round(row["V_tau"] * n_val)
        pairs.append((row["tau_hat"], high, round(2 * row["V_avg"] * n_val) - high))
    seeds = [s for s in SEEDS if seed_fits(s, pairs, 40) and seed_fits(s, pairs, REPLICATES)]
    assert len(seeds) == 1, (task, seeds)
    rng = np.random.default_rng(seeds[0])
    draws = {}
    for k in GRID:
        draws[k] = np.array([rng.choice(POOL, size=k, replace=False) for _ in range(REPLICATES)])
    design = np.zeros((len(rows), POOL))
    for i, row in enumerate(rows):
        design[i, draws[row["K"]][row["replicate"]]] = 1.0
    drawn_sums = np.array([row["K"] * n_val * row["V_avg"] for row in rows])
    counts = np.rint(np.linalg.lstsq(design, drawn_sums, rcond=None)[0]).astype(np.int64)
    pool = counts / n_val
    for k in GRID:
        scores = pool[draws[k]]
        best = np.argmax(scores, axis=1)
        means = scores.mean(axis=1)
        gaps = scores[np.arange(REPLICATES), best] - means
        for i, row in enumerate(rows[GRID.index(k) * REPLICATES : (GRID.index(k) + 1) * REPLICATES]):
            assert (int(best[i]) + 1, float(scores[i, best[i]]), float(means[i]), float(gaps[i]),
                    float(scores[i].std(ddof=1))) == (row["tau_hat"], row["V_tau"], row["V_avg"], row["score_gap"],
                                                      row["sigma_V"]), (task, k, i)
    meta = next(row for row in search["datasets"] if row["dataset"] == task)
    assert (float(pool.min()), float(pool.max()), float(pool.std(ddof=1))) == (
        meta["score_min"], meta["score_max"], meta["score_sd"])
    return counts


pool_counts = {t: recover_pool(t) for t in tasks}
# The recovered pools are the stored ones, configuration by configuration.
stored_pools = {row["dataset"]: row["pool_correct_counts"] for row in search["datasets"]}
assert all(pool_counts[t].tolist() == stored_pools[t] for t in tasks)
GAUSSIAN_SPREAD = float(stats.norm.ppf(0.99) - stats.norm.ppf(0.75))


def benchmark_sigma(block: dict) -> float:
    sigma = per_k(block, "sigma_V")
    return sum(sigma) / len(sigma)


pool_spread = {}
for t in tasks:
    q75, q99 = np.percentile(pool_counts[t] / validation_rows[t], [75, 99])
    pool_spread[t] = float((q99 - q75) / (GAUSSIAN_SPREAD * benchmark_sigma(task_rows[t])))
short_tasks = [t for t in tasks if benchmark_share(task_rows[t]) < 0.5]
assert sorted(short_tasks) == sorted(set(tasks) - {"electricity"})

print({"pool_spread": pool_spread})

import hashlib  # noqa: E402

import model_search_debt  # noqa: E402  (reproduce/ is on the path; the import ships the module with the notebook)

search_debt = read_json("model_search_debt.json")
assert search_debt["config"]["input"]["sha256"] == hashlib.sha256((RESULTS / "data_snooping_scaling_summary.json").read_bytes()).hexdigest()
debt_tasks = search_debt["tasks"]
assert list(debt_tasks) == tasks
DEBT_K = [str(k) for k in search_debt["config"]["k_grid"]]
assert [k for k in DEBT_K if int(k) >= search_debt["config"]["k_min_for_fit"]] == FIT_K
assert all(debt_tasks[t]["n_pool"] == POOL for t in tasks)
# Three values recomputed by the module's exact routes from the stored pools: two tasks and the tie-free pool.
for t, k in (("adult", 32), ("MiniBooNE", 16)):
    _vals, n_le, n_lt = model_search_debt.value_structure(np.asarray(stored_pools[t]))
    assert abs(float(model_search_debt.debt_exact(n_le, n_lt, POOL, k)) - debt_tasks[t]["per_K"][str(k)]["debt"]) < 1e-12
tie_free = search_debt["reference_tie_free"]["per_K"]
assert abs(float(model_search_debt.debt_exact_distinct(POOL, 32)) - tie_free["32"]["debt"]) < 1e-12
# The tie-free debt lies below the i.i.d. closed form at every K and peaks at K = 32.
assert all(abs(search_debt["iid"]["per_K"][k] - selection_debt(int(k))) < 1e-12 for k in DEBT_K)
assert all(tie_free[k]["debt"] < selection_debt(int(k)) for k in DEBT_K)
assert max(DEBT_K, key=lambda k: tie_free[k]["debt"]) == "32"
debt_slopes = [debt_tasks[t]["debt_vs_logK"]["slope"] for t in tasks]
# Ties near the top of a pool move the debt. Distinct values among each pool's best 32 scores:
best_32 = {t: len(set(sorted(stored_pools[t], reverse=True)[:32])) for t in tasks}
other_tasks = [t for t in tasks if t != "adult"]
assert best_32["adult"] == 3 and min(best_32[t] for t in other_tasks) == 20
tie_gap = max(abs(debt_tasks[t]["per_K"][k]["debt"] - tie_free[k]["debt"]) for t in other_tasks for k in DEBT_K)


def untie(counts: list[int], top: bool) -> np.ndarray:
    # strict order inside each tied group among the best 32 scores (top: raised, so the best 32 stay above every
    # other member) or below them (lowered); the shifts never cross another value
    order = np.argsort(-np.asarray(counts, dtype=float), kind="stable")
    shifted = np.asarray(counts, dtype=float).copy()
    for rank, i in enumerate(order):
        if top and rank < 32:
            shifted[i] += 1e-6 * (32 - rank)
        elif not top and rank >= 32:
            shifted[i] -= 1e-6 * rank
    return shifted


adult_debt = {k: debt_tasks["adult"]["per_K"][k]["debt"] for k in FIT_K}
untied = {}
for top in (True, False):
    _vals, n_le, n_lt = model_search_debt.value_structure(untie(stored_pools["adult"], top))
    untied[top] = {k: float(model_search_debt.debt_exact(n_le, n_lt, POOL, int(k))) for k in FIT_K}
untie_gap = max(abs(untied[True][k] - tie_free[k]["debt"]) for k in FIT_K)
assert all(abs(untied[False][k] - adult_debt[k]) < abs(untied[True][k] - adult_debt[k]) for k in FIT_K)
print({"best_32": best_32, "untied_top": untied[True], "untied_below": untied[False]})
import data_snooping_logK_scaling  # noqa: E402, F401  (reproduce/ is on the path; the import ships the script with the notebook)

search_mc = search_debt["summary"]["monte_carlo_debt"]
assert search_mc["n_cells"] == (len(tasks) + len(pools)) * len(DEBT_K)
assert max(search_debt["summary"]["largest_route_gaps"].values()) < 1e-12

record(
    "data-snooping-scaling",
    {
        "_in": ["fig:eval-data-snooping-scaling", "app:b-exp-model-search"],
        "debt_level_rounded_outward": [
            {"value": v, "at": a}
            for v, a in zip(
                outward([debt_tasks[t]["per_K"][k]["debt"] for t in tasks for k in FIT_K], 2),
                ("stays between $", "$0.24$ and $"),
                strict=True,
            )
        ],
        "debt_slope_range_rounded_outward": [
            {"value": v, "at": a}
            for v, a in zip(outward(debt_slopes, 3), ("lies between $-", "$-0.029$ and $-"), strict=True)
        ],
        "tie_free_debt": {
            k: {"value": tie_free[k]["debt"], "at": a}
            for k, a in (("2", "scores it is $"), ("32", "$K=2$, rises to $"), ("256", "and falls to $"))
        },
        "best_32_distinct_values": {"adult": best_32["adult"], "other_tasks_least": min(best_32[t] for t in other_tasks)},
        "untied_top_gap_to_tie_free_rounded_up": {"value": outward([untie_gap], 2)[1], "at": "debt within $"},
        "other_tasks_gap_to_tie_free_rounded_up": {"value": outward([tie_gap], 2)[1], "at": "stays within $"},
        "adult_debt_rounded_outward": [
            {"value": v, "at": a}
            for v, a in zip(outward(list(adult_debt.values()), 2), ("ranges from $", "from $0.24$ to $"), strict=True)
        ],
        "monte_carlo_largest_abs_z": {"value": search_mc["max_abs_z"], "at": "lies within $"},
        "gap_constant_share_of_benchmark": {
            t: {"value": benchmark_share(task_rows[t]), "at": a}
            for t, a in (
                ("covertype", "benchmark: from $"), ("adult", "covertype down to $"), ("electricity", "fitted slope is $")
            )
        },
        "pool_gap_constant_share_of_benchmark": [
            {"value": benchmark_share(pool_rows[p]), "at": a}
            for p, a in zip(pools, ("draws, give $", "give $0.87$, $", "$1.54$ and $"), strict=True)
        ],
        "pool_spread_75_99_gaussian_units": {
            "at": "lies between",
            "short_tasks_rounded_outward": outward([pool_spread[t] for t in short_tasks], 2),
            "electricity": pool_spread["electricity"],
        },
    },
)
print(json.dumps(NUMBERS["data-snooping-scaling"], indent=1))

# %% [markdown]
# ## Write the file

# %%
out = RESULTS / "numbers_supplement.json"
out.write_text(json.dumps(NUMBERS, indent=1, sort_keys=False) + "\n")
print(f"wrote {sum(1 for _ in out.read_text().splitlines())} lines to results/{out.name}")
