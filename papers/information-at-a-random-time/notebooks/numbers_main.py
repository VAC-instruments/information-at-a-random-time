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
# # The numbers of the factorization studies
#
# This notebook computes the closed forms, the exact enumerations and the model-search readings that the paper prints,
# and writes them to `results/numbers_main.json`. The readings come from the stored results in
# `results/`. The rest is exact: debts on a fair $\pm 1$ walk, enumerated over all of its paths; the factor of the
# hot-hand selection, enumerated over all coin sequences; the hot-hand rate, by a forward recursion over the flips; and
# closed forms. Each of those cells says which.
#
# The keys `at` and `_in` in the file serve a comparison of a text with the file. `at` gives words that stand just
# before a number, and `_in` names a section, figure or table of a text by its label. The last section groups the
# values that the paper prints by the place that prints them.

# %%
import itertools
import json
import math
import sys
from decimal import ROUND_CEILING, Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.special import digamma

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # a notebook kernel runs in notebooks/ and has no __file__
    ROOT = Path.cwd().parent
RESULTS = ROOT / "results"


def read_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def bound_up(value: float, step: float) -> float:
    """A measured value rounded up to the printed step, for statements of the form "within" or "below"."""
    rounded = float((Decimal(repr(value)) / Decimal(repr(step))).to_integral_value(rounding=ROUND_CEILING) * Decimal(repr(step)))
    assert value < rounded, (value, rounded)
    return rounded


NUMBERS: dict[str, dict] = {}


def record(name: str, anchors: list[str], values: dict) -> None:
    NUMBERS[name] = {"at": anchors, **values}


# %% [markdown]
# ## Debts on a fair walk, by enumeration
#
# The figure `taxonomy_typology` marks four instances on a fair walk at horizon $8$, each read in $\{1, \dots, 8\}$:
# the first passage to $+1$ read four steps and one step early, the last visit to the origin (the horizon on the paths
# that never return), and the last maximizer. The function enumerates all $2^T$ sign paths in lexicographic order, so
# each cell of $\mathcal{F}_t$ is a block of paths and a conditional expectation is a block mean. The factor is the running
# product of $P(\tau \ge s \mid \mathcal{F}_s) / P(\tau \ge s \mid \mathcal{F}_{s-1})$, and the debt is
# $\mathbb{E}[\log M_\tau]$. The same function gives the argmax's debt at horizon $20$ ($2^{20}$ paths, about a
# second).


# %%
def fair_walk(horizon: int) -> np.ndarray:
    n = 1 << horizon
    steps = (np.arange(n)[:, None] >> np.arange(horizon - 1, -1, -1)) & 1
    return np.cumsum(np.where(steps == 1, 1, -1), axis=1)


def debt(walk: np.ndarray, tau: np.ndarray) -> float:
    n, horizon = walk.shape

    def block_mean(values: np.ndarray, t: int) -> np.ndarray:
        size = 1 << (horizon - t)
        return np.repeat(values.reshape(-1, size).mean(axis=1), size)

    log_factor = np.zeros(n)
    at_time = np.zeros(n)
    for t in range(1, horizon + 1):
        survive = (tau >= t).astype(float)
        now, before = block_mean(survive, t), block_mean(survive, t - 1)
        ratio = np.ones(n)
        ratio[before > 0] = now[before > 0] / before[before > 0]
        with np.errstate(divide="ignore"):
            log_factor = log_factor + np.log(ratio)
        at_time = np.where(tau == t, log_factor, at_time)
    return float(at_time.mean())


def first_passage(walk: np.ndarray) -> np.ndarray:
    horizon = walk.shape[1]
    return np.where((walk == 1).any(axis=1), (walk == 1).argmax(axis=1) + 1, horizon)


def last_maximizer(walk: np.ndarray) -> np.ndarray:
    return walk.shape[1] - np.argmax(walk[:, ::-1], axis=1)


def last_visit_to_origin(walk: np.ndarray) -> np.ndarray:
    horizon = walk.shape[1]
    times = np.arange(1, horizon + 1)
    return np.where((walk == 0).any(axis=1), (times * (walk == 0)).max(axis=1), horizon)


walk8 = fair_walk(8)
passage8 = first_passage(walk8)
typology = {
    "four_steps_early": debt(walk8, np.maximum(1, passage8 - 4)),
    "one_step_early": debt(walk8, np.maximum(1, passage8 - 1)),
    "last_visit": debt(walk8, last_visit_to_origin(walk8)),
    "argmax": debt(walk8, last_maximizer(walk8)),
}
assert debt(walk8, passage8) == 0.0
argmax_at_20 = debt(fair_walk(20), last_maximizer(fair_walk(20)))

record(
    "fair_walk_typology",
    ["read in $\\{1,\\dots,8\\}$:", "nats at $(\\sigma-4)\\vee 1$,", "at $(\\sigma-1)\\vee 1$,", "paths that never return) and", "different times, with debts"],
    typology,
)
record("fair_walk_argmax_at_horizon_20", ["the argmax's reaching"], {"debt": argmax_at_20})
print(json.dumps({k: NUMBERS[k] for k in NUMBERS}, indent=1))

# %% [markdown]
# ## Closed forms
#
# The two-step time is the time at which a fair walk attains its maximum at horizon $2$, the later time in a tie. Its
# debt is $\tfrac12 \log 2$, below $\log \tfrac32$, the logarithm of its factor's mean at the time,
# $\mathbb{E}[M_\tau] = \tfrac32$. Its anticipation index $\mathfrak{A}$ is $\tfrac32$ or $\tfrac12$, each with
# probability $\tfrac12$, so its post-time revision $\tfrac12 \log 2$ lies above the floor
# $-\mathbb{E}[\log \mathfrak{A}] = \tfrac12 \log \tfrac43$.
#
# The doubling martingale has $\mathbb{E}[\log \sup_t N_t] = \log 2$.

# %%
record(
    "two_path_debt",
    ["\\tfrac12\\log 2\\approx", "the debt $\\tfrac12\\log2\\approx", "revision of $\\tfrac12\\log 2 \\approx"],
    {"half_log_2": 0.5 * math.log(2)},
)
record("two_step_ceiling", ["falls below $\\log\\tfrac32\\approx"], {"log_three_halves": math.log(1.5)})
record("doubling_martingale", ["\\sup_t n_t]=\\log 2\\approx", "otherwise, gives $\\log2\\approx"], {"log_2": math.log(2)})

# %% [markdown]
# ## The debt of a best-of-$K$ selection
#
# The paper's proposition on the debt of a best-of-$K$ selection gives, for i.i.d. continuous scores,
# $\mathbb{E}[\log M_{\hat\tau}] = \sum_{v=1}^{K-1} \frac{K-v}{vK}(\psi(2 + v/(K-v)) - \psi(2))$, with limit
# $1 - \sum_{n \ge 2} \log n / (n (n-1)^2)$. The limit's series is summed to $n = 10^6$; the remainder is below
# $10^{-10}$.


# %%
def selection_debt(k: int) -> float:
    return float(sum((k - v) / (v * k) * (digamma(2 + v / (k - v)) - digamma(2)) for v in range(1, k)))


terms = np.arange(2, 1_000_001, dtype=float)
selection_limit = float(1 - np.sum(np.log(terms) / (terms * (terms - 1) ** 2)))
assert selection_debt(2) == 0.25 and selection_debt(8) < selection_debt(256) < selection_limit
record("best_of_k_debt", ["$k=2$. it is $", "\\tfrac14$ at $k=2$,", "at $k=8$ and", "the limit is about"], {"at_8": selection_debt(8), "at_256": selection_debt(256), "limit": selection_limit})

# %% [markdown]
# ## The hot-hand selection, by enumeration
#
# The time is a location chosen uniformly among those preceded by a streak of $k$ hits in $n$ fair flips, under the
# law conditioned on such a location existing; the uniform choice is independent of the flips and never enters the
# filtration. The function enumerates the $2^n$ sequences in exact rational arithmetic and returns the largest
# $|M_t - 1|$. At $n = k + 2$ it is $0$, and at $n = k + 3$ it is $1$ for $k = 1$ and $1/7$ for $k \ge 2$.


# %%
def hot_hand_deviation(k: int, n: int) -> Fraction:
    sequences = list(itertools.product((0, 1), repeat=n))
    admissible = [[s for s in range(k + 1, n + 1) if all(x[s - 2 - j] == 1 for j in range(k))] for x in sequences]
    kept = [i for i, a in enumerate(admissible) if a]
    weight = Fraction(1, len(kept))

    def at_least(t: int, known: int) -> dict[int, Fraction]:
        cells: dict[tuple, list[int]] = {}
        for i in kept:
            cells.setdefault(sequences[i][:known], []).append(i)
        out = {}
        for members in cells.values():
            mass = sum(Fraction(sum(s >= t for s in admissible[i]), len(admissible[i])) for i in members) * weight
            for i in members:
                out[i] = mass / (weight * len(members))
        return out

    factor = {i: Fraction(1) for i in kept}
    worst = Fraction(0)
    for t in range(1, n + 1):
        now, before = at_least(t, t), at_least(t, t - 1)
        for i in kept:
            factor[i] *= now[i] / before[i] if before[i] > 0 else 1
            worst = max(worst, abs(factor[i] - 1))
    return worst


assert all(hot_hand_deviation(k, k + 2) == 0 for k in (1, 2, 3))
boundary = [hot_hand_deviation(k, k + 3) for k in (1, 2, 3)]
assert boundary == [1, Fraction(1, 7), Fraction(1, 7)]

# %% [markdown]
# The paper's proposition on this selection gives the factor for every $k$ and $n$. With $C$ the number of streak
# positions, the factor is identically one for $n \le k + 2$. For $n \ge k + 3$, on the event $\mathcal{H}$ that the
# first $k + 1$ flips are hits, it is $M_{k+2} = 2 v_{X_{k+2}} / (v_0 + v_1)$ with
# $v_x = 1 - \mathbb{E}[1/C \mid \mathcal{H}, X_{k+2} = x]$ and $v_0 < v_1$, and at $n = k + 3$ the two values are
# $v_1 = 2/3$ and $v_0 = 1/2$, so $M_{k+2} \in \{8/7, 6/7\}$. The next cell checks both parts by enumeration for every
# $k \le 10$ and $n \le 17$.
#
# The sequences are in lexicographic order, so a cell of $\mathcal{F}_t$ is a block of $2^{n-t}$ of them. Every sum is
# an integer: a sequence with $C \ge 1$ has weight $L/C$ per streak position, with $L$ the least common multiple of
# $1, \dots, 16$. The factor is computed from its definition, as the running product of the ratios of
# $P(\tau \ge s \mid \mathcal{F}_s)$ to $P(\tau \ge s \mid \mathcal{F}_{s-1})$, and compared with the two statements in
# exact arithmetic.


# %%
HOT_HAND_K_MAX, HOT_HAND_N_MAX = 10, 17
WEIGHT = math.lcm(*range(1, HOT_HAND_N_MAX))


def hot_hand_tables(k: int, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per flip sequence: is C >= 1, C, the streak positions up to each t = 0, ..., n, and WEIGHT / C (0 where C = 0)."""
    flips = (np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
    hits = np.concatenate([np.zeros((1 << n, 1), dtype=np.int64), np.cumsum(flips, axis=1)], axis=1)
    streak = np.zeros((1 << n, n + 1), dtype=np.int64)
    for t in range(k + 1, n + 1):
        streak[:, t] = hits[:, t - 1] - hits[:, t - 1 - k] == k
    up_to = np.cumsum(streak, axis=1)
    total = up_to[:, n]
    kept = total > 0
    weight = np.zeros(1 << n, dtype=np.int64)
    weight[kept] = WEIGHT // total[kept]
    return kept, total, up_to, weight


def hot_hand_parts(k: int, n: int) -> None:
    """Assert the factor's two statements at (k, n)."""
    kept, total, up_to, weight = hot_hand_tables(k, n)

    def cell_sums(values: np.ndarray, t: int) -> np.ndarray:
        return values.reshape(-1, 1 << (n - t)).sum(axis=1)

    def survival(s: int, t: int) -> tuple[np.ndarray, np.ndarray]:
        """On each cell of F_t: WEIGHT * count * P(tau >= s | F_t), and the count of sequences with C >= 1."""
        return cell_sums(weight * (total - up_to[:, s - 1]), t), cell_sums(kept.astype(np.int64), t)

    if n <= k + 2:
        for s in range(1, n + 1):
            (now, now_count), (before, before_count) = survival(s, s), survival(s, s - 1)
            before, before_count = np.repeat(before, 2), np.repeat(before_count, 2)
            read = (now_count > 0) & (before > 0)
            assert (now * before_count == before * now_count)[read].all(), (k, n, s)
        return
    factor = {0: Fraction(1), 1: Fraction(1)}  # M_{k+2} on H, by the flip at k + 2
    for s in range(1, k + 3):
        (now, now_count), (before, before_count) = survival(s, s), survival(s, s - 1)
        parent = (1 << (s - 1)) - 1  # the cell of F_{s-1} on which every flip so far is a hit
        for x in factor:
            child = 2 * parent + (x if s == k + 2 else 1)
            factor[x] *= Fraction(int(now[child]) * int(before_count[parent]), int(now_count[child]) * int(before[parent]))
    inverse, count = cell_sums(weight, k + 2), cell_sums(kept.astype(np.int64), k + 2)
    on_h = {x: (1 << (k + 2)) - 2 + x for x in (0, 1)}  # the cells of H, by the flip at k + 2
    v = {x: 1 - Fraction(int(inverse[cell]), WEIGHT * int(count[cell])) for x, cell in on_h.items()}
    assert v[0] < v[1] and all(factor[x] == 2 * v[x] / (v[0] + v[1]) for x in factor), (k, n)
    if n == k + 3:
        assert (v[0], v[1]) == (Fraction(1, 2), Fraction(2, 3)) and (factor[0], factor[1]) == (Fraction(6, 7), Fraction(8, 7)), k


pairs = [(k, n) for k in range(1, HOT_HAND_K_MAX + 1) for n in range(k + 1, HOT_HAND_N_MAX + 1)]
for k, n in pairs:
    hot_hand_parts(k, n)
print(f"the factor of the hot-hand selection agrees with both statements at {len(pairs)} pairs (k, n), k <= {HOT_HAND_K_MAX} and n <= {HOT_HAND_N_MAX}")

# %% [markdown]
# ## The hot-hand rate, by the forward recursion
#
# The rate is the expected share $\mathbb{E}[\hat p_k \mid N \ge 1]$ of hits among the streak positions, the flips that
# follow $k$ hits in a row, in $n$ fair flips with $N$ streak positions. `reproduce/hot_hand_rate.py` computes it by a
# forward recursion over the run of hits capped at $k$, the number of streak positions so far and the hits among them.
# Each flip sends half of each state's mass to its hit successor and half to its miss successor, and the rate is read
# out over the states with at least one streak position. One pass to $n = 200$ gives every horizon of the figure
# `hot_hand_exact`. The cell checks the closed form at $k = 1$,
# $\mathbb{E}[\hat p_1] = (2^{n-1}(n-2)+1)/((n-1)(2^n-2))$, and the values $1/2$ at $n = k + 1$ and $5/12$ at
# $n = k + 2$ for every $k$. It reads the minimum of each curve and the rate at $k = 3$ and $n = 99$.

# %%
if str(ROOT / "reproduce") not in sys.path:
    sys.path.insert(0, str(ROOT / "reproduce"))
from hot_hand_rate import post_streak_rate  # noqa: E402

HOT_HAND_N = 200  # the longest sequence of the figure hot_hand_exact
hot = {str(k): post_streak_rate(k, HOT_HAND_N) for k in range(1, 6)}
assert all(
    math.isclose(hot["1"][n], (2 ** (n - 1) * (n - 2) + 1) / ((n - 1) * (2**n - 2)), rel_tol=1e-13)
    for n in range(2, HOT_HAND_N + 1)
)
assert all(rate[int(k) + 1] == 0.5 and math.isclose(rate[int(k) + 2], 5 / 12, rel_tol=1e-14) for k, rate in hot.items())
record(
    "hot_hand_first_horizons",
    ["formula. the exact rate is $", "admissible position $n=k+1$ and $", "while the rate sits at $",
     "where the rate is exactly $", "time and the rate is $"],
    {"n_k_plus_1": [rate[int(k) + 1] for k, rate in hot.items()], "n_k_plus_2": [rate[int(k) + 2] for k, rate in hot.items()]},
)
minima = {}
for k, rate in hot.items():
    n, value = min(rate.items(), key=lambda item: item[1])
    minima[k] = {"n": n, "rate": value}
assert minima["1"]["n"] == 4 and minima["3"]["n"] == 12
ks = sorted(minima, key=int)
# the minimum deepens and moves later as the streak lengthens
assert all(minima[a]["n"] < minima[b]["n"] and minima[a]["rate"] > minima[b]["rate"] for a, b in itertools.pairwise(ks))
record("hot_hand_minimum", ["as the streak lengthens, from", "for $k=1$ to"], {"k1": minima["1"]["rate"], "k3": minima["3"]["rate"]})
record("hot_hand_rate_design_horizon", [", the exact rate is $"], {"k3_n99": hot["3"][99]})

# %% [markdown]
# Each minimum is the minimum over every $n \ge k + 1$. The range of `hot_hand_exact` ends at $n = 200$, and two steps
# cover the rest. First, the read-out is linear in the hit count $h$, so the recursion can keep, for each run and each count of
# streak positions, the total mass and the mass-weighted hit count in place of the law of $h$. A hit at a streak
# position adds the mass to the weighted count. This pass costs $O(kn)$ a flip. It agrees with the module on
# $n \le 200$ and extends the exact rate to $n = 2000$, where every rate stays above the minimum. Second, a bound
# covers $n > 2000$. Write $B_t$ for the indicator that $t$ is a streak position, $D = \sum_t B_t (X_t - 1/2)$ and
# $\mu = \mathbb{E}[N] = (n - k) 2^{-k}$. Then $\mathbb{E}[D] = 0$, $D = 0$ when $N = 0$, $\mathbb{E}[D^2] = \mu/4$,
# and the overlapping windows give $\mathrm{Var}(N) \le (n - k) v_k$ with
# $v_k = 2^{-k}(1 - 2^{-k}) + 2\sum_{d=1}^{k-1}(2^{-k-d} - 4^{-k})$. The shortfall times $P(N \ge 1)$ equals
# $\mathbb{E}[D (N - \mu)/(N \mu); N \ge 1]$. Cauchy-Schwarz on $\{N \ge \mu/2\}$ and Chebyshev on $\{N < \mu/2\}$
# bound it by $C_k/(n - k)$ with $C_k = 4^k(\sqrt{2^{-k} v_k} + 2 v_k)$. Disjoint blocks of $k$ flips among the first
# $n - 1$ give $P(N \ge 1) \ge 1 - (1 - 2^{-k})^{\lfloor (n-1)/k \rfloor}$. Both bounds improve as $n$ grows, so for
# every $n \ge 2001$ the shortfall is at most its bound at $n = 2001$, and the rate stays above the minimum there. The
# cell also checks both bounds against the exact values at every $n \le 2000$.


# %%
def post_streak_rate_and_mass(k: int, n_max: int) -> dict[int, tuple[float, float]]:
    """(E[p_hat_k | N >= 1], P(N >= 1)) at every n <= n_max, by the recursion with h kept by its first moment."""
    size = n_max - k + 1
    mass = np.zeros((k + 1, size))  # mass[r, m]: the total mass of the states (r, m, h)
    hits = np.zeros((k + 1, size))  # hits[r, m]: their mass-weighted hit count
    mass[0, 0] = 1.0
    inverse = np.zeros(size)
    inverse[1:] = 1.0 / np.arange(1, size)
    out = {}
    for t in range(1, n_max + 1):
        a = max(t - 1 - k, 0) + 1
        p, q = mass[:, :a].copy(), hits[:, :a].copy()
        mass[:, : a + 1] = 0.0
        hits[:, : a + 1] = 0.0
        mass[0, :a], hits[0, :a] = 0.5 * p[:k].sum(axis=0), 0.5 * q[:k].sum(axis=0)
        mass[1:, :a] += 0.5 * p[:k]
        hits[1:, :a] += 0.5 * q[:k]
        mass[0, 1 : a + 1] += 0.5 * p[k]
        hits[0, 1 : a + 1] += 0.5 * q[k]
        mass[k, 1 : a + 1] += 0.5 * p[k]
        hits[k, 1 : a + 1] += 0.5 * (q[k] + p[k])
        if t >= k + 1:
            pm, hm = mass[:, : a + 1].sum(axis=0), hits[:, : a + 1].sum(axis=0)
            out[t] = (float((hm[1:] * inverse[1 : a + 1]).sum() / pm[1:].sum()), float(pm[1:].sum()))
    return out


HOT_HAND_FAR = 2000
tail = {}
for k in ks:
    kk = int(k)
    far = post_streak_rate_and_mass(kk, HOT_HAND_FAR)
    assert max(abs(far[n][0] - r) for n, r in hot[k].items()) < 1e-14
    v = 2.0**-kk * (1 - 2.0**-kk) + 2 * sum(2.0 ** (-kk - d) - 4.0**-kk for d in range(1, kk))
    c = 4.0**kk * (math.sqrt(2.0**-kk * v) + 2 * v)
    # both bounds against the exact values, wherever both are known
    assert all((0.5 - r) * p <= c / (n - kk) for n, (r, p) in far.items())
    assert all(p >= 1 - (1 - 2.0**-kk) ** ((n - 1) // kk) - 1e-15 for n, (r, p) in far.items())
    start = HOT_HAND_FAR + 1
    bound = c / ((start - kk) * (1 - (1 - 2.0**-kk) ** ((start - 1) // kk)))
    beyond = min(r for n, (r, p) in far.items() if n > HOT_HAND_N)
    assert beyond > minima[k]["rate"] and 0.5 - bound > minima[k]["rate"], (k, beyond, bound)
    tail[k] = {"v": v, "C": c, "bound": bound, "beyond": beyond}
record(
    "hot_hand_minimum_every_k",
    ["the minimum deepens and moves later", "for $k=1$ to $"],
    {
        "n": [minima[k]["n"] for k in ks],
        "rate": [minima[k]["rate"] for k in ks],
        "smallest_rate_from_201_to_2000": [tail[k]["beyond"] for k in ks],
        "variance_constant_v_k": [tail[k]["v"] for k in ks],
        "tail_constant_C_k": [tail[k]["C"] for k in ks],
        "shortfall_bound_from_2001": [tail[k]["bound"] for k in ks],
    },
)

# %% [markdown]
# ## Numbers read from the stored results
#
# The cell reads the model-search summary named in its comment.

# %%
# The model-search study (results/model_search_debt.json): the exact debt E[log M] at the first maximum of a best-of-K
# search over K = 8, ..., 256 on five tasks, its level rounded outward, the range of its fitted slopes against log K
# rounded outward, the debt of a pool of 512 scores without ties at K = 32, where it is largest over the grid, and the
# branch-axis debit log K at the largest K. The debts are exact, so no interval is attached to the slopes.
search = read_json("model_search_debt.json")
fit_k = [str(k) for k in search["config"]["k_grid"] if k >= search["config"]["k_min_for_fit"]]
levels = [search["tasks"][t]["per_K"][k]["debt"] for t in search["tasks"] for k in fit_k]
level_low = math.floor(min(levels) * 100) / 100
assert level_low < min(levels)
record(
    "model_search_debt_level",
    ["the debt stays between", "search stays between", f"${level_low:.2f}$ and"],
    {"rounded_outward": [level_low, bound_up(max(levels), 0.01)]},
)
slopes = [search["tasks"][t]["debt_vs_logK"]["slope"] for t in search["tasks"]]
slope_low = math.floor(min(slopes) * 1000) / 1000
assert slope_low < min(slopes) and max(slopes) < 0
record(
    "model_search_debt_slope",
    ["$\\log K$ lies between", f"${slope_low:.3f}$ and"],
    {"range_rounded_outward": [slope_low, bound_up(max(slopes), 0.001)]},
)
tie_free = search["reference_tie_free"]["per_K"]
assert max(tie_free, key=lambda k: tie_free[k]["debt"]) == "32"
assert all(tie_free[a]["debt"] > tie_free[b]["debt"] for a, b in (("32", "64"), ("64", "128"), ("128", "256")))
record("model_search_tie_free_peak", ["without ties the debt rises to"], {"at_32": tie_free["32"]["debt"]})
record("model_search_log_k", ["charges this report"], {"at_largest_search": math.log(max(search["config"]["k_grid"]))})

# %% [markdown]
# ## The marginal product of e-values under temporal dependence
#
# $X_1$ is a fair coin, $X_2$ equals $X_1$ with probability $0.8$, $e_1 = 1$, and $e_2$ is $1.4$ when $X_2 = 1$ and
# $0.6$ otherwise. The cell computes, in exact arithmetic, the mean of $e_1 e_2$, the conditional mean $\bar e_2$ of
# $e_2$ given $X_1 = 1$, and the mean of the product stopped after the first look when $X_1 = 0$ and after the second
# otherwise.

# %%
P_REPEAT = Fraction(4, 5)
E2 = {1: Fraction(7, 5), 0: Fraction(3, 5)}


def law_x2(x1: int) -> dict[int, Fraction]:
    return {x1: P_REPEAT, 1 - x1: 1 - P_REPEAT}


mean_product = sum(Fraction(1, 2) * sum(q * E2[x2] for x2, q in law_x2(x1).items()) for x1 in (0, 1))
conditional_e2 = {x1: sum(q * E2[x2] for x2, q in law_x2(x1).items()) for x1 in (0, 1)}
stopped_mean = Fraction(1, 2) * 1 + Fraction(1, 2) * conditional_e2[1]
assert mean_product == 1 and conditional_e2[1] > 1
print(f"E[e1 e2] = {mean_product}, bar e2 on X1=1: {conditional_e2[1]}, stopped mean: {stopped_mean}")
record(
    "temporal_dependence_example",
    ["equal $X_1$ with probability", "and let $e_1:=1$ and $e_2:=", "when $X_2=1$, $e_2:=", "but $\\bar e_2=",
     "the stopped product a mean of"],
    {"p_repeat": float(P_REPEAT), "e2_values": [float(E2[1]), float(E2[0])],
     "conditional_mean_e2": float(conditional_e2[1]), "stopped_mean": float(stopped_mean)},
)

# %% [markdown]
# ## The values by the place that prints them
#
# Each group below lists the values of this notebook that one part of the paper prints: the two-step time in the
# section that defines the index and the survival pair, its floor in the section on the ledger, the best-of-$K$
# selection in the introduction and the section on selection on two axes, the factor of the hot-hand selection in its
# appendix, and the closed forms and the example of dependent looks in theirs.

# %%
NUMBERS["introduction"] = {"_in": "sec:intro", "best_of_k_debt_limit": selection_limit}
NUMBERS["index_and_survival_pair"] = {"_in": "sec:objects", "two_step_debt": 0.5 * math.log(2)}
NUMBERS["ledger_and_ladder"] = {"_in": "sec:ledger", "two_step_revision_floor": 0.5 * math.log(4 / 3)}
NUMBERS["selection_on_two_axes"] = {
    "_in": "sec:branch-axis",
    "best_of_k_debt": {"at_8": selection_debt(8), "at_256": selection_debt(256), "limit": selection_limit},
}
NUMBERS["debt_on_the_logarithmic_scale"] = {
    "_in": "app:b-deferred-debt", "two_step_debt": 0.5 * math.log(2), "log_three_halves": math.log(1.5)}
NUMBERS["doob_maximal_identity"] = {"_in": "app:ville-tight", "doubling_martingale": math.log(2)}
NUMBERS["combining_dependent_looks"] = {
    "_in": "sec:combining-looks",
    "p_repeat": float(P_REPEAT),
    "e2_values": [float(E2[1]), float(E2[0])],
    "conditional_mean_e2": float(conditional_e2[1]),
    "stopped_mean": float(stopped_mean),
}
NUMBERS["hot_hand_fallacy"] = {"_in": "sec:hot-hand", "largest_factor_deviation_at_k_plus_3": [float(b) for b in boundary]}

# %% [markdown]
# ## Write the file

# %%
out = RESULTS / "numbers_main.json"
out.write_text(json.dumps(NUMBERS, indent=1) + "\n")
print(f"wrote {len(NUMBERS)} groups to results/{out.name}")
