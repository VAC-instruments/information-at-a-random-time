"""The price of choosing the reported time among k stopping times, against the bound log k + log(1 - O_k/k).

For a class of k random times tau_1, ..., tau_k, a fixed e-process E, W_j = E_{tau_j}, a_j = E[W_j] and the overlap
O_k = E[sum_j W_j - max_j W_j] >= 0, the reported time tau_star = argmax_j W_j has

    log E[E_{tau_star}] = log(sum_j a_j - O_k) <= log k + log(1 - O_k/k),    O_k/k in [0, 1 - 1/k],

with equality in the bound when every a_j = 1. The identity holds path by path, so its residual checks the code only.
The script measures four things: a_j = 1 for every member under a martingale e-process (optional stopping); the
bound's equality when every a_j = 1, and its slack under a strict supermartingale; where O_k/k lands in its range for
a redundant and for a spread class; and the price log E[E_{tau_star}], which is positive for k >= 2 although every
member is a stopping time.

Two classes of k stopping times
-------------------------------
  nested    first passage to k increasing levels, truncated at the horizon T: tau = min(first t with X_t >= level, T).
            A truncated first passage is a bounded stopping time, and reaching a high level entails reaching every
            lower one.
  disjoint  k deterministic looks spread over the horizon, round(linspace(1, T, k)). A constant time is a stopping
            time.

Arm A (exact)
-------------
A walk with steps -1, 0 and +1 of probabilities 0.35, 0.30 and 0.35, enumerated at T = 9 (3^9 = 19,683 paths). Every
expectation is a dot product with the exact path probabilities. k is in {1, 2, 3, 4, 6, 9}, since k distinct
deterministic looks need T >= k. The walk takes integer values, so first passage to a level is first passage to its
ceiling. The nested levels are the integers round(linspace(1, T, k)), which are distinct for k <= T (1, ..., 9 at
k = 9). The script stops unless the k members of every nested class are distinct random variables, each pair
differing on a path of positive probability. The e-processes are the betting products prod_{s<=t} (1 + lambda xi_s)
at lambda = +0.6 and -0.6, the exponential tilt exp(theta X_t) / kappa(theta)^t at theta = 0.5, the uniform mixture
of the betting products over ten values of lambda, and the betting product at lambda = 0.6 damped by 0.9^t, a strict
supermartingale.

Arm B (Gaussian, Monte Carlo)
-----------------------------
100,000 Gaussian walks at T = 256 (seed 20260909), for k in {1, 2, 4, 8, 16, 32, 64}. The nested levels are
linspace(0.25, 3.0, k). The e-processes are the Wald martingale exp(lambda S_t - lambda^2 t / 2) at lambda = +0.1
and -0.1, its closed-form mixture over lambda ~ N(0, 0.1^2), and the Wald martingale at lambda = 0.1 damped by
0.995^t. The a_j and E[max_j W_j] are sample means. Each a_j has its Monte Carlo standard error, and E[max_j W_j] a
95% percentile bootstrap interval from 400 resamples. The k = 1 rows are the zero-price control.

Run from the folder above this one:
    python reproduce/overlap_staircase.py            # arm A at T = 9, k to 9; arm B with 100,000 walks at T = 256, k to 64
    python reproduce/overlap_staircase.py --smoke    # arm A at T = 6, k to 6; arm B with 4,000 walks at T = 64, k to 16

Writes to --out (default: output/ beside this script) overlap_staircase_summary.json, the criteria, the rows of both
arms and the verdicts, and overlap_staircase_per_cell.jsonl, one row per arm, class, k and e-process. A --smoke run
adds a .smoke token to both names. The stored copies in results/ are left as they are.
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "output"
OUT_STEMS = ("overlap_staircase_summary", "overlap_staircase_per_cell")
SEED = 20260909
SUBSTRATE = (
    "Arm A: exact enumeration of a ternary-driver filtration; Arm B: Gaussian "
    "random walk, Monte Carlo of a plain expectation with bootstrap intervals."
)

CRITERIA = {
    "Q1_optional_stopping": "Arm A: max_j |a_j - 1| <= 1e-10 for every martingale e-process at every member of every family of stopping times. This is optional stopping.",
    "Q2_bound_equality_when_aj_1": "Arm A: when every a_j is 1, |log k + log(1 - O_k/k) - log E[E_tau_star]| <= 1e-10, so the bound is an equality.",
    "Q3_bound_slack_for_supermartingale": "Arm A: for the damped supermartingale, a_j < 1 - 1e-6 at some member, and the slack of the bound exceeds 1e-6.",
    "Q4_overlap_in_range": "Both arms: O_k/k is in [-1e-10, 1 - 1/k + 1e-10] for every family, every k and every e-process.",
    "Q5_price_positive_on_all_stopping_class": "For every k >= 2 and every family of stopping times, log E[E_tau_star] > 0 although every member has a_j <= 1: each time alone is valid, and the choice among the times has a positive price. On Arm A the price exceeds 1e-6 and max|a_j - 1| <= 1e-10, both exact. On Arm B the bootstrap interval of the price excludes 0, and each a_j is at most 1 plus 4 Monte Carlo standard errors.",
    "Q6_redundancy_ordering": "The nested first-passage times have a larger O_k/k, and so a smaller price, than the spread deterministic looks at every k >= 4, for the same e-process.",
    "Q7_staircase_below_naive_logk": "Arm B: the measured price is below log k at every k >= 2, and the difference log k - price grows with k.",
    "Q8_fixed_member_zero": "At k = 1 the price is 0 for every martingale e-process: to 1e-12 on Arm A, and on Arm B with a_1 within 4 Monte Carlo standard errors of 1.",
    "Q9_identity_positive_control": "|log E[E_tau_star] - log(sum_j a_j - O_k)| <= 1e-12 everywhere. This is true by definition and checks the code only.",
}


# --- the finite filtration of arm A -----------------------------------------


@dataclass
class FiniteModel:
    """A finite probability space generated by i.i.d. drivers.

    alphabet:    the per-step driver values (e.g. (-1, +1) or (-1, 0, +1)).
    probs:       per-step probabilities for each alphabet symbol (sum to 1).
    T:           horizon (number of driver steps). Outcome space size = len(alphabet)**T.
    """

    # alphabet symbols are either scalars (walk step only) or tuples
    # (walk_step, coord1, coord2, ...). Coordinate 0 always drives the
    # cumulative walk. Extra coordinates are i.i.d. per step and, by DEFAULT,
    # are OBSERVED in the filtration F_t (e.g. an independent observed coin).
    #
    # hidden_coords: indices (into the symbol tuple) of coordinates that are
    # part of the sample space Omega (they have probability and a random
    # time may depend on them) but are NOT observed by the filtration F_t --
    # they are integrated out under F_t conditioning. This is the clean
    # construction of a genuine NON-degenerate pseudo-stopping time: an
    # independent randomized clock whose realization is hidden from F, so
    # P(tau>=t|F_t) is deterministic (= P(tau>=t|F_{t-1})), forcing M==1 while
    # the clock F stays smooth. (An OBSERVED coin makes tau a stopping time
    # with degenerate clock -- Type 1, not Type 2 -- which the smoke caught.)
    alphabet: tuple
    probs: tuple[float, ...]
    T: int
    hidden_coords: tuple[int, ...] = ()

    sym_idx: np.ndarray = field(init=False)  # (N, T) symbol indices
    obs_key_idx: np.ndarray = field(init=False)  # (N, T) per-step OBSERVED-coord key
    path_prob: np.ndarray = field(init=False)  # (N,) probability of each full path
    walk: np.ndarray = field(init=False)  # (N, T+1) cumulative sum of coord-0, X_0 = 0
    aux: np.ndarray = field(init=False)  # (N, T, n_coord-1) all non-walk coords (incl hidden)

    def __post_init__(self) -> None:
        assert abs(sum(self.probs) - 1.0) < 1e-12
        assert len(self.alphabet) == len(self.probs)
        symbols = list(range(len(self.alphabet)))
        combos = list(itertools.product(symbols, repeat=self.T))
        n = len(combos)
        idx = np.array(combos, dtype=int)  # (N, T) indices into alphabet
        self.sym_idx = idx
        sym_vals = [s if isinstance(s, tuple) else (s,) for s in self.alphabet]
        n_coord = len(sym_vals[0])
        table = np.array(sym_vals, dtype=float)  # (n_sym, n_coord)
        vals = table[idx]  # (N, T, n_coord)
        step = vals[:, :, 0]  # (N, T) walk steps
        logp = np.log(np.array(self.probs, dtype=float))
        self.path_prob = np.exp(logp[idx].sum(axis=1))  # (N,)
        self.path_prob /= self.path_prob.sum()  # guard against fp drift
        self.walk = np.zeros((n, self.T + 1))
        self.walk[:, 1:] = np.cumsum(step, axis=1)
        self.aux = vals[:, :, 1:] if n_coord > 1 else np.zeros((n, self.T, 0))
        # Observed-symbol key per step: a unique integer per (observed-coord
        # tuple) so that two symbols sharing observed coords (but differing on
        # a hidden coord) map to the SAME observed key -> F_t cannot tell them
        # apart. Hidden coords are dropped from the key.
        obs_coords = [c for c in range(n_coord) if c not in set(self.hidden_coords)]
        obs_vals_per_sym = table[:, obs_coords]  # (n_sym, n_obs_coord)
        # map each distinct observed-value row to a small integer
        uniq, inv = np.unique(obs_vals_per_sym, axis=0, return_inverse=True)
        self._n_obs_keys = len(uniq)
        self.obs_key_idx = inv[idx]  # (N, T) observed key per step

    @property
    def n_paths(self) -> int:
        return len(self.path_prob)

    def prefix_key(self, t: int) -> np.ndarray:
        """An integer key identifying each path's length-t OBSERVED prefix.

        Two paths share a key iff their first t OBSERVED-coordinate symbols
        agree (so they are F_t-indistinguishable). Hidden coordinates are NOT
        part of the key, so F_t cannot distinguish paths that differ only on a
        hidden coordinate -- they are averaged together by cond_expect. t=0
        maps every path to key 0.
        """
        if t == 0:
            return np.zeros(self.n_paths, dtype=np.int64)
        base = self._n_obs_keys
        sym = self.obs_key_idx[:, :t].astype(np.int64)
        key = np.zeros(self.n_paths, dtype=np.int64)
        for j in range(t):
            key = key * base + sym[:, j]
        return key

    def cond_expect(self, values: np.ndarray, t: int) -> np.ndarray:
        """E[values | F_t] for each path, computed exactly by prefix grouping.

        values: (N,) array of an F_infinity-measurable quantity.
        Returns (N,) array whose entry i is the F_t-conditional expectation
        evaluated on path i (constant within each F_t cell).
        """
        key = self.prefix_key(t)
        out = np.zeros(self.n_paths)
        # group by key; within a group, conditional expectation = prob-weighted mean
        order = np.argsort(key, kind="stable")
        key_s = key[order]
        w_s = self.path_prob[order]
        v_s = values[order]
        # segment boundaries
        boundaries = np.concatenate(([0], np.where(np.diff(key_s) != 0)[0] + 1, [len(key_s)]))
        res_s = np.zeros_like(v_s)
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            wseg = w_s[a:b]
            denom = wseg.sum()
            res_s[a:b] = (wseg * v_s[a:b]).sum() / denom if denom > 0 else 0.0
        out[order] = res_s
        return out


# --- the e-processes of arm A ---------------------------------------------

LAMBDA_GRID = (-0.95, -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 0.95)
DAMP_GAMMA = 0.9


def _steps(model: FiniteModel) -> np.ndarray:
    """(N, T) walk increments xi_1..xi_T, an OBSERVED coordinate of the filtration."""
    return np.diff(model.walk, axis=1)


def betting_eprocess(model: FiniteModel, lam: float) -> np.ndarray:
    """E_t = prod_{s<=t}(1 + lam xi_s), (N, T+1) with E_0 = 1."""
    xi = _steps(model)
    fac = 1.0 + lam * xi
    if fac.min() < 0:
        raise ValueError(f"betting factor negative at lambda={lam}")
    out = np.ones((model.n_paths, model.T + 1))
    out[:, 1:] = np.cumprod(fac, axis=1)
    return out


def adaptive_eprocess(model: FiniteModel, cap: float = 0.6) -> np.ndarray:
    """Predictable-lambda betting martingale (GRAPA-style plug-in bet).

    lambda_s is a function of xi_1..xi_{s-1} only, hence F_{s-1}-measurable, so
    the product is still a martingale. We bet in the direction of the running
    mean of past increments, scaled by their running second moment.
    """
    xi = _steps(model)
    N, T = xi.shape
    out = np.ones((N, T + 1))
    run_sum = np.zeros(N)
    run_sq = np.zeros(N)
    cur = np.ones(N)
    for s in range(T):
        if s == 0:
            lam = np.zeros(N)
        else:
            mean = run_sum / s
            var = np.maximum(run_sq / s - mean**2, 1e-3)
            lam = np.clip(mean / var, -cap, cap)
        cur = cur * (1.0 + lam * xi[:, s])
        out[:, s + 1] = cur
        run_sum = run_sum + xi[:, s]
        run_sq = run_sq + xi[:, s] ** 2
    return out


def mixture_eprocess(model: FiniteModel, lams=LAMBDA_GRID) -> np.ndarray:
    """Uniform mixture of betting martingales (method of mixtures)."""
    acc = np.zeros((model.n_paths, model.T + 1))
    for lam in lams:
        acc += betting_eprocess(model, lam)
    return acc / len(lams)


def damped_eprocess(model: FiniteModel, lam: float = 0.6, gamma: float = DAMP_GAMMA) -> np.ndarray:
    """A strict supermartingale e-process: a betting martingale damped by gamma^t."""
    base = betting_eprocess(model, lam)
    return base * (gamma ** np.arange(model.T + 1))[None, :]


def exp_tilt_eprocess(model: FiniteModel, theta: float) -> np.ndarray:
    """E_t = exp(theta X_t) / kappa(theta)^t, the exponential (Wald) martingale.

    kappa(theta) = E[exp(theta xi)] under the per-step law of the OBSERVED walk
    coordinate. Nonnegative, E_0 = 1, and a martingale, so a bona fide e-process
    that bets on the STATE rather than on the increment. It is the natural
    counterparty to a time defined by where the walk ends up.
    """
    xi_vals, xi_probs = _walk_step_law(model)
    kappa = float((xi_probs * np.exp(theta * xi_vals)).sum())
    t = np.arange(model.T + 1)[None, :]
    return np.exp(theta * model.walk) / kappa**t


def _walk_step_law(model: FiniteModel) -> tuple[np.ndarray, np.ndarray]:
    """Per-step marginal law of the walk increment, read off the model alphabet."""
    agg: dict[float, float] = {}
    for sym, p in zip(model.alphabet, model.probs, strict=True):
        v = float(sym[0] if isinstance(sym, tuple) else sym)
        agg[v] = agg.get(v, 0.0) + float(p)
    vals = np.array(sorted(agg))
    probs = np.array([agg[v] for v in vals])
    return vals, probs / probs.sum()


def build_eprocess_family(model: FiniteModel) -> dict[str, np.ndarray]:
    """The AGNOSTIC family: everything an analyst could run without knowing tau."""
    fam: dict[str, np.ndarray] = {}
    for lam in LAMBDA_GRID:
        fam[f"betting_lam{lam:+.2f}"] = betting_eprocess(model, lam)
    for th in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0):
        fam[f"exptilt_theta{th:+.2f}"] = exp_tilt_eprocess(model, th)
    fam["adaptive_predictable"] = adaptive_eprocess(model)
    fam["mixture_uniform"] = mixture_eprocess(model)
    fam["damped_supermart_lam0.60_g0.90"] = damped_eprocess(model)
    return fam


# --- the e-processes of arm B ---------------------------------------------


def wald_at(s_tau: np.ndarray, tau: np.ndarray, lam: float) -> np.ndarray:
    """exp(lam S_tau - lam^2 tau / 2), the Gaussian betting martingale AT tau.

    Evaluated pointwise at the sampled time rather than on the whole path grid:
    the e-process is a function of (S_t, t) alone, so nothing is lost and the
    (n_walks x T) array is never materialised.
    """
    return np.exp(lam * s_tau - 0.5 * lam**2 * tau)


def normal_mixture_at(s_tau: np.ndarray, tau: np.ndarray, rho: float) -> np.ndarray:
    """Closed-form N(0, rho^2) mixture of Wald martingales, AT tau."""
    denom = 1.0 + rho**2 * tau
    return np.exp(0.5 * rho**2 * s_tau**2 / denom) / np.sqrt(denom)


# --- the ledger for one (family, e-process) pair ----------------------------


def selection_row(W: np.ndarray, w: np.ndarray | None) -> dict:
    """W: (N, k) e-process values at the k members. w: path probs, or None for MC.

    Returns the exact overlap decomposition. All expectations are dot products
    with w (Arm A) or plain sample means (Arm B); nothing is binned anywhere.
    """
    k = W.shape[1]
    if w is None:
        a = W.mean(axis=0)
        mx = W.max(axis=1)
        E_max = float(mx.mean())
        # Monte Carlo standard error of each a_j: Arm B estimates a_j, so
        # "a_j <= 1" is a statistical statement there, not an exact one.
        a_se = (W.std(axis=0, ddof=1) / np.sqrt(W.shape[0])).astype(float)
    else:
        a = (w[:, None] * W).sum(axis=0)
        mx = W.max(axis=1)
        E_max = float((w * mx).sum())
        a_se = np.zeros(k)
    a = np.asarray(a, dtype=float)
    sum_a = float(a.sum())
    overlap = sum_a - E_max
    price = float(np.log(E_max)) if E_max > 0 else float("-inf")
    rhs = float(np.log(sum_a - overlap)) if (sum_a - overlap) > 0 else float("-inf")
    ok = overlap / k
    bound = float(np.log(k) + np.log(1.0 - ok)) if ok < 1.0 else float("-inf")
    return {
        "k": k,
        "a_j": [float(x) for x in a],
        "a_j_se": [float(x) for x in a_se],
        "max_abs_a_minus_1": float(np.abs(a - 1.0).max()),
        "max_a_j_excess_over_1_in_se": float(
            np.max((a - 1.0) / np.maximum(a_se, 1e-300)) if a_se.max() > 0 else 0.0
        ),
        "sum_a": sum_a,
        "E_max_W": E_max,
        "overlap_O_k": float(overlap),
        "overlap_ratio_O_k_over_k": float(ok),
        "overlap_ratio_ceiling_1_minus_1_over_k": 1.0 - 1.0 / k,
        "price_log_E_E_taustar": price,
        "identity_rhs_log_sum_a_minus_O": rhs,
        "identity_residual": abs(price - rhs),
        "bound_log_k_plus_log_1_minus_ratio": bound,
        "bound_slack": float(bound - price),
        "naive_log_k": float(np.log(k)),
        "shortfall_vs_naive_log_k": float(np.log(k) - price),
    }


# --- Arm A: exact enumeration -----------------------------------------------


def _first_passage(model: FiniteModel, level: float) -> np.ndarray:
    """tau = min(inf{t : X_t >= level}, T). Bounded, hence a stopping time."""
    T = model.T
    hit = model.walk[:, 1:] >= level
    any_hit = hit.any(axis=1)
    return np.where(any_hit, hit.argmax(axis=1) + 1, T).astype(int)


def _families_exact(model: FiniteModel, k: int) -> dict[str, np.ndarray]:
    """Two classes of k STOPPING times, as (N, k) integer arrays of times.

    nested_first_passage : first passage to k increasing levels. tau_1 <= ... <= tau_k
                           pathwise, and hitting a high level implies hitting every
                           lower one -- a maximally redundant class. The walk takes
                           integer values, so the levels are the integers
                           round(linspace(1, T, k)), distinct for k <= T, and the k
                           members are checked to be distinct random variables.
    disjoint_looks       : k deterministic times spread over the horizon. A constant
                           time is a stopping time, and successive looks read fresh
                           increments -- the classic k-looks peeking schedule.
    """
    T = model.T
    out = {}
    levels = np.round(np.linspace(1, T, k))
    out["nested_first_passage"] = np.column_stack([_first_passage(model, c) for c in levels])
    _assert_distinct(out["nested_first_passage"], model.path_prob)
    grid = np.unique(np.round(np.linspace(1, T, k)).astype(int))
    if len(grid) < k:  # horizon too short for k distinct looks; pad by repetition
        grid = np.resize(grid, k)
    out["disjoint_looks"] = np.tile(grid[:k].astype(int), (model.n_paths, 1))
    return out


def run_arm_a(T: int = 9, k_values=(1, 2, 3, 4, 6, 9)) -> dict:
    t0 = time.time()
    model = FiniteModel(alphabet=(-1, 0, 1), probs=(0.35, 0.30, 0.35), T=T)
    fam_e = build_eprocess_family(model)
    # keep a readable subset plus the damped supermartingale (the a_j < 1 case)
    keep = [
        "betting_lam+0.60",
        "betting_lam-0.60",
        "exptilt_theta+0.50",
        "mixture_uniform",
        "damped_supermart_lam0.60_g0.90",
    ]
    eprocs = {name: fam_e[name] for name in keep if name in fam_e}
    eprocs["damped_supermart_lam0.60_g0.90"] = damped_eprocess(model)
    w = model.path_prob
    idx = np.arange(model.n_paths)

    rows: list[dict] = []
    per_cell: dict[str, dict] = {}
    for k in k_values:
        fams = _families_exact(model, k)
        for fname, taus in fams.items():
            for ename, E in eprocs.items():
                W = E[idx[:, None], taus]  # (N, k) e-process values at the k members
                r = selection_row(W, w)
                r.update({"family": fname, "eprocess": ename})
                rows.append(r)
                per_cell[f"{fname}__k{k}__{ename}"] = r
    return {
        "config": {
            "T": T,
            "n_paths": int(model.n_paths),
            "alphabet": "walk_step in {-1,0,1}, exact enumeration",
            "k_values": list(k_values),
            "eprocesses": list(eprocs),
            "note": (
                "k is capped by the horizon: k distinct deterministic looks need T >= k, and "
                "an enumerated horizon long enough for k = 64 is out of reach (3^64). The "
                "k = 64 end of the staircase is Arm B."
            ),
        },
        "rows": rows,
        "per_cell": per_cell,
        "wall_s": time.time() - t0,
    }


# --- Arm B: Gaussian walk, Monte Carlo --------------------------------------


def _boot_mean_ci(x: np.ndarray, rng, B: int = 400, chunk: int = 4) -> tuple[float, float]:
    n = len(x)
    means = np.empty(B)
    done = 0
    while done < B:
        b = min(chunk, B - done)
        means[done : done + b] = x[rng.integers(0, n, size=(b, n))].mean(axis=1)
        done += b
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def run_arm_b(
    n_walks: int = 100_000, T: int = 256, k_values=(1, 2, 4, 8, 16, 32, 64), seed: int = SEED
) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    S = np.zeros((n_walks, T + 1))
    S[:, 1:] = np.cumsum(rng.standard_normal((n_walks, T)), axis=1)
    run_max = np.maximum.accumulate(S, axis=1)
    idx = np.arange(n_walks)

    eprocs = {
        "wald_lam+0.10": lambda s, t: wald_at(s, t, 0.10),
        "wald_lam-0.10": lambda s, t: wald_at(s, t, -0.10),
        "normal_mixture_rho0.10": lambda s, t: normal_mixture_at(s, t, 0.10),
        # a strict supermartingale: the a_j < 1 case, so the bound goes slack
        "damped_wald_lam+0.10_g0.995": lambda s, t: wald_at(s, t, 0.10) * 0.995**t,
    }

    rows: list[dict] = []
    for k in k_values:
        # disjoint: k deterministic looks spread over the horizon
        looks = np.unique(np.round(np.linspace(1, T, k)).astype(int))
        looks = np.resize(looks, k) if len(looks) < k else looks[:k]
        taus_disjoint = np.tile(looks, (n_walks, 1))
        # nested: first passage to k increasing levels, truncated at T
        levels = np.linspace(0.25, 3.0, k)
        cols = []
        for c in levels:
            hit = run_max[:, 1:] >= c
            any_hit = hit.any(axis=1)
            cols.append(np.where(any_hit, hit.argmax(axis=1) + 1, T).astype(int))
        taus_nested = np.column_stack(cols)

        for fname, taus in (
            ("disjoint_looks", taus_disjoint),
            ("nested_first_passage", taus_nested),
        ):
            s_at = S[idx[:, None], taus]
            t_at = taus.astype(float)
            for ename, fn in eprocs.items():
                W = fn(s_at, t_at)
                r = selection_row(W, None)
                mx = W.max(axis=1)
                lo, hi = _boot_mean_ci(mx, rng)
                r.update(
                    {
                        "family": fname,
                        "eprocess": ename,
                        "E_max_W_ci95": [lo, hi],
                        "price_ci95": [
                            float(np.log(lo)) if lo > 0 else float("-inf"),
                            float(np.log(hi)) if hi > 0 else float("-inf"),
                        ],
                        "price_ci_excludes_0": bool(lo > 1.0),
                        "max_share_of_mean": float(mx.max() / mx.sum()),
                    }
                )
                rows.append(r)
    return {
        "config": {
            "n_walks": n_walks,
            "T": T,
            "seed": seed,
            "k_values": list(k_values),
            "eprocesses": list(eprocs),
            "note": (
                "Only E[max_j W_j] is estimated; the overlap decomposition is then exact "
                "arithmetic on that estimate. The k = 1 row is the zero-price control."
            ),
        },
        "rows": rows,
        "wall_s": time.time() - t0,
    }


# --- verdicts ---------------------------------------------------------------


def _mart_rows(rows):
    return [r for r in rows if "damped" not in r["eprocess"]]


def evaluate(a: dict, b: dict) -> dict:
    ar, br = a["rows"], b["rows"]
    am, bm = _mart_rows(ar), _mart_rows(br)

    q1 = max(r["max_abs_a_minus_1"] for r in am)
    q2_rows = [r for r in am if r["max_abs_a_minus_1"] <= 1e-10]
    q2 = max(abs(r["bound_slack"]) for r in q2_rows) if q2_rows else float("inf")

    damp = [r for r in ar if "damped" in r["eprocess"] and r["k"] > 1]
    q3_aj = max((1.0 - min(r["a_j"])) for r in damp) if damp else 0.0
    q3_slack = max(r["bound_slack"] for r in damp) if damp else 0.0

    q4_bad = [
        r
        for r in ar + br
        if r["overlap_ratio_O_k_over_k"] < -1e-10
        or r["overlap_ratio_O_k_over_k"] > r["overlap_ratio_ceiling_1_minus_1_over_k"] + 1e-10
    ]

    q5_a = [r for r in am if r["k"] >= 2]
    q5_b = [r for r in bm if r["k"] >= 2]
    q5_min_a = min(r["price_log_E_E_taustar"] for r in q5_a)
    q5_min_b = min(r["price_log_E_E_taustar"] for r in q5_b)
    # Arm A is exact, so a_j = 1 is demanded to round-off. Arm B ESTIMATES a_j, so
    # the corresponding statement is that no a_j sits above 1 by more than 4 s.e.
    q5_aj_exact = max(r["max_abs_a_minus_1"] for r in q5_a)
    q5_aj_mc_se = max(r["max_a_j_excess_over_1_in_se"] for r in q5_b) if q5_b else 0.0
    q5_ci_excl = all(r.get("price_ci_excludes_0", False) for r in q5_b)

    # Q6: same e-process, same k, nested vs disjoint
    q6_detail = {}
    q6_hits = q6_tot = 0
    for src, tag in ((am, "A"), (bm, "B")):
        by = {}
        for r in src:
            by.setdefault((r["k"], r["eprocess"]), {})[r["family"]] = r
        for (k, en), d in by.items():
            if k >= 4 and "nested_first_passage" in d and "disjoint_looks" in d:
                n_, j_ = d["nested_first_passage"], d["disjoint_looks"]
                more_overlap = (
                    n_["overlap_ratio_O_k_over_k"] > j_["overlap_ratio_O_k_over_k"]
                )
                lower_price = n_["price_log_E_E_taustar"] < j_["price_log_E_E_taustar"]
                q6_tot += 1
                q6_hits += int(more_overlap and lower_price)
                q6_detail[f"{tag}_k{k}_{en}"] = {
                    "nested_overlap_ratio": n_["overlap_ratio_O_k_over_k"],
                    "disjoint_overlap_ratio": j_["overlap_ratio_O_k_over_k"],
                    "nested_price": n_["price_log_E_E_taustar"],
                    "disjoint_price": j_["price_log_E_E_taustar"],
                    "nested_more_redundant_and_cheaper": bool(more_overlap and lower_price),
                }

    q7_neg = [r for r in bm if r["k"] >= 2 and r["shortfall_vs_naive_log_k"] <= 0]
    growth = {}
    for en in {r["eprocess"] for r in bm}:
        for fam in {r["family"] for r in bm}:
            sel = sorted(
                (r for r in bm if r["eprocess"] == en and r["family"] == fam and r["k"] >= 2),
                key=lambda r: r["k"],
            )
            if len(sel) >= 2:
                growth[f"{fam}__{en}"] = {
                    "k": [r["k"] for r in sel],
                    "shortfall": [r["shortfall_vs_naive_log_k"] for r in sel],
                    "monotone_increasing": bool(
                        all(
                            sel[i + 1]["shortfall_vs_naive_log_k"]
                            >= sel[i]["shortfall_vs_naive_log_k"] - 1e-9
                            for i in range(len(sel) - 1)
                        )
                    ),
                }

    q8_a = [r for r in am if r["k"] == 1]
    q8_b = [r for r in bm if r["k"] == 1]
    q8_worst = max(abs(r["price_log_E_E_taustar"]) for r in q8_a) if q8_a else float("inf")
    # Arm B: the price at k=1 is an MC estimate of log a_1 = log 1 = 0, so it is scored
    # in standard errors rather than by per-row interval coverage -- several rows are
    # tested at once, and a 95% interval is expected to miss on one of them.
    q8_dev = 0.0
    for r in q8_b:
        se = r["a_j_se"][0]
        if se > 0:
            q8_dev = max(q8_dev, abs(r["a_j"][0] - 1.0) / se)
    q9 = max(r["identity_residual"] for r in ar + br)

    return {
        "Q1_optional_stopping": {"pass": bool(q1 <= 1e-10), "max_abs_a_minus_1": q1},
        "Q2_bound_equality_when_aj_1": {
            "pass": bool(q2 <= 1e-10),
            "max_abs_bound_slack_on_aj_eq_1_rows": q2,
            "n_rows": len(q2_rows),
        },
        "Q3_bound_slack_for_supermartingale": {
            "pass": bool(q3_aj > 1e-6 and q3_slack > 1e-6),
            "max_1_minus_min_a_j": q3_aj,
            "max_bound_slack": q3_slack,
        },
        "Q4_overlap_in_range": {"pass": bool(not q4_bad), "n_violations": len(q4_bad)},
        "Q5_price_positive_on_all_stopping_class": {
            "pass": bool(
                q5_min_a > 1e-6
                and q5_aj_exact <= 1e-10
                and q5_min_b > 0.0
                and q5_ci_excl
                and q5_aj_mc_se <= 4.0
            ),
            "min_price_arm_a": q5_min_a,
            "min_price_arm_b": q5_min_b,
            "arm_a_max_abs_a_minus_1_exact": q5_aj_exact,
            "arm_b_max_a_j_excess_over_1_in_standard_errors": q5_aj_mc_se,
            "arm_b_all_price_CIs_exclude_0": bool(q5_ci_excl),
        },
        "Q6_redundancy_ordering": {
            "pass": bool(q6_tot > 0 and q6_hits == q6_tot),
            "hits": q6_hits,
            "total": q6_tot,
            "detail": q6_detail,
        },
        "Q7_staircase_below_naive_logk": {
            "pass": bool(not q7_neg and all(v["monotone_increasing"] for v in growth.values())),
            "n_rows_at_or_above_log_k": len(q7_neg),
            "shortfall_growth": growth,
        },
        "Q8_fixed_member_zero": {
            "pass": bool(q8_worst <= 1e-12 and q8_dev <= 4.0),
            "arm_a_worst_abs_price_at_k1_exact": q8_worst,
            "arm_b_worst_a1_deviation_from_1_in_standard_errors": q8_dev,
        },
        "Q9_identity_positive_control": {
            "pass": bool(q9 <= 1e-12),
            "max_identity_residual": q9,
            "note": "True by definition: a check of the code, not evidence for the bound.",
        },
    }


def _assert_distinct(taus: np.ndarray, w: np.ndarray) -> None:
    """Stop unless the k columns of taus are k distinct random variables: P(tau_i != tau_j) > 0 for every pair."""
    k = taus.shape[1]
    for i in range(k):
        for j in range(i + 1, k):
            if not float(w[taus[:, i] != taus[:, j]].sum()) > 0.0:
                raise AssertionError(f"members {i + 1} and {j + 1} of the nested class of {k} are the same time")


def main(smoke: bool = False) -> dict:
    if smoke:
        a = run_arm_a(T=6, k_values=(1, 2, 3, 6))
        b = run_arm_b(n_walks=4_000, T=64, k_values=(1, 2, 4, 8, 16))
    else:
        a = run_arm_a(T=9, k_values=(1, 2, 3, 4, 6, 9))
        b = run_arm_b(n_walks=100_000, T=256, k_values=(1, 2, 4, 8, 16, 32, 64))
    return {
        "smoke": smoke,
        "criteria": CRITERIA,
        "arm_a_enumerated_exact": a,
        "arm_b_gaussian_mc": b,
        "verdicts": evaluate(a, b),
    }


def per_cell_rows(res: dict) -> list[dict]:
    """One row per arm, class, k and e-process, sorted by cell id."""
    cells = []
    for arm, key in (("enumerated_exact", "arm_a_enumerated_exact"), ("gaussian_mc", "arm_b_gaussian_mc")):
        blk = res[key]
        for r in blk["rows"]:
            cells.append(
                {
                    "schema_version": 1,
                    "run_mode": "smoke" if res["smoke"] else "production",
                    "run_mode_declared": True,
                    "substrate": SUBSTRATE,
                    "substrate_provenance": "explicit",
                    "cell_id": f"{arm}__{r['family']}__k{r['k']}__{r['eprocess']}",
                    "config": {"arm": arm, "family": r["family"], "k": r["k"], "eprocess": r["eprocess"], **blk["config"]},
                    "measurements": {k: v for k, v in r.items() if k not in ("family", "eprocess")},
                    "wall_s": blk["wall_s"] / max(len(blk["rows"]), 1),
                    "exit_status": "ok",
                }
            )
    return sorted(cells, key=lambda c: c["cell_id"])


def write_outputs(res: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    token = ".smoke" if res["smoke"] else ""
    summary = out_dir / f"{OUT_STEMS[0]}{token}.json"
    summary.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    per_cell = out_dir / f"{OUT_STEMS[1]}{token}.jsonl"
    with per_cell.open("w", encoding="utf-8") as fh:
        for row in per_cell_rows(res):
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return summary, per_cell


def report(res: dict) -> None:
    a, b = res["arm_a_enumerated_exact"], res["arm_b_gaussian_mc"]
    print(f"Arm A: T={a['config']['T']}, {a['config']['n_paths']} paths, wall {a['wall_s']:.1f}s")
    print(f"\n{'family':24s} {'k':>3s} {'eprocess':32s} {'max|a-1|':>9s} {'O_k/k':>7s} "
          f"{'price':>8s} {'bound':>8s} {'slack':>8s} {'log k':>7s}")
    for r in a["rows"]:
        if r["eprocess"] in ("betting_lam+0.60", "damped_supermart_lam0.60_g0.90"):
            print(f"{r['family']:24s} {r['k']:3d} {r['eprocess']:32s} "
                  f"{r['max_abs_a_minus_1']:9.2e} {r['overlap_ratio_O_k_over_k']:7.4f} "
                  f"{r['price_log_E_E_taustar']:8.5f} {r['bound_log_k_plus_log_1_minus_ratio']:8.5f} "
                  f"{r['bound_slack']:8.2e} {r['naive_log_k']:7.4f}")
    print(f"\nArm B: {b['config']['n_walks']} walks, T={b['config']['T']}, wall {b['wall_s']:.1f}s")
    print(f"{'family':24s} {'k':>3s} {'eprocess':26s} {'O_k/k':>7s} {'price':>8s} "
          f"{'CI95':>22s} {'log k':>7s} {'shortfall':>9s}")
    for r in b["rows"]:
        if r["eprocess"] == "wald_lam+0.10":
            ci = r["price_ci95"]
            print(f"{r['family']:24s} {r['k']:3d} {r['eprocess']:26s} "
                  f"{r['overlap_ratio_O_k_over_k']:7.4f} {r['price_log_E_E_taustar']:8.5f} "
                  f"[{ci[0]:8.5f},{ci[1]:8.5f}] {r['naive_log_k']:7.4f} "
                  f"{r['shortfall_vs_naive_log_k']:9.5f}")
    print("\n--- verdicts ---")
    for k, v in res["verdicts"].items():
        print(f"  {k:44s} {'PASS' if v['pass'] else 'FAIL'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", action="store_true",
                    help="arm A at T = 6, k in {1, 2, 3, 6}; arm B with 4,000 walks at T = 64, k to 16")
    ap.add_argument("--out", type=Path, default=OUTPUT_DIR, help="output folder (default: output/ beside this script)")
    args = ap.parse_args()
    print(f"numpy {np.__version__}, Python {platform.python_version()}, {platform.machine()}")
    res = main(smoke=args.smoke)
    report(res)
    summary_path, per_cell_path = write_outputs(res, args.out)
    print(f"\nwrote {summary_path}")
    print(f"wrote {per_cell_path}")
