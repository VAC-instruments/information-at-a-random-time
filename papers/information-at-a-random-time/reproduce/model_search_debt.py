"""The anticipation debt of a best-of-K model search, exact and by Monte Carlo, on fixed pools of scores.

Reporting the best of K candidate models on validation data selects a random time: the position tau_hat of the first
maximum among the K scores, in evaluation order. This script computes the anticipation debt of that time,
E[log M_tau_hat], on the five model-selection pools of data_snooping_logK_scaling.py and on a pool of the same size
without ties, for K = 2, 4, ..., 256. It reads the stored scores of the pools and trains no model.

The debt
--------
For a random time tau with filtration (F_t), write S~_s = P(tau >= s | F_s). The martingale factor is

    M_t = prod_{s <= t} S~_s / P(tau >= s | F_{s-1}),

where a factor whose numerator and denominator both vanish reads as 1, and the anticipation debt is E[log M_tau]. It
is zero exactly when M = 1, as at every stopping time, and at most one nat for every random time. For K independent
scores with a common continuous law the paper's proposition on best-of-K selection gives it in closed form: 0.2500 at
K = 2, 0.4122 at K = 8 and 0.4557 at K = 256, increasing in K towards a limit near 0.457.

The single-ratio statistic
--------------------------
data_snooping_logK_scaling.py reports log Q at tau_hat, with Q_t = P(tau_hat >= t | F_{t-1}) / P(tau_hat >= t). That is
one ratio, of the survival before the t-th score is seen to the unconditional survival, and not the
debt. At a stopping time tau the event {tau >= t} lies in F_{t-1}, so at t = tau the numerator is 1 and
log Q_tau = -log P(tau >= t) at t = tau. Its mean is positive at every stopping time that is not constant, while the
debt of a stopping time is zero. The model-search figure of the paper reads the debt.

Design
------
The pools are the stored ones in results/data_snooping_scaling_summary.json, key "datasets": for each task,
pool_correct_counts holds the numbers of correct validation rows of the 512 candidates, and a score is that number
over n_val. A sub-pool is a uniformly random ordered K-subset of the pool, drawn without replacement. V_t is the score
of its t-th member, F_t = sigma(V_1, ..., V_t) with the pool known, and tau_hat is the first maximum in evaluation
order (numpy's argmax), so a later score equal to the running maximum does not move it. Scores tie within a pool, and
every formula below counts the ties exactly. The reference pool has 512 distinct scores. The selection reads only the
order of the scores, so the debt of a pool without ties is a function of N and K alone; it is the exact debt of each
of the three synthetic pools of data_snooping_logK_scaling.py (Gaussian, Student t3 and Beta(2, 5) draws, all
distinct). The pool is known and the sub-pool is drawn without replacement, so its scores are exchangeable but not
independent. At K = N the first maximum is the time at which the pool's known best score appears, a stopping time,
and the debt is zero. With K fixed and N growing, the debt tends to the i.i.d. value.

The exact debt
--------------
The factor of step s is F_s-measurable, so

    E[log M_tau_hat] = sum_s E[1{tau_hat >= s} log factor_s]
                     = sum_{s=2}^K E[S~_s log(S~_s / P(tau_hat >= s | F_{s-1}))],

with 0 log 0 = 0. Let m be the maximum of the first s - 1 scores, n_le(v) and n_lt(v) the numbers of pool members with
score at most v and below v, and N the pool size. The members after the (s - 1)-th are a uniformly random subset of the
N - s + 1 unseen ones, of which n_le(m) - s + 1 score at most m, so

    p(m, s) = P(tau_hat >= s | F_{s-1}) = 1 - C(n_le(m) - s + 1, K - s + 1) / C(N - s + 1, K - s + 1).

Given F_{s-1}, V_s > m with probability (N - n_le(m)) / (N - s + 1), and then S~_s = 1. Otherwise, with probability
b(m, s) = (n_le(m) - s + 1) / (N - s + 1), S~_s = q(m, s) = 1 - C(n_le(m) - s, K - s) / C(N - s, K - s). The maximum
has the law P(m = v) = [C(n_le(v), s - 1) - C(n_lt(v), s - 1)] / C(N, s - 1). Since p = (1 - b) + b q, the term of step
s given m is phi(p) - b phi(q), with phi(x) = -x log x, and

    E[log M_tau_hat] = sum_{s=2}^K sum_v P(m = v) [phi(p(v, s)) - b(v, s) phi(q(v, s))].

Only the values v with n_le(v) >= K contribute: below them p = q = 1.

Routes and checks
-----------------
- Route A, the exact debt: the sum above, with every binomial coefficient an integer and every quotient and logarithm
  in decimal arithmetic at DECIMAL_DIGITS significant digits. The figure reads this value.
- Route B, in float64. The running maximum is a Markov chain: the t-th score lands on a value w above the maximum
  with probability c_w / (N - t + 1), c_w the multiplicity of w. Along the chain the script sums
  E[log M_tau_hat] = sum_t E[alpha_t(t) log M_t], with alpha_t(t) = P(tau_hat = t | F_t), which is
  C(n_le(V_t) - t, K - t) / C(N - t, K - t) at a record and 0 elsewhere, and the sum above once more. It stops if a
  route differs from route A by more than ROUTES_TOL. The chain also gives E[M_t] at every t, which is 1, the second
  moments E[M_t^2] and E[(log M_tau_hat)^2], the latter by two routes, and its law of the maximum, checked against the
  closed form above.
- On the reference pool, a third route: without ties the terms telescope to
  E[log M_tau_hat] = sum_{v=1}^{K-1} (1/v) E[phi(p(m_v, v + 1))], with m_v the maximum of v scores, in decimal
  arithmetic. It is the finite-pool form of the sum in the proof of the proposition.
- Monte Carlo: R sub-pools per pool and K, drawn as in data_snooping_logK_scaling.py, so the replicates are the ones
  behind its stored score gap: for a task numpy.random.default_rng(42 + crc32(task name) % 10_000), for the three
  synthetic pools default_rng(42 + 3000), with the K of the grid in order and R draws of rng.choice(512, K,
  replace=False) each. Along each sub-pool the script multiplies the factors and reads log M at tau_hat. The mean over
  the R replicates is compared with the exact debt in units of its standard error sqrt(Var(log M_tau_hat) / R), the
  variance exact from route B. At every t from 2 to K the mean of M_t is compared with E[M_t] = 1 in units of
  sqrt(Var(M_t) / R), the variance exact as well. The sample standard errors are recorded beside the exact ones; a
  sample that misses the rare large values of M_t has a small standard deviation and a mean below 1. Every |z| above
  Z_FLAG is listed.
- Fits: over K >= K_MIN_FOR_FIT, the OLS slope of the exact debt against log K with a 95% BCa interval from
  resampling the six K cells (fit_scaling and _bca of data_snooping_logK_scaling.py), and the range of the debt over
  those K. One change to _bca: a resample that holds each cell once has the point slope as its own, up to rounding in
  the last bits, and the bias correction counts each such tie as one half (as scipy.stats.bootstrap does), so that
  the interval does not depend on the platform's rounding.
- The i.i.d. values: the closed form of the proposition at each K,
  sum_{v=1}^{K-1} (K - v)/(v K) (psi(2 + v/(K - v)) - psi(2)), and its limit 1 - sum_{n >= 2} log n / (n (n - 1)^2).

Run from the folder above this one:
    python reproduce/model_search_debt.py            # full run: 5 tasks and the reference, K to 256, 500 replicates
    python reproduce/model_search_debt.py --smoke    # 2 tasks and the reference, K to 32, 60 replicates

Writes model_search_debt.json to --out (default: output/ beside this script); a --smoke run writes
model_search_debt.smoke.json. The stored copy in results/ is left as it is.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import zlib
from decimal import Decimal, localcontext
from math import comb
from pathlib import Path

import numpy as np
from scipy.special import digamma
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "output"
SUMMARY_DEFAULT = HERE.parent / "results" / "data_snooping_scaling_summary.json"
OUT_STEM = "model_search_debt"

# --------------------------------------------------------------------------
# Frozen configuration
# --------------------------------------------------------------------------

BASE_SEED = 42                      # the base seed of data_snooping_logK_scaling.py
N_POOL = 512
K_GRID_FULL = [2, 4, 8, 16, 32, 64, 128, 256]
K_GRID_SMOKE = [2, 4, 8, 16, 32]
R_FULL = 500
R_SMOKE = 60
BOOT_B_FULL = 500
BOOT_B_SMOKE = 100
K_MIN_FOR_FIT = 8
FIT_SEED = BASE_SEED + 1            # the seed of that script's fit of log Q against log K on the tasks
SYNTH_LAWS = ("gaussian", "student_t3", "beta_2_5")
SYNTH_POOL_SEED = BASE_SEED + 555   # that script's synthetic pools
SYNTH_SUBPOOL_SEED = BASE_SEED + 3000  # and their sub-pool draws
DECIMAL_DIGITS = 50                 # significant digits of route A
ROUTES_TOL = 1e-10                  # largest allowed gap between route B (float64) and route A
Z_FLAG = 4.0                        # a |z| above this is listed
IID_LIMIT_TERMS = 1_000_000         # terms of the series of the i.i.d. limit before its tail integral


def subpool_seed(name: str) -> int:
    """The seed of a task's sub-pool draws: BASE_SEED + crc32(name) % 10_000, the same in every process."""
    return BASE_SEED + zlib.crc32(name.encode("utf-8")) % 10_000


def value_structure(pool: np.ndarray) -> tuple[np.ndarray, list[int], list[int]]:
    """The distinct scores in increasing order, and for each the numbers of pool members at most it and below it."""
    srt = np.sort(np.asarray(pool))
    vals = np.unique(srt)
    n_le = [int(x) for x in np.searchsorted(srt, vals, side="right")]
    n_lt = [int(x) for x in np.searchsorted(srt, vals, side="left")]
    return vals, n_le, n_lt


# --------------------------------------------------------------------------
# Route A: the exact debt in integers and decimals
# --------------------------------------------------------------------------


def _phi_dec(x: Decimal) -> Decimal:
    return Decimal(0) if x == 0 else -x * x.ln()


def debt_exact(n_le: list[int], n_lt: list[int], n: int, k: int, digits: int = DECIMAL_DIGITS) -> Decimal:
    """E[log M_tau_hat] = sum_{s=2}^K sum_v P(m = v) [phi(p) - b phi(q)], ties included (module docstring)."""
    with localcontext() as ctx:
        ctx.prec = digits
        total = Decimal(0)
        for s in range(2, k + 1):
            seen = s - 1
            all_m = Decimal(comb(n, seen))
            den_p = comb(n - seen, k - seen)    # C(N - s + 1, K - s + 1)
            den_q = comb(n - s, k - s)          # C(N - s, K - s)
            unseen = Decimal(n - seen)
            for le, lt in zip(n_le, n_lt, strict=True):
                if le < k:                      # p = q = 1, so the term is zero
                    continue
                w = comb(le, seen) - comb(lt, seen)
                p = Decimal(den_p - comb(le - seen, k - seen)) / Decimal(den_p)
                q = Decimal(den_q - comb(le - s, k - s)) / Decimal(den_q)
                b = Decimal(le - seen) / unseen
                total += Decimal(w) / all_m * (_phi_dec(p) - b * _phi_dec(q))
        return +total


def debt_exact_distinct(n: int, k: int, digits: int = DECIMAL_DIGITS) -> Decimal:
    """The debt of a pool of n distinct scores by the telescoped sum, sum_{v=1}^{K-1} (1/v) E[phi(p(m_v, v + 1))].

    m_v is the rank of the maximum of v scores, P(m_v = r) = C(r - 1, v - 1) / C(n, v), and
    p(r, v + 1) = 1 - C(r - v, K - v) / C(n - v, K - v). Only the ranks r >= K contribute.
    """
    with localcontext() as ctx:
        ctx.prec = digits
        total = Decimal(0)
        for v in range(1, k):
            den = comb(n - v, k - v)
            acc = Decimal(0)
            for r in range(k, n + 1):
                p = Decimal(den - comb(r - v, k - v)) / Decimal(den)
                acc += Decimal(comb(r - 1, v - 1)) * _phi_dec(p)
            total += acc / Decimal(comb(n, v)) / v
        return +total


# --------------------------------------------------------------------------
# Route B: the running maximum as a Markov chain, in float64
# --------------------------------------------------------------------------


def _phi(x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x)
    pos = x > 0
    out[pos] = -x[pos] * np.log(x[pos])
    return out


def survival_tables(n_le: list[int], n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """rho[i, t] = C(n_le_i - t, K - t) / C(N - t, K - t) and comp = 1 - rho, for t = 0..K.

    With all t seen scores at most the i-th distinct value, rho is the probability that none of the K - t later ones
    is above it. Both are integer quotients rounded once. p(v, s) = comp[v, s - 1], q(v, s) = comp[v, s], and
    alpha_t(t) at a record on w is rho[w, t].
    """
    rho = np.zeros((len(n_le), k + 1))
    comp = np.ones((len(n_le), k + 1))
    for t in range(k + 1):
        den = comb(n - t, k - t)
        for i, le in enumerate(n_le):
            if le >= k:
                a = comb(le - t, k - t)
                rho[i, t] = a / den
                comp[i, t] = (den - a) / den
    return rho, comp


def chain_moments(n_le: list[int], n_lt: list[int], n: int, k: int, rho: np.ndarray, comp: np.ndarray) -> dict:
    """Route B: the debt, the second moment of log M_tau_hat, E[M_t] and E[M_t^2], forward along the chain of the
    running maximum. G and G2 carry E[L_t; m_t = w] and E[L_t^2; m_t = w] with L_t = log M_t, and H1 and H2 carry
    E[M_t; m_t = w] and E[M_t^2; m_t = w]."""
    nle = np.asarray(n_le, dtype=float)
    mult = nle - np.asarray(n_lt, dtype=float)

    def below(x: np.ndarray) -> np.ndarray:
        return np.cumsum(x) - x

    law = mult / n
    g1, g2 = np.zeros_like(law), np.zeros_like(law)
    h1, h2 = law.copy(), law.copy()
    e_m, e_m2 = [1.0], [1.0]
    debt_alpha = second_alpha = debt_stilde = second_stilde = 0.0
    law_gap = 0.0
    for t in range(2, k + 1):
        d = n - t + 1
        p, q = comp[:, t - 1], comp[:, t]
        jump = mult / d                                 # the t-th score lands on this value, above the maximum
        stay = np.clip(nle - (t - 1), 0.0, None) / d    # the t-th score is at most the maximum
        above = (n - nle) / d
        live = p > 0
        p_safe = np.where(live, p, 1.0)
        l_rec = np.where(live, -np.log(p_safe), 0.0)
        f_rec = np.where(live, 1.0 / p_safe, 1.0)
        f_stay = np.where(live, q / p_safe, 1.0)
        pos = f_stay > 0
        l_stay = np.where(pos, np.log(np.where(pos, f_stay, 1.0)), 0.0)
        if t < k and not pos.all():
            msg = f"a zero factor before the last step (t = {t}, K = {k})"
            raise RuntimeError(msg)
        # the terms of step t given the maximum of the first t - 1 scores (the S~ route)
        t1 = above * l_rec + stay * np.where(q > 0, q * l_stay, 0.0)
        t2 = above * l_rec**2 + stay * np.where(q > 0, q * l_stay**2, 0.0)
        debt_stilde += float(law @ t1)
        second_stilde += float(law @ t2 + 2.0 * (g1 @ t1))
        # a record at t closes the time with probability rho[w, t] (the alpha route)
        rec1 = jump * below(g1 + law * l_rec)
        rec2 = jump * below(g2 + 2.0 * l_rec * g1 + l_rec**2 * law)
        debt_alpha += float(rec1 @ rho[:, t])
        second_alpha += float(rec2 @ rho[:, t])
        new_law = jump * below(law) + stay * law
        if t < k:
            g1, g2 = (rec1 + stay * (g1 + law * l_stay),
                      rec2 + stay * (g2 + 2.0 * l_stay * g1 + l_stay**2 * law))
        h1 = jump * below(h1 * f_rec) + stay * h1 * f_stay
        h2 = jump * below(h2 * f_rec**2) + stay * h2 * f_stay**2
        law = new_law
        e_m.append(float(h1.sum()))
        e_m2.append(float(h2.sum()))
        closed = np.array([(comb(le, t) - comb(lt, t)) / comb(n, t) for le, lt in zip(n_le, n_lt, strict=True)])
        law_gap = max(law_gap, float(np.max(np.abs(law - closed))))
    return {"debt_alpha": debt_alpha, "debt_stilde": debt_stilde, "second_alpha": second_alpha,
            "second_stilde": second_stilde, "e_m": e_m, "e_m2": e_m2, "law_gap": law_gap}


# --------------------------------------------------------------------------
# Monte Carlo along sub-pools
# --------------------------------------------------------------------------


def draw_subpools(rng: np.random.Generator, n: int, k: int, n_rep: int) -> np.ndarray:
    """n_rep ordered K-subsets of range(n), as data_snooping_logK_scaling.py draws them."""
    return np.array([rng.choice(n, size=k, replace=False) for _ in range(n_rep)])


def path_factors(scores: np.ndarray, vals: np.ndarray, comp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each sub-pool (one row of scores, in evaluation order): log M at tau_hat, M_t at t = 1..K, tau_hat."""
    n_rep, k = scores.shape
    idx = np.searchsorted(vals, scores)                 # the rank of each score among the distinct values
    run = np.maximum.accumulate(idx, axis=1)
    tau = np.argmax(scores, axis=1) + 1                 # 1-based; the first maximum
    f = np.ones((n_rep, k))
    for s in range(2, k + 1):
        m = run[:, s - 2]
        p = comp[m, s - 1]
        num = np.where(idx[:, s - 1] > m, 1.0, comp[m, s])
        live = p > 0
        f[:, s - 1] = np.where(live, num / np.where(live, p, 1.0), 1.0)
    big_m = np.cumprod(f, axis=1)
    keep = np.arange(1, k + 1)[None, :] <= tau[:, None]
    with np.errstate(divide="ignore"):
        logf = np.log(f)
    log_m_tau = np.where(keep, logf, 0.0).sum(axis=1)
    if not np.all(np.isfinite(log_m_tau)):
        msg = "a zero factor at or before tau_hat"
        raise RuntimeError(msg)
    return log_m_tau, big_m, tau


def _z(diff: float, se: float) -> float:
    if se > 0:
        return diff / se
    return 0.0 if diff == 0 else math.copysign(math.inf, diff)


def monte_carlo_record(log_m_tau: np.ndarray, big_m: np.ndarray, debt: float, second: float, e_m2: list[float]) -> dict:
    """The mean of log M at tau_hat against the exact debt, and the means of M_t against 1, in exact standard errors."""
    n_rep, k = big_m.shape
    var_log = max(second - debt * debt, 0.0)
    mean = float(np.mean(log_m_tau))
    se = math.sqrt(var_log / n_rep)
    se_sample = float(np.std(log_m_tau, ddof=1)) / math.sqrt(n_rep)
    rows = []
    for t in range(2, k + 1):
        var_t = e_m2[t - 1] - 1.0
        col = big_m[:, t - 1]
        m_t = float(np.mean(col))
        se_t = math.sqrt(var_t / n_rep) if var_t > 0 else 0.0
        se_t_sample = float(np.std(col, ddof=1)) / math.sqrt(n_rep)
        rows.append((t, m_t - 1.0, se_t, _z(m_t - 1.0, se_t), _z(m_t - 1.0, se_t_sample), m_t))
    worst = max(rows, key=lambda r: abs(r[3]))
    return {
        "debt_mc": {"mean": mean, "se": se, "se_sample": se_sample, "z": _z(mean - debt, se),
                    "z_sample": _z(mean - debt, se_sample), "sd_exact": math.sqrt(var_log), "n": n_rep},
        "mean_M_t": {"max_abs_z": abs(worst[3]), "t_at_max_abs_z": worst[0], "dev_at_max_abs_z": worst[1],
                     "se_at_max_abs_z": worst[2], "n_times": len(rows),
                     "n_abs_z_above_1_96": int(sum(abs(r[3]) > 1.96 for r in rows)),
                     "max_abs_dev": max(abs(r[1]) for r in rows),
                     "max_abs_z_sample": max(abs(r[4]) for r in rows),
                     "max_sd_exact": max(math.sqrt(max(e_m2[t - 1] - 1.0, 0.0)) for t in range(2, k + 1)),
                     "mean_by_t": [r[5] for r in rows],
                     "sd_exact_by_t": [math.sqrt(max(e_m2[t - 1] - 1.0, 0.0)) for t in range(2, k + 1)],
                     "by_t_note": "entry i is t = i + 2"},
    }


# --------------------------------------------------------------------------
# Scaling fits, from data_snooping_logK_scaling.py; _bca counts a tie with the point estimate as one half
# --------------------------------------------------------------------------


def _bca(boot: np.ndarray, point: float, jack: np.ndarray | None, alpha: float = 0.05):
    boot = boot[np.isfinite(boot)]
    if len(boot) < 10 or not np.isfinite(point):
        return float("nan"), float("nan")
    # a resample that holds each cell once reproduces the point estimate up to rounding: such a tie counts one half
    tol = 1e-12 * max(1.0, abs(point))
    frac = float(np.mean(boot < point - tol) + 0.5 * np.mean(np.abs(boot - point) <= tol))
    frac = min(max(frac, 1.0 / len(boot)), 1.0 - 1.0 / len(boot))
    z0 = float(norm.ppf(frac))
    if jack is None or len(jack) < 4:
        a = 0.0
    else:
        jm = jack.mean()
        den = 6.0 * (float(np.sum((jm - jack) ** 2)) ** 1.5)
        a = 0.0 if den < 1e-30 else float(np.sum((jm - jack) ** 3)) / den
    zl, zh = norm.ppf(alpha / 2), norm.ppf(1 - alpha / 2)
    al = float(norm.cdf(z0 + (z0 + zl) / max(1e-12, 1.0 - a * (z0 + zl))))
    ah = float(norm.cdf(z0 + (z0 + zh) / max(1e-12, 1.0 - a * (z0 + zh))))
    return float(np.quantile(boot, al)), float(np.quantile(boot, ah))


def fit_scaling(x: np.ndarray, y: np.ndarray, boot_b: int, seed: int) -> dict:
    """OLS slope + intercept + R^2 with a BCa CI from resampling the cells."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.std(x) < 1e-12:
        return {"slope": float("nan"), "intercept": float("nan"), "r2": float("nan"),
                "ci_lo": float("nan"), "ci_hi": float("nan"), "n": int(len(x))}
    b, a = np.polyfit(x, y, 1)
    pred = a + b * x
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum((y - pred) ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    rng = np.random.default_rng(seed)
    boot = np.full(boot_b, np.nan)
    for i in range(boot_b):
        pick = rng.integers(0, len(x), size=len(x))
        if np.std(x[pick]) < 1e-12:
            continue
        boot[i] = np.polyfit(x[pick], y[pick], 1)[0]
    jack = np.array([np.polyfit(np.delete(x, i), np.delete(y, i), 1)[0]
                     for i in range(len(x))]) if len(x) > 4 else None
    lo, hi = _bca(boot, float(b), jack)
    return {"slope": float(b), "intercept": float(a), "r2": r2,
            "ci_lo": lo, "ci_hi": hi, "n": int(len(x))}


def scaling_block(per_k: dict[str, dict], boot_b: int) -> dict:
    """The slope of the exact debt against log K over K >= K_MIN_FOR_FIT, and its range over those K."""
    ks = sorted(int(k) for k in per_k if int(k) >= K_MIN_FOR_FIT)
    debts = np.array([per_k[str(k)]["debt"] for k in ks])
    lo, hi = int(np.argmin(debts)), int(np.argmax(debts))
    return {"K_values_fit": ks,
            "debt_vs_logK": fit_scaling(np.log(np.array(ks, dtype=float)), debts, boot_b, FIT_SEED),
            "range": {"min": float(debts[lo]), "K_at_min": ks[lo], "max": float(debts[hi]), "K_at_max": ks[hi]}}


# --------------------------------------------------------------------------
# The i.i.d. values of the paper's proposition
# --------------------------------------------------------------------------


def iid_debt(k: int) -> float:
    """sum_{v=1}^{K-1} (K - v)/(v K) (psi(2 + v/(K - v)) - psi(2))."""
    v = np.arange(1, k, dtype=float)
    return float(np.sum((k - v) / (v * k) * (digamma(2.0 + v / (k - v)) - digamma(2.0))))


def iid_limit(n_terms: int = IID_LIMIT_TERMS) -> float:
    """1 - sum_{n >= 2} log n / (n (n - 1)^2): the series to n_terms, then the integral of log x / x^3 for the tail."""
    n = np.arange(2, n_terms + 1, dtype=float)
    head = math.fsum((np.log(n) / (n * (n - 1.0) ** 2)).tolist())
    x = n_terms + 0.5
    return 1.0 - head - (2.0 * math.log(x) + 1.0) / (4.0 * x * x)


# --------------------------------------------------------------------------
# One pool
# --------------------------------------------------------------------------


def exact_cell(label: str, n_le: list[int], n_lt: list[int], n: int, k: int, *, distinct: bool) -> tuple[dict, dict]:
    """The exact debt of one (pool, K) by route A, checked against route B (and the telescoped route without ties)."""
    t0 = time.perf_counter()
    dec = debt_exact(n_le, n_lt, n, k)
    t_a = time.perf_counter() - t0
    rho, comp = survival_tables(n_le, n, k)
    ch = chain_moments(n_le, n_lt, n, k, rho, comp)
    debt = float(dec)
    gaps = {"route_b_alpha": abs(ch["debt_alpha"] - debt), "route_b_stilde": abs(ch["debt_stilde"] - debt),
            "second_moment_routes": abs(ch["second_alpha"] - ch["second_stilde"]),
            "max_abs_E_M_t_minus_1": max(abs(x - 1.0) for x in ch["e_m"]),
            "law_of_the_maximum": ch["law_gap"]}
    cell = {"debt": debt, "debt_decimal": format(dec, ".30e"), "debt_route_b": ch["debt_alpha"],
            "second_moment_log_M_tau": ch["second_alpha"], "sd_log_M_tau": math.sqrt(max(
                ch["second_alpha"] - debt * debt, 0.0)),
            "max_sd_M_t": max(math.sqrt(max(x - 1.0, 0.0)) for x in ch["e_m2"]), "checks": gaps}
    if distinct:
        tele = debt_exact_distinct(n, k)
        cell["debt_telescoped_decimal"] = format(tele, ".30e")
        gaps["telescoped_route"] = float(abs(tele - dec))
    bad = {name: g for name, g in gaps.items() if not g <= ROUTES_TOL}
    if bad:
        msg = f"{label} K={k}: routes disagree beyond {ROUTES_TOL:g}: {bad}"
        raise RuntimeError(msg)
    print(f"   K={k:>3}  debt {debt:.10f}  route A {t_a:6.1f} s  "
          f"|A - B| {gaps['route_b_alpha']:.1e}  |E[M_t] - 1| <= {gaps['max_abs_E_M_t_minus_1']:.1e}")
    return cell, {"comp": comp, "e_m2": ch["e_m2"], "second": ch["second_alpha"]}


def task_report(meta: dict, k_grid: list[int], n_rep: int, boot_b: int) -> dict:
    name = meta["dataset"]
    counts = np.asarray(meta["pool_correct_counts"], dtype=np.int64)
    n = len(counts)
    seed = subpool_seed(name)
    if meta.get("subpool_seed") != seed:
        msg = f"{name}: stored sub-pool seed {meta.get('subpool_seed')} is not the CRC-32 seed {seed}"
        raise RuntimeError(msg)
    vals, n_le, n_lt = value_structure(counts)
    print(f"[{name}] pool {n}, {len(vals)} distinct scores, sub-pool seed {seed}")
    rng = np.random.default_rng(seed)
    per_k: dict[str, dict] = {}
    for k in k_grid:
        sub = draw_subpools(rng, n, k, n_rep)
        cell, aux = exact_cell(name, n_le, n_lt, n, k, distinct=False)
        log_m_tau, big_m, tau = path_factors(counts[sub], vals, aux["comp"])
        cell.update(monte_carlo_record(log_m_tau, big_m, cell["debt"], aux["second"], aux["e_m2"]))
        cell["mean_tau_hat"] = float(np.mean(tau))
        per_k[str(k)] = cell
        mc, mt = cell["debt_mc"], cell["mean_M_t"]
        print(f"          Monte Carlo {mc['mean']:.4f} (z {mc['z']:+.2f}), "
              f"E[M_t] = 1: largest |z| {mt['max_abs_z']:.2f} at t = {mt['t_at_max_abs_z']}")
    return {"n_pool": n, "n_val": int(meta["n_val"]), "n_distinct_scores": len(vals), "subpool_seed": seed,
            "per_K": per_k, **scaling_block(per_k, boot_b)}


def synthetic_pools(n: int) -> dict[str, np.ndarray]:
    """The three synthetic pools of data_snooping_logK_scaling.py, drawn in its order from one generator."""
    srng = np.random.default_rng(SYNTH_POOL_SEED)
    return {"gaussian": srng.standard_normal(n), "student_t3": srng.standard_t(3, size=n),
            "beta_2_5": srng.beta(2, 5, size=n)}


def reference_report(n: int, k_grid: list[int], n_rep: int, boot_b: int) -> dict:
    """The pool of n distinct scores: its exact debt by three routes, and Monte Carlo on the three synthetic pools."""
    print(f"[reference] pool {n} without ties")
    ranks = np.arange(n)
    _, n_le, n_lt = value_structure(ranks)
    pools = synthetic_pools(n)
    for law, ps in pools.items():
        if len(np.unique(ps)) != n:
            msg = f"the synthetic pool {law} has ties"
            raise RuntimeError(msg)
    rngs = {law: np.random.default_rng(SYNTH_SUBPOOL_SEED) for law in pools}
    per_k: dict[str, dict] = {}
    for k in k_grid:
        cell, aux = exact_cell("reference", n_le, n_lt, n, k, distinct=True)
        cell["synthetic_pools"] = {}
        for law, ps in pools.items():
            sub = draw_subpools(rngs[law], n, k, n_rep)
            log_m_tau, big_m, tau = path_factors(ps[sub], np.sort(ps), aux["comp"])
            rec = monte_carlo_record(log_m_tau, big_m, cell["debt"], aux["second"], aux["e_m2"])
            rec["mean_tau_hat"] = float(np.mean(tau))
            cell["synthetic_pools"][law] = rec
            print(f"          {law:<10} Monte Carlo {rec['debt_mc']['mean']:.4f} (z {rec['debt_mc']['z']:+.2f}), "
                  f"E[M_t] = 1: largest |z| {rec['mean_M_t']['max_abs_z']:.2f}")
        per_k[str(k)] = cell
    return {"n_pool": n, "n_distinct_scores": n, "synthetic_laws": list(pools), "synthetic_pool_seed": SYNTH_POOL_SEED,
            "synthetic_subpool_seed": SYNTH_SUBPOOL_SEED, "per_K": per_k, **scaling_block(per_k, boot_b)}


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def _mc_cells(tasks: dict, reference: dict) -> list[tuple[str, int, dict]]:
    cells = [(name, int(k), c) for name, rep in tasks.items() for k, c in rep["per_K"].items()]
    cells += [(f"reference/{law}", int(k), c["synthetic_pools"][law])
              for k, c in reference["per_K"].items() for law in c["synthetic_pools"]]
    return cells


def run(smoke: bool, summary_path: Path, out_dir: Path) -> dict:
    t0 = time.perf_counter()
    k_grid = K_GRID_SMOKE if smoke else K_GRID_FULL
    n_rep = R_SMOKE if smoke else R_FULL
    boot_b = BOOT_B_SMOKE if smoke else BOOT_B_FULL
    raw = summary_path.read_bytes()
    stored = json.loads(raw)
    metas = [m for m in stored["datasets"] if m.get("status") == "ok"]
    if smoke:
        metas = metas[:2]
    if any(len(m["pool_correct_counts"]) != N_POOL for m in metas):
        msg = f"every pool must have {N_POOL} members"
        raise RuntimeError(msg)

    tasks = {m["dataset"]: task_report(m, k_grid, n_rep, boot_b) for m in metas}
    reference = reference_report(N_POOL, k_grid, n_rep, boot_b)
    iid = {"per_K": {str(k): iid_debt(k) for k in k_grid}, "limit": iid_limit()}

    cells = _mc_cells(tasks, reference)
    debt_z = [(lab, k, c["debt_mc"]["z"]) for lab, k, c in cells]
    mean_z = [(lab, k, c["mean_M_t"]["max_abs_z"], c["mean_M_t"]["t_at_max_abs_z"]) for lab, k, c in cells]
    worst_debt = max(debt_z, key=lambda r: abs(r[2]))
    worst_mean = max(mean_z, key=lambda r: r[2])
    flags = ([f"{lab} K={k}: Monte Carlo debt |z| = {abs(z):.2f}" for lab, k, z in debt_z if abs(z) > Z_FLAG]
             + [f"{lab} K={k}: mean of M_t at t = {t}, |z| = {z:.2f}" for lab, k, z, t in mean_z if z > Z_FLAG])
    gaps = [c["checks"] for rep in (*tasks.values(), reference) for c in rep["per_K"].values()]
    summary = {
        "slopes": {**{name: rep["debt_vs_logK"] for name, rep in tasks.items()},
                   "reference": reference["debt_vs_logK"]},
        "ranges": {**{name: rep["range"] for name, rep in tasks.items()}, "reference": reference["range"]},
        "monte_carlo_debt": {"max_abs_z": abs(worst_debt[2]), "at": {"pool": worst_debt[0], "K": worst_debt[1]},
                             "n_cells": len(debt_z),
                             "n_abs_z_above_1_96": int(sum(abs(z) > 1.96 for _, _, z in debt_z))},
        "mean_M_t": {"max_abs_z": worst_mean[2], "at": {"pool": worst_mean[0], "K": worst_mean[1], "t": worst_mean[3]},
                     "n_checks": int(sum(c["mean_M_t"]["n_times"] for _, _, c in cells)),
                     "n_abs_z_above_1_96": int(sum(c["mean_M_t"]["n_abs_z_above_1_96"] for _, _, c in cells))},
        "flags_abs_z_above": {"threshold": Z_FLAG, "flags": flags},
        "largest_route_gaps": {name: max(g[name] for g in gaps if name in g)
                               for name in sorted({key for g in gaps for key in g})},
    }
    total = time.perf_counter() - t0
    print()
    for name, fit in summary["slopes"].items():
        rng_ = summary["ranges"][name]
        print(f"  {name:<12} slope {fit['slope']:+.4f} [{fit['ci_lo']:+.4f}, {fit['ci_hi']:+.4f}]  "
              f"range over K >= {K_MIN_FOR_FIT}: {rng_['min']:.4f} to {rng_['max']:.4f}")
    print(f"  i.i.d. values: {', '.join(f'K={k} {v:.4f}' for k, v in iid['per_K'].items())}; limit {iid['limit']:.6f}")
    print(f"  Monte Carlo against the exact debt: largest |z| {abs(worst_debt[2]):.2f} "
          f"({worst_debt[0]}, K = {worst_debt[1]})")
    print(f"  E[M_t] = 1: largest |z| {worst_mean[2]:.2f} ({worst_mean[0]}, K = {worst_mean[1]}, t = {worst_mean[3]})")
    print(f"  flags: {flags if flags else 'none'}")
    print(f"  largest route gaps: {summary['largest_route_gaps']}")
    print(f"  total wall: {total:.1f} s")

    out = {
        "config": {"base_seed": BASE_SEED, "n_pool": N_POOL, "k_grid": k_grid, "n_replicates": n_rep,
                   "boot_b": boot_b, "k_min_for_fit": K_MIN_FOR_FIT, "fit_seed": FIT_SEED,
                   "decimal_digits": DECIMAL_DIGITS, "routes_tol": ROUTES_TOL, "z_flag": Z_FLAG, "smoke": smoke,
                   "subpool_seed_rule": "base_seed + crc32(task name, UTF-8) % 10000 for a task; "
                                        f"base_seed + {SYNTH_SUBPOOL_SEED - BASE_SEED} for the synthetic pools, "
                                        "the K of the grid in order and n_replicates draws each",
                   "input": {"file": summary_path.name, "sha256": hashlib.sha256(raw).hexdigest()}},
        "definition": "debt = E[log M at tau_hat], M_t = prod_{s<=t} P(tau_hat >= s | F_s) / P(tau_hat >= s | "
                      "F_{s-1}), tau_hat the first maximum of a uniformly random ordered K-subset of the pool, "
                      "F_t generated by the first t scores; exact for the sampling design, ties included",
        "tasks": tasks,
        "reference_tie_free": reference,
        "iid": iid,
        "summary": summary,
        "walls": {"total_s": total},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{OUT_STEM}{'.smoke' if smoke else ''}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"  wrote {path.name}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", action="store_true", help="2 tasks and the reference, K to 32, 60 replicates")
    ap.add_argument("--summary", type=Path, default=SUMMARY_DEFAULT,
                    help="the stored summary with the pools (default: results/data_snooping_scaling_summary.json)")
    ap.add_argument("--out", type=Path, default=OUTPUT_DIR, help="output folder (default: output/ beside this script)")
    a = ap.parse_args()
    run(smoke=a.smoke, summary_path=a.summary, out_dir=a.out)
