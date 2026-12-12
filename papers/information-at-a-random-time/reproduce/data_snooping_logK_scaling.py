"""A selection statistic of model search, and the score gap of the reported winner, against the size of the search.

Reporting the best of K candidate models on validation data is a maximizing selection. This script measures, on
real model-selection scores and on three synthetic score laws, how a single-ratio statistic of that selection and
the score gap of the winner grow with K.

Substrate
---------
Five OpenML tabular classification tasks, each in version 1: adult, covertype, higgs, electricity and MiniBooNE.
Each is subsampled to N_MAX rows and split once into training and validation sets with a fixed seed. A pool of
K_POOL hyperparameter configurations (logistic regression, random forest, shallow MLP, sampled from a fixed space
with a fixed seed) is trained once per task. Every K and every fit below reads the cached validation scores, so no
model is retrained per K.

The selection time
------------------
Candidates are the times t = 1..K in evaluation order. V_t is the candidate's validation accuracy, and
tau_hat = argmax_t V_t is the reported best checkpoint, the first maximum in evaluation order (numpy's argmax).
For each K in K_GRID, R sub-pools of K members are drawn from the pool without replacement and in random order.
Each gives one replicate of (log Q at tau_hat, V_tau - V_avg, the binned ratio at tau_hat).

The sub-pool draws of a task come from numpy.random.default_rng(seed) with
seed = BASE_SEED + crc32(task name) % 10_000 (zlib.crc32 of the UTF-8 name). CRC-32 is fixed by its definition,
so the draws are the same in every process and on every machine; Python's built-in string hash is salted per
process and is not used. The synthetic pools use the seed BASE_SEED + 3000.

Two statistics at the selected index
------------------------------------
The marginal martingale factor is identically 1 without censoring (the Kaplan-Meier product limit gives
1 - F_hat_t = S_hat_t), so two non-degenerate statistics are read instead.

  binned       the current-value ratio M_hat_t = P_hat(tau >= t | X_t bin) / P_hat(tau >= t), with X_t the
               running maximum of the scores seen so far, read through percentile bins across the replicates.
  closed form  Q_t = P(tau_hat >= t | F_{t-1}) / P(tau_hat >= t), read at t = tau_hat. Both terms are exact
               for the sampling design:
               - the numerator is the probability that some member from the t-th onward beats m_{t-1}, the
                 maximum of the first t - 1, strictly: one minus a ratio of binomial coefficients, since the
                 K - t + 1 later members are drawn without replacement from the N - t + 1 unseen pool members;
               - the denominator is its expectation over m_{t-1}, computed exactly from the pool's scores with
                 ties included (exact_marginal_survival). With distinct scores it is (K - t + 1)/K. A tie at the
                 top of a sub-pool puts the first maximum earlier, so ties make it smaller.
               Then E[Q_t] = 1 at every t. The script checks this at every t from 2 to K: the mean of Q_t over
               the R replicates against 1, with its Monte Carlo standard error sqrt(Var(Q_t)/R). The variance
               is exact for the design as well (closed_form_martingale_residual says why).

Q_t is one ratio. It is not the anticipation debt, which is the expected log of a running product of such ratios.

Fits
----
Over K >= K_MIN_FOR_FIT: the mean of each statistic against log K, the mean score gap against sqrt(log K), and
1 - d_loc at the selected index against log K, each with an OLS slope and a 95% BCa interval from resampling the
K cells. The effective count of candidates is the participation ratio of the covariance of the candidates' scores
across bootstrap resamples of the validation rows.

Run from the folder above this one:
    python reproduce/data_snooping_logK_scaling.py            # full run: 5 tasks, pool 512, K to 256, 500 replicates
    python reproduce/data_snooping_logK_scaling.py --smoke    # 2 tasks, pool 96, K to 64, 60 replicates

The first run downloads the five datasets from OpenML (about 52 MB) into --data-home (default: data/openml/ in the
folder above this one). Most of the time goes to training the models of the pools.

Writes to --out (default: output/ beside this script) data_snooping_scaling_summary.json, the fits and the per-K
aggregates, and data_snooping_scaling_per_cell.jsonl, one row per (pool, K, replicate) and one aggregate row per
(pool, K). A --smoke run adds a .smoke token to both names. The stored copies in results/ are left as they are.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
import zlib
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
from scipy.special import gammaln
from scipy.stats import norm
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "output"
DATA_HOME = HERE.parent / "data" / "openml"
OUT_STEMS = ("data_snooping_scaling_summary", "data_snooping_scaling_per_cell")

# --------------------------------------------------------------------------
# Frozen pre-run configuration
# --------------------------------------------------------------------------

BASE_SEED = 42
DATASETS = ["adult", "covertype", "higgs", "electricity", "MiniBooNE"]
N_MAX = 20_000                  # rows per dataset after subsampling
VAL_FRAC = 0.35
K_POOL_FULL = 512   # strictly larger than max(K_GRID): the closed-form
                    # conditional needs unseen pool members to remain
K_POOL_SMOKE = 96
K_GRID_FULL = [2, 4, 8, 16, 32, 64, 128, 256]
K_GRID_SMOKE = [2, 4, 8, 16, 32, 64]
R_REPLICATES_FULL = 500
R_REPLICATES_SMOKE = 60
GRID_FRACS = (0.2, 0.4, 0.6, 0.8)
M_BINS = 20
BOOT_B_FULL = 500
BOOT_B_SMOKE = 100
N_BOOT_VAL = 50                 # validation-set resamples for the effective rank
SYNTH_LAWS = ("gaussian", "student_t3", "beta_2_5")
MIN_EVENTS_FOR_INVARIANT = 25   # the narrower check: t whose marginal times R is at least this
N_PERM_FLOOR = 8                # permutation draws for the estimator-bias floor
K_MIN_FOR_FIT = 8               # smallest K entering the scaling fits
SYNTH_SEED_OFFSET = 3000        # the synthetic pools' sub-pool draws use BASE_SEED + 3000
MARGINAL_ROUTES_TOL = 1e-9      # the integer and the floating-point route to P(tau_hat >= t) agree to this


def subpool_seed(name: str) -> int:
    """The seed of a task's sub-pool draws: BASE_SEED + crc32(name) % 10_000, the same in every process."""
    return BASE_SEED + zlib.crc32(name.encode("utf-8")) % 10_000


# --------------------------------------------------------------------------
# Candidate pool
# --------------------------------------------------------------------------


def sample_configs(n: int, seed: int) -> list[dict]:
    """Random hyperparameter configurations over a fixed space."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        fam = rng.choice(["lr", "rf", "mlp"], p=[0.34, 0.33, 0.33])
        if fam == "lr":
            out.append({"fam": "lr",
                        "C": float(10 ** rng.uniform(-3, 2)),
                        "class_weight": None if rng.random() < 0.5 else "balanced"})
        elif fam == "rf":
            out.append({"fam": "rf",
                        "n_estimators": int(rng.integers(8, 40)),
                        "max_depth": int(rng.integers(2, 12)),
                        "max_features": float(rng.uniform(0.2, 1.0)),
                        "min_samples_leaf": int(rng.integers(1, 30))})
        else:
            out.append({"fam": "mlp",
                        "hidden": (int(rng.integers(4, 33)),),
                        "alpha": float(10 ** rng.uniform(-5, 0)),
                        "lr": float(10 ** rng.uniform(-4, -1.5))})
    return out


def build_model(cfg: dict, seed: int):
    if cfg["fam"] == "lr":
        return LogisticRegression(C=cfg["C"], class_weight=cfg["class_weight"],
                                  max_iter=200, random_state=seed)
    if cfg["fam"] == "rf":
        return RandomForestClassifier(
            n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
            max_features=cfg["max_features"], min_samples_leaf=cfg["min_samples_leaf"],
            n_jobs=-1, random_state=seed)
    return MLPClassifier(hidden_layer_sizes=cfg["hidden"], alpha=cfg["alpha"],
                         learning_rate_init=cfg["lr"], max_iter=40,
                         early_stopping=False, random_state=seed)


def load_dataset(name: str, seed: int, data_home: Path):
    d = fetch_openml(name, version=1, as_frame=True, data_home=str(data_home), parser="auto")
    source = {"openml_data_id": int(d.details["id"]), "openml_version": int(d.details["version"]),
              "openml_file_id": int(d.details["file_id"]),
              "openml_md5_checksum": str(d.details.get("md5_checksum", ""))}
    X, y = d.data, np.asarray(d.target).astype(str)
    num = X.select_dtypes(include=[np.number])
    cat = X.select_dtypes(exclude=[np.number])
    rng = np.random.default_rng(seed)
    n = len(X)
    if n > N_MAX:
        keep = rng.choice(n, size=N_MAX, replace=False)
        num, cat, y = num.iloc[keep], cat.iloc[keep], y[keep]
    parts = [np.nan_to_num(num.to_numpy(dtype=np.float64), nan=0.0)] if num.shape[1] else []
    if cat.shape[1]:
        enc = OneHotEncoder(handle_unknown="ignore", max_categories=12, sparse_output=False)
        parts.append(enc.fit_transform(cat.astype(str)))
    Xa = np.hstack(parts) if parts else np.zeros((len(y), 1))
    return train_test_split(Xa, y, test_size=VAL_FRAC, random_state=seed, stratify=y), source


def train_pool(name: str, k_pool: int, seed: int, data_home: Path) -> tuple[np.ndarray, dict]:
    """Return an (k_pool, n_val) boolean correctness matrix, plus meta."""
    (Xtr, Xva, ytr, yva), source = load_dataset(name, seed, data_home)
    cfgs = sample_configs(k_pool, seed + 7)
    correct = np.zeros((k_pool, len(yva)), dtype=bool)
    n_fail = 0
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, cfg in enumerate(cfgs):
            try:
                model = Pipeline([("scale", StandardScaler()),
                                  ("clf", build_model(cfg, seed + i))])
                model.fit(Xtr, ytr)
                correct[i] = model.predict(Xva) == yva
            except Exception:  # noqa: BLE001 -- a failed config is a real pool member
                n_fail += 1
                correct[i] = False
    meta = {"dataset": name, "n_train": int(len(ytr)), "n_val": int(len(yva)),
            "n_features": int(Xtr.shape[1]), "n_classes": int(len(set(yva))),
            "k_pool": k_pool, "n_failed_fits": n_fail,
            "fit_wall_s": time.perf_counter() - t0, **source}
    return correct, meta


# --------------------------------------------------------------------------
# Selection-time diagnostics
# --------------------------------------------------------------------------


def d_loc_at(taus: np.ndarray, t: int) -> float:
    n = len(taus)
    if t <= 0 or n == 0:
        return 1.0
    hits = np.bincount(taus, minlength=t + 1)[: t + 1].astype(float)
    cum_hits = np.cumsum(hits)
    s_t = float((n - cum_hits[t]) / n)
    at_risk = np.empty(t + 1)
    at_risk[0] = n
    at_risk[1:] = n - cum_hits[:-1]
    h = np.zeros(t + 1)
    m = at_risk > 0
    h[m] = hits[m] / at_risk[m]
    one_minus_h = 1.0 - h
    one_minus_h[0] = 1.0
    f_t = float(1.0 - np.prod(one_minus_h))
    if s_t < 1e-12 or f_t < 1e-12 or f_t > 1.0 - 1e-12:
        return 1.0
    return float(-np.log(s_t) / -np.log(1.0 - f_t))


def per_path_m_vals(
    walks: np.ndarray, taus: np.ndarray, t: int, n_bins: int = 40
) -> np.ndarray:
    n = len(taus)
    if t <= 0 or n == 0:
        return np.ones(n)
    p_ge_uncond = float((taus >= t).mean())
    if p_ge_uncond < 1e-12:
        return np.zeros(n)
    n_bins_eff = min(n_bins, max(4, n // 5))
    x_vals = walks[:, t]
    edges = np.percentile(x_vals, np.linspace(0.0, 100.0, n_bins_eff + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    b_idx = np.clip(np.digitize(x_vals, edges) - 1, 0, n_bins_eff - 1)
    m_vals = np.zeros(n)
    for k in range(n_bins_eff):
        mask = b_idx == k
        if mask.any():
            m_vals[mask] = float((taus[mask] >= t).mean()) / p_ge_uncond
    return m_vals


def _log_binom(n: np.ndarray, r: np.ndarray) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    r = np.asarray(r, dtype=float)
    ok = (r >= 0) & (n >= r)
    with np.errstate(invalid="ignore"):
        val = gammaln(n + 1) - gammaln(r + 1) - gammaln(n - r + 1)
    return np.where(ok, val, -np.inf)


def closed_form_cond_survival(
    m_prev: np.ndarray, t: int, k: int, sorted_pool: np.ndarray
) -> np.ndarray:
    """P(tau_hat >= t | F_{t-1}) for max-selection, exact for the sampling design.

    Sub-pools are drawn WITHOUT replacement from a finite candidate pool,
    so the probability that none of the K-t+1 unseen members beats the
    running maximum m_{t-1} is hypergeometric, not G(m)^(K-t+1):

        P(all remaining <= m) = C(N_<=m - (t-1), K-t+1) / C(N_pool - (t-1), K-t+1)

    (the t-1 already-seen members are all <= m by definition of m).  The
    continuous-i.i.d. form G(m)^(K-t+1) is the N_pool -> infinity limit of
    this and is materially biased at the pool sizes used here.  A later
    member equal to m does not move the first maximum, so "beats" is strict
    and ties are counted exactly.
    """
    n_pool = len(sorted_pool)
    n_le = np.searchsorted(sorted_pool, m_prev, side="right")
    rest = k - t + 1
    logp = _log_binom(n_le - (t - 1), rest) - _log_binom(n_pool - (t - 1), rest)
    return 1.0 - np.exp(logp)


def exact_marginal_survival(sorted_pool: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """P(tau_hat >= t), and the variance of Q_t, for t = 0..k, exact for the sampling design, ties included.

    The first t - 1 members of a sub-pool are a uniformly random (t-1)-subset
    of the pool, so their maximum m_{t-1} has
        P(m_{t-1} <= v) = C(N_<=v, t-1) / C(N_pool, t-1),
    and given m_{t-1} = v the conditional survival is that of
    closed_form_cond_survival, 1 - r_v with
        r_v = C(N_<=v - (t-1), K-t+1) / C(N_pool - (t-1), K-t+1).
    Its expectation over the law of m_{t-1} is the marginal,
        P(tau_hat >= t) = 1 - sum_v P(m_{t-1} = v) r_v,
    the sum over the distinct pool values v. With distinct values it is
    (K-t+1)/K. The second moment E[(1 - r)^2] = 2 P(tau_hat >= t) - 1 +
    sum_v P(m_{t-1} = v) r_v^2 gives Var(Q_t) = E[(1 - r)^2] / P(tau_hat >= t)^2 - 1.
    Both are summed in integers and rounded once to a float. Entries 0 and 1
    are 1 and 0.
    """
    n_pool = len(sorted_pool)
    vals = np.unique(sorted_pool)
    n_le = np.searchsorted(sorted_pool, vals, side="right").tolist()
    n_lt = np.searchsorted(sorted_pool, vals, side="left").tolist()
    marg = np.ones(k + 1)
    var_q = np.zeros(k + 1)
    for t in range(2, k + 1):
        seen, rest = t - 1, k - t + 1
        n_first, n_rest = comb(n_pool, seen), comb(n_pool - seen, rest)
        num1 = num2 = 0
        for le, lt in zip(n_le, n_lt, strict=True):
            if le < k:  # fewer than k members at most v: r_v = 0
                continue
            w, r = comb(le, seen) - comb(lt, seen), comb(le - seen, rest)
            num1 += w * r
            num2 += w * r * r
        m = Fraction(n_first * n_rest - num1, n_first * n_rest)
        second = 2 * m - 1 + Fraction(num2, n_first * n_rest * n_rest)
        marg[t] = float(m)
        var_q[t] = float(second / (m * m) - 1)
    return marg, var_q


def exact_marginal_survival_by_max(sorted_pool: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    """The same P(tau_hat >= t), t = 0..k, by a second route, and P(the sub-pool's maximum is tied).

    A sub-pool is a uniformly random k-subset in uniformly random order. Its
    maximum is v and is held by j of its members with probability
        C(c_v, j) C(N_<v, k-j) / C(N_pool, k),
    c_v the multiplicity of v in the pool, and the first of those j
    positions is t or later with probability C(k-t+1, j) / C(k, j).
    This route sums in floating point, so it agrees with the integer route
    to rounding error.
    """
    n_pool = len(sorted_pool)
    vals, counts = np.unique(sorted_pool, return_counts=True)
    n_lt = np.searchsorted(sorted_pool, vals, side="left")
    log_all = float(_log_binom(n_pool, k))
    ts = np.arange(1, k + 1)
    acc = np.zeros(k)
    p_tied = 0.0
    for c, lt in zip(counts.tolist(), n_lt.tolist(), strict=True):
        for j in range(1, min(c, k) + 1):
            lp = float(_log_binom(c, j)) + float(_log_binom(lt, k - j)) - log_all
            if not np.isfinite(lp):
                continue
            p_vj = float(np.exp(lp))
            acc += p_vj * np.exp(_log_binom(k - ts + 1, j) - float(_log_binom(k, j)))
            if j >= 2:
                p_tied += p_vj
    return np.concatenate([[1.0], acc]), p_tied


def closed_form_log_m_at_tau(
    scores: np.ndarray, sorted_pool: np.ndarray, marg_surv: np.ndarray
) -> float:
    """log Q at the selected index, Q_t = P(tau_hat >= t | F_{t-1}) / P(tau_hat >= t).

    ``marg_surv[t]`` is the exact P(tau_hat >= t) of exact_marginal_survival.
    argmax breaks ties toward the earlier index, which that marginal counts.
    """
    k = len(scores)
    tau = int(np.argmax(scores))                    # 0-based
    if tau == 0:
        return 0.0
    t = tau + 1                                     # 1-based selection index
    m_prev = np.array([float(np.max(scores[:tau]))])
    cond = float(closed_form_cond_survival(m_prev, t, k, sorted_pool)[0])
    marg = float(marg_surv[t]) if t < len(marg_surv) else 0.0
    if cond <= 0 or marg <= 0:
        return float("nan")
    return float(np.log(cond / marg))


def closed_form_martingale_residual(
    run_max: np.ndarray, pool_scores: np.ndarray, k: int, marg_surv: np.ndarray, var_q: np.ndarray
) -> dict:
    """The check of E[Q_t] = 1 at every t from 2 to k.

    E[P(tau_hat >= t | F_{t-1})] = P(tau_hat >= t) by the tower property,
    and marg_surv holds that expectation exactly, so E[Q_t] = 1 at every t.
    At each t the mean of Q_t over the R replicates is compared with 1, in
    units of its Monte Carlo standard error sqrt(Var(Q_t) / R), with the
    variance exact (exact_marginal_survival). The sample standard deviation
    of the replicates is not used for the standard error: where Q_t is near
    K/(K-t+1) for most replicates and much smaller for the few whose first
    members hold a top score, a sample that misses those few has a small
    standard deviation and a mean above 1. The record has the largest
    |mean - 1| over t with its standard error and t, the largest |z|, the
    number of t with |z| above 1.96, and the largest |mean - 1|, its
    standard error and t over the narrower set of t from 2 to k - 1 whose
    marginal times R is at least MIN_EVENTS_FOR_INVARIANT.
    """
    order = np.sort(pool_scores)
    n_rep = run_max.shape[0]
    rows = []
    for t in range(2, k + 1):
        m_prev = run_max[:, t - 2]                      # max of V_1..V_{t-1}
        cond = closed_form_cond_survival(m_prev, t, k, order)
        q_t = cond / marg_surv[t]
        resid = float(np.mean(q_t)) - 1.0
        se = float(np.sqrt(max(var_q[t], 0.0) / n_rep))
        se_sample = float(np.std(q_t, ddof=1)) / float(np.sqrt(n_rep))
        z = abs(resid) / se if se > 0 else (0.0 if resid == 0.0 else float("inf"))
        rows.append((t, resid, se, z, se_sample))
    if not rows:
        return {"residual": float("nan"), "residual_se": float("nan"), "residual_se_sample": float("nan"),
                "worst_t": -1, "max_abs_z": float("nan"), "n_times": 0, "n_abs_z_above_1_96": 0,
                "residual_narrow": float("nan"), "residual_narrow_se": float("nan"), "residual_narrow_t": -1}
    worst = max(rows, key=lambda r: abs(r[1]))
    narrow = [r for r in rows if r[0] < k and marg_surv[r[0]] * n_rep >= MIN_EVENTS_FOR_INVARIANT]
    worst_narrow = max(narrow, key=lambda r: abs(r[1])) if narrow else None
    return {"residual": abs(worst[1]), "residual_se": worst[2], "residual_se_sample": worst[4],
            "worst_t": int(worst[0]), "max_abs_z": float(max(r[3] for r in rows)), "n_times": len(rows),
            "n_abs_z_above_1_96": int(sum(r[3] > 1.96 for r in rows)),
            "residual_narrow": abs(worst_narrow[1]) if worst_narrow else float("nan"),
            "residual_narrow_se": worst_narrow[2] if worst_narrow else float("nan"),
            "residual_narrow_t": int(worst_narrow[0]) if worst_narrow else -1}


def effective_rank(mat: np.ndarray) -> float:
    """Participation ratio (sum lambda)^2 / sum lambda^2 of the score covariance."""
    if mat.shape[0] < 3 or mat.shape[1] < 2:
        return float("nan")
    c = np.cov(mat, rowvar=False)
    ev = np.linalg.eigvalsh(c)
    ev = ev[ev > 0]
    if ev.size == 0:
        return float("nan")
    return float(ev.sum() ** 2 / np.sum(ev ** 2))


def tie_structure(pool_scores: np.ndarray) -> dict:
    """How the pool's scores tie: distinct values, the largest multiplicity, that of the top value."""
    _, counts = np.unique(pool_scores, return_counts=True)
    return {"n_distinct_scores": int(len(counts)), "max_multiplicity": int(counts.max()),
            "top_value_multiplicity": int(counts[-1]),
            "n_members_sharing_a_value": int(counts[counts > 1].sum())}


def sweep_one_pool(
    pool_scores: np.ndarray, boot_scores: np.ndarray, k_grid: list[int],
    n_rep: int, seed: int, label: str,
) -> list[dict]:
    """K-sweep over one candidate pool; one record per (K, replicate) cell."""
    rng = np.random.default_rng(seed)
    k_pool = len(pool_scores)
    recs: list[dict] = []
    for k in k_grid:
        if k >= k_pool:
            # A sub-pool as large as the pool leaves nothing unseen, so the
            # closed-form conditional degenerates; such K are not swept.
            continue
        sub = np.array([rng.choice(k_pool, size=k, replace=False) for _ in range(n_rep)])
        scores = pool_scores[sub]                       # (n_rep, k) in evaluation order
        taus = np.argmax(scores, axis=1)                # 0-based selection index
        run_max = np.maximum.accumulate(scores, axis=1)  # filtration state X_t
        v_avg = scores.mean(axis=1)
        gap = scores[np.arange(n_rep), taus] - v_avg

        nb = min(M_BINS, max(4, n_rep // 10))

        def _binned_log_m_at_tau(state_mat: np.ndarray) -> np.ndarray:
            by_t = {t: per_path_m_vals(state_mat, taus, t, n_bins=nb) for t in range(1, k)}
            out = np.full(n_rep, np.nan)
            for i2 in range(n_rep):
                t2 = int(taus[i2])
                if t2 == 0:
                    out[i2] = 0.0
                    continue
                mv2 = by_t[t2][i2]
                if mv2 > 0:
                    out[i2] = float(np.log(mv2))
            return out

        # Binned conditional M_hat at EVERY t, so log M_hat can be read at each
        # replicate's OWN selection time, not as a grid average.
        m_by_t = {t: per_path_m_vals(run_max, taus, t, n_bins=nb) for t in range(1, k)}
        binned_at_tau = np.full(n_rep, np.nan)
        one_minus_dloc = np.full(n_rep, np.nan)
        for i in range(n_rep):
            t_i = int(taus[i])
            if t_i == 0:
                binned_at_tau[i] = 0.0          # first candidate: no prior state
                continue
            mv = m_by_t[t_i][i]
            if mv > 0:
                binned_at_tau[i] = float(np.log(mv))
                s_tau = (k - t_i) / k           # marginal survival at tau_hat
                if 1e-9 < s_tau < 1 - 1e-9:
                    one_minus_dloc[i] = binned_at_tau[i] / (-np.log(s_tau))

        # Estimator-bias floor: permuting the state across replicates at each t
        # destroys the (X_t, tau) dependence, so the true M is 1 and any
        # residual debt is finite-sample bias (Jensen: E[log M_hat] <= 0).
        prng = np.random.default_rng(seed + 77 + k)
        floor_draws = []
        for _ in range(N_PERM_FLOOR):
            pm = run_max.copy()
            for t in range(1, k):
                pm[:, t] = prng.permutation(run_max[:, t])
            floor_draws.append(float(np.nanmean(_binned_log_m_at_tau(pm))))
        floor_mean = float(np.mean(floor_draws))
        floor_sd = float(np.std(floor_draws, ddof=1)) if len(floor_draws) > 1 else 0.0

        ts = sorted({max(1, int(round(f * k))) for f in GRID_FRACS if int(round(f * k)) >= 1})
        ts = [t for t in ts if t < k]
        surv = np.array([float((taus > t).mean()) for t in ts]) if ts else np.array([])
        log_m_t, dloc_t = [], []
        for j, t in enumerate(ts):
            mp = m_by_t[t][m_by_t[t] > 0]
            lm = float(np.mean(np.log(mp))) if mp.size else float("nan")
            log_m_t.append(lm)
            if 1e-9 < surv[j] < 1 - 1e-9 and np.isfinite(lm):
                dloc_t.append(1.0 + (-lm) / (-np.log(surv[j])))
        binned_debt = float(np.nansum(log_m_t)) if log_m_t else float("nan")
        binned_dloc = float(np.nanmean(dloc_t)) if dloc_t else float("nan")

        sorted_pool = np.sort(pool_scores)
        # exact P(tau_hat >= t), t = 0..k, checked against a second route
        marg_surv, var_q = exact_marginal_survival(sorted_pool, k)
        marg_check, p_tied_max = exact_marginal_survival_by_max(sorted_pool, k)
        routes_diff = float(np.max(np.abs(marg_surv - marg_check)))
        if not routes_diff <= MARGINAL_ROUTES_TOL:
            msg = f"{label} K={k}: the two routes to P(tau_hat >= t) differ by {routes_diff:.3e}"
            raise RuntimeError(msg)
        uniform = (k - np.arange(k + 1) + 1) / k
        marg_dev = float(np.max(np.abs(marg_surv[1:] - uniform[1:])))
        cf = np.array([closed_form_log_m_at_tau(scores[i], sorted_pool, marg_surv)
                       for i in range(n_rep)])
        mart = closed_form_martingale_residual(run_max, pool_scores, k, marg_surv, var_q)
        k_eff = effective_rank(boot_scores[:, sub[0]]) if boot_scores.size else float("nan")
        marg_res = (float(max(abs(d_loc_at(taus + 1, t) - 1.0) for t in ts))
                    if ts else float("nan"))

        for i in range(n_rep):
            recs.append({
                "label": label, "K": int(k), "replicate": int(i),
                "tau_hat": int(taus[i]) + 1,
                "V_tau": float(scores[i, taus[i]]), "V_avg": float(v_avg[i]),
                "score_gap": float(gap[i]), "sigma_V": float(scores[i].std(ddof=1)),
                "log_M_closed_form": float(cf[i]),
                "log_M_binned_at_tau": float(binned_at_tau[i]),
                "one_minus_dloc_at_tau": float(one_minus_dloc[i]),
            })
        recs.append({
            "label": label, "K": int(k), "replicate": -1, "aggregate": True,
            "binned_debt": binned_debt, "binned_d_loc": binned_dloc,
            "mean_log_M_binned_at_tau": float(np.nanmean(binned_at_tau)),
            "binned_bias_floor": floor_mean, "binned_bias_floor_sd": floor_sd,
            "binned_excess_over_floor": float(np.nanmean(binned_at_tau)) - floor_mean,
            "mean_one_minus_dloc_at_tau": float(np.nanmean(one_minus_dloc)),
            "max_log_M_binned_at_tau": float(np.nanmax(binned_at_tau)),
            "mean_log_M_closed_form": float(np.nanmean(cf)),
            "mean_score_gap": float(np.mean(gap)),
            "mean_sigma_V": float(np.mean(scores.std(axis=1, ddof=1))),
            "k_eff": k_eff, "marginal_dloc_residual": marg_res,
            "closed_form_martingale_residual": mart["residual"],
            "closed_form_martingale_residual_se": mart["residual_se"],
            "closed_form_martingale_residual_se_sample": mart["residual_se_sample"],
            "closed_form_martingale_worst_t": mart["worst_t"],
            "closed_form_martingale_max_abs_z": mart["max_abs_z"],
            "closed_form_martingale_n_times": mart["n_times"],
            "closed_form_martingale_n_abs_z_above_1_96": mart["n_abs_z_above_1_96"],
            "closed_form_martingale_residual_narrow": mart["residual_narrow"],
            "closed_form_martingale_residual_narrow_se": mart["residual_narrow_se"],
            "closed_form_martingale_residual_narrow_t": mart["residual_narrow_t"],
            "marginal_max_abs_dev_from_uniform": marg_dev,
            "marginal_routes_max_abs_diff": routes_diff,
            "p_tied_max": p_tied_max,
            "grid_times": ts,
        })
    return recs


# --------------------------------------------------------------------------
# Scaling fits
# --------------------------------------------------------------------------


def _bca(boot: np.ndarray, point: float, jack: np.ndarray | None, alpha: float = 0.05):
    boot = boot[np.isfinite(boot)]
    if len(boot) < 10 or not np.isfinite(point):
        return float("nan"), float("nan")
    frac = float(np.mean(boot < point))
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


def aggregate_by_k(recs: list[dict], label: str) -> dict[int, dict]:
    agg = {}
    for r in recs:
        if r.get("aggregate") and r["label"] == label:
            agg[r["K"]] = r
    return agg


PER_K_KEYS = {  # name in per_K: name in the aggregate row
    "mean_log_M_binned_at_tau": "mean_log_M_binned_at_tau",
    "binned_bias_floor": "binned_bias_floor",
    "binned_excess_over_floor": "binned_excess_over_floor",
    "max_log_M_binned_at_tau": "max_log_M_binned_at_tau",
    "mean_one_minus_dloc_at_tau": "mean_one_minus_dloc_at_tau",
    "binned_debt_grid_sum": "binned_debt",
    "closed_form_log_ratio": "mean_log_M_closed_form",
    "score_gap": "mean_score_gap",
    "sigma_V": "mean_sigma_V",
    "binned_d_loc": "binned_d_loc",
    "k_eff": "k_eff",
    "closed_form_martingale_residual": "closed_form_martingale_residual",
    "marginal_dloc_residual": "marginal_dloc_residual",
    "closed_form_martingale_residual_se": "closed_form_martingale_residual_se",
    "closed_form_martingale_residual_se_sample": "closed_form_martingale_residual_se_sample",
    "closed_form_martingale_worst_t": "closed_form_martingale_worst_t",
    "closed_form_martingale_max_abs_z": "closed_form_martingale_max_abs_z",
    "closed_form_martingale_n_times": "closed_form_martingale_n_times",
    "closed_form_martingale_n_abs_z_above_1_96": "closed_form_martingale_n_abs_z_above_1_96",
    "closed_form_martingale_residual_narrow": "closed_form_martingale_residual_narrow",
    "closed_form_martingale_residual_narrow_se": "closed_form_martingale_residual_narrow_se",
    "closed_form_martingale_residual_narrow_t": "closed_form_martingale_residual_narrow_t",
    "marginal_max_abs_dev_from_uniform": "marginal_max_abs_dev_from_uniform",
    "p_tied_max": "p_tied_max",
}


def scaling_report(recs: list[dict], label: str, boot_b: int, seed: int) -> dict:
    agg = aggregate_by_k(recs, label)
    ks = sorted(k for k in agg if k >= K_MIN_FOR_FIT)
    if not ks:
        return {}
    logk = np.log(np.array(ks, dtype=float))
    debt = np.array([agg[k]["mean_log_M_binned_at_tau"] for k in ks])
    debt_excess = np.array([agg[k]["binned_excess_over_floor"] for k in ks])
    debt_grid = np.array([agg[k]["binned_debt"] for k in ks])
    debt_cf = np.array([agg[k]["mean_log_M_closed_form"] for k in ks])
    gap = np.array([agg[k]["mean_score_gap"] for k in ks])
    dloc_at_tau = np.array([agg[k]["mean_one_minus_dloc_at_tau"] for k in ks])
    keff = np.array([agg[k]["k_eff"] for k in ks])
    return {
        "K_values_fit": ks,
        "log_ratio_vs_logK_binned": fit_scaling(logk, debt, boot_b, seed),
        "debt_excess_vs_logK_binned": fit_scaling(logk, debt_excess, boot_b, seed + 6),
        "debt_grid_sum_vs_logK": fit_scaling(logk, debt_grid, boot_b, seed + 5),
        "log_ratio_vs_logK_closed_form": fit_scaling(logk, debt_cf, boot_b, seed + 1),
        "log_ratio_vs_logKeff_closed_form": fit_scaling(
            np.log(np.clip(keff, 1.0001, None)), debt_cf, boot_b, seed + 2),
        "gap_vs_sqrt_logK": fit_scaling(np.sqrt(logk), gap, boot_b, seed + 3),
        "one_minus_dloc_vs_logK": fit_scaling(logk, dloc_at_tau, boot_b, seed + 4),
        "per_K": {str(k): {name: agg[k][src] for name, src in PER_K_KEYS.items()} for k in ks},
    }


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def _print_fit(name: str, fit: dict, digits: int = 4) -> None:
    print(f"   {name:<34}= {fit['slope']:+.{digits}f} [{fit['ci_lo']:+.{digits}f}, {fit['ci_hi']:+.{digits}f}]")


def run(smoke: bool, out_dir: Path, data_home: Path) -> dict:
    t0 = time.perf_counter()
    k_pool = K_POOL_SMOKE if smoke else K_POOL_FULL
    k_grid = K_GRID_SMOKE if smoke else K_GRID_FULL
    n_rep = R_REPLICATES_SMOKE if smoke else R_REPLICATES_FULL
    boot_b = BOOT_B_SMOKE if smoke else BOOT_B_FULL
    datasets = DATASETS[:2] if smoke else DATASETS

    all_recs: list[dict] = []
    metas: list[dict] = []
    reports: dict[str, dict] = {}
    rng = np.random.default_rng(BASE_SEED + 99)

    for ds in datasets:
        try:
            correct, meta = train_pool(ds, k_pool, BASE_SEED, data_home)
        except Exception as exc:  # noqa: BLE001 -- disclose, never substitute
            print(f"[{ds}] UNAVAILABLE: {type(exc).__name__}: {str(exc)[:120]}")
            metas.append({"dataset": ds, "status": f"unavailable:{type(exc).__name__}"})
            continue
        pool_scores = correct.mean(axis=1)
        n_val = correct.shape[1]
        boot_idx = rng.integers(0, n_val, size=(N_BOOT_VAL, n_val))
        boot_scores = np.array([correct[:, bi].mean(axis=1) for bi in boot_idx])
        meta["status"] = "ok"
        meta["score_min"] = float(pool_scores.min())
        meta["score_max"] = float(pool_scores.max())
        meta["score_sd"] = float(pool_scores.std(ddof=1))
        meta["k_eff_pool"] = effective_rank(boot_scores)
        meta["subpool_seed"] = subpool_seed(ds)
        meta.update(tie_structure(pool_scores))
        meta["pool_correct_counts"] = [int(c) for c in correct.sum(axis=1)]
        metas.append(meta)
        print(f"[{ds}] pool={k_pool} n_train={meta['n_train']} n_val={n_val} "
              f"acc range [{pool_scores.min():.4f}, {pool_scores.max():.4f}] "
              f"sd={pool_scores.std(ddof=1):.4f} k_eff_pool={meta['k_eff_pool']:.1f} "
              f"failed_fits={meta['n_failed_fits']} ({meta['fit_wall_s']:.0f}s)")
        print(f"   distinct scores {meta['n_distinct_scores']}, top value held by {meta['top_value_multiplicity']}, "
              f"largest multiplicity {meta['max_multiplicity']}, sub-pool seed {meta['subpool_seed']}")
        recs = sweep_one_pool(pool_scores, boot_scores, k_grid, n_rep, meta["subpool_seed"], ds)
        all_recs.extend(recs)
        reports[ds] = scaling_report(recs, ds, boot_b, BASE_SEED)
        rep = reports[ds]
        if rep:
            _print_fit("log-ratio vs log K (binned)", rep["log_ratio_vs_logK_binned"])
            _print_fit("log-ratio vs log K (bias-corrected)", rep["debt_excess_vs_logK_binned"])
            _print_fit("log-ratio vs log K (closed form)", rep["log_ratio_vs_logK_closed_form"])
            _print_fit("gap vs sqrt(log K)", rep["gap_vs_sqrt_logK"])
            _print_fit("(1-d_loc) vs log K", rep["one_minus_dloc_vs_logK"])
            worst = max(rep["per_K"].items(), key=lambda kv: kv[1]["closed_form_martingale_residual"])
            print(f"   E[Q_t] = 1: worst |mean - 1| {worst[1]['closed_form_martingale_residual']:.4f} "
                  f"(se {worst[1]['closed_form_martingale_residual_se']:.4f}) at K={worst[0]}, "
                  f"t={worst[1]['closed_form_martingale_worst_t']}")

    # --- distribution-dependence probe on synthetic score laws
    synth_reports: dict[str, dict] = {}
    srng = np.random.default_rng(BASE_SEED + 555)
    for law in SYNTH_LAWS:
        if law == "gaussian":
            ps = srng.standard_normal(k_pool)
        elif law == "student_t3":
            ps = srng.standard_t(3, size=k_pool)
        else:
            ps = srng.beta(2, 5, size=k_pool)
        recs = sweep_one_pool(ps, np.zeros((0, 0)), k_grid, n_rep,
                              BASE_SEED + SYNTH_SEED_OFFSET, law)
        all_recs.extend(recs)
        synth_reports[law] = scaling_report(recs, law, boot_b, BASE_SEED + 11)
        r = synth_reports[law]
        if r:
            print(f"[synthetic {law}] log-ratio vs log K (binned) slope="
                  f"{r['log_ratio_vs_logK_binned']['slope']:+.4f} "
                  f"[{r['log_ratio_vs_logK_binned']['ci_lo']:+.4f}, "
                  f"{r['log_ratio_vs_logK_binned']['ci_hi']:+.4f}]  "
                  f"closed-form slope={r['log_ratio_vs_logK_closed_form']['slope']:+.4f}")

    ok_ds = [d for d in reports if reports[d]]
    ok_laws = [law for law in synth_reports if synth_reports[law]]
    binned_slopes = [reports[d]["log_ratio_vs_logK_binned"]["slope"] for d in ok_ds]
    cf_slopes = [reports[d]["log_ratio_vs_logK_closed_form"]["slope"] for d in ok_ds]
    gap_slopes = [reports[d]["gap_vs_sqrt_logK"]["slope"] for d in ok_ds]
    dloc_slopes = [reports[d]["one_minus_dloc_vs_logK"]["slope"] for d in ok_ds]
    contains_one = [d for d in ok_ds
                    if reports[d]["log_ratio_vs_logK_binned"]["ci_lo"] <= 1.0
                    <= reports[d]["log_ratio_vs_logK_binned"]["ci_hi"]]
    dloc_flat = [d for d in ok_ds
                 if reports[d]["one_minus_dloc_vs_logK"]["ci_lo"] <= 0.0
                 <= reports[d]["one_minus_dloc_vs_logK"]["ci_hi"]]
    all_debt_vals = [v["mean_log_M_binned_at_tau"] for d in ok_ds
                     for v in reports[d]["per_K"].values()]
    all_cf_vals = [v["closed_form_log_ratio"] for d in ok_ds
                   for v in reports[d]["per_K"].values()]
    all_excess = [v["binned_excess_over_floor"] for d in ok_ds
                  for v in reports[d]["per_K"].values()]
    max_debt_nats = max((v for v in all_debt_vals if np.isfinite(v)), default=float("nan"))
    max_cf_nats = max((v for v in all_cf_vals if np.isfinite(v)), default=float("nan"))
    max_excess_nats = max((v for v in all_excess if np.isfinite(v)), default=float("nan"))
    excess_slopes = [reports[d]["debt_excess_vs_logK_binned"]["slope"] for d in ok_ds]

    def _invariant(blocks: dict[str, dict], labels: list[str]) -> dict:
        cells = [(lab, int(k), v) for lab in labels for k, v in blocks[lab]["per_K"].items()
                 if np.isfinite(v["closed_form_martingale_residual"])]
        if not cells:
            return {"max_abs_E_M_minus_1": float("nan")}
        lab, k, v = max(cells, key=lambda c: c[2]["closed_form_martingale_residual"])
        narrow = [c for c in cells if np.isfinite(c[2]["closed_form_martingale_residual_narrow"])]
        out = {
            "max_abs_E_M_minus_1": v["closed_form_martingale_residual"],
            "worst": {"label": lab, "K": k, "t": v["closed_form_martingale_worst_t"],
                      "residual": v["closed_form_martingale_residual"],
                      "se": v["closed_form_martingale_residual_se"]},
            "max_abs_z": max(c[2]["closed_form_martingale_max_abs_z"] for c in cells),
            "n_checks": sum(c[2]["closed_form_martingale_n_times"] for c in cells),
            "n_abs_z_above_1_96": sum(c[2]["closed_form_martingale_n_abs_z_above_1_96"] for c in cells),
            "max_abs_E_M_minus_1_narrow": float("nan"),
        }
        if narrow:
            lab_n, k_n, v_n = max(narrow, key=lambda c: c[2]["closed_form_martingale_residual_narrow"])
            out["max_abs_E_M_minus_1_narrow"] = v_n["closed_form_martingale_residual_narrow"]
            out["worst_narrow"] = {"label": lab_n, "K": k_n, "t": v_n["closed_form_martingale_residual_narrow_t"],
                                   "residual": v_n["closed_form_martingale_residual_narrow"],
                                   "se": v_n["closed_form_martingale_residual_narrow_se"]}
        return out

    invariant = _invariant(reports, ok_ds)
    invariant_synthetic = _invariant(synth_reports, ok_laws)
    max_marg_res = max(
        (v["marginal_dloc_residual"] for d in ok_ds
         for v in reports[d]["per_K"].values() if np.isfinite(v["marginal_dloc_residual"])),
        default=float("nan"))
    routes_diff = max((r["marginal_routes_max_abs_diff"] for r in all_recs if r.get("aggregate")),
                      default=float("nan"))

    total = time.perf_counter() - t0
    print()
    print(f"  log-ratio vs log K slope (binned, per dataset): {[round(s, 3) for s in binned_slopes]}")
    print(f"           closed-form slopes:                    {[round(s, 3) for s in cf_slopes]}")
    print(f"           datasets whose binned slope CI contains 1: "
          f"{len(contains_one)}/{len(ok_ds)} {contains_one}")
    print(f"  score-gap vs sqrt(log K) slopes: {[round(s, 4) for s in gap_slopes]}")
    print(f"  (1 - d_loc) vs log K slopes:     {[round(s, 4) for s in dloc_slopes]}  "
          f"CI contains 0 for {len(dloc_flat)}/{len(ok_ds)}")
    print(f"  bias-corrected slopes: {[round(v, 3) for v in excess_slopes]}")
    print(f"  largest cell mean: {max_debt_nats:+.4f} (binned), {max_cf_nats:+.4f} (closed form), "
          f"{max_excess_nats:+.4f} (bias-corrected)")
    print(f"  E[Q_t] = 1 over K >= {K_MIN_FOR_FIT}, every t from 2 to K: tasks {invariant}")
    print(f"                                                   synthetic {invariant_synthetic}")
    print(f"  the two exact routes to P(tau_hat >= t) agree to {routes_diff:.2e}")
    print(f"  max |marginal d_loc - 1| over all cells = {max_marg_res:.3e}")
    print(f"  total wall: {total:.1f} s")

    out_dir.mkdir(parents=True, exist_ok=True)
    token = ".smoke" if smoke else ""
    per_cell = out_dir / f"{OUT_STEMS[1]}{token}.jsonl"
    with per_cell.open("w") as fh:
        for r in all_recs:
            fh.write(json.dumps(r) + "\n")

    summary = {
        "config": {"base_seed": BASE_SEED, "datasets": datasets, "n_max": N_MAX,
                   "val_frac": VAL_FRAC, "k_pool": k_pool, "k_grid": k_grid,
                   "n_replicates": n_rep, "boot_b": boot_b, "m_bins": M_BINS,
                   "grid_fracs": list(GRID_FRACS), "k_min_for_fit": K_MIN_FOR_FIT,
                   "synth_laws": list(SYNTH_LAWS), "smoke": smoke,
                   "subpool_seeds": {d: subpool_seed(d) for d in datasets},
                   "subpool_seed_rule": "base_seed + crc32(task name, UTF-8) % 10000; "
                                        f"base_seed + {SYNTH_SEED_OFFSET} for the synthetic pools",
                   "marginal": "P(tau_hat >= t) exact for the sampling design, ties included"},
        "datasets": metas,
        "results": {
            "summary": {
                "per_dataset": reports,
                "synthetic_laws": synth_reports,
                "binned_slopes": binned_slopes,
                "closed_form_slopes": cf_slopes,
                "datasets_with_ci_containing_one": contains_one,
                "datasets_with_flat_dloc": dloc_flat,
                "excess_slopes": excess_slopes,
                "one_nat_ceiling": {
                    "max_E_logM_binned": max_debt_nats,
                    "max_E_logM_closed_form": max_cf_nats,
                    "max_E_logM_bias_corrected": max_excess_nats,
                    "ceiling_nats": 1.0,
                    "any_cell_exceeds_ceiling": bool(
                        max(v for v in (max_debt_nats, max_cf_nats, max_excess_nats)
                            if np.isfinite(v)) > 1.0),
                    "note": "The largest reading of each of the three statistics over the cells. "
                            "The anticipation debt of a random time is at most one nat.",
                },
                "closed_form_martingale_invariant": {
                    **invariant,
                    "synthetic": invariant_synthetic,
                    "marginal_routes_max_abs_diff": routes_diff,
                    "note": "E[Q_t] = 1 at every t, since the marginal P(tau_hat >= t) is the exact expectation "
                            "of the conditional survival for the sampling design, ties included. At each t from "
                            "2 to K the mean of Q_t over the replicates is compared with 1 and with its Monte Carlo "
                            "standard error sqrt(Var(Q_t) / R), the variance exact for the design. The record is "
                            "the largest |mean - 1| over t and K >= 8.",
                },
                "marginal_estimator_degeneracy": {
                    "max_abs_d_loc_minus_1": max_marg_res,
                    "note": "Without censoring, the factor estimated from the marginal Kaplan-Meier survival "
                            "is identically 1. The audit uses the state-conditional form and a closed form for "
                            "the selection of a maximum.",
                },
            },
        },
        "walls": {"total_s": total},
    }
    out = out_dir / f"{OUT_STEMS[0]}{token}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"  wrote {out}")
    print(f"  wrote {per_cell}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", action="store_true", help="2 tasks, pool 96, K to 64, 60 replicates")
    ap.add_argument("--out", type=Path, default=OUTPUT_DIR, help="output folder (default: output/ beside this script)")
    ap.add_argument("--data-home", type=Path, default=DATA_HOME,
                    help="OpenML download cache (default: data/openml/ in the folder above this one)")
    a = ap.parse_args()
    run(smoke=a.smoke, out_dir=a.out, data_home=a.data_home)
