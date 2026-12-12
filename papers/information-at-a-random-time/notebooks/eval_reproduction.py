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
# # One check of the stored results
#
# This notebook checks the model search against the artifacts in `../results/`. The check
# re-derives the stored debts from the stored scores, with explicit tolerances.
#
# Nothing here re-runs an experiment. The check confirms that the stored debts follow from
# the stored scores and, where a quantity has a closed form, that it closes without any
# stored number.
#
# It needs `numpy` and `scipy`, runs on a CPU in well under a minute, and uses no
# network and no GPU. The other notebooks write the figures, the tables and the recorded
# numbers; this one is a separate check.

# %%
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import digamma, gammaln
from scipy.stats import chi2, norm

NOTEBOOK_START = time.time()


def find_root() -> Path:
    """Locate the reproduction folder, wherever this is run from.

    A notebook's working directory depends on how it was launched, so rather than
    assume one, walk up from every plausible starting point until a directory
    with both `results/` and the shared module comes into view.
    """
    starts = [Path.cwd()]
    if "__file__" in globals():
        starts.append(Path(__file__).resolve().parent)
    for start in starts:
        for candidate in [start, *start.parents][:4]:
            if (candidate / "results").is_dir() and (
                candidate / "survival_factorization.py"
            ).is_file():
                return candidate
    msg = (
        "cannot find the reproduction folder: no parent of "
        f"{starts} contains both results/ and survival_factorization.py"
    )
    raise RuntimeError(msg)


ROOT = find_root()
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))

from survival_factorization import EXACTNESS_THRESHOLD  # noqa: E402


def close(got: float, want: float, rel: float = 1e-9) -> bool:
    """Relative agreement, falling back to absolute near zero."""
    return abs(got - want) <= rel * max(1.0, abs(want))


print("artifacts available:")
for path in sorted(RESULTS.glob("*_summary.json")):
    print("  ", path.name)

# %% [markdown]
# ## The anticipation debt of a model search
#
# Reporting the best checkpoint of a model search is a maximizing selection. On each of five
# tabular tasks a pool of $512$ configurations was scored on $7{,}000$ validation rows. A search of
# size $K$ draws $K$ of the $512$ scores without replacement, in random order, and reports the
# index $\hat\tau$ of the first maximum. Its anticipation debt is $\mathbb{E}[\log M_{\hat\tau}]$,
# where $M_t$ is the running product over $s \le t$ of
# $P(\hat\tau \ge s \mid \mathcal F_s) / P(\hat\tau \ge s \mid \mathcal F_{s-1})$ and
# $\mathcal F_t$ holds the first $t$ scores. `model_search_debt.json` stores the debt exactly for
# this sampling design, ties among the scores included, for $K$ from $2$ to $256$, with a Monte
# Carlo estimate on the $500$ sub-pools per $K$ that the model-search study drew. A reference pool
# of $512$ scores without ties has a debt that depends on $K$ and the pool size alone; three
# synthetic pools without ties give its Monte Carlo.
#
# With $m$ the largest of the first $s - 1$ scores, the debt is
# $\sum_{s=2}^{K} \sum_v P(m = v)\,[\varphi(p) - b\,\varphi(q)]$ with $\varphi(x) = -x \log x$.
# Here $p = P(\hat\tau \ge s \mid \mathcal F_{s-1})$ is the chance that a later score exceeds $m$,
# $b$ is the chance that the $s$-th score does not, and $q$ is the chance that a later one does
# once the $s$-th has not. All of them are ratios of binomial coefficients in the numbers of pool
# members at most and below $v$.
#
# The cell recomputes the debt of every pool from the stored scores alone, in floating point,
# and compares it with the stored values. It then checks that the Monte Carlo means meet the
# exact debt in units of the exact standard error, that $\mathbb{E}[M_t] = 1$ holds at every
# $t$, that the slopes and ranges drawn in the figure follow from the stored debts, and that the
# proposition's i.i.d. values close from scratch. $M_t$ has a heavy right tail: most sub-pools
# give a value below one and a rare one a large value, so the mean of $500$ draws is skewed and
# its $z$ at successive $t$ are strongly correlated. A $|z|$ of $\mathbb{E}[M_t] = 1$ above $4$
# is listed; it would count as a defect only together with a failure of the exact checks.
#
# The model-search study's own file also stores a single-ratio statistic, $\log Q$ at
# $\hat\tau$ with $Q_t = P(\hat\tau \ge t \mid \mathcal F_{t-1}) / P(\hat\tau \ge t)$, under
# `closed_form_log_ratio`. It is not the debt: at a stopping time it equals
# $-\log P(\tau \ge t)$ at $t = \tau$, whose mean is positive unless the time is constant, while
# the debt of a stopping time is zero. No check here reads it.

# %%
debt_store = json.loads((RESULTS / "model_search_debt.json").read_text())
search_bytes = (RESULTS / "data_snooping_scaling_summary.json").read_bytes()
pools = {m["dataset"]: np.asarray(m["pool_correct_counts"], dtype=np.int64)
         for m in json.loads(search_bytes)["datasets"] if m.get("status") == "ok"}
config = debt_store["config"]
ks = config["k_grid"]
n_draws = config["n_replicates"]

print("configuration of the stored run:")
print(f"  tasks            : {list(pools)}")
print(f"  pool size        : {config['n_pool']}, and a reference pool of {config['n_pool']} scores without ties")
print(f"  K swept          : {ks}")
print(f"  sub-pools per K  : {n_draws}")
assert config["smoke"] is False and config["n_pool"] == 512 and max(ks) == 256
assert list(pools) == list(debt_store["tasks"]) and all(len(c) == config["n_pool"] for c in pools.values())
assert config["input"]["sha256"] == hashlib.sha256(search_bytes).hexdigest()
print("the debt file records the sha256 of results/data_snooping_scaling_summary.json, whose pools are read here")


def log_comb(n, r):
    return gammaln(n + 1.0) - gammaln(r + 1.0) - gammaln(n - r + 1.0)


def phi(x):
    return -x * np.log(np.where(x > 0, x, 1.0))


def debt_float(scores: np.ndarray, k: int) -> float:
    """The debt of the first maximum of K scores drawn from a known pool, ties counted, in float64."""
    ordered = np.sort(scores)
    values = np.unique(ordered)
    n_le = np.searchsorted(ordered, values, side="right").astype(float)
    n_lt = np.searchsorted(ordered, values, side="left").astype(float)
    n = float(len(scores))
    live = n_le >= k  # elsewhere p = q = 1 and the term is zero
    le, lt = n_le[live], n_lt[live]
    total = 0.0
    for s in range(2, k + 1):
        r = s - 1  # the scores seen before the s-th
        law = np.exp(log_comb(le, r) - log_comb(n, r))
        law -= np.where(lt >= r, np.exp(log_comb(np.maximum(lt, r), r) - log_comb(n, r)), 0.0)
        p = -np.expm1(log_comb(le - r, k - r) - log_comb(n - r, k - r))
        q = -np.expm1(log_comb(le - s, k - s) - log_comb(n - s, k - s))
        b = (le - r) / (n - r)
        total += float(np.sum(law * (phi(p) - b * phi(q))))
    return total


rows = {name: (scores, debt_store["tasks"][name]) for name, scores in pools.items()}
rows["reference"] = (np.arange(config["n_pool"]), debt_store["reference_tie_free"])
cells = {(name, k): block["per_K"][str(k)] for name, (_scores, block) in rows.items() for k in ks}

print(f"\nthe exact debt, nats\n{'':<13}" + "".join(f"{'K=' + str(k):>9}" for k in ks))
for name, (_scores, block) in rows.items():
    print(f"{name:<13}" + "".join(f"{block['per_K'][str(k)]['debt']:>9.4f}" for k in ks))
print(f"{'i.i.d.':<13}" + "".join(f"{debt_store['iid']['per_K'][str(k)]:>9.4f}" for k in ks))

recomputed = max(abs(debt_float(rows[name][0], k) - cell["debt"]) for (name, k), cell in cells.items())
second_route = max(abs(cell["debt"] - cell["debt_route_b"]) for cell in cells.values())
own_checks = max(v for cell in cells.values() for v in cell["checks"].values())
n_reference = config["n_pool"]
pairs = np.arange(1, n_reference) / (n_reference - 1)
at_two = float(np.sum(phi(pairs))) / n_reference
print(f"\nrecomputed here from the scores, against the stored debts : worst difference {recomputed:.1e}")
print(f"the file's second route and its own checks                : worst {max(second_route, own_checks):.1e}")
print(f"reference at K = 2, (1/N) sum_j phi(j / (N - 1))           : {at_two:.6f} "
      f"(stored {cells[('reference', 2)]['debt']:.6f})")
assert recomputed < EXACTNESS_THRESHOLD and max(second_route, own_checks) < EXACTNESS_THRESHOLD
assert abs(at_two - cells[("reference", 2)]["debt"]) < EXACTNESS_THRESHOLD

# The Monte Carlo: the five tasks on their own draws, and the reference on each synthetic pool's draws.
draws = [(name, k, cells[(name, k)]["debt_mc"], cells[(name, k)]["mean_M_t"]) for name in pools for k in ks]
draws += [(f"reference/{law}", k, pool["debt_mc"], pool["mean_M_t"])
          for k in ks for law, pool in cells[("reference", k)]["synthetic_pools"].items()]
z_debt = []
for label, k, mc, _mean in draws:
    exact = cells[(label.split("/")[0], k)]
    sd = float(np.sqrt(exact["second_moment_log_M_tau"] - exact["debt"] ** 2))
    z = (mc["mean"] - exact["debt"]) / (sd / np.sqrt(n_draws))
    assert mc["n"] == n_draws and close(sd, mc["sd_exact"], rel=1e-9) and abs(z - mc["z"]) < 1e-9
    z_debt.append((abs(z), label, k))
abs_z = np.array([a for a, _label, _k in z_debt])
worst = max(z_debt)
chi_sq = float(np.sum(abs_z**2))
print(f"\nMonte Carlo of the debt over {len(z_debt)} cells : largest |z| {worst[0]:.2f} ({worst[1]}, K = {worst[2]}), "
      f"{int(np.sum(abs_z > 1.96))} past 1.96 where 5% is {0.05 * len(z_debt):.1f}")
print(f"sum of z^2                           : {chi_sq:.1f} on {len(z_debt)} cells, chi-square tail "
      f"{chi2.sf(chi_sq, len(z_debt)):.2f}")
assert worst[0] < 4.0

exact_mean = max(cell["checks"]["max_abs_E_M_t_minus_1"] for cell in cells.values())
print(f"\nE[M_t] = 1 by the exact chain        : worst departure {exact_mean:.1e} over every t of every cell")
assert exact_mean < EXACTNESS_THRESHOLD
z_t, flags = [], []
for label, k, _mc, mean in draws:
    by_t, sd_t = np.asarray(mean["mean_by_t"]), np.asarray(mean["sd_exact_by_t"])
    z = np.where(sd_t > 0, (by_t - 1.0) / np.where(sd_t > 0, sd_t, 1.0) * np.sqrt(n_draws), 0.0)
    assert len(z) == k - 1 and close(float(np.max(np.abs(z))), mean["max_abs_z"], rel=1e-9)
    z_t.extend(np.abs(z).tolist())
    flags += [(label, k, int(i) + 2, float(z[i])) for i in np.flatnonzero(np.abs(z) > 4.0)]
z_t = np.array(z_t)
print(f"Monte Carlo of E[M_t] = 1            : {len(z_t)} checks at t = 2, ..., K; largest |z| {z_t.max():.2f}, "
      f"{int(np.sum(z_t > 1.96))} past 1.96")
for label, k, t, z in flags:
    print(f"  |z| above 4: {label}, K = {k}, t = {t}, z = {z:+.2f}, a mean above one, as a rare large M_t gives")
assert all(z > 0 for *_where, z in flags)

# The slope against log K over K >= 8 with its BCa interval, refit from the stored debts as the
# script fit it (500 resamples of the six K cells, seed 43), and the range drawn in the figure. A
# resample that holds each K once has the point slope as its own, up to rounding, and the bias
# correction counts each such tie as one half.
fit_k = [k for k in ks if k >= config["k_min_for_fit"]]
x = np.log(np.array(fit_k, dtype=float))


def ols_slope(xs, ys):
    return float(np.polyfit(xs, ys, 1)[0])


def bca_interval(xs, ys, n_boot, seed):
    rng = np.random.default_rng(seed)
    boot = np.full(n_boot, np.nan)
    for i in range(n_boot):
        pick = rng.integers(0, len(xs), size=len(xs))
        if np.std(xs[pick]) >= 1e-12:
            boot[i] = ols_slope(xs[pick], ys[pick])
    boot = boot[np.isfinite(boot)]
    point = ols_slope(xs, ys)
    tol = 1e-12 * max(1.0, abs(point))
    frac = float(np.mean(boot < point - tol) + 0.5 * np.mean(np.abs(boot - point) <= tol))
    frac = min(max(frac, 1.0 / len(boot)), 1.0 - 1.0 / len(boot))
    z0 = norm.ppf(frac)
    jack = np.array([ols_slope(np.delete(xs, i), np.delete(ys, i)) for i in range(len(xs))])
    d = jack.mean() - jack
    a = float(np.sum(d**3)) / (6.0 * float(np.sum(d**2)) ** 1.5)
    ends = [norm.cdf(z0 + (z0 + zq) / max(1e-12, 1.0 - a * (z0 + zq))) for zq in norm.ppf([0.025, 0.975])]
    return float(np.quantile(boot, ends[0])), float(np.quantile(boot, ends[1]))


print(f"\n{'':<13}{'slope in log K':>15}{'95% BCa':>22}{'range over K >= ' + str(fit_k[0]):>24}")
slopes = []
for name, (_scores, block) in rows.items():
    y = np.array([block["per_K"][str(k)]["debt"] for k in fit_k])
    slope, (lo, hi) = ols_slope(x, y), bca_interval(x, y, config["boot_b"], config["fit_seed"])
    fit = block["debt_vs_logK"]
    assert block["K_values_fit"] == fit_k and fit["n"] == len(fit_k)
    assert close(slope, fit["slope"], rel=1e-12) and close(lo, fit["ci_lo"], rel=1e-12)
    assert close(hi, fit["ci_hi"], rel=1e-12)
    assert block["range"]["min"] == y.min() and block["range"]["max"] == y.max()
    slopes.append(slope)
    print(f"{name:<13}{slope:>+15.4f}{f'[{lo:+.4f}, {hi:+.4f}]':>22}{f'[{y.min():.4f}, {y.max():.4f}]':>24}")
print(f"a log-K law has slope 1 and would need {np.log(max(ks)):.2f} nats at K = {max(ks)}")
assert max(abs(s) for s in slopes) < 0.03

# The proposition's i.i.d. values, from its closed form and its limit series.
iid = []
for k in ks:
    v = np.arange(1, k, dtype=float)
    iid.append(float(np.sum((k - v) / (v * k) * (digamma(2.0 + v / (k - v)) - digamma(2.0)))))
n_terms = np.arange(2, 1_000_001, dtype=float)
limit = 1.0 - float(np.sum(np.log(n_terms) / (n_terms * (n_terms - 1.0) ** 2)))
print(f"\ni.i.d. closed form against the stored values: worst difference "
      f"{max(abs(a - debt_store['iid']['per_K'][str(k)]) for a, k in zip(iid, ks, strict=True)):.1e}; "
      f"limit {limit:.6f} (stored {debt_store['iid']['limit']:.6f})")
assert all(close(a, debt_store["iid"]["per_K"][str(k)], rel=1e-12) for a, k in zip(iid, ks, strict=True))
assert abs(limit - debt_store["iid"]["limit"]) < EXACTNESS_THRESHOLD
assert abs(iid[0] - 0.25) < 1e-15 and all(np.diff(iid) > 0) and iid[-1] < limit < 0.46

print("\nOK: the debt closes from the stored scores, its Monte Carlo on the stored sub-pools meets it,")
print("    E[M_t] = 1 holds exactly at every t, and the slopes and ranges of the figure follow from")
print("    the stored debts.")

# %% [markdown]
# ## Summary
#
# * The anticipation debt of the model search closes from the stored scores at the round-off
#   floor, and its Monte Carlo on the stored sub-pools meets it, with no $|z|$ above $4$. Its
#   slope against $\log K$ over $K \ge 8$ is below $0.03$ in absolute value on every pool, where a
#   $\log K$ law has slope $1$.

# %%
print(f"all reproduction checks passed in {time.time() - NOTEBOOK_START:.1f} s")
