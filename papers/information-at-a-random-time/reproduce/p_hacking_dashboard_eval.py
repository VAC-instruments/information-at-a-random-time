"""Reports with a search debt and an anticipation debt, on simulated p-hacked studies.

The report of a study (class DashboardReport) splits its raw log-evidence,

    raw = certified + search debt + log-factor.

The search debt is log(q(A) / pi(A)) for the reported branch A, the selection law q and an audit prior pi over the
branches that the study could report. It is log m for the best of m branches under a uniform prior. The log-factor of a
report is log M_tau, which is zero at a stopping time; the anticipation debt of the time is its mean E[log M_tau]. The
report also has an overlap score of the branches and the local temporal dimension 1 - log M_tau / L_tau, with
L_tau = -log(1 - F_tau).

The module has
  S1 to S6   six simulated strategies: optional stopping, outcome switching, covariate fishing, two-stage HARKing,
             rounding of p-values, and seed selection,
  B1 to B4   four tests to compare with: the p-curve, a plug-in z-curve, the caliper test and the GRIM check,
  C1, C2     the search debt as the number of branches grows, and the rate at which the certified evidence reaches
             log(1/alpha) under the null. The rate is at most alpha for the four strategies with a search debt. Optional
             stopping and p-rounding report a p-value at a data-dependent look, and for them it is only measured,
  SC1, SC2   the run time as the number of branches and the number of studies grow.

The one-sample tests refer the studentized mean to Student's t law, and covariate fishing uses the exact t-test of the
fitted regression. Under the null the p-value of a test that is fixed in advance is therefore uniform, and the
calibrator _p_to_e turns it into an e-value. Seed selection turns a standardized score s into 1 / (1 + exp(s)) and uses
the same calibrator. The tests B1 to B3 read the p-values that the studies report.

Other scripts of this folder import these functions. The module is also a command-line program, run from the folder of
the README:

    python reproduce/p_hacking_dashboard_eval.py run-all --n-studies 1000 --seeds 5
    python reproduce/p_hacking_dashboard_eval.py simulate optional-stopping
    python reproduce/p_hacking_dashboard_eval.py baselines outcome-switching
    python reproduce/p_hacking_dashboard_eval.py calibrate outcome-switching
    python reproduce/p_hacking_dashboard_eval.py scalability

The first writes one results file per seed to reproduce/output/dashboard_eval/. The others print their results.
"""

from __future__ import annotations

import enum
import json
import logging
import math
import time
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from numpy.typing import NDArray
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "dashboard_eval"

# ---------------------------------------------------------------------------
# Configuration models
# ---------------------------------------------------------------------------


class StrategyName(str, enum.Enum):
    optional_stopping = "optional-stopping"
    outcome_switching = "outcome-switching"
    covariate_fishing = "covariate-fishing"
    harking = "harking"
    p_rounding = "p-rounding"
    seed_selection = "seed-selection"


class SimConfig(BaseModel):
    """Configuration for a single simulation strategy."""

    strategy: StrategyName
    n_studies: int = Field(default=1000, ge=1, description="Number of simulated studies per run.")
    effect_size: float = Field(default=0.0, ge=0.0, description="True effect size delta.")
    n_branches: int = Field(default=10, ge=1, description="Number of candidate branches |A_k|.")
    correlation: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Pairwise correlation among branches."
    )
    max_n: int = Field(default=200, ge=10, description="Maximum sample size per study.")
    seed: int = Field(default=42, description="Random seed.")

    class Config:
        use_enum_values = True


# ---------------------------------------------------------------------------
# Dashboard core — the decomposition quantities
# ---------------------------------------------------------------------------


class DashboardReport(BaseModel):
    """The report of one study: raw = certified + search debt + log-factor (the field ``anticipation_debt``)."""

    raw_log_evidence: float
    search_debt: float
    anticipation_debt: float
    certified_log_evidence: float
    overlap_score: float
    temporal_dimension: float
    reported_p_value: float | None = Field(
        default=None,
        exclude=True,
        description=(
            "The study's own reported p-value, where its strategy reports one. The corpus "
            "baselines read it. Excluded from serialization, so dumped reports keep their keys."
        ),
    )


def compute_search_debt(
    selected_branch: int,
    audit_prior: NDArray[np.float64],
    selection_posterior: NDArray[np.float64] | None = None,
) -> float:
    """Compute pathwise search debt K_k = log(q_k(A_k) / pi_k(A_k)).

    If selection_posterior is None, assume deterministic selection
    (point mass on selected_branch).
    """
    pi_a = audit_prior[selected_branch]
    if pi_a <= 0:
        return float("inf")
    if selection_posterior is not None:
        q_a = selection_posterior[selected_branch]
    else:
        q_a = 1.0
    if q_a <= 0:
        return 0.0
    return float(np.log(q_a / pi_a))


def compute_anticipation_debt(
    survival_martingale_at_tau: float,
) -> float:
    """The log-factor log(M_tau) of a report, whose mean is the anticipation debt of the time.

    M_tau = 1 for stopping and pseudo-stopping times, so their debt is zero.  Dividing
    a reported e-value by M_tau gives mean at most one at any random time, and the
    debt E[log M_tau] is nonnegative.
    """
    if survival_martingale_at_tau <= 0:
        return float("-inf")
    return math.log(survival_martingale_at_tau)


def compute_temporal_dimension(
    anticipation_debt: float,
    temporal_log_length: float,
) -> float:
    """Compute d_loc(tau) = 1 - A_tau / L_tau."""
    if temporal_log_length <= 0:
        return 1.0
    return 1.0 - anticipation_debt / temporal_log_length


def compute_overlap_score(
    branch_log_evidences: NDArray[np.float64],
    weights: NDArray[np.float64] | None = None,
) -> float:
    """An overlap score of the branches: 1 / (1 + CV) of their log-evidences.

    CV is the coefficient of variation of the branches' log-evidences under ``weights``
    (uniform by default). The score is 1 when all branches have the same log-evidence and
    falls as they spread, so a high score marks redundant branches. It stands in for the
    exact overlap score exp(-C_k(alpha)) of the mixed partition function.
    """
    m = branch_log_evidences.shape[0]
    if m <= 1:
        return 1.0
    if weights is None:
        weights = np.ones(m) / m

    # Weighted mean and variance of the log-evidences
    mean_val = np.average(branch_log_evidences, weights=weights)
    var_val = np.average((branch_log_evidences - mean_val) ** 2, weights=weights)
    if var_val < 1e-12:
        return 1.0  # All branches identical
    # Coefficient of variation as the measure of their spread
    cv = math.sqrt(float(var_val)) / (abs(float(mean_val)) + 1e-12)
    return float(np.clip(1.0 / (1.0 + cv), 0.0, 1.0))


def assemble_dashboard_report(
    branch_log_evidences: NDArray[np.float64],
    selected_branch: int,
    audit_prior: NDArray[np.float64],
    survival_martingale: float,
    temporal_log_length: float,
    selection_posterior: NDArray[np.float64] | None = None,
) -> DashboardReport:
    """Assemble the full dashboard report for a single study."""
    raw = float(branch_log_evidences[selected_branch])
    k_debt = compute_search_debt(selected_branch, audit_prior, selection_posterior)
    a_debt = compute_anticipation_debt(survival_martingale)
    certified = raw - k_debt - a_debt
    d_loc = compute_temporal_dimension(a_debt, temporal_log_length)
    overlap = compute_overlap_score(branch_log_evidences)
    return DashboardReport(
        raw_log_evidence=raw,
        search_debt=k_debt,
        anticipation_debt=a_debt,
        certified_log_evidence=certified,
        overlap_score=overlap,
        temporal_dimension=d_loc,
    )


# ---------------------------------------------------------------------------
# P-hacking simulation strategies (S1--S6)
# ---------------------------------------------------------------------------


def _p_to_e(p: float) -> float:
    """Convert a p-value to an e-value with a calibrator of Vovk and Wang.

    The calibrator is ``f(p) = (1 - p + p*log p) / (p * (log p)**2)``, the average of
    ``k * p**(k - 1)`` over ``k`` uniform on (0, 1). It is non-increasing, and its integral
    over (0, 1) is exactly 1, since ``F(p) = -(1 - p)/log p`` is an antiderivative with the
    limits 0 and 1. So ``f(U)`` has mean 1 for ``U`` uniform on (0, 1), and the calibrated
    value of a valid p-value is an e-value. It tends to infinity as ``p -> 0`` and to 1/2 as
    ``p -> 1``. At ``p <= 0`` the function returns infinity and at ``p >= 1`` it returns 0.
    """
    if p <= 0:
        return float("inf")
    if p >= 1:
        return 0.0
    log_p = math.log(p)
    return float((1.0 - p + p * log_p) / (p * log_p * log_p))


def _t_two_sided_p(t_stat: float, df: int) -> float:
    """Two-sided p-value of a statistic with Student's t law on ``df`` degrees of freedom.

    ``scipy.special.stdtr(df, -|t|)`` is the function ``scipy.stats.t.sf(|t|, df)``
    evaluates, without the distribution wrapper's per-call overhead.
    """
    from scipy import special

    return float(2.0 * special.stdtr(df, -abs(t_stat)))


def _t_test_p(data: NDArray[np.float64], mu0: float = 0.0) -> float:
    """Two-sided one-sample t-test p-value.

    The statistic is studentized by the sample standard deviation (``ddof=1``), so its
    null law is Student's t with ``n - 1`` degrees of freedom when the data are Gaussian
    with any variance. The p-value is then exactly Uniform(0, 1) under the null, and the
    calibrated value ``_p_to_e(p)`` has null mean exactly 1.
    """
    n = len(data)
    if n < 2:
        return 1.0
    sd = float(data.std(ddof=1))
    diff = float(data.mean()) - mu0
    if sd == 0.0:
        return 1.0 if diff == 0.0 else 0.0
    return _t_two_sided_p(diff / (sd / math.sqrt(n)), n - 1)


def _ols_coef_t_test_p(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    coef: int = 0,
    intercept: bool = False,
) -> float:
    """Two-sided exact t-test p-value for one coefficient of an OLS fit of ``y`` on ``x``.

    The standard error is ``sqrt(s^2 [(X'X)^{-1}]_{jj})`` for the design ``X`` that is
    fitted (with a leading column of ones when ``intercept``), with
    ``s^2 = RSS / (n - k)``, and the reference law is Student's t with ``n - k`` degrees
    of freedom. Under Gaussian errors and a true null coefficient the p-value is exactly
    Uniform(0, 1), whatever the correlation of the columns.
    """
    n = x.shape[0]
    design = np.column_stack([np.ones(n), x]) if intercept else x
    j = coef + 1 if intercept else coef
    k = design.shape[1]
    df = n - k
    if df < 1:
        return 1.0
    beta_hat = np.linalg.lstsq(design, y, rcond=None)[0]
    residuals = y - design @ beta_hat
    s2 = float(residuals @ residuals) / df
    var_j = s2 * float(np.linalg.inv(design.T @ design)[j, j])
    if not (var_j > 0.0 and math.isfinite(var_j)):
        return 1.0
    return _t_two_sided_p(float(beta_hat[j]) / math.sqrt(var_j), df)


def simulate_optional_stopping(cfg: SimConfig, rng: np.random.Generator) -> list[DashboardReport]:
    """Strategy S1: sequential one-sample t-test with optional stopping."""
    reports = []
    for _ in range(cfg.n_studies):
        data = rng.normal(cfg.effect_size, 1.0, size=cfg.max_n)
        # Monitor at every 10th observation
        checkpoints = list(range(10, cfg.max_n + 1, 10))
        stopped = False
        for n in checkpoints:
            p = _t_test_p(data[:n])
            if p < 0.05:
                log_e = math.log(max(_p_to_e(p), 1e-300))
                report = DashboardReport(
                    raw_log_evidence=log_e,
                    search_debt=0.0,  # Single branch
                    anticipation_debt=0.0,  # Stopping time
                    certified_log_evidence=log_e,
                    overlap_score=1.0,
                    temporal_dimension=1.0,
                    reported_p_value=p,
                )
                reports.append(report)
                stopped = True
                break
        if not stopped:
            p = _t_test_p(data)
            log_e = math.log(max(_p_to_e(p), 1e-300))
            reports.append(
                DashboardReport(
                    raw_log_evidence=log_e,
                    search_debt=0.0,
                    anticipation_debt=0.0,
                    certified_log_evidence=log_e,
                    overlap_score=1.0,
                    temporal_dimension=1.0,
                    reported_p_value=p,
                )
            )
    return reports


def simulate_outcome_switching(cfg: SimConfig, rng: np.random.Generator) -> list[DashboardReport]:
    """Strategy S2: pick the outcome with smallest p-value from m correlated outcomes."""
    m = cfg.n_branches
    rho = cfg.correlation
    reports = []
    for _ in range(cfg.n_studies):
        # Generate correlated outcomes
        cov = np.full((m, m), rho) + np.eye(m) * (1 - rho)
        mean = np.full(m, cfg.effect_size)
        data_matrix = rng.multivariate_normal(mean, cov, size=cfg.max_n)

        # Compute p-value per outcome
        p_values = np.array([_t_test_p(data_matrix[:, j]) for j in range(m)])
        best_branch = int(np.argmin(p_values))

        log_e_all = np.array([math.log(max(_p_to_e(p), 1e-300)) for p in p_values])
        audit_prior = np.ones(m) / m  # Uniform
        k_debt = compute_search_debt(best_branch, audit_prior)
        overlap = compute_overlap_score(log_e_all)

        reports.append(
            DashboardReport(
                raw_log_evidence=float(log_e_all[best_branch]),
                search_debt=k_debt,
                anticipation_debt=0.0,  # Fixed-n, so stopping is trivial
                certified_log_evidence=float(log_e_all[best_branch]) - k_debt,
                overlap_score=overlap,
                temporal_dimension=1.0,
                reported_p_value=float(p_values[best_branch]),
            )
        )
    return reports


def simulate_covariate_fishing(cfg: SimConfig, rng: np.random.Generator) -> list[DashboardReport]:
    """Strategy S3: try subsets of covariates, report best specification."""
    n = cfg.max_n
    p_covariates = min(cfg.n_branches, 15)  # Cap for tractability
    reports = []
    for _ in range(cfg.n_studies):
        # Generate data: y = beta * x1 + noise, with p_covariates nuisance vars
        x_all = rng.normal(size=(n, p_covariates + 1))
        beta_true = cfg.effect_size
        y = beta_true * x_all[:, 0] + rng.normal(size=n)

        # Try adding/removing each covariate (2^p_covariates specs, sample a subset)
        n_specs = min(2**p_covariates, cfg.n_branches)
        best_p = 1.0
        best_log_e = -float("inf")
        log_es = []

        for spec_idx in range(n_specs):
            # Random subset of covariates
            mask = rng.choice([True, False], size=p_covariates)
            cols = [0] + [j + 1 for j in range(p_covariates) if mask[j]]
            x_spec = x_all[:, cols]

            # OLS for coefficient of x1: the exact t-test of the fitted design (no intercept)
            try:
                p_val = _ols_coef_t_test_p(x_spec, y, coef=0)
            except (np.linalg.LinAlgError, ValueError):
                p_val = 1.0

            log_e = math.log(max(_p_to_e(p_val), 1e-300))
            log_es.append(log_e)
            if p_val < best_p:
                best_p = p_val
                best_log_e = log_e

        log_es_arr = np.array(log_es)
        best_idx = int(np.argmax(log_es_arr))
        audit_prior = np.ones(n_specs) / n_specs
        k_debt = compute_search_debt(best_idx, audit_prior)
        overlap = compute_overlap_score(log_es_arr)

        reports.append(
            DashboardReport(
                raw_log_evidence=best_log_e,
                search_debt=k_debt,
                anticipation_debt=0.0,
                certified_log_evidence=best_log_e - k_debt,
                overlap_score=overlap,
                temporal_dimension=1.0,
                reported_p_value=best_p,
            )
        )
    return reports


def simulate_harking(cfg: SimConfig, rng: np.random.Generator) -> list[DashboardReport]:
    """Strategy S4: two-stage HARKing — explore, then re-test as if a priori.

    Stage one tests all m hypotheses on the first half of the sample. Stage two re-tests
    the promoted fifth on the whole sample, the exploration half included, and the best
    of them is reported as if it had been declared in advance.
    """
    m1 = cfg.n_branches  # Stage-1 exploratory tests
    k_promote = max(1, m1 // 5)  # Promote top 20% to stage 2
    n_explore = max(2, cfg.max_n // 2)  # Stage 1 sees the first half of the sample
    reports = []
    for _ in range(cfg.n_studies):
        data = rng.normal(cfg.effect_size, 1.0, size=(cfg.max_n, m1))
        # Stage 1: exploratory, on the first n_explore observations
        p_stage1 = np.array([_t_test_p(data[:n_explore, j]) for j in range(m1)])
        promoted = np.argsort(p_stage1)[:k_promote]

        # Stage 2: re-test the promoted hypotheses on the whole sample, exploration rows
        # included (the key HARKing move: the confirming data contain the exploring data)
        p_stage2 = np.array([_t_test_p(data[:, j]) for j in promoted])
        best_in_promoted = int(np.argmin(p_stage2))
        best_p = float(p_stage2[best_in_promoted])

        log_e = math.log(max(_p_to_e(best_p), 1e-300))

        # The analyst declares only the stage-2 prior (uniform on k_promote).
        declared_prior = np.ones(k_promote) / k_promote
        declared_k = compute_search_debt(best_in_promoted, declared_prior)

        # The full search debt includes stage 1: log(m1/k_promote) + declared_k = log m1.
        # It is booked on the search axis. The report comes at a fixed n, so nothing is
        # anticipated and the anticipation debt is 0.
        true_k = math.log(m1 / k_promote) + declared_k

        reports.append(
            DashboardReport(
                raw_log_evidence=log_e,
                search_debt=true_k,
                anticipation_debt=0.0,
                certified_log_evidence=log_e - true_k,
                overlap_score=compute_overlap_score(
                    np.array([math.log(max(_p_to_e(p), 1e-300)) for p in p_stage1])
                ),
                # The report comes at a fixed n, a stopping time, so F_tau = 1 and
                # L_tau = inf: d_loc = 1 - A/L = 1.
                temporal_dimension=compute_temporal_dimension(0.0, math.inf),
                reported_p_value=best_p,
            )
        )
    return reports


def simulate_p_rounding(cfg: SimConfig, rng: np.random.Generator) -> list[DashboardReport]:
    """Strategy S5: look every 5 observations from n = 20, stop at the first look with p < 0.06 or at max_n, and
    report any p in (0.05, 0.06) as 0.049."""
    reports = []
    for _ in range(cfg.n_studies):
        data = rng.normal(cfg.effect_size, 1.0, size=cfg.max_n)
        # Monitor sequentially, stop when p < 0.06 (slightly above threshold)
        stopped_n = cfg.max_n
        for n in range(20, cfg.max_n + 1, 5):
            p = _t_test_p(data[:n])
            if p < 0.06:
                stopped_n = n
                break

        p_at_stop = _t_test_p(data[:stopped_n])
        # Report 0.049 if p is in (0.05, 0.06)
        if 0.05 < p_at_stop < 0.06:
            p_reported = 0.049  # Rounded down
        else:
            p_reported = p_at_stop

        log_e = math.log(max(_p_to_e(p_reported), 1e-300))
        # The rounding is a reporting artifact at a stopping time; it anticipates nothing,
        # so the anticipation debt is 0.

        reports.append(
            DashboardReport(
                raw_log_evidence=log_e,
                search_debt=0.0,
                anticipation_debt=0.0,
                certified_log_evidence=log_e,
                overlap_score=1.0,
                # The report comes at the first look with p < 0.06, or at max_n: a
                # stopping time, so F_tau = 1, L_tau = inf and d_loc = 1.
                temporal_dimension=compute_temporal_dimension(0.0, math.inf),
                reported_p_value=p_reported,
            )
        )
    return reports


def simulate_seed_selection(cfg: SimConfig, rng: np.random.Generator) -> list[DashboardReport]:
    """Strategy S6: train with R seeds, report the best."""
    r_seeds = cfg.n_branches
    reports = []
    for _ in range(cfg.n_studies):
        # Simulate R validation scores (higher = better)
        # Correlated via shared training data
        cov = np.full((r_seeds, r_seeds), cfg.correlation) + np.eye(r_seeds) * (1 - cfg.correlation)
        base_score = cfg.effect_size * 10  # Scale effect
        scores = rng.multivariate_normal(np.full(r_seeds, base_score), cov)

        # Convert to evidence against null (score <= 0)
        log_es = np.array(
            [math.log(max(_p_to_e(float(1.0 / (1.0 + math.exp(s)))), 1e-300)) for s in scores]
        )
        best_idx = int(np.argmax(log_es))
        audit_prior = np.ones(r_seeds) / r_seeds
        k_debt = compute_search_debt(best_idx, audit_prior)

        reports.append(
            DashboardReport(
                raw_log_evidence=float(log_es[best_idx]),
                search_debt=k_debt,
                anticipation_debt=0.0,
                certified_log_evidence=float(log_es[best_idx]) - k_debt,
                overlap_score=compute_overlap_score(log_es),
                temporal_dimension=1.0,
                reported_p_value=float(1.0 / (1.0 + math.exp(scores[best_idx]))),
            )
        )
    return reports


_STRATEGY_DISPATCH: dict[str, type] = {
    "optional-stopping": simulate_optional_stopping,  # type: ignore[dict-item]
    "outcome-switching": simulate_outcome_switching,
    "covariate-fishing": simulate_covariate_fishing,
    "harking": simulate_harking,
    "p-rounding": simulate_p_rounding,
    "seed-selection": simulate_seed_selection,
}


def run_simulation(cfg: SimConfig) -> list[DashboardReport]:
    """Run a single simulation strategy and return per-study dashboard reports."""
    rng = np.random.default_rng(cfg.seed)
    strategy_fn = _STRATEGY_DISPATCH[cfg.strategy]
    return strategy_fn(cfg, rng)


# ---------------------------------------------------------------------------
# Detection baselines (B1--B4)
# ---------------------------------------------------------------------------


def reported_p_values(reports: list[DashboardReport]) -> NDArray[np.float64]:
    """The reports' native reported p-values, clipped to [1e-20, 1], for the corpus baselines.

    Raises when a report has none: the baselines are scored on the p-values the studies
    report, never on a value reconstructed from the dashboard's e-values.
    """
    missing = sum(r.reported_p_value is None for r in reports)
    if missing:
        msg = f"{missing} of {len(reports)} reports have no reported p-value"
        raise ValueError(msg)
    p = np.array([r.reported_p_value for r in reports], dtype=np.float64)
    return np.clip(p, 1e-20, 1.0)


def pcurve_test(p_values: NDArray[np.float64], alpha: float = 0.05) -> dict:
    """Baseline B1: p-curve skew tests (Stouffer form).

    Under the null of no real effect, significant p-values are uniform on [0, alpha].
    Under a real effect, they are right-skewed toward 0.
    Under p-hacking, they bunch just below alpha, which skews the curve to the left.
    ``p_value`` is the right-skew (evidential-value) test; ``p_value_left_skew`` is the
    left-skew test, the one whose rejection flags p-hacking.
    """
    sig = p_values[p_values < alpha]
    if len(sig) < 3:
        return {
            "test_stat": 0.0,
            "p_value": 1.0,
            "n_significant": len(sig),
            "p_value_left_skew": 1.0,
        }

    # pp-values: under uniform[0, alpha], each sig/alpha is Uniform[0,1]
    pp = sig / alpha
    # Right-skew test: are pp-values concentrated near 0?
    from scipy import stats

    z_scores = stats.norm.ppf(pp)
    stouffer_z = float(np.sum(z_scores) / math.sqrt(len(z_scores)))
    p_combined = float(stats.norm.cdf(stouffer_z))
    # Left-skew test: are pp-values concentrated near 1, i.e. just below alpha?
    p_left = float(stats.norm.sf(stouffer_z))
    return {
        "test_stat": stouffer_z,
        "p_value": p_combined,
        "n_significant": len(sig),
        "p_value_left_skew": p_left,
    }


def zcurve_estimate(z_scores: NDArray[np.float64]) -> dict:
    """Baseline B2: a plug-in expected replication rate (ERR), a simplified z-curve.

    It fits no mixture. The significant results are those with |z| > 1.96. With fewer than
    five of them, ``err`` is 0.0. Otherwise ``mu`` is the mean of their |z|, and ``err`` is
    the power of the two-sided z-test at the 1.96 cut when the mean is ``mu``:
    P(|Z| > 1.96) for Z ~ N(mu, 1). Every significant |z| exceeds 1.96, so ``mu`` does too and
    ``err`` exceeds 0.5 whenever five or more results are significant: ``err > 0.5`` holds on
    honest corpora too, so it is no test of inflation.
    """
    sig_z = z_scores[np.abs(z_scores) > 1.96]
    if len(sig_z) < 5:
        return {"err": 0.0, "mean_z_significant": 0.0, "n_significant": len(sig_z)}

    mean_abs_z = float(np.mean(np.abs(sig_z)))
    # Approximate ERR: P(|Z| > 1.96 | mu = mean_abs_z)
    from scipy import stats

    err = float(stats.norm.sf(1.96 - mean_abs_z) + stats.norm.cdf(-1.96 - mean_abs_z))
    return {"err": err, "mean_z_significant": mean_abs_z, "n_significant": len(sig_z)}


def caliper_test(
    p_values: NDArray[np.float64],
    threshold: float = 0.05,
    epsilon: float = 0.005,
) -> dict:
    """Baseline B3: caliper test for discontinuity at the significance threshold.

    Counts p-values in [threshold - epsilon, threshold) vs [threshold, threshold + epsilon)
    and tests for an excess just below the threshold (one-sided), the direction p-hacking
    pushes the p-values.
    """
    below = np.sum((p_values >= threshold - epsilon) & (p_values < threshold))
    above = np.sum((p_values >= threshold) & (p_values < threshold + epsilon))
    total = below + above
    if total == 0:
        return {"below": 0, "above": 0, "ratio": 1.0, "p_value": 1.0}

    # Binomial test: under H0 of continuity, P(below) = 0.5; the alternative is P(below) > 0.5.
    from scipy import stats

    binom_p = float(stats.binomtest(int(below), int(total), 0.5, alternative="greater").pvalue)
    return {
        "below": int(below),
        "above": int(above),
        "ratio": float(below / max(above, 1)),
        "p_value": binom_p,
    }


def grim_check(reported_mean: float, n: int, scale_max: int = 7) -> bool:
    """Baseline B4: GRIM consistency check.

    Tests whether a reported mean is a multiple of 1/n up to rounding, as the mean
    of n integers is. The end of the scale, ``scale_max``, does not enter the check.
    """
    # The mean of n integers must be a multiple of 1/n
    # Check if reported mean is within rounding of a valid granularity step (1/n)
    remainder = (reported_mean * n) % 1.0
    return min(remainder, 1.0 - remainder) < 0.01


# ---------------------------------------------------------------------------
# Corpus-level metrics
# ---------------------------------------------------------------------------


def corpus_metrics(reports: list[DashboardReport], alpha: float = 0.05) -> dict:
    """Compute corpus-level summary metrics from dashboard reports."""
    n = len(reports)
    if n == 0:
        return {}

    raw = np.array([r.raw_log_evidence for r in reports])
    certified = np.array([r.certified_log_evidence for r in reports])
    k_debts = np.array([r.search_debt for r in reports])
    a_debts = np.array([r.anticipation_debt for r in reports])
    overlaps = np.array([r.overlap_score for r in reports])
    d_locs = np.array([r.temporal_dimension for r in reports])

    # Ville's inequality check
    threshold = math.log(1.0 / alpha)
    ville_violation_rate = float(np.mean(certified >= threshold))

    return {
        "n_studies": n,
        "mean_raw_log_evidence": float(np.mean(raw)),
        "mean_certified_log_evidence": float(np.mean(certified)),
        "mean_search_debt": float(np.mean(k_debts)),
        "mean_anticipation_debt": float(np.mean(a_debts)),
        "median_search_debt": float(np.median(k_debts)),
        "mean_overlap_score": float(np.mean(overlaps)),
        "mean_temporal_dimension": float(np.mean(d_locs)),
        "evidence_gap": float(np.mean(raw) - np.mean(certified)),
        "ville_violation_rate": ville_violation_rate,
        "ville_alpha": alpha,
        "ville_passes": ville_violation_rate <= alpha + 0.01,
        "frac_positive_search_debt": float(np.mean(k_debts > 0)),
        "frac_positive_anticipation_debt": float(np.mean(a_debts > 0)),
    }


# ---------------------------------------------------------------------------
# Calibration experiments (C1 and C2)
# ---------------------------------------------------------------------------


def debt_severity_curve(
    strategy: str,
    severity_grid: list[int],
    n_studies: int = 1000,
    seed: int = 42,
) -> list[dict]:
    """Experiment C1: sweep severity and measure estimated vs true debt."""
    results = []
    for m in severity_grid:
        cfg = SimConfig(
            strategy=strategy,
            n_studies=n_studies,
            n_branches=m,
            seed=seed,
        )
        reports = run_simulation(cfg)
        metrics = corpus_metrics(reports)
        theoretical_debt = math.log(m)
        results.append(
            {
                "n_branches": m,
                "theoretical_debt": theoretical_debt,
                "estimated_mean_debt": metrics["mean_search_debt"],
                "calibration_error": abs(metrics["mean_search_debt"] - theoretical_debt),
            }
        )
    return results


def ville_check(
    strategy: str,
    n_studies: int = 10_000,
    alpha_levels: list[float] | None = None,
    seed: int = 42,
) -> list[dict]:
    """Experiment C2: the rate at which the certified evidence reaches log(1/alpha) under the null."""
    if alpha_levels is None:
        alpha_levels = [0.01, 0.05, 0.10]
    cfg = SimConfig(strategy=strategy, n_studies=n_studies, seed=seed)
    reports = run_simulation(cfg)
    certified = np.array([r.certified_log_evidence for r in reports])
    results = []
    for alpha in alpha_levels:
        threshold = math.log(1.0 / alpha)
        violation_rate = float(np.mean(certified >= threshold))
        results.append(
            {
                "alpha": alpha,
                "threshold": threshold,
                "empirical_violation_rate": violation_rate,
                "passes": violation_rate <= alpha + 0.01,
            }
        )
    return results


# ---------------------------------------------------------------------------
# Scalability benchmarks (SC1 and SC2)
# ---------------------------------------------------------------------------


def benchmark_branch_scaling(branch_sizes: list[int], seed: int = 42) -> list[dict]:
    """Experiment SC1: wall-clock time for dashboard computation vs |A_k|."""
    rng = np.random.default_rng(seed)
    results = []
    for m in branch_sizes:
        log_es = rng.normal(size=m)
        audit_prior = np.ones(m) / m

        t0 = time.perf_counter()
        for _ in range(100):
            selected = rng.integers(m)
            compute_search_debt(selected, audit_prior)
            compute_overlap_score(log_es)
        elapsed = (time.perf_counter() - t0) / 100

        results.append(
            {
                "n_branches": m,
                "mean_time_seconds": elapsed,
                "meets_target": elapsed < 0.1,  # < 100ms
            }
        )
    return results


def benchmark_corpus_scaling(corpus_sizes: list[int], seed: int = 42) -> list[dict]:
    """Experiment SC2: wall-clock time for corpus-level metrics vs N."""
    results = []
    for n in corpus_sizes:
        reports = [
            DashboardReport(
                raw_log_evidence=float(np.random.normal()),
                search_debt=abs(float(np.random.normal())),
                anticipation_debt=0.0,
                certified_log_evidence=float(np.random.normal()),
                overlap_score=0.5,
                temporal_dimension=1.0,
            )
            for _ in range(n)
        ]
        t0 = time.perf_counter()
        corpus_metrics(reports)
        elapsed = time.perf_counter() - t0
        results.append(
            {
                "corpus_size": n,
                "time_seconds": elapsed,
                "meets_target": elapsed < 10.0,  # < 10s
            }
        )
    return results


# ---------------------------------------------------------------------------
# Run-all driver
# ---------------------------------------------------------------------------


def run_all(
    n_studies: int = 1000,
    seed: int = 42,
    output_dir: Path = OUTPUT_DIR,
) -> dict:
    """Run the simulations, the tests and the benchmarks at one seed; write and return the results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results: dict = {}

    # --- Simulations ---
    log.info("=== Running simulations (S1--S6) ===")
    sim_results = {}
    for strategy in StrategyName:
        cfg = SimConfig(strategy=strategy.value, n_studies=n_studies, seed=seed)
        log.info("  Strategy: %s", strategy.value)
        reports = run_simulation(cfg)
        metrics = corpus_metrics(reports)
        sim_results[strategy.value] = metrics
        log.info(
            "    mean_K=%.3f  mean_A=%.3f  ville_passes=%s",
            metrics["mean_search_debt"],
            metrics["mean_anticipation_debt"],
            metrics["ville_passes"],
        )
    all_results["simulations"] = sim_results

    # --- Baselines ---
    log.info("=== Running baseline comparisons (B1, B2) ===")
    baseline_results = {}
    for strategy in StrategyName:
        cfg = SimConfig(strategy=strategy.value, n_studies=n_studies, seed=seed)
        reports = run_simulation(cfg)
        # The baselines read the studies' native reported p-values.
        p_vals = reported_p_values(reports)

        from scipy import stats

        z_scores = np.abs(stats.norm.ppf(p_vals / 2))
        pc = pcurve_test(p_vals)
        zc = zcurve_estimate(z_scores)
        baseline_results[strategy.value] = {
            "pcurve": pc,
            "zcurve": zc,
            "dashboard_mean_debt": sim_results[strategy.value]["mean_search_debt"],
            "p_value_source": "reported",
        }
    all_results["baselines"] = baseline_results

    # --- Calibration ---
    log.info("=== Running calibration experiments (C1--C2) ===")
    cal_results = {}
    for strategy in ["outcome-switching", "seed-selection"]:
        log.info("  C1 debt-severity for %s", strategy)
        dsc = debt_severity_curve(
            strategy, [2, 5, 10, 20], n_studies=min(n_studies, 500), seed=seed
        )
        log.info("  C2 Ville check for %s", strategy)
        vc = ville_check(strategy, n_studies=min(n_studies, 5000), seed=seed)
        cal_results[strategy] = {"debt_severity": dsc, "ville_check": vc}
    all_results["calibration"] = cal_results

    # --- Scalability ---
    log.info("=== Running scalability benchmarks (SC1--SC2) ===")
    sc1 = benchmark_branch_scaling([10, 100, 1_000, 10_000])
    sc2 = benchmark_corpus_scaling([100, 1_000, 10_000])
    all_results["scalability"] = {"branch_scaling": sc1, "corpus_scaling": sc2}

    # --- Write results ---
    results_path = output_dir / f"dashboard_eval_results_seed{seed}.json"
    with results_path.open("w") as f:
        json.dump(all_results, f, indent=2, default=str)
    log.info("Results written to %s", results_path)

    return all_results


# ---------------------------------------------------------------------------
# Typer CLI
# ---------------------------------------------------------------------------
app = typer.Typer(help="P-hacking dashboard evaluation suite.", no_args_is_help=True)


@app.command()
def simulate(
    strategy: Annotated[StrategyName, typer.Argument(help="Which p-hacking strategy to simulate.")],
    n_studies: Annotated[int, typer.Option(help="Number of studies.")] = 1000,
    n_branches: Annotated[int, typer.Option(help="Number of branches.")] = 10,
    effect_size: Annotated[float, typer.Option(help="True effect size.")] = 0.0,
    correlation: Annotated[float, typer.Option(help="Pairwise branch correlation.")] = 0.0,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
) -> None:
    """Run a single simulation strategy and print corpus metrics."""
    cfg = SimConfig(
        strategy=strategy.value,
        n_studies=n_studies,
        n_branches=n_branches,
        effect_size=effect_size,
        correlation=correlation,
        seed=seed,
    )
    reports = run_simulation(cfg)
    metrics = corpus_metrics(reports)
    print(json.dumps(metrics, indent=2))


@app.command()
def baselines(
    strategy: Annotated[StrategyName, typer.Argument(help="Strategy for baseline comparison.")],
    n_studies: Annotated[int, typer.Option(help="Number of studies.")] = 1000,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
) -> None:
    """Run baseline detection methods on a simulated corpus."""
    cfg = SimConfig(strategy=strategy.value, n_studies=n_studies, seed=seed)
    reports = run_simulation(cfg)
    p_vals = reported_p_values(reports)

    from scipy import stats

    z_scores = np.abs(stats.norm.ppf(p_vals / 2))
    result = {
        "pcurve": pcurve_test(p_vals),
        "zcurve": zcurve_estimate(z_scores),
        "dashboard": corpus_metrics(reports),
    }
    print(json.dumps(result, indent=2, default=str))


@app.command()
def calibrate(
    strategy: Annotated[StrategyName, typer.Argument(help="Strategy for calibration.")],
    severity_grid: Annotated[
        str, typer.Option(help="Comma-separated branch counts.")
    ] = "2,5,10,20",
    n_studies: Annotated[int, typer.Option(help="Studies per severity level.")] = 500,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
) -> None:
    """Run calibration experiments C1 and C2."""
    grid = [int(x.strip()) for x in severity_grid.split(",")]
    dsc = debt_severity_curve(strategy.value, grid, n_studies=n_studies, seed=seed)
    vc = ville_check(strategy.value, n_studies=n_studies * 10, seed=seed)
    result = {"debt_severity_curve": dsc, "ville_check": vc}
    print(json.dumps(result, indent=2, default=str))


@app.command()
def scalability() -> None:
    """Run scalability benchmarks SC1--SC2."""
    sc1 = benchmark_branch_scaling([10, 100, 1_000, 10_000, 100_000])
    sc2 = benchmark_corpus_scaling([100, 1_000, 10_000, 100_000])
    result = {"branch_scaling": sc1, "corpus_scaling": sc2}
    print(json.dumps(result, indent=2, default=str))


@app.command(name="run-all")
def run_all_cmd(
    n_studies: Annotated[int, typer.Option(help="Studies per strategy.")] = 1000,
    seeds: Annotated[int, typer.Option(help="Number of seeds, from 42 on; each has its own results file.")] = 1,
    output_dir: Annotated[Path, typer.Option(help="Output directory.")] = OUTPUT_DIR,
) -> None:
    """Run the simulations, the tests and the benchmarks, once per seed."""
    for s in range(seeds):
        log.info("=== Seed %d/%d ===", s + 1, seeds)
        run_all(n_studies=n_studies, seed=42 + s, output_dir=output_dir)


if __name__ == "__main__":
    app()
