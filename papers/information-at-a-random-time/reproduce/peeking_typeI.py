"""Type-I error under repeated looks: a fixed-n test against a mixture e-process.

Under the null, an analyst who looks at a fixed-n test after each batch and stops at the first p < alpha has a type-I
error that increases with the number of looks K. The same analyst who monitors a mixture e-process and stops at the first
E_n >= 1/alpha has a type-I error of at most alpha for every K, by Ville's inequality. The script measures both on the
same null data and the same looks.

  ID-A  Ville's bound             For any nonnegative supermartingale (M_n) with M_0 = 1 under the null P_0, for every
                                  x >= 1 and every reporting rule,
                                      P_0( sup_n M_n >= x ) <= 1/x.
                                  At x = 1/alpha the rule "reject when M_n >= 1/alpha" has anytime type-I error at most
                                  alpha, for every number of looks. The realized rate is compared with that bound.

  ID-B  the fixed-n test          The two-sided z-test rejects when |Z_n| >= z_{alpha/2} at some look. Z_n = S_n/sqrt(n)
                                  crosses any fixed boundary almost surely as the horizon grows, by the law of the
                                  iterated logarithm, so its type-I error tends to 1.

  ID-C  the difference            Both procedures see the same data, the same looks and the same nominal level, each with
                                  its own statistic. The run reports the difference of the two type-I errors by K.

The mixture e-process is the normal-mixture test martingale of Robbins,

    M_n = sqrt( 1 / (1 + n*c) ) * exp( c * S_n^2 / (2 * (1 + n*c)) ),
    S_n = sum_{i=1}^n X_i,   X_i ~ N(0, 1) under the null,

which is a nonnegative martingale with M_0 = 1: the Gaussian likelihood ratio integrated over a N(0, c) prior on the
mean.

The fixed-n test uses the known unit variance, the variance the mixture e-process assumes: Z_n = S_n/sqrt(n), compared
with the normal critical value z_{alpha/2}. Under the null Z_n is N(0, 1) at every n, so a single look has error exactly
alpha, and the excess over alpha at K looks comes from the repeated looks alone.
The script imports nothing from the other scripts.

Run without arguments from the folder of the README:

    python reproduce/peeking_typeI.py

Outputs (fixed seed):
  - reproduce/peeking_typeI_results.json
  - reproduce/output/peeking_typeI/summary.json
  - reproduce/output/peeking_typeI/cells.jsonl (one line per (alpha, K) cell)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

# --- The grid ---------------------------------------------------------------
ALPHAS = [0.05, 0.01]            # nominal significance levels
LOOK_BUDGETS = [1, 2, 5, 10, 20, 50, 100]  # K: number of peeks (checkpoints)
N_MAX = 1000                     # max sample size (checkpoints spread over [10, N_MAX])
N_MIN_LOOK = 10                  # first checkpoint sample size
N_TRIALS = 20_000                # null-data trials per (alpha, K) cell (MC type-I est)
MIX_C = 1.0                      # Robbins normal-mixture prior variance c (N(0, c) on mean)
SEED = 42
# Ville's exact bound on the e-process anytime type-I, by significance level.
# It is *exactly* alpha (P(sup M >= 1/alpha) <= 1/(1/alpha) = alpha); the MC
# realized rate must land AT OR BELOW this for every K (a one-sided check).
TOL_VILLE_SLACK = 0.005          # allowed MC overshoot above the exact alpha bound
                                  # (binomial noise on N_TRIALS=2e4 at alpha=0.05 is
                                  #  ~1.96*sqrt(.05*.95/2e4) ~= 0.003)

# --- This script's folder (summary beside it, the rest under output/) ------
_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))


def _checkpoints(k: int) -> list[int]:
    """K monitoring sample sizes, log-spaced over [N_MIN_LOOK, N_MAX] (inclusive).

    Log spacing is the standard monitoring schedule for sequential tests (looks
    get sparser as information accrues); it also makes the naive boundary
    crossings accumulate the way continuous monitoring does.  Deduplicated and
    sorted; K=1 is the single terminal look at N_MAX, a fixed-n test whose error is
    alpha up to Monte Carlo noise.
    """
    if k == 1:
        return [N_MAX]
    pts = np.geomspace(N_MIN_LOOK, N_MAX, num=k)
    out = sorted({int(round(p)) for p in pts})
    # geomspace rounding can collapse early points; pad up to k distinct looks.
    n = N_MIN_LOOK
    while len(out) < k and n <= N_MAX:
        if n not in out:
            out.append(n)
        n += 1
    return sorted(out)[:k]


def _robbins_mixture_logM(cumsum: np.ndarray, n_grid: np.ndarray, c: float) -> np.ndarray:
    """log M_n for the Robbins normal-mixture martingale at sample sizes n_grid.

    M_n = (1 + n c)^(-1/2) * exp( c S_n^2 / (2 (1 + n c)) ),  S_n = cumsum at n.

    Under H0: X_i ~ N(0,1) iid, (M_n) is a non-negative martingale with M_0 = 1
    (method of mixtures with a N(0, c) prior on the mean).  Vectorized over the
    monitoring grid; ``cumsum`` is the running sum S_n evaluated at ``n_grid``.
    """
    denom = 1.0 + n_grid * c
    return -0.5 * np.log(denom) + (c * cumsum**2) / (2.0 * denom)


def run_cell(alpha: float, k: int, rng: np.random.Generator) -> dict:
    """One (alpha, K) cell: realized type-I of the naive-peek and e-process arms.

    Both arms see the SAME null data (X ~ N(0,1)) and the SAME K-look schedule.
      naive arm:     reject iff min_look two-sided z-test p < alpha
                     (equivalently |Z_n| >= z_{alpha/2} at some look, Z_n = S_n/sqrt(n)).
      e-process arm: reject iff max_look M_n >= 1/alpha  (Ville stop).
    Returns realized rejection fractions (= type-I under the null) for both arms
    and the Ville bound.
    """
    looks = _checkpoints(k)
    z_crit = float(ph_norm_isf(alpha / 2.0))  # two-sided critical z for the naive arm
    ville_thresh = 1.0 / alpha

    naive_rej = 0
    eproc_rej = 0
    # Batch the trials to bound memory; N_MAX columns x batch rows.
    batch = 2000
    done = 0
    while done < N_TRIALS:
        b = min(batch, N_TRIALS - done)
        x = rng.normal(0.0, 1.0, size=(b, N_MAX))  # null data
        cs = np.cumsum(x, axis=1)                  # running sum S_n, columns 1..N_MAX
        # --- naive arm: any-look nominal z-test rejection ---
        # Z_n = S_n / sqrt(n) with the known unit variance; reject the trial if |Z_n| >= z_crit
        # at any look.
        idx = np.array(looks) - 1                  # 0-based column indices
        S_looks = cs[:, idx]                       # (b, K)
        n_looks = np.array(looks, dtype=np.float64)
        z_looks = S_looks / np.sqrt(n_looks)
        naive_hit = (np.abs(z_looks) >= z_crit).any(axis=1)
        naive_rej += int(naive_hit.sum())
        # --- e-process arm: any-look Ville crossing ---
        logM_looks = _robbins_mixture_logM(S_looks, n_looks, MIX_C)
        eproc_hit = (logM_looks >= math.log(ville_thresh)).any(axis=1)
        eproc_rej += int(eproc_hit.sum())
        done += b

    naive_t1 = naive_rej / N_TRIALS
    eproc_t1 = eproc_rej / N_TRIALS
    return {
        "alpha": alpha,
        "K": k,
        "looks": looks,
        "naive_type_I": naive_t1,
        "eproc_type_I": eproc_t1,
        "ville_bound": alpha,            # exact: P(sup M >= 1/alpha) <= alpha
        "eproc_within_ville": bool(eproc_t1 <= alpha + TOL_VILLE_SLACK),
        "margin_naive_minus_eproc": naive_t1 - eproc_t1,
        "n_trials": N_TRIALS,
    }


def ph_norm_isf(q: float) -> float:
    """Inverse survival function of N(0,1) (upper-tail quantile). scipy-backed."""
    from scipy import stats

    return float(stats.norm.isf(q))


def main() -> None:
    rng = np.random.default_rng(SEED)
    cells: list[dict] = []
    # By-alpha growth traces.
    by_alpha: dict[str, dict] = {}
    for alpha in ALPHAS:
        naive_curve: list[float] = []
        eproc_curve: list[float] = []
        margin_curve: list[float] = []
        ville_all_ok = True
        for k in LOOK_BUDGETS:
            cell = run_cell(alpha, k, rng)
            cells.append(cell)
            naive_curve.append(cell["naive_type_I"])
            eproc_curve.append(cell["eproc_type_I"])
            margin_curve.append(cell["margin_naive_minus_eproc"])
            ville_all_ok = ville_all_ok and cell["eproc_within_ville"]
            print(
                f"  alpha={alpha:<5} K={k:<4} "
                f"naive_typeI={cell['naive_type_I']:.4f}  "
                f"eproc_typeI={cell['eproc_type_I']:.4f}  "
                f"(Ville bound {alpha:.3f})  "
                f"margin={cell['margin_naive_minus_eproc']:+.4f}  "
                f"ville_ok={cell['eproc_within_ville']}"
            )
        # monotone-non-decreasing naive inflation in K (the ID-B signature).
        naive_monotone = all(
            naive_curve[i + 1] >= naive_curve[i] - TOL_VILLE_SLACK
            for i in range(len(naive_curve) - 1)
        )
        by_alpha[f"{alpha}"] = {
            "look_budgets": LOOK_BUDGETS,
            "naive_type_I_curve": naive_curve,
            "eproc_type_I_curve": eproc_curve,
            "margin_curve": margin_curve,
            "ville_bound": alpha,
            "eproc_within_ville_all_K": ville_all_ok,
            "naive_inflation_monotone_in_K": naive_monotone,
            "naive_type_I_at_K1": naive_curve[0],
            "naive_type_I_at_Kmax": naive_curve[-1],
            "eproc_type_I_at_Kmax": eproc_curve[-1],
            "margin_at_Kmax": margin_curve[-1],
        }

    # --- The checks --------------------------------------------------------
    eproc_controlled = all(v["eproc_within_ville_all_K"] for v in by_alpha.values())
    naive_inflates = all(
        v["naive_type_I_at_Kmax"] > v["ville_bound"] + 0.05 for v in by_alpha.values()
    )
    naive_monotone_all = all(v["naive_inflation_monotone_in_K"] for v in by_alpha.values())
    # K=1 anchor: naive type-I matches alpha to MC precision at the single look.
    k1_anchor_ok = all(
        abs(v["naive_type_I_at_K1"] - v["ville_bound"]) <= TOL_VILLE_SLACK
        for v in by_alpha.values()
    )

    summary = {
        "experiment_id": "peeking_typeI",
        "title": "Peeking type-I dichotomy: naive p-value inflation vs. the exact Ville bound",
        "seed": SEED,
        "grid": {
            "alphas": ALPHAS,
            "look_budgets": LOOK_BUDGETS,
            "n_max": N_MAX,
            "n_min_look": N_MIN_LOOK,
            "n_trials": N_TRIALS,
            "mixture_c": MIX_C,
        },
        "by_alpha": by_alpha,
        "headline": {
            "eproc_anytime_typeI_within_ville_all_alpha_all_K": eproc_controlled,
            "naive_typeI_inflates_above_alpha_at_Kmax_all_alpha": naive_inflates,
            "naive_inflation_monotone_in_K_all_alpha": naive_monotone_all,
            "naive_K1_anchor_equals_alpha": k1_anchor_ok,
            "verdict": (
                "PASS"
                if (eproc_controlled and naive_inflates and naive_monotone_all and k1_anchor_ok)
                else "REVIEW"
            ),
        },
    }

    # --- The summary and one row per cell ----------------------------------
    out_results = _HERE.parent / "peeking_typeI_results.json"
    out_results.write_text(json.dumps(summary, indent=2))

    exp_results = _HERE.parent / "output" / "peeking_typeI"
    exp_results.mkdir(parents=True, exist_ok=True)
    (exp_results / "summary.json").write_text(json.dumps(summary, indent=2))
    with (exp_results / "cells.jsonl").open("w") as fh:
        for cell in cells:
            fh.write(json.dumps(cell) + "\n")

    print()
    print("HEADLINE:")
    print(f"  e-process anytime type-I <= Ville bound (alpha), all alpha, all K: {eproc_controlled}")
    print(f"  naive type-I inflates above alpha at K_max, all alpha:            {naive_inflates}")
    print(f"  naive inflation monotone in K, all alpha:                         {naive_monotone_all}")
    print(f"  naive K=1 anchor == alpha (MC precision):                         {k1_anchor_ok}")
    print(f"  VERDICT: {summary['headline']['verdict']}")
    print(f"\nWrote {out_results}")
    print(f"Wrote {exp_results / 'summary.json'} and {exp_results / 'cells.jsonl'}")


if __name__ == "__main__":
    main()
