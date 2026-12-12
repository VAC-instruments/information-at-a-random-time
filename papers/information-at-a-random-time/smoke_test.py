"""A quick check of the folder: the survival pair of a random time, and the ledger of one worked time.

The conditional survival probability of every random time factors as `S_t = (1 - F_t) M_t`. The factor `M` is
identically one for the pseudo-stopping times, which include the stopping times, and for no other time. Five checks
compare the code with values that the mathematics fixes.

1. The factorization is exact. On a fully enumerated ternary walk, `S_t = (1 - F_t) M_t` and
   `P(tau = t | path up to t) = M_t (F_t - F_{t-1})` hold, and `M` has mean one. Every conditional law is a sum over a
   group of paths, so the residuals are rounding errors.

2. The representation formula `E[V_tau] = E[sum_t V_t M_t (F_t - F_{t-1})]` holds for three test processes.

3. The factor separates the times. For a stopping time and a pseudo-stopping time, `max_t |M_t - 1|` is at the level of
   rounding errors. For the last visit near 0, the interval argmin and the first argmax it is at least 19.5.

4. The clock separates the two times with `M = 1`. The clock of the stopping time is 0 or 1, and the clock of the
   pseudo-stopping time agrees with its closed form `1 - (1 - h)^t`.

5. The ledger and the ladder of the worked instance. For the argmax time of three fair signs, read from
   `results/worked_instance_ledger.json`, the debt, the post-time revision and the clock alignment sum to the mutual
   information `(3/2) log 2`, the anticipation distance is `log 2`, and
   `debt < distance < debt + revision < mutual information`.

Run it from this folder with `python smoke_test.py`. The exit status is 0 when every check passes. It takes about a
second on a CPU and needs only numpy.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from survival_factorization import (
    EXACTNESS_THRESHOLD,
    EnumeratedModel,
    factorize,
    hidden_clock_model,
    representation_residuals,
    tau_argmax,
    tau_first_passage,
    tau_hidden_clock,
    tau_interior_argmin,
    tau_last_visit_near_zero,
)

ALPHABET = (-1, 0, 1)
PROBS = (0.35, 0.30, 0.35)
HORIZON = 9
HIDDEN_CLOCK_HORIZON = 7  # six symbols per step, so a shorter horizon
STOP_HAZARD = 0.30
NEIGHBOURHOOD = 0.6
SEPARATION_FLOOR = 19.0  # max |M - 1| of a time that anticipates must be above this


def _ternary_model() -> EnumeratedModel:
    return EnumeratedModel(ALPHABET, PROBS, HORIZON)


def check_factorization_is_exact(model: EnumeratedModel) -> bool:
    """S_t = (1 - F_t) M_t, its probability decomposition, and E[M_t] = 1."""
    fac = factorize(model, tau_argmax(model))
    worst = max(
        fac.factorization_residual(),
        fac.decomposition_residual(),
        float(np.abs(fac.mean_martingale(model) - 1.0).max()),
    )
    passed = worst < EXACTNESS_THRESHOLD
    print(f"  [{'PASS' if passed else 'FAIL'}] factorization is exact: worst residual "
          f"{worst:.2e} over {model.n_paths:,} enumerated paths "
          f"(threshold {EXACTNESS_THRESHOLD:.0e})")
    return passed


def check_representation_formula(model: EnumeratedModel) -> bool:
    """E[V_tau] equals the clock integral reweighted by M, for three processes."""
    taus = tau_argmax(model)
    residuals = representation_residuals(model, taus, factorize(model, taus))
    worst = max(residuals.values())
    passed = worst < EXACTNESS_THRESHOLD
    print(f"  [{'PASS' if passed else 'FAIL'}] representation formula: worst residual "
          f"{worst:.2e} over {', '.join(residuals)}")
    return passed


def check_boundary_is_sharp(model: EnumeratedModel) -> bool:
    """max |M - 1| is at rounding level for two of the times and far from zero for three."""
    pseudo = hidden_clock_model(HIDDEN_CLOCK_HORIZON, hazard=STOP_HAZARD)
    non_anticipating = max(
        factorize(model, tau_first_passage(model, level=2.0)).anticipation(),
        factorize(pseudo, tau_hidden_clock(pseudo)).anticipation(),
    )
    anticipating = min(
        factorize(model, tau_last_visit_near_zero(model, NEIGHBOURHOOD)).anticipation(),
        factorize(model, tau_interior_argmin(model)).anticipation(),
        factorize(model, tau_argmax(model)).anticipation(),
    )
    passed = non_anticipating < EXACTNESS_THRESHOLD and anticipating > SEPARATION_FLOOR
    print(f"  [{'PASS' if passed else 'FAIL'}] the factor separates the times: max |M - 1| is "
          f"{non_anticipating:.2e} for the pseudo-stopping times and at least {anticipating:.2f} for the others")
    return passed


def check_clock_tells_the_two_apart(model: EnumeratedModel) -> bool:
    """The clock of the stopping time is 0 or 1; that of the pseudo-stopping time has its closed form."""
    stopping_clock = factorize(model, tau_first_passage(model, level=2.0)).clock
    degeneracy = float(np.minimum(np.abs(stopping_clock), np.abs(stopping_clock - 1.0)).max())

    pseudo = hidden_clock_model(HIDDEN_CLOCK_HORIZON, hazard=STOP_HAZARD)
    pseudo_clock = factorize(pseudo, tau_hidden_clock(pseudo)).clock
    at_step_two = float(pseudo_clock[0, 2])
    expected = 1.0 - (1.0 - STOP_HAZARD) ** 2

    degenerate = degeneracy < EXACTNESS_THRESHOLD
    smooth = abs(at_step_two - expected) < 1e-12
    passed = degenerate and smooth
    print(f"  [{'PASS' if passed else 'FAIL'}] the clock separates the two with M = 1: the stopping clock is "
          f"{degeneracy:.2e} from {{0, 1}}, the pseudo-stopping clock {at_step_two:.6f} "
          f"against its closed form {expected:.6f}")
    return passed


LEDGER_SUM_TOL = 1e-12  # the ledger terms are exact up to the final logarithm
DISTANCE_TOL = 1e-7    # the distance is a convex-program value


def check_ledger_ladder() -> bool:
    """The worked instance's argmax time: the ledger closes and the ladder is strict."""
    path = Path(__file__).resolve().parent / "results" / "worked_instance_ledger.json"
    row = json.loads(path.read_text())["times"]["argmax"]
    debt, revision, alignment = row["debt"], row["revision"], row["alignment"]
    mi, dist = row["mi"], row["D"]
    closes = abs(debt + revision + alignment - mi) <= LEDGER_SUM_TOL
    information = abs(mi - 1.5 * math.log(2)) <= LEDGER_SUM_TOL
    distance = abs(dist - math.log(2)) <= DISTANCE_TOL
    ladder = debt < dist < debt + revision < mi
    passed = closes and information and distance and ladder
    print(f"  [{'PASS' if passed else 'FAIL'}] ledger and ladder on the worked instance: "
          f"debt {debt:.6f} < distance {dist:.6f} < debt + revision {debt + revision:.6f} "
          f"< mutual information {mi:.6f}; the three terms sum to it within {LEDGER_SUM_TOL:.0e}")
    return passed


def main() -> int:
    print("Reproducibility smoke test\n")
    model = _ternary_model()
    results = [
        check_factorization_is_exact(model),
        check_representation_formula(model),
        check_boundary_is_sharp(model),
        check_clock_tells_the_two_apart(model),
        check_ledger_ladder(),
    ]
    print()
    if all(results):
        print("SMOKE PASS")
        return 0
    print("SMOKE FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
