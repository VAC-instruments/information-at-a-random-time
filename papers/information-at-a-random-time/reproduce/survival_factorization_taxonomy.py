"""The survival pair (F, M) of six random times on an enumerated filtration.

The script builds one time of each class and computes its survival pair exactly. A ternary driver over a horizon of nine
gives 3^9 paths, each with its exact probability, so every conditional law is a sum over a group of paths.

  - S_t = (1 - F_t) M_t at every one of the six times, every path and every t, to rounding error.
  - The factor M separates the times that anticipate from those that do not. For the stopping time and for the
    pseudo-stopping time, max_t |M_t - 1| is at the level of rounding errors. For the last visit near 0, the interval
    argmin and the first argmax it is at least 19.5.
  - The clock F separates the two times with M = 1. The clock of the stopping time is 0 or 1, and the clock of the
    pseudo-stopping time is 1 - (1 - h)^t for a hazard h.
  - A time is honest exactly when P(tau = t | F_t) P(tau < t | F_t) = 0 for every t, which is a condition on the pair.
    The pseudo-stopping time is not honest, and the other five times are.
  - The last-passage time of a martingale L at a level y satisfies S = (1 - F) M, as every random time does. Its closed
    form S = min(L/y, 1) is exact for a continuous martingale that tends to zero. On this walk, which jumps and stops at
    a finite horizon, it differs by up to 0.47 before the last step and by 1 at the last step.

Run from the folder of the README:

    python reproduce/survival_factorization_taxonomy.py [--horizon 9]

It prints its readings and writes no file. The exit status is nonzero if a separation or an exact identity fails. The
script needs only numpy and takes about a second.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from survival_factorization import (  # noqa: E402
    EXACTNESS_THRESHOLD,
    EnumeratedModel,
    exponential_martingale,
    factorize,
    hidden_clock_model,
    representation_residuals,
    tau_argmax,
    tau_first_passage,
    tau_hidden_clock,
    tau_interior_argmin,
    tau_last_passage_of,
    tau_last_visit_near_zero,
)

ALPHABET = (-1, 0, 1)
PROBS = (0.35, 0.30, 0.35)
NEIGHBOURHOOD = 0.6
STOP_HAZARD = 0.30
BARRIER = 2.0
LAST_PASSAGE_LEVEL = 1.5
TILT = 0.7


def main(horizon: int, hidden_clock_horizon: int) -> int:
    model = EnumeratedModel(ALPHABET, PROBS, horizon)
    print(f"Enumerated filtration: alphabet {ALPHABET}, probabilities {PROBS}, "
          f"horizon {horizon}, {model.n_paths:,} paths\n")

    times = {
        "stopping": tau_first_passage(model, BARRIER),
        "last visit near 0": tau_last_visit_near_zero(model, NEIGHBOURHOOD),
        "interval argmin": tau_interior_argmin(model),
        "first argmax": tau_argmax(model),
    }
    factorizations = {name: factorize(model, tau) for name, tau in times.items()}

    pseudo = hidden_clock_model(hidden_clock_horizon, hazard=STOP_HAZARD)
    pseudo_fac = factorize(pseudo, tau_hidden_clock(pseudo))

    print(f"{'class':<18}{'max|M - 1|':>16}   regime")
    print(f"{'stopping':<18}{factorizations['stopping'].anticipation():>16.3e}"
          f"   M == 1")
    print(f"{'pseudo-stopping':<18}{pseudo_fac.anticipation():>16.3e}"
          f"   M == 1   (horizon {hidden_clock_horizon}, six symbols per step)")
    for name in ("last visit near 0", "interval argmin", "first argmax"):
        print(f"{name:<18}{factorizations[name].anticipation():>16.4f}   M != 1")

    non_anticipating = max(
        factorizations["stopping"].anticipation(), pseudo_fac.anticipation()
    )
    anticipating = min(
        factorizations[name].anticipation()
        for name in ("last visit near 0", "interval argmin", "first argmax")
    )
    separated = non_anticipating < EXACTNESS_THRESHOLD < anticipating
    print(f"\nlargest max|M - 1| with M == 1: {non_anticipating:.2e}; smallest with M != 1: "
          f"{anticipating:.4f}; separated: {separated}")

    print("\nThe clock distinguishes the two non-anticipating classes.")
    stopping_clock = factorizations["stopping"].clock
    degeneracy = float(np.minimum(np.abs(stopping_clock), np.abs(stopping_clock - 1.0)).max())
    smooth = float(pseudo_fac.clock[0, 2])
    closed_form = 1.0 - (1.0 - STOP_HAZARD) ** 2
    print(f"  stopping clock, distance to {{0, 1}} : {degeneracy:.2e}  (degenerate)")
    print(f"  pseudo-stopping clock at step 2    : {smooth:.6f} against the closed "
          f"form {closed_form:.6f}  (smooth)")

    print("\nExact identities on the first argmax, which reads the whole path.")
    clair = factorizations["first argmax"]
    identities = {
        "S_t = (1 - F_t) M_t": clair.factorization_residual(),
        "P(tau = t | F_t) = M_t dF_t": clair.decomposition_residual(),
        "E[M_t] = 1": float(np.abs(clair.mean_martingale(model) - 1.0).max()),
    }
    identities.update({
        f"E[V_tau] = E[sum_t V_t M_t dF_t], V = {name}": value
        for name, value in representation_residuals(model, times["first argmax"], clair).items()
    })
    for label, value in identities.items():
        print(f"  {label:<46}{value:>11.2e}")

    print("\nWhere the first argmax's own factor peaks at the time.")
    martingale = clair.martingale
    gap = martingale.max(axis=1) - martingale[np.arange(model.n_paths), times["first argmax"]]
    fraction = float(np.mean(gap <= 1e-9))
    print(f"  M_tau attains sup_t M_t on {fraction:.4f} of the paths, counted without weights;")
    print(f"  on the remaining {1 - fraction:.2%} the factor peaks after the time. The time reads a")
    print("  maximum at 0 as time 1.")

    levels = exponential_martingale(model, TILT)
    last_passage = tau_last_passage_of(levels, LAST_PASSAGE_LEVEL)
    lp_fac = factorize(model, last_passage)

    print("\nHonesty: max_t P(tau = t | F_t) P(tau < t | F_t), which is zero exactly for an honest time.")
    honesty = {name: fac.honesty_residual() for name, fac in factorizations.items()}
    honesty["last passage"] = lp_fac.honesty_residual()
    for name, value in honesty.items():
        print(f"  {name:<18}{value:>11.2e}")
    not_honest = pseudo_fac.honesty_residual()
    print(f"  {'pseudo-stopping':<18}{not_honest:>11.4f}")

    every = {**factorizations, "pseudo-stopping": pseudo_fac, "last passage": lp_fac}
    worst = max(fac.factorization_residual() for fac in every.values())
    print(f"\nLargest |S_t - (1 - F_t) M_t| over the {len(every)} times: {worst:.2e}")

    print("\nThe last passage of a martingale L at a level y.")
    predicted = np.minimum(levels / LAST_PASSAGE_LEVEL, 1.0)
    interior = float(np.abs(lp_fac.survival[:, :-1] - predicted[:, :-1]).max())
    overall = float(np.abs(lp_fac.survival - predicted).max())
    print(f"  S = (1 - F) M                : largest difference {lp_fac.factorization_residual():.2e}")
    print(f"  the closed form S = min(L/y, 1): largest difference {interior:.4f} before the horizon, "
          f"{overall:.4f} with the horizon")
    print("    (the closed form is exact for a continuous martingale L that tends to zero)")

    checks = {
        "the factor separates the times": separated,
        f"every exact identity has a residual below {EXACTNESS_THRESHOLD:.0e}":
            max(worst, *identities.values()) < EXACTNESS_THRESHOLD,
        "the clock of the stopping time is 0 or 1": degeneracy < EXACTNESS_THRESHOLD,
        "the clock of the pseudo-stopping time has its closed form": abs(smooth - closed_form) < 1e-12,
        "the pseudo-stopping time alone is not honest": max(honesty.values()) < EXACTNESS_THRESHOLD < not_honest,
    }
    print()
    for label, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {label}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--horizon", type=int, default=9,
                        help="horizon for the ternary model (3^horizon paths); default 9")
    parser.add_argument("--hidden-clock-horizon", type=int, default=7,
                        help="horizon for the pseudo-stopping model (6^horizon paths); default 7")
    args = parser.parse_args()
    raise SystemExit(main(args.horizon, args.hidden_clock_horizon))
