"""The exact expected post-streak hit rate of a fair coin, by a forward recursion over the flips.

Take n fair flips X_1, ..., X_n in {0, 1} and a streak length k. A position t in {k+1, ..., n} is a streak
position when X_{t-k} = ... = X_{t-1} = 1, and N counts them. On the event N >= 1, p_hat_k is the share of the
streak positions t with X_t = 1. The function returns E[p_hat_k | N >= 1].

The state after flip t is (r, m, h): the number of consecutive hits ending at flip t, capped at k; the number of
streak positions among 1, ..., t; and the hits among them. It starts as the unit mass at (0, 0, 0). Flip t is a
streak position exactly when the run before it is k, so each flip sends half of the mass at (r, m, h) to
(0, m + [r = k], h), a miss, and half to (min(r + 1, k), m + [r = k], h + [r = k]), a hit. After flip n the
rate is the sum of (h / m) times the mass over the states with m >= 1, divided by the mass of those states. The
law after t flips is the law of a sequence of t flips, so one pass to n_max gives the rate at every horizon.

The masses are float64. A mass is 2^-t times a count of sequences, so the sums are exact while the counts fit the
53-bit mantissa, and the rounding after that is of the order of 1e-16 relative per flip. Needs numpy only.
"""

import numpy as np


def post_streak_rate(k: int, n_max: int) -> dict[int, float]:
    """E[p_hat_k | N >= 1] at every horizon n = k + 1, ..., n_max, keyed by n."""
    if k < 1 or n_max < k + 1:
        raise ValueError(f"need k >= 1 and n_max >= k + 1, got k={k}, n_max={n_max}")
    size = n_max - k + 1  # m and h take the values 0, ..., n_max - k
    mu = np.zeros((k + 1, size, size))  # mu[r, m, h]
    mu[0, 0, 0] = 1.0
    share = np.zeros((size, size))  # h / m, for m >= 1
    share[1:, :] = np.arange(size, dtype=float)[None, :] / np.arange(1, size, dtype=float)[:, None]
    rates: dict[int, float] = {}
    for t in range(1, n_max + 1):
        a = max(t - 1 - k, 0) + 1  # before flip t, m and h are below a; after it, below a + 1
        before = mu[:, :a, :a].copy()
        mu[:, : a + 1, : a + 1] = 0.0
        # a run below k before flip t: t is not a streak position
        mu[0, :a, :a] = 0.5 * before[:k].sum(axis=0)
        mu[1:, :a, :a] += 0.5 * before[:k]
        # a run of k before flip t: t is a streak position, and a hit there counts in h
        mu[0, 1 : a + 1, :a] += 0.5 * before[k]
        mu[k, 1 : a + 1, 1 : a + 1] += 0.5 * before[k]
        if t >= k + 1:
            mass = mu[:, : a + 1, : a + 1].sum(axis=0)
            rates[t] = float((share[: a + 1, : a + 1] * mass).sum() / mass[1:, :].sum())
    assert abs(mu.sum() - 1.0) < 1e-12, mu.sum()  # no mass left the arrays
    return rates
