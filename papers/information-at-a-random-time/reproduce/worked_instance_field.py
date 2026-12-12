"""The three-step instance: its sample space, its five random times and their density fields.

Three fair signs generate the filtration (8 paths), and an independent uniform u in {0,1,2,3} supplies outside
randomness (32 atoms). The five times are those of the paper's section "Five enumerated times":

  first-success                  the first up-step, or 3; a stopping time
  argmax                         the last up-step, or 1 on the path with none
  randomized look-ahead          1 if the last sign is + and u <= 1, else 2 if the last two signs agree, else 3
  positive-field                 a draw of 1, 2 or 3 whose law depends on the last sign and is positive everywhere
  late-information               3 if u = 3, else 1 if the last sign is + or u = 0, else 2; a pseudo-stopping time

The module has the exact rational objects of the instance: the joint law of a time with the path, the density field
alpha_t(theta) = P(tau = theta | F_t) on every prefix, and the hazard H, the clock F and the factor M on a path. It
needs only the standard library. worked_instance_ledger.py computes the ledger from these objects.
"""
from fractions import Fraction as Fr
from itertools import product

T = 3
COINS = list(product([1, -1], repeat=T))
N = len(COINS)


def first_success(c, u):
    return next((t for t in range(1, T + 1) if c[t - 1] == 1), T)


def argmax_time(c, u):
    walk = [sum(c[:t]) for t in range(1, T + 1)]
    return max(t for t in range(1, T + 1) if walk[t - 1] == max(walk))


def randomized_lookahead(c, u):
    if c[2] == 1 and u < 2:
        return 1
    return 2 if c[1] == c[2] else 3


def positive_field(c, u):
    if c[2] == 1:
        return 1 if u <= 1 else (2 if u == 2 else 3)
    return 1 if u == 0 else (2 if u == 1 else 3)


def late_information(c, u):
    if u == 3:
        return 3
    return 1 if (c[2] == 1 or u == 0) else 2


TIMES = {"first-success": first_success, "argmax": argmax_time,
         "randomized look-ahead": randomized_lookahead, "positive-field": positive_field,
         "late-information": late_information}


def joint_law(tau):
    law = {}
    for c in COINS:
        for u in range(4):
            key = (c, tau(c, u))
            law[key] = law.get(key, Fr(0)) + Fr(1, 4 * N)
    return law


def fields(law):
    out = {}
    for t in range(T + 1):
        for pre in {c[:t] for c in COINS}:
            members = [c for c in COINS if c[:t] == pre]
            mass = Fr(len(members), N)
            for th in range(1, T + 1):
                out[(t, pre, th)] = sum(law.get((c, th), Fr(0)) for c in members) / mass
    return out


def coordinates(fld, c):
    F, M, H = [Fr(0)], [Fr(1)], [None]
    for t in range(1, T + 1):
        R = sum(fld[(t, c[:t], s)] for s in range(t, T + 1))
        Rp = sum(fld[(t - 1, c[:t - 1], s)] for s in range(t, T + 1))
        h = fld[(t, c[:t], t)] / R if R else Fr(0)
        H.append(h)
        F.append(1 - (1 - F[-1]) * (1 - h))
        M.append(M[-1] * (R / Rp if Rp else Fr(1)))
    return F, M, H
