"""The ledger and the ladder of five random times on the three-step instance.

worked_instance_field.py defines the instance of the paper's section "Five enumerated times": three fair signs, an
independent uniform u on four values, and five random times. For each time the script computes

  - the terms of the ledger: the anticipation debt, the post-time revision, the clock alignment, and their sum, which is
    the mutual information of the time and the path,
  - the anticipation distance D, by a convex program (cvxpy with CLARABEL),
  - the mean terminal clock E[F_T] and the floor -log E[F_T] of the debt,
  - the mass of the measure lambda in part (iii) of the theorem "Mutual-information ledger" and of the reciprocal tilt,
    the entropy of the time's law, the conditional timing entropy, and whether the factor is identically one.

For the instance it also computes

  - the largest change of a path's probability under the reciprocal tilt of the positive-field time,
  - whether the field of the late-information time keeps its initial value through the second step, and the closed form
    of its revision,
  - the largest difference |P(tau = t | F_3) - P(tau = t | F_t)| over the recouplings with predictable tails, by linear
    programs,
  - an atom on which the hazard of the argmax time takes two values, so that the hazard is not predictable.

Every probability is a rational number, and floats enter in logarithms and in the solvers.

Run without arguments from the folder of the README:

    python reproduce/worked_instance_ledger.py

It writes reproduce/worked_instance_ledger_results.json and needs numpy, scipy and cvxpy. The stored result is
results/worked_instance_ledger.json.
"""
import json
import math
import pathlib
from fractions import Fraction as Fr

import cvxpy as cp
import numpy as np
from scipy.optimize import linprog

# The sample space, the five times and their density fields are in a module that imports no
# solver, so that a script that reads only the fields needs no cvxpy.
from worked_instance_field import COINS, N, T, TIMES, coordinates, fields, joint_law


def ledger(law):
    fld = fields(law)
    a0 = {th: fld[(0, (), th)] for th in range(1, T + 1)}
    row = dict(debt=0.0, revision=0.0, alignment=0.0, mi=0.0, H_cond=0.0)
    e_FT, lam_mass, recip_mass = Fr(0), Fr(0), Fr(0)
    factor_is_one = True
    for c in COINS:
        F, M, _ = coordinates(fld, c)
        e_FT += Fr(1, N) * F[T]
        for th in range(1, T + 1):
            dF = F[th] - F[th - 1]
            if dF > 0:
                lam_mass += Fr(1, N) * M[th] * a0[th]
            w = law.get((c, th), Fr(0))
            if w == 0:
                continue
            factor_is_one &= all(m == 1 for m in M[1:th + 1])
            aT, ad = fld[(T, c, th)], fld[(th, c[:th], th)]
            recip_mass += w / M[th]
            row["debt"] += float(w) * math.log(M[th])
            row["revision"] += float(w) * math.log(aT / ad)
            row["alignment"] += float(w) * math.log(dF / a0[th])
            row["mi"] += float(w) * math.log(aT / a0[th])
            row["H_cond"] -= float(w) * math.log(ad)
    row["H"] = -sum(float(a) * math.log(a) for a in a0.values() if a > 0)
    row["law"] = [str(a0[th]) for th in range(1, T + 1)]
    row["E_FT"] = str(e_FT)
    row["floor"] = -math.log(e_FT)
    row["alignment_measure_mass"] = str(lam_mass)
    row["reciprocal_tilt_mass"] = str(recip_mass)
    row["factor_identically_one"] = factor_is_one
    return row, fld


def polytope_constraints():
    idx = [(c, th) for c in COINS for th in range(1, T + 1)]
    pos = {k: i for i, k in enumerate(idx)}
    rows, rhs = [], []
    for c in COINS:
        a = np.zeros(len(idx))
        a[[pos[(c, th)] for th in range(1, T + 1)]] = 1.0
        rows.append(a)
        rhs.append(1.0 / N)
    for t in range(1, T + 1):
        for pre in sorted({c[:t] for c in COINS}):
            kids = [c for c in COINS if c[:t] == pre]
            family = [c for c in COINS if c[:t - 1] == pre[:t - 1]]
            a = np.zeros(len(idx))
            for c in kids:
                for th in range(t, T + 1):
                    a[pos[(c, th)]] += 1.0 / len(kids)
            for c in family:
                for th in range(t, T + 1):
                    a[pos[(c, th)]] -= 1.0 / len(family)
            rows.append(a)
            rhs.append(0.0)
    return idx, pos, np.array(rows), np.array(rhs)


def distance(law):
    idx, pos, A, b = polytope_constraints()
    p = np.array([float(law.get(k, 0)) for k in idx])
    q = cp.Variable(len(idx), nonneg=True)
    mask = p > 0
    problem = cp.Problem(cp.Minimize(cp.sum(cp.rel_entr(p[mask], q[mask]))), [A @ q == b])
    problem.solve(solver=cp.CLARABEL)
    return float(problem.value), problem.status


def max_no_lookahead_violation():
    """The largest |Q(tau=t | F_3) - Q(tau=t | F_t)| over the recouplings Q with predictable tails, by linear programs;
    the HiGHS dual simplex returns a vertex."""
    idx, pos, A, b = polytope_constraints()
    best = (0.0, None)
    for t in range(1, T + 1):
        for c in COINS:
            kids = [d for d in COINS if d[:t] == c[:t]]
            g = np.zeros(len(idx))
            g[pos[(c, t)]] += N  # mu_Q(tau = t | F_3) on the path c
            for d in kids:
                g[pos[(d, t)]] -= N / len(kids)  # mu_Q(tau = t | F_t) on the atom of c
            for sign in (1.0, -1.0):
                res = linprog(-sign * g, A_eq=A, b_eq=b, bounds=[(0, None)] * len(idx), method="highs-ds")
                if res.status == 0 and -res.fun > best[0] + 1e-12:
                    best = (-res.fun, {"t": t, "path": list(c), "sign": sign})
    return best


def main():
    out = {"T": T, "atoms": 4 * N, "times": {}}
    fld_by_time = {}
    for name, tau in TIMES.items():
        law = joint_law(tau)
        row, fld = ledger(law)
        row["D"], row["D_status"] = distance(law)
        out["times"][name] = row
        fld_by_time[name] = (law, fld)
        print(f"{name:27s} debt {row['debt']:.6f} alignment {row['alignment']:.6f} revision {row['revision']:.6f}"
              f" I {row['mi']:.6f} D {row['D']:.6f} ({row['D_status']}) E[F_T] {row['E_FT']} H_cond {row['H_cond']:.6f}")

    law, fld = fld_by_time["positive-field"]
    deviation = Fr(0)
    for c in COINS:
        _, M, _ = coordinates(fld, c)
        tilted = sum(law.get((c, th), Fr(0)) / M[th] for th in range(1, T + 1) if law.get((c, th), Fr(0)) > 0)
        deviation = max(deviation, abs(tilted - Fr(1, N)))
    out["positive_field_reciprocal_tilt_max_path_deviation"] = str(deviation)
    out["path_probability"] = str(Fr(1, N))

    law, fld = fld_by_time["late-information"]
    a0 = [fld[(0, (), th)] for th in range(1, T + 1)]
    frozen = all(fld[(t, c[:t], th)] == a0[th - 1] for t in range(0, 3) for c in COINS for th in range(1, T + 1))
    out["late_information_field_frozen_through_t2"] = frozen
    out["late_information_revision_closed_form"] = math.log(27 / 4) / 8

    value, where = max_no_lookahead_violation()
    out["polytope_max_no_lookahead_violation"] = value
    out["polytope_max_no_lookahead_violation_at"] = where

    law, fld = fld_by_time["argmax"]
    witness = None
    for s in range(2, T + 1):
        for pre in sorted({c[:s - 1] for c in COINS}):
            values = set()
            for c in COINS:
                if c[:s - 1] != pre:
                    continue
                R = sum(fld[(s, c[:s], th)] for th in range(s, T + 1))
                if R > 0:
                    values.add(coordinates(fld, c)[2][s])
            if len(values) > 1 and witness is None:
                witness = {"s": s, "prefix": list(pre), "H_s_values": sorted(str(v) for v in values)}
    out["argmax_optional_hazard_not_predictable_witness"] = witness

    here = pathlib.Path(__file__).resolve().parent
    (here / "worked_instance_ledger_results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "times"}, indent=1))
    print("wrote worked_instance_ledger_results.json")


if __name__ == "__main__":
    main()
