"""The anticipation ledger across reporting-rule families on a betting protocol.

Exact enumeration, T=8 fair coins (256 paths); wealth e-process
E_t = prod_{s<=t}(1 + lam xi_s), lam = 1/2.

Five reporting rules tau (values in {1..T}):
  fixed          tau = T                                   (stopping)
  threshold      first t with E_t >= 2, else T             (stopping)
  argmax         last argmax of E_t over t in {1..T}       (anticipatory)
  half-argmax    last argmax of E_t over t in {1..T/2}     (anticipatory)
  oblivious      tau uniform on {1..T}, independent        (independent)

Per rule: the exact ledger (debt, revision, alignment, MI), the debt floor
-log E[F_T], the reported-wealth mean E[E_tau], and the anticipation
distance D(tau) = min KL(P||Q) over pseudo-stopping recouplings of the
path law (convex program, CLARABEL).  Rational arithmetic for every
probability; floats only in logs and in the convex solve.

Run without arguments from the folder of the README:

    python reproduce/reporting_rules.py

It writes reproduce/reporting_rule_ledger.json and needs numpy and cvxpy, which solve the distance.
"""
import json
import math
import pathlib
from fractions import Fraction as Fr
from itertools import product

T = 8
LAM = Fr(1, 2)
COINS = list(product([1, -1], repeat=T))
PW = Fr(1, len(COINS))

def eproc(c):
    E, out = Fr(1), []
    for s in range(T):
        E *= (1 + LAM * c[s])
        out.append(E)
    return out  # E_1..E_T

def r_fixed(c):
    return T

def r_threshold(c):
    for t, e in enumerate(eproc(c), 1):
        if e >= 2:
            return t
    return T

def r_argmax(c):
    es = eproc(c)
    m = max(es)
    return max(t for t, e in enumerate(es, 1) if e == m)

def r_half_argmax(c):
    es = eproc(c)[: T // 2]
    m = max(es)
    return max(t for t, e in enumerate(es, 1) if e == m)

RULES = {"fixed": r_fixed, "threshold": r_threshold,
         "argmax": r_argmax, "half-argmax": r_half_argmax}

def pair_law(rule):
    """joint law over (path, theta); oblivious handled separately."""
    d = {}
    for c in COINS:
        th = rule(c)
        d[(c, th)] = d.get((c, th), Fr(0)) + PW
    return d

def pair_law_oblivious():
    d = {}
    for c in COINS:
        for th in range(1, T + 1):
            d[(c, th)] = PW * Fr(1, T)
    return d

def ledger(jp):
    """exact ledger terms from a pair law with uniform path marginal."""
    # conditional fields alpha_t(theta) on prefix atoms
    def cond(t):
        # returns dict prefix -> dict theta -> Fr
        out = {}
        for pre in {c[:t] for c in COINS}:
            mem = [c for c in COINS if c[:t] == pre]
            tot = Fr(len(mem), len(COINS))
            out[pre] = {th: sum(jp.get((c, th), Fr(0)) for c in mem) / tot
                        for th in range(1, T + 1)}
        return out
    fields = {t: cond(t) for t in range(T + 1)}
    a0 = fields[0][()]
    debt = rev = align = mi = 0.0
    e_FT = Fr(0)
    for c in COINS:
        # factorization along the path
        Fs, Ms = [Fr(0)], [Fr(1)]
        for t in range(1, T + 1):
            fld_t = fields[t][c[:t]]
            fld_tm = fields[t - 1][c[:t - 1]]
            R = sum(fld_t[u] for u in range(t, T + 1))
            Rp = sum(fld_tm[u] for u in range(t, T + 1))
            S = R - fld_t[t]
            H = (R - S) / R if R != 0 else Fr(0)
            Fs.append(1 - (1 - Fs[-1]) * (1 - H))
            Ms.append(Ms[-1] * (R / Rp if Rp != 0 else Fr(1)))
        e_FT += Fr(1, len(COINS)) * Fs[T]
        for th in range(1, T + 1):
            w = jp.get((c, th), Fr(0))
            if w == 0:
                continue
            aT = fields[T][c][th]
            adiag = fields[th][c[:th]][th]
            dF = Fs[th] - Fs[th - 1]
            debt += float(w) * math.log(float(Ms[th]))
            rev += float(w) * math.log(float(aT / adiag))
            align += float(w) * math.log(float(dF / a0[th]))
            mi += float(w) * math.log(float(aT / a0[th]))
    return dict(debt=debt, revision=rev, alignment=align, mi=mi,
                floor=-math.log(float(e_FT)), e_FT=float(e_FT))

def wealth_mean(jp):
    tot = Fr(0)
    for (c, th), w in jp.items():
        tot += w * eproc(c)[th - 1]
    return float(tot)

def log_wealth_mean(jp):
    """E[log E_tau]: the reported wealth is a martingale bet, so this is at most the debt."""
    return sum(float(w) * math.log(eproc(c)[th - 1]) for (c, th), w in jp.items())

def distance(jp):
    import cvxpy as cp
    import numpy as np
    idx = [(c, th) for c in COINS for th in range(1, T + 1)]
    pos = {k: i for i, k in enumerate(idx)}
    p = np.zeros(len(idx))
    for k, v in jp.items():
        p[pos[k]] = float(v)
    q = cp.Variable(len(idx), nonneg=True)
    cons = []
    pc = 1.0 / len(COINS)
    for c in COINS:
        sel = np.zeros(len(idx))
        for th in range(1, T + 1):
            sel[pos[(c, th)]] = 1.0
        cons.append(sel @ q == pc)
    for t in range(1, T + 1):
        for pre in {c[:t] for c in COINS}:
            parent = pre[:t - 1]
            mA = pc * len([c for c in COINS if c[:t] == pre])
            mP = pc * len([c for c in COINS if c[:t - 1] == parent])
            selA = np.zeros(len(idx))
            selP = np.zeros(len(idx))
            for c in COINS:
                for th in range(t, T + 1):
                    if c[:t] == pre:
                        selA[pos[(c, th)]] = 1.0
                    if c[:t - 1] == parent:
                        selP[pos[(c, th)]] = 1.0
            cons.append(selA @ q / mA == selP @ q / mP)
    mask = p > 0
    prob = cp.Problem(cp.Minimize(cp.sum(cp.rel_entr(p[mask], q[mask]))), cons)
    prob.solve(solver=cp.CLARABEL)
    return float(prob.value), prob.status

def main():
    out = {}
    laws = {nm: pair_law(fn) for nm, fn in RULES.items()}
    laws["oblivious"] = pair_law_oblivious()
    for nm, jp in laws.items():
        led = ledger(jp)
        D, status = distance(jp)
        led.update(D=D, D_status=status, wealth=wealth_mean(jp), log_wealth=log_wealth_mean(jp))
        out[nm] = led
        print(f"{nm:12s} debt={led['debt']:+.6f} rev={led['revision']:.6f} "
              f"align={led['alignment']:+.6f} MI={led['mi']:.6f} "
              f"D={D:.6f} ({status}) E[E_tau]={led['wealth']:.6f} "
              f"floor={led['floor']:.6f}")
    here = pathlib.Path(__file__).resolve().parent
    (here / "reporting_rule_ledger.json").write_text(json.dumps(
        {"T": T, "lam": "1/2", "rules": out}, indent=1))
    print("wrote reporting_rule_ledger.json")

if __name__ == "__main__":
    main()
