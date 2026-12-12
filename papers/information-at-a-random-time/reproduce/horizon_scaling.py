"""The ledger of the argmax time against the horizon.

tau is the last time in {1..T} at which the fair +-1 walk attains its maximum over that window. It coincides with the
last up-step only for T <= 3: on (+,-,-,+) the maximum is last attained at t = 1 while the last up-step is t = 4. For
the horizons T = 2..12 the script computes the ledger terms (debt, revision, alignment, mutual information) and the lower
bound -log E[F_T] on the debt from exact rational probabilities, and for T <= 9 the anticipation distance D(tau) by a
convex program. It plots the terms and the distance against T.

Writes horizon_scaling.json and the plot horizon_scaling.pdf beside this file. The figure
figures/argmax_horizon_scaling.pdf is drawn by notebooks/figures_ledger.py from results/horizon_scaling.json. Run
from the folder of the README with

    python reproduce/horizon_scaling.py

Needs numpy, cvxpy for the distance and matplotlib for the plot. With --plot-only it redraws the plot from
horizon_scaling.json.
"""
import json
import math
import pathlib
import sys
from fractions import Fraction as Fr
from itertools import product

def run_T(T, want_D):
    COINS = list(product([1, -1], repeat=T))
    PW = Fr(1, len(COINS))
    def tau(c):
        vals, s = [], 0
        for x in c:
            s += x
            vals.append(s)
        m = max(vals)
        return max(t for t, v in enumerate(vals, 1) if v == m)
    jp = {}
    for c in COINS:
        jp[(c, tau(c))] = jp.get((c, tau(c)), Fr(0)) + PW
    def cond(t):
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
        Fs, Ms = [Fr(0)], [Fr(1)]
        for t in range(1, T + 1):
            fld_t, fld_tm = fields[t][c[:t]], fields[t - 1][c[:t - 1]]
            R = sum(fld_t[u] for u in range(t, T + 1))
            Rp = sum(fld_tm[u] for u in range(t, T + 1))
            S = R - fld_t[t]
            H = (R - S) / R if R != 0 else Fr(0)
            Fs.append(1 - (1 - Fs[-1]) * (1 - H))
            Ms.append(Ms[-1] * (R / Rp if Rp != 0 else Fr(1)))
        e_FT += PW * Fs[T]
        th = tau(c)
        aT = fields[T][c][th]
        adiag = fields[th][c[:th]][th]
        dF = Fs[th] - Fs[th - 1]
        debt += float(PW) * math.log(float(Ms[th]))
        rev += float(PW) * math.log(float(aT / adiag))
        align += float(PW) * math.log(float(dF / a0[th]))
        mi += float(PW) * math.log(float(aT / a0[th]))
    row = dict(T=T, debt=debt, revision=rev, alignment=align, mi=mi,
               floor=-math.log(float(e_FT)))
    if want_D:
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
        prob = cp.Problem(cp.Minimize(cp.sum(cp.rel_entr(p[mask], q[mask]))),
                          cons)
        prob.solve(solver=cp.CLARABEL)
        row["D"] = float(prob.value)
        row["D_status"] = prob.status
    return row

def main():
    here = pathlib.Path(__file__).resolve().parent
    if "--plot-only" in sys.argv:
        rows = json.loads((here / "horizon_scaling.json").read_text())
        plot(rows, here)
        return
    rows = []
    for T in range(2, 13):
        row = run_T(T, want_D=(T <= 9))
        rows.append(row)
        msg = (f"T={T:2d} debt={row['debt']:.6f} rev={row['revision']:.6f} "
               f"align={row['alignment']:.6f} MI={row['mi']:.6f} "
               f"floor={row['floor']:.6f}")
        if "D" in row:
            msg += f" D={row['D']:.6f} ({row['D_status']})"
        print(msg, flush=True)
    (here / "horizon_scaling.json").write_text(json.dumps(rows, indent=1))
    print("wrote horizon_scaling.json")
    plot(rows, here)

def plot(rows, here):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # The colours of the ledger figures (notebooks/figure_style.py): the ledger terms one brown in a
    # lightness series, the distance yellow with a black edge, the bound on the debt grey and dotted.
    COLOR = {"debt": "#613F27", "revision": "#9B7459", "alignment": "#D9AD90",
             "mi": "#000000", "D": "#F0E442", "floor": "#6E6E6E"}
    fig, ax = plt.subplots(figsize=(5.4, 4.3))
    Ts = [r["T"] for r in rows]
    for key, label, ls in [("mi", "mutual information $I(\\tau;\\mathcal{F}_T)$", "-"),
                           ("revision", "post-time revision", "-"),
                           ("debt", "anticipation debt $\\mathrm{\\mathbb{E}}[\\log M_\\tau]$", "-"),
                           ("alignment", "clock alignment", "-"),
                           ("floor", "lower bound $-\\log \\mathrm{\\mathbb{E}}[F_T]$ on the debt", ":")]:
        ax.plot(Ts, [r[key] for r in rows], ls, marker="o", ms=3.5,
                lw=1.4, color=COLOR[key], mec=COLOR[key] if key == "floor" else "#000000", mew=0.4, label=label)
    Td = [r["T"] for r in rows if "D" in r]
    ax.plot(Td, [r["D"] for r in rows if "D" in r], "-", lw=2.6, color="#000000", label="_casing")
    ax.plot(Td, [r["D"] for r in rows if "D" in r], "-", marker="p", ms=4.8, mec="#000000", mew=0.5,
            lw=1.4, color=COLOR["D"], label="anticipation distance $\\mathcal{D}(\\tau)$")
    ax.set_xlabel("horizon $T$")
    ax.set_ylabel("nats")
    ax.legend(fontsize=9.3, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17),
              columnspacing=1.2, handlelength=1.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    # beside this script: the notebooks write the files of figures/
    fig.savefig(here / "horizon_scaling.pdf", metadata={"CreationDate": None})
    print("wrote horizon_scaling.pdf")

if __name__ == "__main__":
    main()
