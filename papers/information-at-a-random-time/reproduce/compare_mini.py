"""The search debt on the COMPare trials.

This script computes the reading of the paper's section "The search debt on the COMPare trials". COMPare checked the
trials that five medical journals published in a fixed window against their registrations. Its public results table has,
per trial, the number of prespecified outcomes, the number of them that the article reports correctly, the number of
outcomes that the article adds, and the number of these that it describes as novel (Goldacre et al., "COMPare: a
prospective cohort study correcting and monitoring 58 misreported trials in real time", Trials 2019; 20:118,
doi:10.1186/s13063-019-3173-2).

Input
-----
The table is a public Google sheet. `python data/fetch_data.py` writes its CSV export to
data/registered_vs_published_outcomes.csv. The stored result, results/compare_trials_search_debt.json, used the export
of 11 July 2026. The sheet has 69 rows below its header: 67 trials and two rows of column totals, which the script
skips. Two trials list no prespecified outcome and are excluded, which leaves 65.

Search debt
-----------
The table has counts and no p-values. A trial has m_pre prespecified outcomes, of which n_rep are correctly reported, and
n_und added outcomes that the article does not describe as novel. Its search debt is that of a selection uniform over
the correctly reported outcomes, for an audit prior uniform over all the prespecified and added outcomes; for any other
selection on the correctly reported outcomes the mean debt is larger. It has two terms, both from compute_search_debt of
p_hacking_dashboard_eval.py,
  K_supp = log((m_pre + 1) / (n_rep + 1/2)), the suppression debt, with the share of the reported outcomes smoothed, and
  K_add  = log((m_pre + n_und) / m_pre), the undeclared-search debt,
and K = K_supp + K_add. The smoothing keeps K_supp finite on the 6 trials with n_rep = 0. For a perfectly reported trial
K_add is zero and K_supp is log((m_pre + 1) / (m_pre + 1/2)). The audit prior, the selection law and the smoothing are
the modeling choices.

Readings
--------
  H1  K against COMPare's letter decision, its final decision on whether a correction letter was required. Of the 65
      trials, 55 have a letter required and 9 do not. The last one has a blank entry in the decision column, although a
      letter was sent for it, and is left out. COMPare made the decision from the same discrepancies that K counts: of
      the 9 trials without a letter, 5 have a nonzero count of discrepancies.
      The script reports the two medians and their difference with a bootstrap 95% interval and a permutation p-value,
      and the rank correlation of K with the count of discrepancies.
  H2  K against the nominal evidence log 20 of a result "p < 0.05" that is taken at face value. The table has no
      evidence per trial, so this reading illustrates the size of the debt only.
  H3  The dashboard's temporal dimension needs the stopping time of a trial. The table has none, so it is not computed.

Run without arguments from the folder of the README:

    python data/fetch_data.py
    python reproduce/compare_mini.py

Output: reproduce/compare_mini_results.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import date
from pathlib import Path

import numpy as np

# --- the dashboard functions ------------------------------------------------
import importlib.util

_DASH = Path(__file__).resolve().parent / "p_hacking_dashboard_eval.py"
_spec = importlib.util.spec_from_file_location("phacking_dashboard", _DASH)
_dash = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dash)  # type: ignore[union-attr]
compute_search_debt = _dash.compute_search_debt  # exact log(q(A)/pi(A))
corpus_metrics = _dash.corpus_metrics
DashboardReport = _dash.DashboardReport
_p_to_e = _dash._p_to_e

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE.parent / "data" / "registered_vs_published_outcomes.csv"
OUT_PATH = HERE / "compare_mini_results.json"
STORED_COPY_SHA256 = "a0f6f1d7ffb9ef9e22a405f38e3076b67dc8d66a6e865c1d99c78eb7151ed5df"

# Column indices of the COMPare sheet, by its header row.
C_JOURNAL = 2
C_PP_TOT, C_PP_CORR = 17, 19
C_SP_TOT, C_SP_CORR = 20, 22
C_NOVEL_TOT, C_NOVEL_DESC = 23, 24
C_LETTER = 27

JEFFREYS = 0.5


def _num(x: str) -> float | None:
    x = (x or "").strip()
    try:
        return float(x)
    except ValueError:
        return None


def access_date() -> str:
    """The date of the copy behind the stored result, or of the last change of the file if it is another copy."""
    if hashlib.sha256(CSV_PATH.read_bytes()).hexdigest() == STORED_COPY_SHA256:
        return "2026-07-11"
    return date.fromtimestamp(CSV_PATH.stat().st_mtime).isoformat()


def load_trials() -> list[dict]:
    if not CSV_PATH.exists():
        raise SystemExit(f"data/{CSV_PATH.name} is not there: run python data/fetch_data.py first")
    rows = list(csv.reader(CSV_PATH.open(encoding="utf-8")))[1:]
    trials = []
    for r in rows:
        if len(r) < 28:
            continue
        if not r[0].strip() and not r[3].strip():
            continue  # the two untitled rows are the sheet's column totals
        ppt, ppc = _num(r[C_PP_TOT]), _num(r[C_PP_CORR])
        spt, spc = _num(r[C_SP_TOT]), _num(r[C_SP_CORR])
        nvt, nvd = _num(r[C_NOVEL_TOT]), _num(r[C_NOVEL_DESC])
        if ppt is None and spt is None and nvt is None:
            continue  # fully blank row
        m_pre = (ppt or 0) + (spt or 0)
        n_rep = (ppc or 0) + (spc or 0)
        n_undeclared = max(0.0, (nvt or 0) - (nvd or 0))
        trials.append(
            {
                "journal": r[C_JOURNAL].strip(),
                "m_pre": m_pre,
                "n_rep": n_rep,
                "n_undeclared": n_undeclared,
                "letter": r[C_LETTER].strip(),
            }
        )
    return trials


def trial_search_debt(m_pre: float, n_rep: float, n_undeclared: float) -> dict:
    """The two search debts log(q/pi) of a trial, from compute_search_debt(0, pi, q) = log(q0/pi0).

    K_supp: the audit prior is uniform on the prespecified outcomes. The reported ones have the share
      (n_rep + 1/2) / (m_pre + 1), after Jeffreys smoothing, and the selection law gives them mass 1.
    K_add:  the library grows by the undeclared outcomes. The prespecified ones then have the share
      m_pre / (m_pre + n_undeclared), and the selection law gives them mass 1.
    """
    # --- K_supp -----------------------------------------------------------
    rep_s = n_rep + JEFFREYS
    tot_s = m_pre + 2 * JEFFREYS
    pi_supp = np.array([rep_s / tot_s, 1.0 - rep_s / tot_s])
    q_supp = np.array([1.0, 0.0])
    k_supp = compute_search_debt(0, pi_supp, q_supp)  # = log(1 / (rep_s/tot_s))

    # --- K_add ------------------------------------------------------------
    menu = m_pre + n_undeclared
    pi_share = m_pre / menu if menu > 0 else 1.0
    pi_add = np.array([pi_share, 1.0 - pi_share])
    q_add = np.array([1.0, 0.0])
    k_add = compute_search_debt(0, pi_add, q_add)  # = log(menu / m_pre)

    return {
        "k_supp": float(k_supp),
        "k_add": float(k_add),
        "k_total": float(k_supp + k_add),
    }


def bootstrap_median_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 42
) -> dict:
    """Two-sample bootstrap CI + permutation p-value for median(a)-median(b)."""
    rng = np.random.default_rng(seed)
    obs = float(np.median(a) - np.median(b))
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        ra = rng.choice(a, size=len(a), replace=True)
        rb = rng.choice(b, size=len(b), replace=True)
        diffs[i] = np.median(ra) - np.median(rb)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # permutation p-value (H0: no group difference in median)
    pooled = np.concatenate([a, b])
    na = len(a)
    perm = np.empty(n_boot)
    for i in range(n_boot):
        rng.shuffle(pooled)
        perm[i] = np.median(pooled[:na]) - np.median(pooled[na:])
    p_perm = float((np.abs(perm) >= abs(obs)).mean())
    return {
        "obs_median_diff": obs,
        "ci95": [float(lo), float(hi)],
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "perm_p_value": p_perm,
    }


def main() -> dict:
    trials = load_trials()
    n_total_rows = len(trials)
    # exclude trials with no declared outcome library (K_add undefined)
    usable = [t for t in trials if t["m_pre"] > 0]
    n_excluded = n_total_rows - len(usable)

    for t in usable:
        t.update(trial_search_debt(t["m_pre"], t["n_rep"], t["n_undeclared"]))

    k_total = np.array([t["k_total"] for t in usable])
    k_supp = np.array([t["k_supp"] for t in usable])
    k_add = np.array([t["k_add"] for t in usable])

    flagged = np.array([t["k_total"] for t in usable if t["letter"] == "Yes"])
    nonflag = np.array([t["k_total"] for t in usable if t["letter"] == "No"])

    # ---- H1: K against COMPare's letter decision --------------------------
    h1 = bootstrap_median_diff(flagged, nonflag)
    h1.update(
        {
            "n_flagged": int(len(flagged)),
            "n_nonflagged": int(len(nonflag)),
            "median_k_flagged": float(np.median(flagged)),
            "median_k_nonflagged": float(np.median(nonflag)),
            "mean_k_flagged": float(np.mean(flagged)),
            "mean_k_nonflagged": float(np.mean(nonflag)),
        }
    )

    # does K rise with the number of discrepancies that COMPare counted?
    severity = np.array([t["n_undeclared"] + (t["m_pre"] - t["n_rep"]) for t in usable])
    from scipy import stats

    rho_sev, p_sev = stats.spearmanr(k_total, severity)

    # ---- H2: K against a nominal level of evidence -----------------------
    # A result "p < 0.05" taken at face value stands for the Ville threshold, log(1/0.05)
    # nats, or for the log of the module's calibrator at p = 0.05. Both are nominal and the
    # same for every trial.
    raw_ville = math.log(1.0 / 0.05)
    raw_calib = math.log(_p_to_e(0.05))
    certified_ville = raw_ville - k_total
    flagged_mask = np.array([t["letter"] == "Yes" for t in usable])
    h2 = {
        "raw_nominal_ville_nats": raw_ville,
        "raw_nominal_calibrator_nats": raw_calib,
        "median_k_all": float(np.median(k_total)),
        "median_certified_ville_all": float(np.median(certified_ville)),
        "median_certified_ville_flagged": float(np.median(certified_ville[flagged_mask])),
        "frac_flagged_debt_exceeds_ville": float(
            (k_total[flagged_mask] > raw_ville).mean()
        ),
        "frac_flagged_debt_exceeds_calibrator": float(
            (k_total[flagged_mask] > raw_calib).mean()
        ),
        "note": (
            "raw is a NOMINAL face-value anchor for a p<0.05 headline; "
            "COMPare provides no per-trial evidence, so this is an "
            "illustration of the discount magnitude, not a measured raw-vs-certified gap."
        ),
    }

    # ---- the corpus-level dashboard summary ------------------------------
    reports = [
        DashboardReport(
            raw_log_evidence=raw_ville,
            search_debt=t["k_total"],
            anticipation_debt=0.0,
            certified_log_evidence=raw_ville - t["k_total"],
            overlap_score=1.0,
            temporal_dimension=1.0,
        )
        for t in usable
    ]
    corpus = corpus_metrics(reports, alpha=0.05)

    # the mean of K per journal
    journals: dict[str, list[float]] = {}
    for t in usable:
        journals.setdefault(t["journal"], []).append(t["k_total"])
    journal_mean_k = {
        j: {"n": len(v), "mean_k": float(np.mean(v))}
        for j, v in sorted(journals.items(), key=lambda kv: -np.mean(kv[1]))
        if j
    }

    result = {
        "experiment": "compare_mini",
        "real_data": True,
        "provenance": {
            "source": "COMPare project public results table (Google Sheet "
            "1EgNcKJ_p4v7P0JNq5GSElKGvDX88z8QZN52n8C-yQAc), gviz CSV export",
            "citation": "Goldacre et al., Trials 2019;20:118, doi:10.1186/s13063-019-3173-2",
            "access_date": access_date(),
            "snapshot": "data/registered_vs_published_outcomes.csv",
            "n_rows": n_total_rows,
            "n_usable_trials": len(usable),
            "n_excluded_no_library": n_excluded,
        },
        "debt_summary": {
            "mean_k_total": float(np.mean(k_total)),
            "median_k_total": float(np.median(k_total)),
            "mean_k_supp": float(np.mean(k_supp)),
            "mean_k_add": float(np.mean(k_add)),
            "frac_zero_debt": float((k_total < 1e-9).mean()),
            "max_k_total": float(np.max(k_total)),
        },
        "H1_debt_and_letter_decision": h1,
        "H1_direction_check": {
            "spearman_k_vs_severity": float(rho_sev),
            "p_value": float(p_sev),
            "interpretation": "positive: more dropped+undeclared outcomes -> higher search debt",
        },
        "H2_certified_vs_nominal_raw": h2,
        "H3_temporal_dimension": {
            "status": "not computable",
            "reason": "The COMPare table has no stopping times, so the temporal "
            "dimension by stopping class is not computable from this corpus.",
        },
        "corpus_dashboard_metrics": corpus,
        "journal_mean_k": journal_mean_k,
    }
    OUT_PATH.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    res = main()
    print(json.dumps(res, indent=2))
