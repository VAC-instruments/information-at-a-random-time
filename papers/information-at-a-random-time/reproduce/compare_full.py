"""The search debt on registered clinical trials.

This script computes the reading of the paper's section "The search debt on 16,769 registered clinical trials" from the
public records of ClinicalTrials.gov. compare_mini.py computes the same search debt from the counts of the COMPare
project.

Corpus
------
The records are in results/registry_outcomes_2026-07-11.jsonl.gz, one JSON line per trial: the registration number, the
primary and secondary outcomes as first registered (version 0 of the record) and as posted with the results, the class
of the sponsor, the masking, the phase and the year of registration. They were read from the registry on 11 July 2026,
for 17,988 trials with a posted primary outcome, in the order in which the registry returns trials with results. A trial
is usable if its version 0 was retrieved and lists a primary outcome, which leaves 16,769.

With --acquire the script reads the registry anew. It pages through the trials with posted results, keeps each trial
with a posted primary outcome, and fetches version 0 of its record from the registry's history-of-changes endpoint. The
registry changes with time, so a new acquisition reads other trials. On 8 December 2026 the history endpoint refused
automated requests with HTTP status 403, and the script stops with a message when it does.

The script reads version 0 because the current record is no record of the original plan: it is later aligned with the
posted results. current_record_concordance.py measures this. On one page of 1,000 trials, read on 2026-12-03, the
current and the posted primary outcomes agree for every trial.

Search debt
-----------
Each outcome title becomes a set of tokens, less a list of stopwords, and two sets are compared by their Dice
coefficient. A registered outcome, primary or secondary, counts as reported when its best coefficient with the posted
outcomes is at least 0.5, and a posted outcome counts as undeclared when its best coefficient with the registered
outcomes is below 0.5. A trial has m_pre registered outcomes, n_rep reported ones and n_und undeclared ones. Its search
debt is that of a selection uniform over the reported outcomes, for an audit prior uniform over all the registered and
undeclared outcomes; for any other selection on the reported outcomes the mean debt is larger. It has two terms,
  K_supp = log((m_pre + 1) / (n_rep + 1/2)), the suppression debt, with the share of the reported outcomes smoothed, and
  K_add  = log((m_pre + n_und) / m_pre), the undeclared-search debt,
both from compute_search_debt of p_hacking_dashboard_eval.py, and K = K_supp + K_add. The matcher, its threshold, the
audit prior, the selection law and the smoothing are the modeling choices.

Readings
--------
  H1  K against the primary-switch flag. A trial is switched when its posted primary outcomes differ as a set from its
      registered primary outcomes, by the same matcher. The script reports the two medians, their difference with a
      bootstrap 95% interval and a permutation p-value, a Mann-Whitney test, and the rank correlation of K with the
      number of dropped and added primary outcomes. The flag and K are read from the same comparison, so this reading
      gives the size of a switch in nats and is not an independent classification.
  H2  K against the nominal evidence log 20 of a result "p < 0.05" that is taken at face value. The script reads no
      p-value per trial, so this reading illustrates the size of the debt only.
  H3  The dashboard's temporal dimension needs the stopping time of a trial. The records that the script reads have
      none, so it is not computed.
  The summary also has the readings at the matcher thresholds 0.4, 0.5 and 0.6, a comparison of the numbers of primary
  outcomes that uses no text match, and K with the switch rate by sponsor class, masking, phase and registration year.

Run from the folder of the README:

    python reproduce/compare_full.py
    python reproduce/compare_full.py --acquire --target-usable 15000

The first reads the stored records and writes reproduce/compare_full_results.json, whose copy in results/ is
full_scale_search_debt_ledger.json. The second needs network access and writes the new records to
reproduce/ct_cache.jsonl (about 20 MB), which a later run with --acquire reads. --target-usable 15000 stops after 18
pages of 1,000 trials, as many as the stored records have; the default is 10000.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import numpy as np
from scipy import stats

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
RECORDS_PATH = HERE.parent / "results" / "registry_outcomes_2026-07-11.jsonl.gz"
RECORDS_DATE = "2026-07-11"
CACHE_PATH = HERE / "ct_cache.jsonl"  # the records of a new acquisition
OUT_PATH = HERE / "compare_full_results.json"

API_STUDIES = "https://clinicaltrials.gov/api/v2/studies"
API_HISTORY = "https://clinicaltrials.gov/api/int/studies/{nct}/history/0"
UA = {"User-Agent": "phacking-dashboard-reproduction (clinical-trial outcome audit)"}

JEFFREYS = 0.5

_STOP = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "with",
    "by", "from", "is", "are", "as", "that", "this", "based", "measured",
    "assessment", "assessed", "using", "per", "over", "up", "was", "were",
    "number", "rate", "score", "change", "mean", "total", "study", "patients",
    "subjects", "participants", "baseline",
}


# ----------------------------------------------------------------------------
# text normalisation + matcher
# ----------------------------------------------------------------------------
def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _core_tokens(s: str) -> frozenset[str]:
    return frozenset(t for t in _norm(s).split() if t not in _STOP and len(t) > 1)


def _dice(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return 2 * inter / (len(a) + len(b))


def _best_match(x: frozenset[str], pool: list[frozenset[str]]) -> float:
    """The largest Dice coefficient of x with the token sets of a pool (1 for equal sets)."""
    if not pool:
        return 0.0
    return max(_dice(x, p) for p in pool)


# ----------------------------------------------------------------------------
# acquisition
# ----------------------------------------------------------------------------
def _get_json(url: str, tries: int = 4, backoff: float = 0.8):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.load(r)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403):
                raise  # the service refuses the request, and a repeat will not change that
            last = e
            time.sleep(backoff * (2 ** k))
    raise last  # type: ignore[misc]


_STUDY_FIELDS = ",".join(
    [
        "protocolSection.identificationModule",
        "protocolSection.outcomesModule",
        "protocolSection.sponsorCollaboratorsModule",
        "protocolSection.designModule",
        "protocolSection.statusModule",
        "resultsSection.outcomeMeasuresModule",
    ]
)


def _iter_result_pages(page_size: int = 1000, max_pages: int = 30):
    token = None
    for _ in range(max_pages):
        params = {
            "query.term": "AREA[HasResults]true",
            "pageSize": str(page_size),
            "fields": _STUDY_FIELDS,
            "format": "json",
        }
        if token:
            params["pageToken"] = token
        url = API_STUDIES + "?" + urllib.parse.urlencode(params)
        d = _get_json(url)
        yield d.get("studies", [])
        token = d.get("nextPageToken")
        if not token:
            break


def _extract_posted(study: dict) -> dict | None:
    ps = study.get("protocolSection", {})
    nct = ps.get("identificationModule", {}).get("nctId")
    if not nct:
        return None
    oms = (
        study.get("resultsSection", {})
        .get("outcomeMeasuresModule", {})
        .get("outcomeMeasures", [])
    )
    post_pri = [o.get("title", "") for o in oms if o.get("type") == "PRIMARY"]
    post_sec = [o.get("title", "") for o in oms if o.get("type") == "SECONDARY"]
    if not post_pri:
        return None
    sp = ps.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {})
    dm = ps.get("designModule", {})
    masking = (
        dm.get("designInfo", {}).get("maskingInfo", {}).get("masking", "UNKNOWN")
    )
    phases = dm.get("phases", []) or ["NA"]
    st = ps.get("statusModule", {})
    first_post = st.get("studyFirstPostDateStruct", {}).get("date", "")
    year = None
    m = re.match(r"(\d{4})", first_post)
    if m:
        year = int(m.group(1))
    return {
        "nct": nct,
        "post_pri": post_pri,
        "post_sec": post_sec,
        "sponsor_class": sp.get("class", "UNKNOWN"),
        "masking": masking,
        "phase": phases[-1],
        "year": year,
    }


def _fetch_original_outcomes(nct: str) -> dict:
    """Version-0 (original registration) primary + secondary outcome measures."""
    try:
        h = _get_json(API_HISTORY.format(nct=nct))
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise SystemExit(f"The registry's history endpoint refused the request for {nct} (HTTP status {e.code}). "
                             "Run without --acquire to use the stored records.") from e
        return {"nct": nct, "ok": False}
    except Exception:
        return {"nct": nct, "ok": False}
    om = (
        h.get("study", {})
        .get("protocolSection", {})
        .get("outcomesModule", {})
    )
    reg_pri = [o["measure"] for o in om.get("primaryOutcomes", []) if o.get("measure")]
    reg_sec = [o["measure"] for o in om.get("secondaryOutcomes", []) if o.get("measure")]
    return {"nct": nct, "ok": True, "reg_pri": reg_pri, "reg_sec": reg_sec}


def stored_records() -> list[dict]:
    """The records of 11 July 2026, in the order in which they were read."""
    with gzip.open(RECORDS_PATH, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def acquire(target_usable: int, max_pages: int, workers: int) -> list[dict]:
    """Page the results API, then fetch version-0 outcomes for each trial with
    posted primaries.  Returns the merged per-trial records.  Cached to disk."""
    if CACHE_PATH.exists():
        recs = [json.loads(ln) for ln in CACHE_PATH.read_text().splitlines() if ln.strip()]
        usable = [r for r in recs if r.get("reg_pri") and r.get("post_pri")]
        if len(usable) >= target_usable:
            print(f"[cache] {len(recs)} records, {len(usable)} usable -> reuse", flush=True)
            return recs
        print(f"[cache] {len(usable)} usable < target {target_usable}; re-acquiring", flush=True)

    # 1. page the studies API for posted records
    posted: list[dict] = []
    t0 = time.time()
    for pg, studies in enumerate(_iter_result_pages(max_pages=max_pages)):
        for s in studies:
            e = _extract_posted(s)
            if e:
                posted.append(e)
        print(f"[page {pg}] posted-primary trials so far: {len(posted)} "
              f"({time.time()-t0:.0f}s)", flush=True)
        # some trials have no retrievable version 0, or no primary outcome in it, so more
        # trials are pulled than the target asks for
        if len(posted) >= int(target_usable / 0.9) + 800:
            break

    # 2. fetch version-0 original outcomes in parallel
    print(f"[history] fetching v0 outcomes for {len(posted)} trials "
          f"({workers} workers)...", flush=True)
    by_nct = {p["nct"]: p for p in posted}
    _fetch_original_outcomes(posted[0]["nct"])  # stops here if the endpoint refuses the request
    recs: list[dict] = []
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_original_outcomes, p["nct"]): p["nct"] for p in posted}
        for fut in as_completed(futs):
            o = fut.result()
            done += 1
            base = dict(by_nct[o["nct"]])
            if o.get("ok"):
                base["reg_pri"] = o["reg_pri"]
                base["reg_sec"] = o["reg_sec"]
            recs.append(base)
            if done % 1000 == 0:
                usbl = sum(1 for r in recs if r.get("reg_pri") and r.get("post_pri"))
                print(f"[history] {done}/{len(posted)} fetched, {usbl} usable "
                      f"({time.time()-t0:.0f}s)", flush=True)

    with CACHE_PATH.open("w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    usbl = sum(1 for r in recs if r.get("reg_pri") and r.get("post_pri"))
    print(f"[history] done: {len(recs)} records, {usbl} usable, "
          f"cached to {CACHE_PATH.name} ({time.time()-t0:.0f}s)", flush=True)
    return recs


# ----------------------------------------------------------------------------
# the search debt of a trial
# ----------------------------------------------------------------------------
def trial_search_debt(rec: dict, thr: float = 0.5) -> dict:
    reg_pri = [_core_tokens(x) for x in rec["reg_pri"]]
    reg_sec = [_core_tokens(x) for x in rec.get("reg_sec", [])]
    post_pri = [_core_tokens(x) for x in rec["post_pri"]]
    post_sec = [_core_tokens(x) for x in rec.get("post_sec", [])]
    reg_all = reg_pri + reg_sec
    post_all = post_pri + post_sec

    m_pre = len(reg_all)
    # prespecified outcomes that appear in the posted set (any type)
    n_rep = sum(1 for r in reg_all if _best_match(r, post_all) >= thr)
    # posted outcomes that match no registered outcome
    n_undeclared = sum(1 for p in post_all if _best_match(p, reg_all) < thr)

    # --- K_supp: the registered outcomes that are not reported -------------
    rep_s = n_rep + JEFFREYS
    tot_s = m_pre + 2 * JEFFREYS
    pi_supp = np.array([rep_s / tot_s, 1.0 - rep_s / tot_s])
    k_supp = compute_search_debt(0, pi_supp, np.array([1.0, 0.0]))
    # --- K_add: the posted outcomes that were not registered ---------------
    menu = m_pre + n_undeclared
    pi_share = m_pre / menu if menu > 0 else 1.0
    pi_add = np.array([pi_share, 1.0 - pi_share])
    k_add = compute_search_debt(0, pi_add, np.array([1.0, 0.0]))

    # --- the primary-switch flag -------------------------------------------
    dropped_pri = sum(1 for r in reg_pri if _best_match(r, post_pri) < thr)
    added_pri = sum(1 for p in post_pri if _best_match(p, reg_pri) < thr)
    # of the added primaries, how many were originally registered SECONDARY?
    promoted_pri = sum(
        1
        for p in post_pri
        if _best_match(p, reg_pri) < thr and _best_match(p, reg_sec) >= thr
    )
    switched = bool(dropped_pri > 0 or added_pri > 0)

    return {
        "k_supp": float(k_supp),
        "k_add": float(k_add),
        "k_total": float(k_supp + k_add),
        "m_pre": m_pre,
        "n_rep": n_rep,
        "n_undeclared": n_undeclared,
        "n_reg_pri": len(reg_pri),
        "n_post_pri": len(post_pri),
        "dropped_pri": dropped_pri,
        "added_pri": added_pri,
        "promoted_pri": promoted_pri,
        "switched": switched,
        "pri_count_delta": len(post_pri) - len(reg_pri),  # matcher-independent
    }


def bootstrap_median_diff(a, b, n_boot=10_000, seed=42) -> dict:
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    obs = float(np.median(a) - np.median(b))
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = np.median(rng.choice(a, len(a), True)) - np.median(
            rng.choice(b, len(b), True)
        )
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    pooled = np.concatenate([a, b])
    na = len(a)
    perm = np.empty(n_boot)
    for i in range(n_boot):
        rng.shuffle(pooled)
        perm[i] = np.median(pooled[:na]) - np.median(pooled[na:])
    return {
        "obs_median_diff": obs,
        "ci95": [float(lo), float(hi)],
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "perm_p_value": float((np.abs(perm) >= abs(obs)).mean()),
    }


def _strat(usable: list[dict], key: str) -> dict:
    groups: dict[str, list[float]] = {}
    sw: dict[str, list[int]] = {}
    for t in usable:
        g = str(t.get(key))
        groups.setdefault(g, []).append(t["k_total"])
        sw.setdefault(g, []).append(1 if t["switched"] else 0)
    out = {}
    for g, ks in sorted(groups.items(), key=lambda kv: -np.mean(kv[1])):
        if len(ks) < 30:
            continue
        out[g] = {
            "n": len(ks),
            "mean_k": float(np.mean(ks)),
            "median_k": float(np.median(ks)),
            "switch_rate": float(np.mean(sw[g])),
        }
    # Kruskal-Wallis across the retained groups (>=2)
    arrs = [np.asarray(groups[g], float) for g in out]
    kw = None
    if len(arrs) >= 2:
        H, p = stats.kruskal(*arrs)
        kw = {"H": float(H), "p_value": float(p), "n_groups": len(arrs)}
    return {"groups": out, "kruskal_wallis": kw}


# ----------------------------------------------------------------------------
def main() -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--acquire", action="store_true", help="read the registry anew instead of the stored records")
    ap.add_argument("--target-usable", type=int, default=10000, help="with --acquire: the number of usable trials")
    ap.add_argument("--max-pages", type=int, default=30, help="with --acquire: the largest number of pages")
    ap.add_argument("--workers", type=int, default=10, help="with --acquire: the number of parallel requests")
    args = ap.parse_args()

    if args.acquire:
        recs = acquire(args.target_usable, args.max_pages, args.workers)
        access_date = date.fromtimestamp(CACHE_PATH.stat().st_mtime).isoformat()
        snapshot = "reproduce/ct_cache.jsonl"
    else:
        recs = stored_records()
        access_date = RECORDS_DATE
        snapshot = "results/registry_outcomes_2026-07-11.jsonl.gz"
    usable = [r for r in recs if r.get("reg_pri") and r.get("post_pri")]
    n_pull = len(recs)
    n_usable = len(usable)

    # the search debt at the default threshold
    THR = 0.5
    for t in usable:
        t.update(trial_search_debt(t, thr=THR))

    k_total = np.array([t["k_total"] for t in usable])
    k_supp = np.array([t["k_supp"] for t in usable])
    k_add = np.array([t["k_add"] for t in usable])
    switched_mask = np.array([t["switched"] for t in usable])

    # ---- H1: K against the primary-switch flag ----------------------------
    kf = k_total[switched_mask]
    kn = k_total[~switched_mask]
    h1 = bootstrap_median_diff(kf, kn)
    # Mann-Whitney test
    U, p_mw = stats.mannwhitneyu(kf, kn, alternative="greater")
    # rank-biserial effect size
    rbc = 2 * U / (len(kf) * len(kn)) - 1
    h1.update(
        {
            "n_switched": int(len(kf)),
            "n_concordant": int(len(kn)),
            "median_k_switched": float(np.median(kf)),
            "median_k_concordant": float(np.median(kn)),
            "mean_k_switched": float(np.mean(kf)),
            "mean_k_concordant": float(np.mean(kn)),
            "mannwhitney_U": float(U),
            "mannwhitney_p_greater": float(p_mw),
            "rank_biserial_effect": float(rbc),
        }
    )

    severity = np.array([t["dropped_pri"] + t["added_pri"] for t in usable])
    rho_sev, p_sev = stats.spearmanr(k_total, severity)

    # ---- the readings at three matcher thresholds ------------------------
    sens = {}
    for thr in (0.4, 0.5, 0.6):
        sw = 0
        ks = []
        for t in usable:
            led = trial_search_debt(t, thr=thr)
            sw += 1 if led["switched"] else 0
            ks.append(led["k_total"])
        sens[f"thr_{thr}"] = {
            "switch_rate": float(sw / n_usable),
            "median_k": float(np.median(ks)),
            "mean_k": float(np.mean(ks)),
        }
    # the numbers of primary outcomes, with no text match
    delta = np.array([t["pri_count_delta"] for t in usable])
    count_signal = {
        "frac_posted_more_primaries": float((delta > 0).mean()),
        "frac_posted_fewer_primaries": float((delta < 0).mean()),
        "frac_equal_primary_count": float((delta == 0).mean()),
        "mean_primary_count_delta": float(delta.mean()),
        "note": "compares the number of posted primary outcomes with the number of "
        "originally registered ones, with no text match",
    }

    # ---- H2: K against a nominal level of evidence, as in compare_mini.py --
    raw_ville = math.log(1.0 / 0.05)
    raw_calib = math.log(_p_to_e(0.05))
    certified_ville = raw_ville - k_total
    h2 = {
        "raw_nominal_ville_nats": raw_ville,
        "raw_nominal_calibrator_nats": raw_calib,
        "median_k_all": float(np.median(k_total)),
        "median_certified_ville_all": float(np.median(certified_ville)),
        "median_certified_ville_switched": float(np.median(certified_ville[switched_mask])),
        "frac_switched_debt_exceeds_ville": float((k_total[switched_mask] > raw_ville).mean()),
        "frac_switched_debt_exceeds_calibrator": float((k_total[switched_mask] > raw_calib).mean()),
        "note": "raw is a NOMINAL face-value anchor for a p<0.05 headline; the "
        "script reads no per-trial p-values, so this illustrates the discount "
        "magnitude, not a measured raw-vs-certified gap.",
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

    # ---- by characteristics of the trial ---------------------------------
    strat = {
        "sponsor_class": _strat(usable, "sponsor_class"),
        "masking": _strat(usable, "masking"),
        "phase": _strat(usable, "phase"),
        "year": _strat(usable, "year"),
    }

    result = {
        "experiment": "compare_full",
        "real_data": True,
        "method": (
            "Both sides of the comparison are from the registry's own records: the "
            "outcomes as first registered (version 0, from the history-of-changes "
            "endpoint) and the outcomes of the posted results. The audit prior is "
            "uniform over the registered and the undeclared outcomes, and the selection "
            "is uniform over the reported ones."
        ),
        "provenance": {
            "source": "ClinicalTrials.gov v2 API (AREA[HasResults]true) + internal "
            "history-of-changes endpoint (/api/int/studies/{nct}/history/0)",
            "citation": "ClinicalTrials.gov, U.S. National Library of Medicine. "
            "Method after Goldacre et al. COMPare, Trials 2019;20:118.",
            "access_date": access_date,
            "snapshot": snapshot,
            "n_pulled_with_posted_primaries": n_pull,
            "n_usable_orig_and_posted": n_usable,
            "usable_definition": ">=1 original (v0) registered primary AND >=1 "
            "posted-results primary outcome",
            "matcher": "stopword-stripped token Dice, default threshold 0.5",
        },
        "debt_summary": {
            "mean_k_total": float(np.mean(k_total)),
            "median_k_total": float(np.median(k_total)),
            "mean_k_supp": float(np.mean(k_supp)),
            "mean_k_add": float(np.mean(k_add)),
            "frac_positive_debt": float((k_total > 1e-6).mean()),
            "frac_switched": float(switched_mask.mean()),
            "mean_promoted_primaries": float(np.mean([t["promoted_pri"] for t in usable])),
            "max_k_total": float(np.max(k_total)),
            "p90_k_total": float(np.percentile(k_total, 90)),
        },
        "H1_debt_and_switch_flag": h1,
        "H1_direction_check": {
            "spearman_k_vs_primary_severity": float(rho_sev),
            "p_value": float(p_sev),
            "interpretation": "positive: more dropped+added primaries -> higher K",
        },
        "matcher_threshold_sensitivity": sens,
        "matcher_independent_count_signal": count_signal,
        "H2_certified_vs_nominal_raw": h2,
        "H3_temporal_dimension": {
            "status": "not computable",
            "reason": "The outcome records that the script reads have no stopping "
            "times, so the temporal dimension by stopping class is not computable "
            "from this corpus.",
        },
        "corpus_dashboard_metrics": corpus,
        "stratifications": strat,
    }
    OUT_PATH.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    res = main()
    # compact console summary
    p = res["provenance"]
    h1 = res["H1_debt_and_switch_flag"]
    print(json.dumps({
        "n_usable": p["n_usable_orig_and_posted"],
        "frac_switched": res["debt_summary"]["frac_switched"],
        "median_k": res["debt_summary"]["median_k_total"],
        "H1_median_diff": h1["obs_median_diff"],
        "H1_ci95": h1["ci95"],
        "H1_perm_p": h1["perm_p_value"],
        "H1_mannwhitney_p": h1["mannwhitney_p_greater"],
        "H1_rank_biserial": h1["rank_biserial_effect"],
        "H1_direction_rho": res["H1_direction_check"]["spearman_k_vs_primary_severity"],
    }, indent=2))
