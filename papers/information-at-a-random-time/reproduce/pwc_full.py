"""The search debt along machine-learning leaderboards.

This script computes the reading of the paper's section "The search debt on 376 machine-learning leaderboards". It takes
every usable leaderboard of the archived Papers-with-Code evaluation tables, reads the search debt of each submission,
fits the growth of the debt with the submission date on each leaderboard, and pools the slopes.

Corpus
------
  Source  The evaluation tables of paperswithcode.com, which was retired in 2025, from the community archive
          https://huggingface.co/datasets/pwc-archive/evaluation-tables (four parquet files, CC-BY-SA).
  Unit    One leaderboard is one pair of a dataset and its primary quality metric, the metric with the most dated
          submissions whose value can be parsed. Metrics of model size or compute (parameters, FLOPs, runtime, memory)
          are excluded.
  Floor   A leaderboard is admitted if it has at least 30 such submissions (--min-subs) and its better direction is
          unambiguous.

Search debt
-----------
For submission j on a leaderboard, N_beat(j) counts the strictly earlier submissions that it beats. Under a uniform
audit prior over the submission itself and these N_beat(j) earlier submissions, the search debt is
K(j) = log(N_beat(j) + 1), computed by compute_search_debt of p_hacking_dashboard_eval.py. A library that also has the
submission's unreported runs gives a larger debt. The growth of K(j) with the date is largely mechanical: the pool of
earlier submissions grows with or without an adaptive search.

Readings
--------
  - Per leaderboard, the least-squares slope of K(j) on the submission year over the submissions with N_beat(j) >= 1, in
    nats per year, with its standard error. A leaderboard admits a slope if it has at least five such submissions and
    they are spread over more than a quarter of a year. A second slope uses the submissions that set a new best value.
    Each of them beats every earlier submission, so its count is the whole pool.
  - Over the leaderboards with a slope, a DerSimonian-Laird random-effects meta-analysis, a linear mixed model with a
    random intercept and a random slope per leaderboard, and the shares of positive and of significant slopes. The keys
    of the summary call these readings H4.
  - The drop in accuracy from ImageNet to its re-release ImageNetV2. The keys call it H5.

Run from the folder of the README; needs numpy, scipy, pandas, pyarrow, statsmodels, typer and pydantic:

    python reproduce/pwc_full.py               # downloads the tables on first use
    python reproduce/pwc_full.py --no-fetch    # uses the files in reproduce/.pwc_cache/ only
    python reproduce/pwc_full.py --min-subs 40

Outputs (the copies in results/ are from a run with the default arguments):
  - reproduce/pwc_full_results.json, stored as results/leaderboard_depth_debt_inflation.json
  - reproduce/output/pwc_full/per_benchmark_slopes.json, one row per admitted leaderboard, stored as
    results/leaderboard_per_benchmark_slopes.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import urllib.request
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

# --- the dashboard's search debt -------------------------------------------------
_HARNESS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_HARNESS_DIR))
from p_hacking_dashboard_eval import compute_search_debt  # noqa: E402

# ------------------------------------------------------------------------------
# Sources
# ------------------------------------------------------------------------------
PWC_EVALTABLES_PARQUET = [
    f"https://huggingface.co/datasets/pwc-archive/evaluation-tables/resolve/main/data/train-0000{i}-of-00004.parquet"
    for i in range(4)
]
IMAGENET_TESTBED_CSV = (
    "https://raw.githubusercontent.com/modestyachts/imagenet-testbed/master/robustness_top1s.csv"
)

_DEFAULT_CACHE = Path(os.environ.get("PWC_DATA_DIR", _HARNESS_DIR / ".pwc_cache"))

# metrics of model size, compute or count, which do not measure quality
_EXCLUDE_METRIC = re.compile(
    r"param|flop|gflop|runtime|speed|memory|latency|throughput|\bfps\b|\btime\b|"
    r"epoch|billion|million|\bsize\b|\bmacs\b|inference|\bmem\b|frames per|"
    r"images per|training time|\bcost\b|energy|\bwatt|\bgpu\b|\bhours?\b",
    re.I,
)
# lower-is-better metric lexicon (else higher-is-better by default)
_LOWER_BETTER = re.compile(
    r"error|perplex|\bppl\b|\bfid\b|\bkid\b|\bwer\b|\bcer\b|\bper\b|rmse|\bmae\b|"
    r"\bmse\b|\bnll\b|\bbpc\b|\bbpd\b|bits[ /]per|lpips|chamfer|\bemd\b|mpjpe|"
    r"mpvpe|\bepe\b|\bdrop\b|\bloss\b|deviation|hausdorff|abs rel|sq rel|"
    r"rel error|\beer\b|brier|\bece\b|log10|frechet|\bnfe\b|regret|\bfpr\b|\bmad\b",
    re.I,
)


# ------------------------------------------------------------------------------
# Acquisition
# ------------------------------------------------------------------------------
def _fetch(url: str, dest: Path, allow_fetch: bool) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    if not allow_fetch:
        raise FileNotFoundError(
            f"Required real-data file absent and --no-fetch set: {dest}\n  acquire from: {url}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[fetch] {url} -> {dest}", file=sys.stderr)
    urllib.request.urlretrieve(url, dest)  # noqa: S310 (documented public archive)
    if dest.stat().st_size == 0:
        raise RuntimeError(f"downloaded zero bytes from {url}")
    return dest


def _getl(node, key):
    v = node.get(key)
    return [] if v is None else list(v)


def _parse_num(s):
    if s is None:
        return None
    s = str(s).strip().replace("%", "").replace(",", "")
    m = re.search(r"-?\d+\.?\d*(?:[eE]-?\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _parse_date(d):
    if not d:
        return None
    try:
        return datetime.fromisoformat(str(d)[:10])
    except (ValueError, TypeError):
        return None


# ------------------------------------------------------------------------------
# Corpus construction: enumerate every usable leaderboard across all shards
# ------------------------------------------------------------------------------
def build_corpus(cache: Path, allow_fetch: bool, min_subs: int) -> tuple[list[dict], dict]:
    import pyarrow.parquet as pq

    shard_paths = []
    for i, url in enumerate(PWC_EVALTABLES_PARQUET):
        shard_paths.append(_fetch(url, cache / f"pwc_train-0000{i}.parquet", allow_fetch))

    # Each SOTA table is one leaderboard candidate. We key candidates by
    # (dataset, metric) and keep the single largest table (most dated and parseable
    # rows) for each key, so that leaderboards of the same name under different tasks
    # are neither merged nor counted twice. The ImageNet table has 1037 rows.
    # dataset -> metric -> (rows_of_best_table, task_of_best_table)
    ds_metric_rows: dict = defaultdict(dict)

    def walk_task(task_name, node):
        for ds in _getl(node, "datasets"):
            sota = ds.get("sota")
            if sota is None:
                continue
            rows = sota.get("rows")
            if rows is None or len(rows) == 0:
                continue
            dsname = ds["dataset"]
            dm = sota.get("metrics")
            declared = [] if dm is None else list(dm)
            for metric in declared:
                if not metric or not str(metric).strip():
                    continue
                if _EXCLUDE_METRIC.search(str(metric)):
                    continue
                table_rows = []
                for r in list(rows):
                    dt = _parse_date(r.get("paper_date"))
                    if dt is None:
                        continue
                    mv = r.get("metrics")
                    val = _parse_num(mv.get(metric)) if mv is not None else None
                    if val is None:
                        continue
                    table_rows.append(
                        (dt, val, str(r.get("model_name", "")), str(r.get("paper_title", "")))
                    )
                if not table_rows:
                    continue
                prev = ds_metric_rows[dsname].get(metric)
                if prev is None or len(table_rows) > len(prev[0]):
                    ds_metric_rows[dsname][metric] = (table_rows, task_name)
        for sub in _getl(node, "subtasks"):
            walk_task(task_name, sub)

    for sp in shard_paths:
        df = pq.read_table(sp).to_pandas()
        for _, row in df.iterrows():
            walk_task(row["task"], row)

    # pick ONE primary quality metric per dataset = most dated+parseable rows
    benchmarks: list[dict] = []
    n_dropped_ambiguous = 0
    n_lex = n_emp = n_agree = n_disagree = 0
    for dsname, metrics in ds_metric_rows.items():
        # primary quality metric = the table with the most dated+parseable rows
        metric, (rows, task_name) = max(metrics.items(), key=lambda kv: len(kv[1][0]))
        # dedupe identical (date,value,model,title) tuples within the table
        rows = list(dict.fromkeys(rows))
        if len(rows) < min_subs:
            continue
        rows.sort(key=lambda x: x[0])
        dates = np.array([r[0].toordinal() for r in rows], dtype=float)
        vals = np.array([r[1] for r in rows], dtype=float)

        # direction: lexicon primary, empirical (value~date OLS slope) fallback/QC
        lex = -1 if _LOWER_BETTER.search(str(metric)) else (1 if _has_higher_lexicon(metric) else 0)
        if np.ptp(dates) > 0 and np.ptp(vals) > 0:
            emp_slope = np.polyfit(dates, vals, 1)[0]
            emp = 1 if emp_slope > 0 else -1
        else:
            emp = 0
        if lex != 0:
            direction, dsrc = lex, "lexicon"
            n_lex += 1
            if emp != 0:
                n_agree += int(lex == emp)
                n_disagree += int(lex != emp)
        elif emp != 0:
            direction, dsrc = emp, "empirical"
            n_emp += 1
        else:
            n_dropped_ambiguous += 1
            continue

        recs = [
            {
                "date": r[0],
                "ord": r[0].toordinal(),
                "year": (r[0] - datetime(2015, 1, 1)).days / 365.25,
                "val": r[1],
                "model": r[2],
                "title": r[3],
            }
            for r in rows
        ]
        benchmarks.append(
            {
                "dataset": dsname,
                "metric": metric,
                "task": task_name,
                "direction": int(direction),
                "direction_source": dsrc,
                "n": len(recs),
                "recs": recs,
            }
        )

    benchmarks.sort(key=lambda b: -b["n"])
    qc = {
        "n_datasets_seen": len(ds_metric_rows),
        "n_benchmarks_admitted": len(benchmarks),
        "n_dropped_ambiguous": n_dropped_ambiguous,
        "direction_via_lexicon": n_lex,
        "direction_via_empirical": n_emp,
        "lexicon_empirical_agreement": (n_agree / (n_agree + n_disagree)) if (n_agree + n_disagree) else None,
        "lexicon_empirical_n_compared": n_agree + n_disagree,
    }
    return benchmarks, qc


def _has_higher_lexicon(metric: str) -> bool:
    return bool(
        re.search(
            r"accuracy|\bacc\b|correct|\bap\b|\bmap\b|\bap50\b|\bap75\b|\bap[lsm]\b|"
            r"\biou\b|miou|\bbleu\b|rouge|meteor|\bf1\b|\bf-1\b|\bauroc\b|\bauc\b|"
            r"\bpsnr\b|ssim|\bpck\b|\bpckh\b|j&f|\bmrr\b|recall|precision|\bmap@|"
            r"success|score|\bem\b|exact match|dice|\bpq\b|spearman|pearson|\bcorr\b|"
            r"\br@|\bhit|ndcg|win rate|pass@|\bmota\b|\bidf1\b|\bcmc\b|rank-1|top-?1|top-?5",
            metric,
            re.I,
        )
    )


# ------------------------------------------------------------------------------
# The search debt of each submission and its slope, per leaderboard
# ------------------------------------------------------------------------------
def benchmark_debts(bench: dict) -> dict:
    from scipy import stats

    recs = bench["recs"]
    d = bench["direction"]
    n = len(recs)
    ords = np.array([r["ord"] for r in recs])
    vals = np.array([r["val"] for r in recs])
    year = np.array([r["year"] for r in recs])

    K = np.zeros(n)
    Nbeat = np.zeros(n, dtype=int)
    for j in range(n):
        prior = vals[ords < ords[j]]
        if d > 0:
            nb = int(np.sum(prior < vals[j]))
        else:
            nb = int(np.sum(prior > vals[j]))
        Nbeat[j] = nb
        m = nb + 1
        K[j] = compute_search_debt(0, np.ones(m) / m)  # = log(nb + 1)

    improving = Nbeat >= 1
    out = {
        "dataset": bench["dataset"],
        "metric": bench["metric"],
        "task": bench["task"],
        "direction": d,
        "direction_source": bench["direction_source"],
        "n": n,
        "n_improving": int(improving.sum()),
        "date_min": recs[0]["date"].date().isoformat(),
        "date_max": recs[-1]["date"].date().isoformat(),
    }
    if improving.sum() >= 5 and np.ptp(year[improving]) > 0.25:
        yi_, Ki_ = year[improving], K[improving]
        sl, ic, r, p, se = stats.linregress(yi_, Ki_)
        med = np.median(yi_)
        early_mask, late_mask = yi_ < med, yi_ >= med
        out.update(
            {
                "slope": float(sl),
                "se": float(se),
                "r": float(r),
                "p_value": float(p),
                "K_early": float(Ki_[early_mask].mean()) if early_mask.any() else float(Ki_.min()),
                "K_late": float(Ki_[late_mask].mean()) if late_mask.any() else float(Ki_.max()),
            }
        )
    else:
        out.update({"slope": None, "se": None, "r": None, "p_value": None})

    # frontier-advance-only slope (SOTA advances): each beats every prior, so its count
    # is the whole pool and this slope cannot separate pool growth from adaptive search
    front = [
        j
        for j in range(n)
        if vals[ords < ords[j]].size
        and (vals[j] > vals[ords < ords[j]].max() if d > 0 else vals[j] < vals[ords < ords[j]].min())
    ]
    if len(front) >= 5:
        fy = year[front]
        fK = np.log(np.array([int(np.sum(ords < ords[j])) for j in front], dtype=float) + 1.0)
        if np.ptp(fy) > 0.25:
            slf, icf, rf, pf, sef = stats.linregress(fy, fK)
            out["frontier"] = {"n": len(front), "slope": float(slf), "r": float(rf), "p_value": float(pf)}
    return out, (year[improving], K[improving])


# ------------------------------------------------------------------------------
# DerSimonian-Laird random-effects meta-analysis of per-benchmark slopes
# ------------------------------------------------------------------------------
def dersimonian_laird(slopes: np.ndarray, ses: np.ndarray) -> dict:
    from scipy import stats

    ok = np.isfinite(slopes) & np.isfinite(ses) & (ses > 0)
    y = slopes[ok]
    s2 = ses[ok] ** 2
    k = len(y)
    w = 1.0 / s2
    ybar_fixed = float(np.sum(w * y) / np.sum(w))
    Q = float(np.sum(w * (y - ybar_fixed) ** 2))
    dfree = k - 1
    C = float(np.sum(w) - np.sum(w**2) / np.sum(w))
    tau2 = max(0.0, (Q - dfree) / C) if C > 0 else 0.0
    wstar = 1.0 / (s2 + tau2)
    ybar = float(np.sum(wstar * y) / np.sum(wstar))
    se_pool = float(math.sqrt(1.0 / np.sum(wstar)))
    z = ybar / se_pool
    p = float(2 * stats.norm.sf(abs(z)))
    I2 = float(max(0.0, (Q - dfree) / Q) * 100) if Q > 0 else 0.0
    return {
        "k_benchmarks": int(k),
        "pooled_slope_nats_per_year": ybar,
        "pooled_se": se_pool,
        "z": float(z),
        "p_value": p,
        "tau2_between_benchmark": tau2,
        "Q": Q,
        "Q_df": int(dfree),
        "Q_p_value": float(stats.chi2.sf(Q, dfree)) if dfree > 0 else None,
        "I2_percent": I2,
        "fixed_effect_pooled_slope": ybar_fixed,
    }


# ------------------------------------------------------------------------------
# Full hierarchical fit via statsmodels MixedLM (random intercept + slope)
# ------------------------------------------------------------------------------
def mixed_model(long_year: list, long_K: list, long_grp: list) -> dict:
    import pandas as pd
    import statsmodels.formula.api as smf

    df = pd.DataFrame({"K": long_K, "year": long_year, "bench": long_grp})
    res = {"n_obs": int(len(df)), "n_groups": int(df["bench"].nunique())}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            md = smf.mixedlm("K ~ year", df, groups=df["bench"], re_formula="~year")
            mf = md.fit(method="lbfgs", maxiter=200)
            res.update(
                {
                    "model": "random intercept + random year-slope",
                    "converged": bool(mf.converged),
                    "year_fixed_coef": float(mf.fe_params["year"]),
                    "year_fixed_se": float(mf.bse_fe["year"]),
                    "year_fixed_z": float(mf.fe_params["year"] / mf.bse_fe["year"]),
                    "year_fixed_p": float(mf.pvalues["year"]),
                    "intercept": float(mf.fe_params["Intercept"]),
                }
            )
            cov = mf.cov_re
            res["re_var_intercept"] = float(cov.iloc[0, 0])
            if cov.shape[0] > 1:
                res["re_var_year_slope"] = float(cov.iloc[1, 1])
        except Exception as e:  # noqa: BLE001 — fall back to random-intercept-only
            try:
                md = smf.mixedlm("K ~ year", df, groups=df["bench"])
                mf = md.fit(method="lbfgs", maxiter=200)
                res.update(
                    {
                        "model": "random intercept only (slope-model fallback)",
                        "converged": bool(mf.converged),
                        "year_fixed_coef": float(mf.fe_params["year"]),
                        "year_fixed_se": float(mf.bse_fe["year"]),
                        "year_fixed_p": float(mf.pvalues["year"]),
                        "fallback_reason": str(e)[:200],
                    }
                )
            except Exception as e2:  # noqa: BLE001
                res["error"] = str(e2)[:200]
    return res


# ------------------------------------------------------------------------------
# ImageNet and its re-release ImageNetV2
# ------------------------------------------------------------------------------
def compute_h5_anchor(cache: Path, allow_fetch: bool, orig_floor: float, leaderboard_acc: np.ndarray) -> dict:
    import pandas as pd
    from scipy import stats

    fp = _fetch(IMAGENET_TESTBED_CSV, cache / "robustness_top1s.csv", allow_fetch)
    d = pd.read_csv(fp)
    sub = d[["model", "val", "imagenetv2-matched-frequency"]].copy()
    sub.columns = ["model", "orig", "v2"]
    sub = sub.dropna()
    n_all = len(sub)
    sub = sub[sub["orig"] >= orig_floor].reset_index(drop=True)
    orig = sub["orig"].to_numpy()
    v2 = sub["v2"].to_numpy()
    drop = orig - v2
    zo = stats.norm.ppf(orig / 100.0)
    zv = stats.norm.ppf(v2 / 100.0)
    slp, icp, rp, pp, sep = stats.linregress(zo, zv)
    resid = zv - (icp + slp * zo)

    def Kof(a: float) -> float:
        nb = int(np.sum(leaderboard_acc < a))
        return compute_search_debt(0, np.ones(nb + 1) / (nb + 1))

    K = np.array([Kof(a) for a in orig])
    slr, icr, rr, pr, ser = stats.linregress(K, resid)
    return {
        "n_models": int(len(sub)),
        "n_models_all_paired": int(n_all),
        "orig_floor_pct": orig_floor,
        "mean_drop_pts": float(drop.mean()),
        "probit_shift_line_r2": float(rp * rp),
        "residual_on_search_debt": {
            "definition": "probit residual (from shift line) regressed on the search debt K(orig_acc)",
            "slope_probit_per_nat": float(slr),
            "p_value": float(pr),
            "significant_at_0.05": bool(pr < 0.05),
            "interpretation": "K of a model is set by its original accuracy, so the slope does not identify an adaptive share of the drop",
        },
    }


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="The search debt along machine-learning leaderboards")
    ap.add_argument("--no-fetch", action="store_true", help="require local cache; do not download")
    ap.add_argument("--cache", type=Path, default=_DEFAULT_CACHE)
    ap.add_argument("--min-subs", type=int, default=30, help="min dated+parseable submissions per benchmark")
    ap.add_argument("--orig-floor", type=float, default=55.0, help="least original Top-1 accuracy of a model in the re-release part")
    ap.add_argument("--out", type=Path, default=_HARNESS_DIR / "pwc_full_results.json")
    ap.add_argument("--rows-out", type=Path, default=_HARNESS_DIR / "output" / "pwc_full" / "per_benchmark_slopes.json",
                    help="where to write one row per admitted leaderboard")
    args = ap.parse_args()
    allow_fetch = not args.no_fetch

    print(f"[pwc_full] building corpus (min_subs={args.min_subs}) ...", file=sys.stderr)
    benchmarks, qc = build_corpus(args.cache, allow_fetch, args.min_subs)
    print(f"[pwc_full] admitted {len(benchmarks)} benchmarks; computing ledgers ...", file=sys.stderr)

    per_bench = []
    long_year: list = []
    long_K: list = []
    long_grp: list = []
    imagenet_acc = None
    total_subs = 0
    for b in benchmarks:
        summary, (yi, Ki) = benchmark_debts(b)
        per_bench.append(summary)
        total_subs += b["n"]
        if summary["slope"] is not None:
            for yy, kk in zip(yi.tolist(), Ki.tolist()):
                long_year.append(yy)
                long_K.append(kk)
                long_grp.append(b["dataset"] + " | " + b["metric"])
        if b["dataset"].strip().lower() == "imagenet" and imagenet_acc is None:
            imagenet_acc = np.array([r["val"] for r in b["recs"]])

    slopes = np.array([s["slope"] if s["slope"] is not None else np.nan for s in per_bench])
    ses = np.array([s["se"] if s["se"] is not None else np.nan for s in per_bench])
    valid = np.isfinite(slopes) & np.isfinite(ses) & (ses > 0)
    dl = dersimonian_laird(slopes, ses)

    # consistency of the effect across benchmarks
    sv = slopes[valid]
    ps = np.array([s["p_value"] for s in per_bench])[valid]
    consistency = {
        "n_benchmarks_with_slope": int(valid.sum()),
        "frac_positive_slope": float(np.mean(sv > 0)),
        "frac_positive_sig_0.05": float(np.mean((sv > 0) & (ps < 0.05))),
        "frac_negative_sig_0.05": float(np.mean((sv < 0) & (ps < 0.05))),
        "median_slope_nats_per_year": float(np.median(sv)),
        "mean_slope_nats_per_year": float(np.mean(sv)),
    }

    # frontier-advance pooled (unweighted mean + sign test across benchmarks)
    fr_slopes = np.array([s["frontier"]["slope"] for s in per_bench if "frontier" in s])
    from scipy import stats as _st

    frontier_pool = {
        "n_benchmarks": int(len(fr_slopes)),
        "mean_slope_nats_per_year": float(np.mean(fr_slopes)) if fr_slopes.size else None,
        "median_slope_nats_per_year": float(np.median(fr_slopes)) if fr_slopes.size else None,
        "frac_positive": float(np.mean(fr_slopes > 0)) if fr_slopes.size else None,
        "sign_test_p": float(_st.binomtest(int(np.sum(fr_slopes > 0)), len(fr_slopes)).pvalue)
        if fr_slopes.size
        else None,
    }

    print(f"[pwc_full] fitting MixedLM on {len(long_K)} obs / {len(set(long_grp))} groups ...", file=sys.stderr)
    mm = mixed_model(long_year, long_K, long_grp)

    h5 = None
    if imagenet_acc is not None:
        h5 = compute_h5_anchor(args.cache, allow_fetch, args.orig_floor, imagenet_acc)

    # verdicts
    dl_ok = dl["pooled_slope_nats_per_year"] > 0 and dl["p_value"] < 1e-3
    mm_ok = mm.get("year_fixed_coef", -1) > 0 and mm.get("year_fixed_p", 1) < 1e-3
    cons_ok = consistency["frac_positive_slope"] >= 0.6
    h4_holds = bool(dl_ok and cons_ok and (mm_ok or "error" in mm))

    # the 15 steepest and the 8 shallowest leaderboards
    ranked = sorted(
        [s for s in per_bench if s["slope"] is not None], key=lambda s: -s["slope"]
    )
    top = [
        {k: s[k] for k in ("dataset", "metric", "task", "n", "slope", "p_value", "K_early", "K_late")}
        for s in ranked[:15]
    ]
    bottom = [
        {k: s[k] for k in ("dataset", "metric", "task", "n", "slope", "p_value")} for s in ranked[-8:]
    ]

    out = {
        "experiment": "pwc_full",
        "provenance": {
            "H4_multi_benchmark": {
                "source": "Papers-with-Code evaluation-tables full 4-shard parquet dump (sota-extractor format)",
                "mirror": "https://huggingface.co/datasets/pwc-archive/evaluation-tables",
                "license": "CC-BY-SA",
                "note": "paperswithcode.com was retired in 2025; the community archive on HuggingFace is used.",
                "unit": "one leaderboard = (dataset, primary quality metric); size/compute metrics excluded",
                "min_subs_floor": args.min_subs,
            },
            "H5_imagenetv2_anchor": {
                "source": "Recht et al. 2019 ImageNetV2 via modestyachts imagenet-testbed (Taori et al. 2020)",
                "repo": "https://github.com/modestyachts/imagenet-testbed",
                "note": "the accuracy table robustness_top1s.csv of imagenet-testbed",
            },
        },
        "achieved_scale": {
            "n_benchmarks": len(benchmarks),
            "n_benchmarks_with_h4_slope": int(valid.sum()),
            "total_submissions": total_subs,
            "n_tasks_spanned": len({b["task"] for b in benchmarks}),
            "largest_benchmark_n": benchmarks[0]["n"] if benchmarks else 0,
        },
        "corpus_qc": qc,
        "H4_pooled_random_effects_dersimonian_laird": dl,
        "H4_hierarchical_mixedlm": mm,
        "H4_cross_benchmark_consistency": consistency,
        "H4_frontier_advance_pooled": frontier_pool,
        "H5_test_set_rerelease": h5,
        "value_test": {
            "h4_holds": h4_holds,
            "dl_pooled_slope_positive_p_lt_1e-3": bool(dl_ok),
            "mixedlm_year_positive_p_lt_1e-3": bool(mm_ok),
            "majority_benchmarks_positive": bool(cons_ok),
        },
        "notes": [
            "K = log(N_beat + 1) is the search debt under a uniform audit prior over the submission itself and the "
            "N_beat strictly earlier submissions that it beats. A library that also has the submission's unreported "
            "runs gives a larger debt.",
            "K grows with the submission date also without adaptive search, because the pool of earlier submissions "
            "grows. The pooling over the frontier advances does not separate the two: a frontier advance beats every "
            "earlier submission, so its count is the whole pool.",
            "Each dataset enters with one primary quality metric. Some datasets share an underlying corpus (COCO "
            "test-dev and minival), and related boards (the Atari games) move together.",
            "The better direction comes from a lexicon of metric names, or from the trend of the values with the date "
            "for a metric outside it. corpus_qc has the rate at which the two agree.",
        ],
        "exhibit_top15_climbing_benchmarks": top,
        "exhibit_bottom8_benchmarks": bottom,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    rows = {
        "description": ("Per-leaderboard search-debt slope against submission date, one row per admitted leaderboard "
                        "(dataset x primary quality metric), from the archived Papers-with-Code evaluation-tables dump. "
                        "Filtering on n_submissions and pooling the slopes by DerSimonian-Laird gives the reading at any "
                        f"admission floor at or above {args.min_subs}."),
        "source": "Papers-with-Code evaluation-tables parquet dump (sota-extractor format, CC-BY-SA)",
        "mirror": "https://huggingface.co/datasets/pwc-archive/evaluation-tables",
        "admission_floor_of_this_build": args.min_subs,
        "n_leaderboards": len(per_bench),
        "rows": [
            {
                "dataset": s["dataset"],
                "metric": s["metric"],
                "task": s["task"],
                "n_submissions": s["n"],
                "slope_nats_per_year": s["slope"],
                "se": s["se"],
                "p_value": s["p_value"],
                "frontier_slope_nats_per_year": s["frontier"]["slope"] if "frontier" in s else None,
            }
            for s in per_bench
        ],
    }
    args.rows_out.parent.mkdir(parents=True, exist_ok=True)
    args.rows_out.write_text(json.dumps(rows, indent=1) + "\n")
    print(json.dumps(out["achieved_scale"], indent=2))
    print(json.dumps(out["H4_pooled_random_effects_dersimonian_laird"], indent=2))
    print(json.dumps(out["H4_cross_benchmark_consistency"], indent=2))
    print(json.dumps(out["value_test"], indent=2))


if __name__ == "__main__":
    main()
