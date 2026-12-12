#!/usr/bin/env python3
"""The anticipation debt of reporting rules on semi-synthetic click streams built from the Upworthy Research Archive.

The archive records headline tests: each test compares several packages as traffic arrives, and its exploratory file,
the one used here, gives each package's impressions and clicks. A package is kept if it has at least 1,000 impressions.
The control of a test is its kept package that was created first, and the other kept packages are its treatment arms.
Impressions, realized lifts and their order are the archive's. The click stream at each look is constructed from them,
so every reading is semi-synthetic:

  * an arm's click rate is its realized lift over its own control times the median control rate of its month;
  * its impressions are split into 40 equal looks, and its control receives the same number at each look;
  * the clicks of a look are drawn independently for each impression (`iid`), or without replacement from two finite
    pools, the arm's and its control's (`wor`).

Each arm has a two-sample mixture wealth against its control, called its e-value here: a treatment click multiplies the
wealth by 1 + eta and a control click by 1 - eta, and the wealth is mixed over eta with the law Beta(1/2, 1/2).
With independent clicks the wealth is an e-process for the null that the arm's click rate is at most its control's.
Without replacement its value at each fixed look is still an e-value for that null.

A report at one of the looks is a random time on the arm's trajectory. The estimator groups the trajectories at each
look by a statistic of the path, estimates the conditional survival of the report within the groups, and multiplies the
ratios P(tau >= s | g_s) / P(tau >= s | g_{s-1}) up to the reported look. The estimated debt is the mean logarithm of
that product. Its floor is the mean of the same estimate over permutations of the reported looks across the
trajectories, under which the factor is one. The reading is the excess over the floor.

Cells, each a reporting rule with a grouping, under both unit models:

  calibration      the first look at which the e-value reaches 20, or the last look (a stopping time). With percentile
                   bins alone some groups straddle the level 20, so the estimate at this stopping time is not zero;
                   `upworthy_anticipation_index.py` adds the level as a bin edge and reads exactly zero
  run1_lastmax     the last look at which the e-value attains its maximum
  run2_bestofk     in each test, the stream with the largest peak among all its arms' streams, at the first look of it
  run3_lookahead   the first look at which the e-value attains its maximum
  run4_index       the first rule again, with a permutation floor of its own

The groups here are percentile bins of the current log e-value and, except for `run2_bestofk`, of its running maximum.
The key `index` of a cell is the mutual information, in nats, of the reported look and the binned final e-value, and
`d_loc` is the local dimension of the product-limit clock, which departs from one only through the share of the reports
at the first look. The
anticipation index, and the finer grouping of the paper's table, are in `upworthy_anticipation_index.py`, which imports
this module and reads the same ensembles.

Run from the folder of the README:

    python reproduce/upworthy_timing_panel.py --mode full

Modes (`--mode`):

  synthetic   two generated months, in seconds, without a download
  smoke       one real month, 12 looks, 4 replicate click streams and 40 permutations (the default)
  full        all 22 months, 40 looks, 8 replicates and 200 permutations: about four minutes on a CPU

The first two run the independent clicks only. The archive file (14 MB, CC BY 4.0, https://osf.io/jd64p/) is downloaded
into data/, or the folder given by `--data`, on the first run and checked against its sha256.

Output: reproduce/output/upworthy_timing_panel_summary.json, with the mode in the name for the modes other than full. The
copy of the full mode in results/ is upworthy_timing_panel_summary.json. Needs NumPy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"
OUTPUT_DIR = HERE / "output"

SEED_BASE = 20261116

ALPHA = 0.05                       # discovery level: the report at the first look with e-value >= 1/ALPHA
MIN_IMPRESSIONS = 1000             # packages with fewer impressions are dropped
PROBLEM_FIRST_DAY = "2013-06-25"   # tests that the archive flags for a possible failure of the randomization are
PROBLEM_LAST_DAY = "2014-01-10"    # dropped, by date when the file has no `problem` column
T_LOOKS = 40                       # looks per arm, equal shares of its impressions
N_LAMBDA = 64                      # nodes of the Beta(1/2, 1/2) mixture over the betting fraction
M_BINS = 20                        # percentile bins of each grouping statistic
GRID_FRACS = (0.2, 0.4, 0.6, 0.8)  # the looks, as fractions of the horizon, at which d_loc is averaged
R_REPS = 8                         # replicate click streams per arm
N_PERM = 200                       # permutations of the reported looks behind a floor

DATASET = {
    "name": "upworthy-archive-exploratory-packages-03.12.2020.csv",
    "url": "https://osf.io/download/3vqmp/",
    "sha256": "8368313b060f4015a0c6fb34e6d788163cee29554144aba9390b14922eb9d8ce",
    "bytes": 14260949,
    "license": "CC BY 4.0",
}


# ------------------------------------------------------------------ the archive


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_dataset(data_dir: Path) -> tuple[Path, str]:
    """The archive's package file in `data_dir`, downloaded when absent and checked against its sha256."""
    target = data_dir / DATASET["name"]
    if target.is_file() and _sha256(target) == DATASET["sha256"]:
        return target, "previous download"
    data_dir.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(DATASET["url"], headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as fh:  # noqa: S310
                while True:
                    buf = resp.read(1 << 20)
                    if not buf:
                        break
                    fh.write(buf)
            digest = _sha256(part)
            if digest != DATASET["sha256"]:
                msg = f"sha256 mismatch for {DATASET['url']}: got {digest}, expected {DATASET['sha256']}"
                raise RuntimeError(msg)
            part.replace(target)
            return target, "download"
        except Exception as exc:  # noqa: BLE001 -- retried, then re-raised
            last_exc = exc
            print(f"download attempt {attempt + 1} failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            time.sleep(5.0 * (attempt + 1))
    msg = f"could not fetch {DATASET['url']} after 4 attempts"
    raise RuntimeError(msg) from last_exc


_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(\.\d+)?$")


def load_rows(csv_path: Path) -> tuple[list[tuple], bool]:
    """One tuple per package: row number, test id, creation time, impressions, clicks, problem flag."""
    rows = []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        has_problem = "problem" in (rd.fieldnames or [])
        for i, row in enumerate(rd):
            ts = row["created_at"].strip().replace("T", " ")
            if not _TS_RE.match(ts):
                msg = f"data row {i}: created_at is not a time: {row['created_at']!r}"
                raise ValueError(msg)
            prob = None
            if has_problem:
                prob = (row.get("problem") or "").strip() in ("1", "1.0", "True", "true")
            rows.append((i, row["clickability_test_id"].strip(), ts,
                         int(row["impressions"]), int(row["clicks"]), prob))
    return rows, has_problem


def build_months(rows: list[tuple], has_problem: bool) -> tuple[dict, dict]:
    """The kept treatment arms by month, with each month's median control rate, and the counts of the drops.

    An arm's rate is its realized lift over its own control times the month's median control rate, capped at 1. An
    arm is null when its realized rate does not exceed its control's.
    """
    tests: dict[str, list[tuple]] = {}
    for r in rows:
        tests.setdefault(r[1], []).append(r)
    stats: Counter = Counter()
    stats["packages_in_file"] = len(rows)
    stats["tests_in_file"] = len(tests)
    month_tests: dict[str, list] = {}
    for tid, pk in tests.items():
        tdate = min(p[2] for p in pk)
        problem = (any(bool(p[5]) for p in pk) if has_problem
                   else PROBLEM_FIRST_DAY <= tdate[:10] <= PROBLEM_LAST_DAY)
        if problem:
            stats["tests_problem"] += 1
            continue
        keep = sorted((p for p in pk if p[3] >= MIN_IMPRESSIONS), key=lambda p: (p[2], p[0]))
        if len(keep) < 2:
            stats["tests_fewer_than_two_packages"] += 1
            continue
        ctrl = keep[0]
        if ctrl[4] == 0:
            stats["tests_control_zero_clicks"] += 1
            continue
        month_tests.setdefault(tdate[:7], []).append((tdate, tid, ctrl, keep[1:]))

    months: dict[str, dict] = {}
    for mkey in sorted(month_tests):
        tl = sorted(month_tests[mkey], key=lambda t: (t[0], t[1]))
        ctr0 = float(np.median([t[2][4] / t[2][3] for t in tl]))
        arms = []   # (test id, impressions, rate, null)
        for _tdate, tid, ctrl, treats in tl:
            c0_rate = ctrl[4] / ctrl[3]
            for p in sorted(treats, key=lambda p: (p[2], p[0])):
                n_imp, clicks = p[3], p[4]
                mu = min((clicks / n_imp) / c0_rate * ctr0, 1.0)
                null = (clicks / n_imp) <= c0_rate
                arms.append((tid, int(n_imp), float(mu), bool(null)))
        if arms:
            months[mkey] = {"ctr0": ctr0, "arms": arms, "n_tests": len(tl)}
    stats["months"] = len(months)
    stats["arms"] = int(sum(len(m["arms"]) for m in months.values()))
    return months, dict(stats)


def synthetic_months() -> tuple[dict, dict]:
    """Two generated months of 60 arms each, to run the code without the archive."""
    rng = np.random.default_rng(0)
    months = {}
    for mkey in ("S1", "S2"):
        arms = []
        for j in range(60):
            tid = f"{mkey}-t{j // 3}"
            n_imp = int(rng.integers(2000, 20000))
            null = (j % 2 == 0)
            mu = 0.013 * (1.0 if null else rng.uniform(1.1, 1.8))
            arms.append((tid, n_imp, float(min(mu, 1.0)), bool(null)))
        months[mkey] = {"ctr0": 0.013, "arms": arms, "n_tests": 20}
    return months, {"synthetic": True, "months": 2, "arms": 120}


# ------------------------------------------------------------------ the mixture wealth


def beta_half_nodes(m: int) -> np.ndarray:
    """Equal-weight Gauss-Chebyshev nodes of Beta(1/2, 1/2) on (0, 1)."""
    k = np.arange(1, m + 1)
    x = np.cos((2 * k - 1) * np.pi / (2 * m))
    return (1.0 + x) / 2.0


def logmeanexp(x: np.ndarray, axis: int) -> np.ndarray:
    mx = np.max(x, axis=axis, keepdims=True)
    return (mx + np.log(np.mean(np.exp(x - mx), axis=axis, keepdims=True))).squeeze(axis)


_LAM = beta_half_nodes(N_LAMBDA)
_LOG1P_LAM = np.log1p(_LAM)        # log factor of a treatment click
_LOG1M_LAM = np.log1p(-_LAM)       # log factor of a control click


def e_log_wealth(cum_kt: np.ndarray, cum_kc: np.ndarray) -> np.ndarray:
    """The log mixture e-value from the cumulative treatment and control clicks.

    With equal allocation a treatment click multiplies the wealth by 1 + eta and a control click by 1 - eta; a
    unit without a click leaves it unchanged. The wealth is mixed over the Beta(1/2, 1/2) nodes. Both inputs have
    shape (..., T), and so has the output.
    """
    logw = (cum_kt[..., None] * _LOG1P_LAM + cum_kc[..., None] * _LOG1M_LAM)
    return logmeanexp(logw, axis=-1)


# ------------------------------------------------------------------ the ensemble of trajectories


def build_ensemble(months: dict, unit_model: str, t_looks: int, r_reps: int, seed: int) -> dict:
    """The trajectories that the estimator reads, `r_reps` per arm.

    states[N, T]       the log mixture e-value at each look
    runmax_prev[N, T]  its running maximum strictly before each look
    e_peak[N]          its peak over the horizon
    test_key[N]        an integer test id; the trajectories of one test compete in the best-of-K rule
    is_null[N]         whether the arm is null
    """
    rng = np.random.default_rng(seed)
    S = []
    RMP = []
    PK = []
    TK = []
    NL = []
    test_ids: dict[str, int] = {}
    fracs = (np.arange(1, t_looks + 1) / t_looks)
    for mkey, m in months.items():
        ctr0 = m["ctr0"]
        for (tid, n_imp, mu, null) in m["arms"]:
            tkey = test_ids.setdefault(f"{mkey}:{tid}", len(test_ids))
            n_t = np.rint(fracs * n_imp).astype(np.int64)          # cumulative treatment units by look
            inc = np.diff(n_t, prepend=0)                          # units per look, the same for the control
            inc = np.clip(inc, 0, None)
            for _r in range(r_reps):
                if unit_model == "iid":
                    kt = rng.binomial(inc, mu)
                    kc = rng.binomial(inc, ctr0)
                else:  # without replacement, from the finite pools of the arm and of its control
                    pool_t = int(round(mu * n_imp))
                    pool_c = int(round(ctr0 * n_imp))
                    kt = _hypergeom_stream(rng, inc, pool_t, n_imp)
                    kc = _hypergeom_stream(rng, inc, pool_c, n_imp)
                cum_kt = np.cumsum(kt).astype(np.float64)
                cum_kc = np.cumsum(kc).astype(np.float64)
                logw = e_log_wealth(cum_kt, cum_kc)
                incl = np.maximum.accumulate(logw)
                rmp = np.empty_like(incl)
                rmp[0] = -1.0e9                                    # below every value before the first look
                rmp[1:] = incl[:-1]
                S.append(logw)
                RMP.append(rmp)
                PK.append(float(logw.max()))
                TK.append(tkey)
                NL.append(null)
    return {
        "states": np.asarray(S, dtype=np.float64),
        "runmax_prev": np.asarray(RMP, dtype=np.float64),
        "e_peak": np.asarray(PK, dtype=np.float64),
        "test_key": np.asarray(TK, dtype=np.int64),
        "is_null": np.asarray(NL, dtype=bool),
        "n_tests": len(test_ids),
        "T": t_looks,
    }


def _hypergeom_stream(rng, inc: np.ndarray, pool_k: int, pool_n: int) -> np.ndarray:
    """Clicks per look, drawn without replacement from a pool of `pool_n` units with `pool_k` clicks."""
    out = np.zeros(len(inc), dtype=np.int64)
    rem_k, rem_n = pool_k, pool_n
    for s, d in enumerate(inc):
        d = int(min(d, rem_n))
        if d <= 0 or rem_n <= 0:
            continue
        if 0 < rem_k < rem_n:
            draw = int(rng.hypergeometric(max(rem_k, 0), max(rem_n - rem_k, 0), d))
        else:
            draw = d if rem_k >= rem_n else 0
        out[s] = draw
        rem_k -= draw
        rem_n -= d
    return out


# ------------------------------------------------------------------ the estimator


def grid_times(T: int) -> list[int]:
    return sorted({max(1, min(T - 1, int(round(f * T)))) for f in GRID_FRACS})


def _bin_index(x: np.ndarray, nb: int) -> np.ndarray:
    edges = np.percentile(x, np.linspace(0.0, 100.0, nb + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    return np.clip(np.digitize(x, edges) - 1, 0, nb - 1).astype(np.int64)


def group_keys(states: np.ndarray, runmax_prev: np.ndarray, grouping: str, nb: int) -> np.ndarray:
    """Integer group keys of shape (N, T), one column per look, from percentile bins computed at that look.

    `state` bins the current value; `state_max` crosses its bins with those of the running maximum before the look.
    The number of bins is reduced when there are few trajectories.
    """
    n, T = states.shape
    nb = int(min(nb, max(2, n // 5)))
    keys = np.zeros((n, T), dtype=np.int64)
    for s in range(T):
        b1 = _bin_index(states[:, s], nb)
        if grouping == "state_max":
            b2 = _bin_index(runmax_prev[:, s], nb)
            keys[:, s] = b1 * nb + b2
        else:
            keys[:, s] = b1
    return keys


def _group_freq(keys_col: np.ndarray, flag: np.ndarray) -> np.ndarray:
    """The mean of `flag` within each trajectory's group."""
    cnt = np.bincount(keys_col)
    num = np.bincount(keys_col, weights=flag, minlength=len(cnt))
    with np.errstate(divide="ignore", invalid="ignore"):
        freq = np.where(cnt > 0, num / np.maximum(cnt, 1), 0.0)
    return freq[keys_col]


def estimate_debt(keys: np.ndarray, taus: np.ndarray, T: int) -> float:
    """The mean over trajectories of the log running product of within-group survival ratios up to the report."""
    n = len(taus)
    log_m = np.zeros(n)
    for s in range(1, T):
        ge = (taus >= s).astype(float)
        a = _group_freq(keys[:, s], ge)
        b = _group_freq(keys[:, s - 1], ge)
        alive = taus >= s
        la = np.where(a[alive] > 0, np.log(np.clip(a[alive], 1e-12, None)), 0.0)
        lb = np.where(b[alive] > 0, np.log(np.clip(b[alive], 1e-12, None)), 0.0)
        log_m[alive] += la - lb
    return float(np.mean(log_m))


def km_estimator(taus: np.ndarray, T: int) -> dict:
    """The product-limit clock F, survival S, factor S / (1 - F) and local dimension d_loc of the law of the times.

    The clock starts after the first look, so the factor is one less the share of the reports at that look, and d_loc
    departs from one through this share only.
    """
    n = len(taus)
    hits = np.bincount(taus, minlength=T + 1)[: T + 1].astype(float)
    cum = np.cumsum(hits)
    s_hat = (n - cum) / n
    at_risk = np.empty(T + 1)
    at_risk[0] = n
    at_risk[1:] = n - cum[:-1]
    h = np.zeros(T + 1)
    m = at_risk > 0
    h[m] = hits[m] / at_risk[m]
    omh = 1.0 - h
    omh[0] = 1.0
    f_hat = 1.0 - np.cumprod(omh)
    f_hat[0] = 0.0
    denom = 1.0 - f_hat
    with np.errstate(divide="ignore", invalid="ignore"):
        m_hat = np.where(denom > 1e-12, s_hat / denom, 1.0)
        num = -np.log(np.clip(s_hat, 1e-15, None))
        den = -np.log(np.clip(denom, 1e-15, None))
    d_loc = np.ones(T + 1)
    dm = (f_hat > 1e-12) & (s_hat > 1e-12) & (denom < 1.0 - 1e-12)
    d_loc[dm] = num[dm] / den[dm]
    return {"S": s_hat, "F": f_hat, "M": m_hat, "d_loc": d_loc}


def permutation_floor(keys: np.ndarray, taus: np.ndarray, T: int, n_perm: int, seed: int) -> tuple[float, float]:
    """Mean and standard deviation of the estimated debt over permutations of the reports across trajectories.

    A permuted report is independent of the trajectories, so its factor is one and the estimate is the estimator's
    finite-sample error.
    """
    rng = np.random.default_rng(seed + 991)
    n = len(taus)
    debts = [estimate_debt(keys, taus[rng.permutation(n)], T) for _ in range(n_perm)]
    return float(np.mean(debts)), float(np.std(debts, ddof=1)) if len(debts) > 1 else 0.0


def time_state_information(final_state: np.ndarray, taus: np.ndarray, T: int) -> float:
    """The mutual information, in nats, of the report and the binned final log e-value."""
    n = len(taus)
    if n < 20:
        return float("nan")
    xb = _bin_index(final_state, min(M_BINS, max(4, n // 5)))
    tb = np.clip(taus, 0, T)
    mi = 0.0
    for xi in np.unique(xb):
        px = (xb == xi).mean()
        for ti in np.unique(tb):
            pxt = ((xb == xi) & (tb == ti)).mean()
            if pxt > 0:
                mi += pxt * np.log(pxt / (px * (tb == ti).mean()))
    return float(mi)


def conditional_audit(states: np.ndarray, runmax_prev: np.ndarray, taus: np.ndarray, grouping: str, T: int,
                      n_perm: int, seed: int) -> dict:
    """The readings of one cell: the debt with its floor and excess, the mean d_loc and the mutual information."""
    n = len(taus)
    out = {"n_realisations": int(n), "debt": float("nan"), "log_M_at_tau": float("nan"),
           "d_loc": float("nan"), "index": float("nan")}
    if n < 20:
        return out
    keys = group_keys(states, runmax_prev, grouping, M_BINS)
    debt = estimate_debt(keys, taus, T)
    out["debt"] = debt
    out["log_M_at_tau"] = debt
    km = km_estimator(taus, T)
    ts = grid_times(T)
    dvals = [float(km["d_loc"][t]) for t in ts if np.isfinite(km["d_loc"][t])]
    out["d_loc"] = float(np.mean(dvals)) if dvals else float("nan")
    out["index"] = time_state_information(states[:, -1], taus, T)
    if n_perm > 0:
        fm, fsd = permutation_floor(keys, taus, T, n_perm, seed)
        out["debt_permutation_floor"] = fm
        out["debt_permutation_sd"] = fsd
        out["debt_excess_over_floor"] = debt - fm
        out["debt_excess_z"] = ((debt - fm) / fsd) if fsd > 1e-12 else float("nan")
    return out


# ------------------------------------------------------------------ the reporting rules, as look indices


def taus_discovery(states: np.ndarray, T: int) -> np.ndarray:
    """The first look at which the e-value reaches 1/ALPHA, or the last look: a stopping time."""
    thr = np.log(1.0 / ALPHA)
    crossed = states >= thr
    has = crossed.any(axis=1)
    taus = np.full(len(states), T - 1, dtype=np.int64)
    taus[has] = np.argmax(crossed[has], axis=1)
    return taus


def taus_lastmax(states: np.ndarray) -> np.ndarray:
    """The last look at which the e-value attains its maximum over the horizon."""
    T = states.shape[1]
    mx = states.max(axis=1, keepdims=True)
    at_max = states >= mx - 1e-12
    return (T - 1 - np.argmax(at_max[:, ::-1], axis=1)).astype(np.int64)


def taus_lookahead(states: np.ndarray) -> np.ndarray:
    """The first look at which the e-value attains its maximum over the horizon."""
    return np.argmax(states, axis=1).astype(np.int64)


def taus_bestofk(states: np.ndarray, test_key: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """In each test, the trajectory with the largest peak e-value among those of all its arms, at the first look of it.

    Returns the mask of the selected trajectories and the first-maximum looks of all of them. A test with one
    trajectory makes no selection and is left out.
    """
    peak = states.max(axis=1)
    sel = np.zeros(len(states), dtype=bool)
    for k in np.unique(test_key):
        idx = np.nonzero(test_key == k)[0]
        if len(idx) >= 2:
            sel[idx[int(np.argmax(peak[idx]))]] = True
    taus = np.argmax(states, axis=1).astype(np.int64)
    return sel, taus


# ------------------------------------------------------------------ the cells


def run_cell(ens: dict, rule: str, grouping: str, n_perm: int, seed: int) -> dict:
    states, rmp, T = ens["states"], ens["runmax_prev"], ens["T"]
    sel = None
    if rule == "discovery":
        taus = taus_discovery(states, T)
    elif rule == "lastmax":
        taus = taus_lastmax(states)
    elif rule == "lookahead":
        taus = taus_lookahead(states)
    elif rule == "bestofk":
        sel, taus = taus_bestofk(states, ens["test_key"])
    else:
        raise ValueError(rule)
    if sel is not None:
        st, rm, tt = states[sel], rmp[sel], taus[sel]
    else:
        st, rm, tt = states, rmp, taus
    res = conditional_audit(st, rm, tt, grouping, T, n_perm, seed)
    res.update({"rule": rule, "grouping": grouping,
                "tau_mean": float(np.mean(tt)) if len(tt) else float("nan"),
                "tau_frac_censored": float(np.mean(tt == T - 1)) if len(tt) else float("nan")})
    return res


def load_months(mode: str, provenance: dict, data_dir: Path) -> dict:
    """The months of a mode, with their source and counts written into `provenance`."""
    if mode == "synthetic":
        months, stats = synthetic_months()
        provenance["data_source"] = "two generated months"
    else:
        path, src = fetch_dataset(data_dir)
        provenance["data_source"] = "Upworthy Research Archive (OSF jd64p, CC BY 4.0)"
        provenance["data_sha256"] = DATASET["sha256"]
        provenance["data_fetch"] = src
        rows, has_problem = load_rows(path)
        months, stats = build_months(rows, has_problem)
        if mode == "smoke":  # the month with the most arms
            mk = max(months, key=lambda k: len(months[k]["arms"]))
            months = {mk: months[mk]}
            provenance["smoke_month"] = mk
    provenance["build_stats"] = stats
    return months


def run(mode: str, data_dir: Path) -> dict:
    t0 = time.time()
    small = mode in ("smoke", "synthetic")
    t_looks = 12 if small else T_LOOKS
    r_reps = 4 if small else R_REPS
    n_perm = 40 if small else N_PERM
    provenance: dict = {"mode": mode, "t_looks": t_looks, "r_reps": r_reps, "n_perm": n_perm}
    months = load_months(mode, provenance, data_dir)

    cells = []
    grid = [("calibration", "discovery", "state_max"),
            ("run1_lastmax", "lastmax", "state_max"),
            ("run2_bestofk", "bestofk", "state"),
            ("run3_lookahead", "lookahead", "state_max"),
            ("run4_index", "discovery", "state_max")]
    unit_models = ["iid"] if small else ["iid", "wor"]
    for um in unit_models:
        ens = build_ensemble(months, um, t_looks, r_reps, SEED_BASE)
        provenance.setdefault("ensemble", {})[um] = {
            "n_trajectories": int(ens["states"].shape[0]), "n_tests": ens["n_tests"], "T": ens["T"]}
        for ci, (cell_id, rule, grouping) in enumerate(grid):
            res = run_cell(ens, rule, grouping, n_perm, SEED_BASE + 17 * ci)
            res["cell_id"] = f"{cell_id}__{um}"
            res["unit_model"] = um
            cells.append(res)

    return {"mode": mode, "provenance": provenance, "cells": cells, "checks": _checks(cells),
            "wall_seconds": round(time.time() - t0, 2)}


def _checks(cells: list[dict]) -> dict:
    """The excess and d_loc of the calibration cell, and the debt and the excess of the best-of-K cell."""
    def find(cid_prefix, um="iid"):
        for c in cells:
            if c["cell_id"].startswith(cid_prefix) and c["unit_model"] == um:
                return c
        return None
    calib = find("calibration")
    bestk = find("run2_bestofk")
    checks = {}
    if calib and "debt_excess_z" in calib:
        checks["calibration_excess"] = calib.get("debt_excess_over_floor")
        checks["calibration_excess_z"] = calib.get("debt_excess_z")
        checks["calibration_d_loc"] = calib.get("d_loc")
    if bestk:
        checks["bestofk_debt"] = bestk.get("debt")
        checks["bestofk_excess"] = bestk.get("debt_excess_over_floor")
    return checks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", default="smoke", choices=["synthetic", "smoke", "full"])
    ap.add_argument("--data", type=Path, default=DATA_DIR, help="folder of the archive file (default: ../data/)")
    ap.add_argument("--out", type=Path, default=OUTPUT_DIR, help="output folder (default: output/ beside this script)")
    args = ap.parse_args()

    result = run(args.mode, args.data)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.mode == "full" else f".{args.mode}"
    out_path = out_dir / f"upworthy_timing_panel_summary{suffix}.json"
    out_path.write_text(json.dumps(result, indent=2, default=float))
    print(f"mode={args.mode} wrote {out_path} ({result['wall_seconds']}s)")
    for c in result["cells"]:
        print(f"  {c['cell_id']:28s} n={c['n_realisations']:6d} "
              f"debt={c.get('debt'):+.4f} excess={c.get('debt_excess_over_floor', float('nan')):+.4f} "
              f"z={c.get('debt_excess_z', float('nan')):+.2f} d_loc={c.get('d_loc', float('nan')):.3f}")
    print(f"checks: {json.dumps(result['checks'], default=float)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
