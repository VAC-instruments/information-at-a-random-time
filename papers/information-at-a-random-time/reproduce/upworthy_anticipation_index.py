#!/usr/bin/env python3
"""The anticipation index and the debt of reporting rules on click streams built from the Upworthy Research Archive.

The trajectories, the reporting rules and the debt estimator are those of `upworthy_timing_panel.py`, imported and run
with the same ensemble seed. The anticipation index of a reporting time sums over the looks the conditional probability
of a report at that look given the path so far. Its estimate on trajectory i sums the within-group frequency of a report
at each look in the trajectory's group,

    A_hat(i) = sum_t P_hat(tau = t | g_t)   at the groups g_t of trajectory i.

The index is one on every path for a stopping time, and for a time independent of the paths. An anticipatory time
spreads it, and the spread is read against its floor: the mean spread over permutations of the reported looks across
the trajectories, under which the true index is one on every path. The index and the debt have separate floors. Each
draws its own permutations, from its own seed.

Readings of a cell:

  debt, debt_permutation_*, debt_excess_*   the estimated debt, its floor and the excess over it
  index_mean            the mean index, one up to rounding by construction
  index_mean_crossfit   the same mean with the group frequencies fitted on one half and read on the other
  index_sd, index_q05 to index_q95, index_min, index_max, index_frac_near_one (within 0.05 of one)
  index_sd_floor_*, index_sd_excess*        the permutation floor of the spread, the excess over it and its z
  cov_final_*           the covariance of the index with the final log e-value, its floor, excess and z
  rep_*                 the mean log e-value at the report against the sum over looks of the log e-value times the
                        group frequency of a report there, and their difference

Cells, each a reporting rule with a grouping, under both unit models:

  calibration, run1_lastmax, run2_bestofk, run3_lookahead
                        the groupings of `upworthy_timing_panel.py`: percentile bins of the value and, except for the
                        best-of-K rule, of its running maximum
  calibration_thr       the discovery rule with the level log(1/alpha) added as a bin edge in both coordinates
  *_flag                the four rules with that edge and with the position of the value against the running maximum
                        before the look: below it, equal to it, or a new strict maximum

The `*_flag` cells are the paper's grouping, and its table reads the discovery, last-maximum and first-maximum cells. No
group straddles the discovery level there, so the estimated debt of the stopping time is exactly zero and its index is
one on every trajectory. Percentile bins alone do not have this property: some groups straddle the level or the running
maximum.

In the output, `checks` collects the z values of the spread and of the covariance, and `*_anticipation_detected` says
whether both are above 2.

Run from the folder of the README:

    python reproduce/upworthy_anticipation_index.py --mode full

The modes and `--data` are those of `upworthy_timing_panel.py`. The default mode is smoke, and the full mode takes about
seven minutes on a CPU.

Output: reproduce/output/upworthy_anticipation_index_summary.json, with the mode in the name for the modes other than
full. The copy of the full mode in results/ is upworthy_anticipation_index_summary.json. Needs NumPy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import upworthy_timing_panel as panel  # noqa: E402

SEED_BASE = panel.SEED_BASE       # the ensemble's seed, and the base of the debt floors' seeds
INDEX_SEED_OFFSET = 7919          # the index floor and the cross-fit split draw from their own stream
NEAR_ONE = 0.05

# (cell id, reporting rule, grouping, position: the seed of the debt floor is SEED_BASE + 17 * position)
GRID = [("calibration", "discovery", "state_max", 0),
        ("run1_lastmax", "lastmax", "state_max", 1),
        ("run2_bestofk", "bestofk", "state", 2),
        ("run3_lookahead", "lookahead", "state_max", 3),
        ("calibration_thr", "discovery", "state_max_thr", 5),
        ("calibration_flag", "discovery", "flag_thr", 6),
        ("run1_lastmax_flag", "lastmax", "flag_thr", 7),
        ("run2_bestofk_flag", "bestofk", "flag_thr", 8),
        ("run3_lookahead_flag", "lookahead", "flag_thr", 9)]


def _bin_index_thr(x: np.ndarray, nb: int, thr: float) -> np.ndarray:
    edges = np.percentile(x, np.linspace(0.0, 100.0, nb + 1))[1:-1]
    edges = np.unique(np.concatenate([edges, [thr]]))
    return np.searchsorted(edges, x, side="right").astype(np.int64)


def group_keys_thr(states: np.ndarray, runmax_prev: np.ndarray, nb: int, thr: float) -> np.ndarray:
    """Percentile bins of the value and of its running maximum, with the discovery level as an edge of both.

    No group straddles the level, so for the discovery rule a report at a look is a union of groups.
    """
    n, T = states.shape
    nb = int(min(nb, max(2, n // 5)))
    keys = np.zeros((n, T), dtype=np.int64)
    for s in range(T):
        b1 = _bin_index_thr(states[:, s], nb, thr)
        b2 = _bin_index_thr(runmax_prev[:, s], nb, thr)
        keys[:, s] = b1 * (nb + 2) + b2
    return keys


def group_keys_flag_thr(states: np.ndarray, runmax_prev: np.ndarray, nb: int, thr: float) -> np.ndarray:
    """The groups of `group_keys_thr`, split by the value's position against the running maximum before the look."""
    base = group_keys_thr(states, runmax_prev, nb, thr)
    flag = np.where(states > runmax_prev + 1e-12, 2, np.where(states >= runmax_prev - 1e-12, 1, 0))
    return base * 3 + flag.astype(np.int64)


def make_keys(states: np.ndarray, runmax_prev: np.ndarray, grouping: str, thr: float) -> np.ndarray:
    if grouping == "state_max_thr":
        return group_keys_thr(states, runmax_prev, panel.M_BINS, thr)
    if grouping == "flag_thr":
        return group_keys_flag_thr(states, runmax_prev, panel.M_BINS, thr)
    return panel.group_keys(states, runmax_prev, grouping, panel.M_BINS)


def index_field(keys: np.ndarray, taus: np.ndarray, states: np.ndarray, T: int,
                fit: np.ndarray | None = None, with_rep: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The index of each trajectory, and the sum over looks of its log e-value times the group frequency of a report.

    `fit` masks the trajectories on which the group frequencies are estimated (None: all of them). A group without a
    fitted trajectory reads the fitted marginal frequency of a report at that look.
    """
    n = len(taus)
    a_hat = np.zeros(n)
    rep = np.zeros(n)
    for s in range(T):
        col = keys[:, s]
        eq = (taus == s).astype(np.float64)
        if fit is None:
            freq = panel._group_freq(col, eq)
        else:
            m = int(col.max()) + 1
            cnt = np.bincount(col[fit], minlength=m)
            num = np.bincount(col[fit], weights=eq[fit], minlength=m)
            per = np.where(cnt > 0, num / np.maximum(cnt, 1), float(eq[fit].mean()))
            freq = per[col]
        a_hat += freq
        if with_rep:
            rep += states[:, s] * freq
    return a_hat, rep


def _floor(real: float, draws: list[float], prefix: str) -> dict:
    fm = float(np.mean(draws))
    fsd = float(np.std(draws, ddof=1)) if len(draws) > 1 else 0.0
    return {f"{prefix}_floor_mean": fm, f"{prefix}_floor_sd": fsd,
            f"{prefix}_excess": real - fm,
            f"{prefix}_excess_z": ((real - fm) / fsd) if fsd > 1e-12 else float("nan")}


def index_readings(keys: np.ndarray, taus: np.ndarray, states: np.ndarray, T: int, n_perm: int, seed: int) -> dict:
    """The index readings of a cell: moments and percentiles, the cross-fitted mean, and the floors."""
    n = len(taus)
    a_hat, rep = index_field(keys, taus, states, T)
    v_tau = states[np.arange(n), taus]
    v_fin = states[:, -1]
    rng = np.random.default_rng(seed)
    half = rng.permutation(n) < n // 2
    a0, _ = index_field(keys, taus, states, T, fit=half, with_rep=False)
    a1, _ = index_field(keys, taus, states, T, fit=~half, with_rep=False)
    q = np.percentile(a_hat, [5, 25, 50, 75, 95])
    sd = float(np.std(a_hat, ddof=1))
    cov = float(np.cov(v_fin, a_hat)[0, 1])
    sd_vtau = float(np.std(v_tau, ddof=1))
    out = {
        "index_mean": float(np.mean(a_hat)),
        "index_mean_crossfit": float(0.5 * (np.mean(a0[~half]) + np.mean(a1[half]))),
        "index_sd": sd,
        "index_q05": float(q[0]), "index_q25": float(q[1]), "index_q50": float(q[2]),
        "index_q75": float(q[3]), "index_q95": float(q[4]),
        "index_min": float(np.min(a_hat)), "index_max": float(np.max(a_hat)),
        "index_frac_near_one": float(np.mean(np.abs(a_hat - 1.0) <= NEAR_ONE)),
        "cov_final_state_index": cov,
        "mean_state_at_tau": float(np.mean(v_tau)),
        "rep_sum": float(np.mean(rep)),
        "rep_residual": float(np.mean(v_tau) - np.mean(rep)),
        "rep_residual_rel": (float(np.mean(v_tau) - np.mean(rep)) / sd_vtau) if sd_vtau > 1e-12
        else float("nan"),
    }
    if n_perm > 0:
        sds, covs = [], []
        for _ in range(n_perm):
            ap, _ = index_field(keys, taus[rng.permutation(n)], states, T, with_rep=False)
            sds.append(float(np.std(ap, ddof=1)))
            covs.append(float(np.cov(v_fin, ap)[0, 1]))
        out.update(_floor(sd, sds, "index_sd"))
        out.update(_floor(cov, covs, "cov_final"))
    return out


def debt_readings(keys: np.ndarray, taus: np.ndarray, T: int, n_perm: int, seed: int) -> dict:
    """The estimated debt of a cell with its permutation floor."""
    debt = panel.estimate_debt(keys, taus, T)
    out = {"debt": debt}
    if n_perm > 0:
        fm, fsd = panel.permutation_floor(keys, taus, T, n_perm, seed)
        out.update({"debt_permutation_floor": fm, "debt_permutation_sd": fsd,
                    "debt_excess_over_floor": debt - fm,
                    "debt_excess_z": ((debt - fm) / fsd) if fsd > 1e-12 else float("nan")})
    return out


def report_times(ens: dict, rule: str) -> tuple[np.ndarray | None, np.ndarray]:
    """The reported look of every trajectory and, for the best-of-K rule, the mask of the selected ones."""
    states, T = ens["states"], ens["T"]
    if rule == "discovery":
        return None, panel.taus_discovery(states, T)
    if rule == "lastmax":
        return None, panel.taus_lastmax(states)
    if rule == "lookahead":
        return None, panel.taus_lookahead(states)
    if rule == "bestofk":
        return panel.taus_bestofk(states, ens["test_key"])
    raise ValueError(rule)


def run_cell(ens: dict, rule: str, grouping: str, pos: int, n_perm: int, thr: float) -> dict:
    T = ens["T"]
    sel, taus = report_times(ens, rule)
    if sel is None:
        st, rm, tt = ens["states"], ens["runmax_prev"], taus
    else:
        st, rm, tt = ens["states"][sel], ens["runmax_prev"][sel], taus[sel]
    res = {"rule": rule, "grouping": grouping, "n_realisations": int(len(tt)),
           "tau_mean": float(np.mean(tt)) if len(tt) else float("nan"),
           "tau_frac_censored": float(np.mean(tt == T - 1)) if len(tt) else float("nan")}
    if len(tt) < 20:
        return res
    keys = make_keys(st, rm, grouping, thr)
    res["n_groups_max"] = int(keys.max()) + 1
    seed = SEED_BASE + 17 * pos
    res.update(debt_readings(keys, tt, T, n_perm, seed))
    res.update(index_readings(keys, tt, st, T, n_perm, seed + INDEX_SEED_OFFSET))
    return res


def run(mode: str, data_dir: Path) -> dict:
    t0 = time.time()
    small = mode in ("smoke", "synthetic")
    t_looks = 12 if small else panel.T_LOOKS
    r_reps = 4 if small else panel.R_REPS
    n_perm = 40 if small else panel.N_PERM
    provenance: dict = {"mode": mode, "t_looks": t_looks, "r_reps": r_reps, "n_perm": n_perm,
                        "ensemble_code": "upworthy_timing_panel.py (imported)"}
    months = panel.load_months(mode, provenance, data_dir)
    thr = float(np.log(1.0 / panel.ALPHA))

    cells = []
    unit_models = ["iid"] if small else ["iid", "wor"]
    for um in unit_models:
        ens = panel.build_ensemble(months, um, t_looks, r_reps, SEED_BASE)
        provenance.setdefault("ensemble", {})[um] = {
            "n_trajectories": int(ens["states"].shape[0]), "n_tests": ens["n_tests"], "T": ens["T"]}
        for cell_id, rule, grouping, pos in GRID:
            res = run_cell(ens, rule, grouping, pos, n_perm, thr)
            res["cell_id"] = f"{cell_id}__{um}"
            res["unit_model"] = um
            cells.append(res)
            print(f"{res['cell_id']} done at {time.time() - t0:.1f}s", flush=True)

    return {"mode": mode, "provenance": provenance, "cells": cells, "checks": _checks(cells),
            "wall_seconds": round(time.time() - t0, 2)}


def _checks(cells: list[dict]) -> dict:
    """The mean index, the exactness of the stopping time's index, and the excesses of the maximum rules."""
    by_id = {c["cell_id"]: c for c in cells}
    checks: dict = {}
    for c in cells:
        if "index_mean" in c:
            checks.setdefault("index_mean_max_abs_dev", 0.0)
            checks["index_mean_max_abs_dev"] = max(checks["index_mean_max_abs_dev"],
                                                   abs(c["index_mean"] - 1.0))
    for um in ("iid", "wor"):
        for cal in ("calibration_thr", "calibration_flag"):
            c = by_id.get(f"{cal}__{um}")
            if c and "index_min" in c:
                checks[f"{cal}_index_exact__{um}"] = bool(
                    abs(c["index_min"] - 1.0) <= 1e-9 and abs(c["index_max"] - 1.0) <= 1e-9)
        c = by_id.get(f"calibration__{um}")
        if c and "index_sd_excess_z" in c:
            checks[f"calibration_state_max_index_sd_excess_z__{um}"] = c["index_sd_excess_z"]
        for run_id in ("run1_lastmax", "run2_bestofk", "run3_lookahead"):
            c = by_id.get(f"{run_id}_flag__{um}")
            if c and "index_sd_excess_z" in c:
                checks[f"{run_id}_flag_index_sd_excess_z__{um}"] = c["index_sd_excess_z"]
                checks[f"{run_id}_flag_cov_final_excess_z__{um}"] = c["cov_final_excess_z"]
                checks[f"{run_id}_flag_anticipation_detected__{um}"] = bool(
                    c["index_sd_excess_z"] > 2.0 and c["cov_final_excess_z"] > 2.0)
    return checks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", default="smoke", choices=["synthetic", "smoke", "full"])
    ap.add_argument("--data", type=Path, default=panel.DATA_DIR, help="folder of the archive file (default: ../data/)")
    ap.add_argument("--out", type=Path, default=panel.OUTPUT_DIR,
                    help="output folder (default: output/ beside this script)")
    args = ap.parse_args()

    result = run(args.mode, args.data)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.mode == "full" else f".{args.mode}"
    out_path = out_dir / f"upworthy_anticipation_index_summary{suffix}.json"
    out_path.write_text(json.dumps(result, indent=2, default=float))
    print(f"mode={args.mode} wrote {out_path} ({result['wall_seconds']}s)")
    for c in result["cells"]:
        print(f"  {c['cell_id']:24s} n={c['n_realisations']:6d} "
              f"A sd={c.get('index_sd', float('nan')):.4f} z={c.get('index_sd_excess_z', float('nan')):+.2f} "
              f"[{c.get('index_min', float('nan')):.3f},{c.get('index_max', float('nan')):.3f}] "
              f"cov z={c.get('cov_final_excess_z', float('nan')):+.2f} "
              f"debt={c.get('debt', float('nan')):+.4f} rep_res={c.get('rep_residual', float('nan')):+.4f}")
    print(f"checks: {json.dumps(result['checks'], default=float)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
