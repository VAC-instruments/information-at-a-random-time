"""How often a trial's current registered primaries match its posted primaries.

The registry-scale study (compare_full.py) reads each trial's outcome library as
it stood at first registration, version 0 of the record's change history,
because a sponsor can edit the current record after the trial to match what it
posted. This script measures how closely the current record matches. On the
first results page of the registry (1000 trials with posted results, the page
compare_full.py starts from), it compares each trial's current registered
primary outcomes with its posted primary outcomes. The comparison uses the
matcher and threshold compare_full.py applies to the version-0 library, and a
trial's primaries differ when a registered primary is absent from the posted
primaries or a posted primary is absent from the registered ones. As a positive
control, the same matcher pairs each trial's current primaries with the posted
primaries of the next compared trial on the page, where nearly every pair should
differ.

The registry is live, so the output records the registry's own data timestamp,
read from the API's version endpoint. The run needs network access and takes
well under a minute. The reading in results/ is from 3 December 2026.

Run from the folder of the README:

    python reproduce/current_record_concordance.py [--out PATH]

Output: reproduce/current_record_concordance_results.json, or PATH.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # compare_full and the dashboard module it loads sit alongside

import p_hacking_dashboard_eval  # noqa: E402,F401  (compare_full loads this file by path)
import compare_full as cf  # noqa: E402

API_VERSION = "https://clinicaltrials.gov/api/v2/version"
QUERY_TERM = "AREA[HasResults]true"  # the query compare_full.py pages through
PAGE_SIZE = 1000
THRESHOLD = 0.5  # the matcher threshold compare_full.trial_ledger uses


def _current_outcomes(study: dict) -> tuple[list[str], list[str]]:
    om = study.get("protocolSection", {}).get("outcomesModule", {})
    reg_pri = [o["measure"] for o in om.get("primaryOutcomes", []) if o.get("measure")]
    reg_sec = [o["measure"] for o in om.get("secondaryOutcomes", []) if o.get("measure")]
    return reg_pri, reg_sec


def main() -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE / "current_record_concordance_results.json",
    )
    args = parser.parse_args()

    version = cf._get_json(API_VERSION)
    page = next(cf._iter_result_pages(page_size=PAGE_SIZE, max_pages=1))

    compared = []
    trials = []
    for study in page:
        posted = cf._extract_posted(study)
        if posted is None:
            continue
        reg_pri, reg_sec = _current_outcomes(study)
        if not reg_pri:
            continue
        compared.append((posted, reg_pri, reg_sec))
        rec = {**posted, "reg_pri": reg_pri, "reg_sec": reg_sec}
        ledger = cf.trial_ledger(rec, thr=THRESHOLD)
        trials.append(
            {
                "nct": posted["nct"],
                "registered_primaries": ledger["n_reg_pri"],
                "posted_primaries": ledger["n_post_pri"],
                "dropped_primaries": ledger["dropped_pri"],
                "added_primaries": ledger["added_pri"],
                "primaries_differ": ledger["switched"],
            }
        )
    if not trials:
        raise RuntimeError("no trial on the page has both current and posted primaries")

    differing = sum(1 for t in trials if t["primaries_differ"])
    count_mismatch = sum(
        1 for t in trials if t["registered_primaries"] != t["posted_primaries"]
    )
    control_differing = 0
    for (_, reg_pri, reg_sec), (posted_next, _, _) in zip(
        compared, compared[1:] + compared[:1], strict=True
    ):
        rec = {**posted_next, "reg_pri": reg_pri, "reg_sec": reg_sec}
        control_differing += cf.trial_ledger(rec, thr=THRESHOLD)["switched"]
    summary = {
        "experiment": "current_record_concordance",
        "paper": "Information at a random time",
        "registry_data_timestamp": version.get("dataTimestamp"),
        "registry_api_version": version.get("apiVersion"),
        "query": {
            "endpoint": cf.API_STUDIES,
            "query.term": QUERY_TERM,
            "pageSize": PAGE_SIZE,
            "page": 1,
        },
        "match_threshold": THRESHOLD,
        "page_trials": len(page),
        "compared_trials": len(trials),
        "differing_trials": differing,
        "agreeing_share": 1.0 - differing / len(trials),
        "count_mismatch_trials": count_mismatch,
        "control_differing_trials": control_differing,
        "control_differing_share": control_differing / len(trials),
        "trials": trials,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    shown = {k: v for k, v in summary.items() if k != "trials"}
    print(json.dumps(shown, indent=2))
    print(f"wrote {args.out.name}")
    return summary


if __name__ == "__main__":
    main()
