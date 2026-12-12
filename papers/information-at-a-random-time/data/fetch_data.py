"""Fetch the public inputs of the scripts in reproduce/.

The notebooks need none of these files, because they read the stored results in results/. The files are in three groups:

  compare       The table of the COMPare project (Goldacre et al., Trials 2019;20:118), as the CSV export of a public
                Google sheet, for compare_mini.py. It goes to data/.
  upworthy      The exploratory file of the Upworthy Research Archive (https://osf.io/jd64p/, CC BY 4.0), for
                upworthy_timing_panel.py and upworthy_anticipation_index.py. It goes to data/.
  leaderboards  The evaluation tables of the Papers-with-Code archive and the accuracy table of imagenet-testbed, for
                pwc_full.py (138 MB). They go to reproduce/.pwc_cache/.

The scripts of the last two groups also download their files themselves. The records of ClinicalTrials.gov that
compare_full.py reads are in results/, and current_record_concordance.py reads the live registry.

Run from the folder of the README, for all groups or for the groups that you name:

    python data/fetch_data.py
    python data/fetch_data.py compare upworthy

A file that is already there is not downloaded again. Each file is compared with the sha256 of the copy that the stored
results were computed from. The COMPare sheet is live, so a different digest gives a message there. For every other file
it is an error.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMPARE = "data/registered_vs_published_outcomes.csv"
CACHE = "reproduce/.pwc_cache"
SHARD = "https://huggingface.co/datasets/pwc-archive/evaluation-tables/resolve/main/data/train-0000{}-of-00004.parquet"
TESTBED = "https://raw.githubusercontent.com/modestyachts/imagenet-testbed/master/robustness_top1s.csv"

#: group -> (file in the folder, address, sha256 of the copy behind the stored results)
FILES: dict[str, list[tuple[str, str, str]]] = {
    "compare": [
        (COMPARE,
         "https://docs.google.com/spreadsheets/d/1EgNcKJ_p4v7P0JNq5GSElKGvDX88z8QZN52n8C-yQAc/gviz/tq?tqx=out:csv",
         "a0f6f1d7ffb9ef9e22a405f38e3076b67dc8d66a6e865c1d99c78eb7151ed5df"),
    ],
    "upworthy": [
        ("data/upworthy-archive-exploratory-packages-03.12.2020.csv", "https://osf.io/download/3vqmp/",
         "8368313b060f4015a0c6fb34e6d788163cee29554144aba9390b14922eb9d8ce"),
    ],
    "leaderboards": [
        (f"{CACHE}/pwc_train-00000.parquet", SHARD.format(0),
         "2b78d66e8dc616eb87f43bb21ae0dfe9c74ac54e85bda822293fec7f914e918d"),
        (f"{CACHE}/pwc_train-00001.parquet", SHARD.format(1),
         "f2fcd10ea12f23d53a8c47fb80cffa287296c75047caafdba358cb071761c51b"),
        (f"{CACHE}/pwc_train-00002.parquet", SHARD.format(2),
         "159098c3413e9b46411f683ba291d544d8d4122daa1eb3733700ff96a516a0e2"),
        (f"{CACHE}/pwc_train-00003.parquet", SHARD.format(3),
         "c168cbac73ea73c4dac85493db6ee555fba59d8c2060c155f3a7d8b9427a8c53"),
        (f"{CACHE}/robustness_top1s.csv", TESTBED,
         "6b32665be2eef1594d6d296fcb07d33fed0dd4ecacacff463841d7cb08e835f7"),
    ],
}


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name: str, url: str, digest: str) -> None:
    """Download ``url`` to ``name`` in the folder unless the file is there, and compare its sha256 with ``digest``."""
    path = ROOT / name
    if path.is_file():
        print(f"have   {name}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})  # noqa: S310 - fixed addresses
        with urllib.request.urlopen(request, timeout=300) as response, part.open("wb") as out:  # noqa: S310
            shutil.copyfileobj(response, out)
        part.replace(path)
        print(f"wrote  {name} ({path.stat().st_size:,} bytes)")
    got = _sha256(path)
    if got == digest:
        print("       sha256 as in the copy behind the stored results")
    elif name == COMPARE:
        print(f"       sha256 {got}: the sheet differs from the copy behind the stored result")
    else:
        raise SystemExit(f"{name}: sha256 {got}, expected {digest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch the public inputs of the scripts in reproduce/.")
    parser.add_argument("groups", nargs="*", metavar="group", help=f"one or more of {', '.join(FILES)} (default: all)")
    groups = parser.parse_args().groups or list(FILES)
    unknown = sorted(set(groups) - set(FILES))
    if unknown:
        parser.error(f"unknown group {', '.join(unknown)}; the groups are {', '.join(FILES)}")
    for group in groups:
        for name, url, digest in FILES[group]:
            fetch(name, url, digest)


if __name__ == "__main__":
    main()
