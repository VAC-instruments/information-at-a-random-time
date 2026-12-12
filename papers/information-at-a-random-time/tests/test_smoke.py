"""The quick check, the notebook that reads the stored results back, and one script, under pytest."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(script: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_smoke() -> None:
    result = _run(ROOT / "smoke_test.py")
    assert result.returncode == 0, (
        f"smoke_test.py exited {result.returncode}\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )
    assert "SMOKE PASS" in result.stdout


def test_notebook_replays_the_stored_results() -> None:
    result = _run(ROOT / "notebooks" / "eval_reproduction.py")
    assert result.returncode == 0, (
        f"the replay notebook exited {result.returncode}\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )
    assert "all reproduction checks passed" in result.stdout


def test_taxonomy_script_closes_its_identities() -> None:
    result = _run(ROOT / "reproduce" / "survival_factorization_taxonomy.py")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout
