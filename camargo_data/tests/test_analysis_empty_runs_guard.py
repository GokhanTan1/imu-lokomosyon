from __future__ import annotations

from pathlib import Path

import pytest

from analysis.stats import analyze_runs


def test_analyze_runs_raises_when_runs_are_empty(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    out = tmp_path / "analysis"
    runs.mkdir(parents=True, exist_ok=True)
    with pytest.raises(RuntimeError):
        analyze_runs(runs, out)


def test_analyze_runs_can_allow_empty(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    out = tmp_path / "analysis"
    runs.mkdir(parents=True, exist_ok=True)
    summary = analyze_runs(runs, out, fail_on_empty=False)
    assert summary["records"] == 0
