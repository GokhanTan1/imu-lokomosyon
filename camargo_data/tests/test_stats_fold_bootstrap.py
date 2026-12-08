from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis.stats import analyze_runs


def _write_result(run_dir: Path, *, protocol: str, dataset: str, split_id: str, model: str, f1: float) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": protocol,
        "dataset": dataset,
        "split_id": split_id,
        "model": model,
        "test_metrics": {
            "main": {"macro_f1": f1},
            "main_subject": {"per_subject": {"AB01": f1, "AB02": max(0.0, f1 - 0.1)}},
        },
    }
    (run_dir / "results.json").write_text(json.dumps(payload), encoding="utf-8")


def test_bootstrap_contains_fold_and_subject_units(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _write_result(runs / "loso" / "s1" / "d1" / "m1", protocol="loso", dataset="d1", split_id="s1", model="m1", f1=0.71)
    _write_result(runs / "loso" / "s2" / "d1" / "m1", protocol="loso", dataset="d1", split_id="s2", model="m1", f1=0.74)
    out = tmp_path / "analysis"
    analyze_runs(runs, out)
    df = pd.read_csv(out / "bootstrap_subject_ci.csv")
    assert "unit" in df.columns
    assert set(df["unit"].dropna().astype(str)).issuperset({"subject", "fold"})

