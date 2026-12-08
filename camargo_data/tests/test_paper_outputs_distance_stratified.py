from __future__ import annotations

import json
from pathlib import Path

from analysis.plots import make_paper_outputs


def test_paper_outputs_include_distance_stratified_table(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    p = runs_root / "loso" / "s1" / "d1" / "m1"
    p.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "loso",
        "dataset": "d1",
        "split_id": "s1",
        "model": "m1",
        "test_metrics": {
            "main": {"macro_f1": 0.7, "balanced_accuracy": 0.68, "mcc": 0.55},
            "main_boundary_stratified": {
                "distance_buckets": {
                    "d_00_10": {"macro_f1": 0.61, "balanced_accuracy": 0.6, "mcc": 0.45},
                    "d_11_20": {"macro_f1": 0.67, "balanced_accuracy": 0.66, "mcc": 0.5},
                }
            },
        },
    }
    (p / "results.json").write_text(json.dumps(payload), encoding="utf-8")
    out = make_paper_outputs(runs_root, tmp_path / "analysis")
    assert "distance_stratified_performance_csv" in out
    assert Path(out["distance_stratified_performance_csv"]).exists()

