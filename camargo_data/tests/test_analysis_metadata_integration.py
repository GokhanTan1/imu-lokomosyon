from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis.stats import analyze_runs


def test_analyze_runs_surfaces_metadata_columns_and_summary(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "loso" / "s1" / "d1" / "tcn"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "protocol": "loso",
                "dataset": "d1",
                "split_id": "s1",
                "model": "tcn",
                "experiment_tag": "seg_mainonly_fixed",
                "task_mode": "main_only",
                "main_training": {"label_mode": "majority"},
                "transition_training": {"label_mode": "buffered-center", "enabled": False},
                "dataset_meta": {"sensor_preset": "shank_thigh", "transition_task_enabled": False, "task_mode": "main_only"},
                "personalization": {"enabled": True, "duration_sec": 30.0},
                "runtime": {
                    "device": "cpu",
                    "test_windows": 128,
                    "test_inference_sec": 0.64,
                    "test_latency_ms_per_window": 5.0,
                    "test_throughput_windows_per_sec": 200.0,
                },
                "calibration": {"transition_enabled": False},
                "test_metrics": {
                    "main": {"macro_f1": 0.73},
                    "main_subject": {"per_subject": {"AB01": 0.70, "AB02": 0.76}},
                },
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "artifacts.json").write_text(
        json.dumps(
            {
                "config_snapshot": {
                    "train_config": {
                        "dataset_name": "d1",
                        "model_name": "tcn",
                        "protocol": "loso",
                        "split_id": "s1",
                        "main_label_mode": "majority",
                        "transition_label_mode": "buffered-center",
                        "sensor_preset": "shank_thigh",
                        "experiment_tag": "seg_mainonly_fixed",
                        "transition_task_enabled": False,
                        "transition_calibration_enabled": False,
                        "personalization_duration_sec": 30.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "analysis"
    summary = analyze_runs(tmp_path / "runs", out_dir)
    assert Path(summary["outputs"]["metadata_slice_summary_csv"]).exists()

    all_runs = pd.read_csv(out_dir / "all_runs.csv")
    assert set(all_runs.columns).issuperset(
        {
            "main_label_mode",
            "transition_label_mode",
            "sensor_preset",
            "personalization_duration_sec",
            "transition_calibration_enabled",
            "experiment_tag",
            "transition_task_enabled",
            "task_mode",
            "comparison_group",
            "runtime_device",
            "runtime_test_windows",
            "runtime_test_inference_sec",
            "runtime_test_latency_ms_per_window",
            "runtime_test_throughput_windows_per_sec",
        }
    )
    assert all_runs.loc[0, "main_label_mode"] == "majority"
    assert all_runs.loc[0, "sensor_preset"] == "shank_thigh"
    assert all_runs.loc[0, "experiment_tag"] == "seg_mainonly_fixed"
    assert bool(all_runs.loc[0, "transition_task_enabled"]) is False
    assert all_runs.loc[0, "runtime_device"] == "cpu"
    assert float(all_runs.loc[0, "runtime_test_latency_ms_per_window"]) == 5.0

    meta = pd.read_csv(out_dir / "metadata_slice_summary.csv")
    assert not meta.empty
    assert set(meta.columns).issuperset({"main_label_mode", "transition_label_mode", "sensor_preset", "experiment_tag", "task_mode", "count", "mean"})
