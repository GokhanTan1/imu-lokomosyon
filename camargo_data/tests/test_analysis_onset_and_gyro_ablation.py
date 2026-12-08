from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.stats import analyze_runs


def _write_run(
    p: Path,
    *,
    protocol: str,
    dataset: str,
    split_id: str,
    model: str,
    main_f1: float,
    onset_f1_100: float,
    gyro_bias_protocol: str,
) -> None:
    p.mkdir(parents=True, exist_ok=True)
    results = {
        "protocol": protocol,
        "dataset": dataset,
        "split_id": split_id,
        "model": model,
        "test_metrics": {
            "main": {"macro_f1": float(main_f1)},
            "main_subject": {"per_subject": {"AB01": float(main_f1), "AB02": float(max(0.0, main_f1 - 0.05))}},
            "onset": {"tolerance": {"100": {"f1": float(onset_f1_100)}}},
            "onset_by_subject": {
                "AB01": {"tolerance": {"100": {"f1": float(onset_f1_100)}}},
                "AB02": {"tolerance": {"100": {"f1": float(max(0.0, onset_f1_100 - 0.05))}}},
            },
        },
    }
    (p / "results.json").write_text(json.dumps(results), encoding="utf-8")
    artifacts = {
        "preprocess_manifest": {
            "gyro_bias": {
                "protocol": gyro_bias_protocol,
            }
        }
    }
    (p / "artifacts.json").write_text(json.dumps(artifacts), encoding="utf-8")

    # event-level timing significance için ham onset dizileri
    y_true = np.array([-100, -100, 2, 2, -100, 6, 6, -100], dtype=np.int16)
    # model farkı oluşturmak için küçük gecikme
    if model == "m1":
        y_pred = np.array([-100, -100, 2, 2, -100, 6, 6, -100], dtype=np.int16)
    else:
        y_pred = np.array([-100, -100, -100, 2, -100, -100, 6, -100], dtype=np.int16)
    t = np.array([0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35], dtype=np.float32)
    s = np.array(["AB01", "AB01", "AB01", "AB01", "AB02", "AB02", "AB02", "AB02"], dtype=object)
    np.save(p / "test_yt_all_true.npy", y_true)
    np.save(p / "test_yt_all_pred.npy", y_pred)
    np.save(p / "test_window_center_time.npy", t)
    np.save(p / "test_window_subject.npy", s)


def test_analyze_runs_writes_onset_and_gyro_outputs(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    # 3 split eşleşmesi: onset Wilcoxon için yeterli çift (>=3)
    for split_id, a, b in [
        ("s1", 0.55, 0.50),
        ("s2", 0.58, 0.52),
        ("s3", 0.60, 0.54),
    ]:
        _write_run(
            runs / "loso" / split_id / "d1" / "m1",
            protocol="loso",
            dataset="d1",
            split_id=split_id,
            model="m1",
            main_f1=0.75,
            onset_f1_100=a,
            gyro_bias_protocol="benchmark_safe",
        )
        _write_run(
            runs / "loso" / split_id / "d1" / "m2",
            protocol="loso",
            dataset="d1",
            split_id=split_id,
            model="m2",
            main_f1=0.70,
            onset_f1_100=b,
            gyro_bias_protocol="adaptation_like",
        )

    out = tmp_path / "analysis"
    summary = analyze_runs(runs, out)
    assert Path(summary["outputs"]["onset_wilcoxon_csv"]).exists()
    assert Path(summary["outputs"]["onset_timing_wilcoxon_csv"]).exists()
    assert Path(summary["outputs"]["distance_bucket_wilcoxon_csv"]).exists()
    assert Path(summary["outputs"]["gyro_bias_ablation_csv"]).exists()
    assert Path(summary["outputs"]["gyro_bias_wilcoxon_csv"]).exists()

    odf = pd.read_csv(out / "onset_wilcoxon_pairwise.csv")
    assert not odf.empty
    assert "metric" in odf.columns
    assert "onset_f1_tol100ms" in set(odf["metric"].astype(str))
    assert set(odf["unit"].astype(str)).issuperset({"fold", "subject"})

    tdf = pd.read_csv(out / "onset_timing_wilcoxon_pairwise.csv")
    assert set(tdf.columns).issuperset({"metric", "unit", "n_pairs", "p_value"})
    assert "onset_timing_mae_ms_tol100" in set(tdf["metric"].astype(str))

    gdf = pd.read_csv(out / "gyro_bias_ablation.csv")
    assert not gdf.empty
    assert "gyro_bias_protocol" in gdf.columns
    assert set(gdf["gyro_bias_protocol"].astype(str)).issuperset({"benchmark_safe", "adaptation_like"})

    gw = pd.read_csv(out / "gyro_bias_wilcoxon_pairwise.csv")
    assert set(gw.columns).issuperset({"protocol_a", "protocol_b", "metric", "unit"})
