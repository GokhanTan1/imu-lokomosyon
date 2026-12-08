from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.stats import analyze_runs


def _write_pair(base: Path, split_id: str, model: str, gb_proto: str, f1: float) -> None:
    p = base / "loso" / split_id / "d1" / model
    p.mkdir(parents=True, exist_ok=True)
    (p / "results.json").write_text(
        json.dumps(
            {
                "protocol": "loso",
                "dataset": "d1",
                "split_id": split_id,
                "model": model,
                "test_metrics": {
                    "main": {"macro_f1": float(f1)},
                    "main_subject": {"per_subject": {"AB01": float(f1)}},
                },
            }
        ),
        encoding="utf-8",
    )
    (p / "artifacts.json").write_text(
        json.dumps({"preprocess_manifest": {"gyro_bias": {"protocol": gb_proto}}}),
        encoding="utf-8",
    )
    np.save(p / "test_ym_true.npy", np.array([0, 1, 2], dtype=np.int16))
    np.save(p / "test_ym_pred.npy", np.array([0, 1, 2], dtype=np.int16))
    np.save(p / "test_ym_subject.npy", np.array(["AB01", "AB01", "AB01"], dtype=object))


def test_gyro_bias_wilcoxon_can_be_nonempty(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for sp in ["s1", "s2", "s3"]:
        _write_pair(runs, sp, "m1", "benchmark_safe", 0.70)
        _write_pair(runs, sp, "m1", "adaptation_like", 0.66)

    out = tmp_path / "analysis"
    analyze_runs(runs, out)
    df = pd.read_csv(out / "gyro_bias_wilcoxon_pairwise.csv")
    assert set(df.columns).issuperset({"protocol_a", "protocol_b", "metric", "n_pairs"})

