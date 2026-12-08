from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from config.settings import IMU18, Paths, ProcessingConfig
from data.windowing import _sliding, _window_targets, run_window_npz_pipeline


def test_sliding_window_stays_in_bounds() -> None:
    x = np.random.randn(25, 18).astype(np.float32)
    w = 10
    s = 4
    xw, starts = _sliding(x, w=w, s=s)
    assert xw.shape[1] == w
    assert len(starts) == len(xw)
    assert int(starts.min()) >= 0
    assert int(starts.max()) <= (len(x) - w)


def test_window_targets_transition_modes_and_boundary_flags() -> None:
    n = 60
    df = pd.DataFrame(
        {
            "main_class": [0] * n,
            "trans_class": ([-100] * 24) + ([2] * 12) + ([-100] * 24),
        }
    )
    out_center = _window_targets(
        df,
        w=15,
        s=5,
        boundary_thr=5,
        transition_label_mode="center",
        transition_shift_samples=3,
        transition_buffer_samples=4,
    )
    out_start = _window_targets(
        df,
        w=15,
        s=5,
        boundary_thr=5,
        transition_label_mode="start",
        transition_shift_samples=3,
        transition_buffer_samples=4,
    )
    out_majority = _window_targets(
        df,
        w=15,
        s=5,
        boundary_thr=5,
        transition_label_mode="majority",
        transition_shift_samples=3,
        transition_buffer_samples=4,
    )
    out_shifted = _window_targets(
        df,
        w=15,
        s=5,
        boundary_thr=5,
        transition_label_mode="shifted",
        transition_shift_samples=3,
        transition_buffer_samples=4,
    )
    assert len(out_center["y_trans_selected"]) == len(out_center["window_center_idx"])
    assert len(out_start["y_trans_selected"]) == len(out_center["y_trans_selected"])
    assert len(out_majority["y_trans_selected"]) == len(out_center["y_trans_selected"])
    assert len(out_shifted["y_trans_selected"]) == len(out_center["y_trans_selected"])
    assert np.any(out_center["is_near_transition_boundary"] == 1)
    assert np.any(out_center["distance_to_nearest_transition_boundary"] <= 5)
    assert out_center["y_trans_selected"].tolist() == [-100, -100, -100, -100, 2, 2, -100, -100, -100, -100]
    assert out_start["y_trans_selected"].tolist() == [-100, -100, -100, -100, -100, 2, 2, 2, -100, -100]
    assert out_shifted["y_trans_selected"].tolist() == [-100, -100, -100, 2, 2, 2, -100, -100, -100, -100]
    assert np.array_equal(out_start["y_trans_start"], out_start["y_trans_selected"])
    assert np.array_equal(out_shifted["y_trans_shifted"], out_shifted["y_trans_selected"])


def test_window_npz_preserves_segment_metadata_and_activity_counts() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src_dir = root / "data" / "normalized_csv" / "gravity_standard" / "AB06" / "ramp_asc"
        src_dir.mkdir(parents=True, exist_ok=True)

        n = 70
        df = pd.DataFrame({c: np.linspace(0.0, 1.0, n, dtype=np.float32) for c in IMU18})
        df.insert(0, "subject_id", ["AB06"] * n)
        df.insert(1, "session_id", ["S1"] * n)
        df.insert(2, "activity", ["ramp_asc"] * n)
        df.insert(3, "activity_family", ["ramp"] * n)
        df.insert(4, "file_id", ["trial__seg01"] * n)
        df.insert(5, "segment_id", [1] * n)
        df.insert(6, "segment_type", ["ramp_asc"] * n)
        df.insert(7, "sample_index", np.arange(n, dtype=int))
        df.insert(8, "sample_time_sec", np.arange(n, dtype=float) * 0.01)
        df.insert(9, "raw_time", np.arange(n, dtype=float) * 0.01)
        df.insert(10, "raw_label", ["rampascent"] * n)
        df.insert(11, "main_class", [1] * n)
        df.insert(12, "trans_class", [-100] * n)
        csv_path = src_dir / "S1__trial__seg01.csv"
        df.to_csv(csv_path, index=False)

        paths = Paths(project_root=root)
        out = run_window_npz_pipeline(
            paths,
            ProcessingConfig(),
            dataset_names=("gravity_standard_w64_s10",),
        )
        assert out["datasets"] == 1

        npz_path = root / "data" / "npz" / "gravity_standard_w64_s10" / "AB06" / "ramp_asc" / "S1__trial__seg01.npz"
        with np.load(npz_path, allow_pickle=True) as z:
            windows = len(z["X"])
            assert str(z["activity_name"]) == "ramp_asc"
            assert str(z["activity_family"]) == "ramp"
            assert str(z["segment_type"]) == "ramp_asc"
            assert int(z["segment_id"]) == 1
            assert int(z["activity_code"]) == 1

        summary = json.loads(
            (root / "data" / "npz" / "gravity_standard_w64_s10" / "dataset_summary.json").read_text(encoding="utf-8")
        )
        assert summary["activity_window_counts"]["ramp_asc"] == windows
        assert summary["activity_file_counts"]["ramp_asc"] == 1
