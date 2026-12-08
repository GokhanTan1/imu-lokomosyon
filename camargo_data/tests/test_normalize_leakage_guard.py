from __future__ import annotations

from pathlib import Path
import tempfile

import pandas as pd

from config import SplitConfig
from config.settings import Paths, ProcessingConfig
from config.settings import IMU18
from data.splits import fixed_split
from features.normalize import run_train_only_normalization


def test_train_only_normalization_no_val_test_in_fit_path() -> None:
    split = fixed_split(SplitConfig())
    train_ids = set(split.train)

    # Synthetic path-style guard mirroring features.normalize selection logic:
    # only files whose subject folder is in train_ids should be selected.
    fake_paths = [
        Path("gravity/AB06/level/a.csv"),
        Path("gravity/AB20/level/b.csv"),
        Path("gravity/AB25/level/c.csv"),
    ]
    selected = [p for p in fake_paths if p.parts[-3] in train_ids]
    assert all(p.parts[-3] in train_ids for p in selected)
    assert not any(p.parts[-3] == "AB20" for p in selected)
    assert not any(p.parts[-3] == "AB25" for p in selected)


def test_imu18_columns_constant_count() -> None:
    assert len(IMU18) == 18
    assert len(set(IMU18)) == 18


def test_normalizer_fits_train_subjects_only_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # build minimal project layout
        (root / "data" / "normalized_csv" / "_pre_norm" / "gravity").mkdir(parents=True, exist_ok=True)

        # one train subject (AB06), one val subject (AB20)
        for sid, val in [("AB06", 1.0), ("AB20", 100.0)]:
            p = root / "data" / "normalized_csv" / "_pre_norm" / "gravity" / sid / "level"
            p.mkdir(parents=True, exist_ok=True)
            row = {c: val for c in IMU18}
            row.update(
                {
                    "subject_id": sid,
                    "session_id": "S1",
                    "activity": "levelground",
                    "file_id": "F1",
                    "sample_index": 0,
                    "sample_time_sec": 0.0,
                    "raw_time": 0.0,
                    "raw_label": "walk",
                    "main_class": 0,
                    "trans_class": -100,
                }
            )
            pd.DataFrame([row]).to_csv(p / "s1__f1.csv", index=False)

        paths = Paths(project_root=root)
        out = run_train_only_normalization(paths, ProcessingConfig())
        assert out["variants"] >= 1
        row = next(r for r in out["rows"] if r["variant"] == "gravity_standard")
        assert row["train_segment_rows"]["levelground"] == 1
        assert row["train_segment_files"]["levelground"] == 1

        # standard scaler should center train value ~1.0, not influenced by val value 100.0
        scaler_path = root / "data" / "reports" / "scalers" / "gravity_standard.json"
        assert scaler_path.exists()
        import json

        sc = json.loads(scaler_path.read_text(encoding="utf-8"))
        for c in IMU18:
            assert abs(float(sc["center"][c]) - 1.0) < 1e-6


def test_normalizer_supports_custom_train_subjects_with_tagged_outputs() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        (root / "data" / "normalized_csv" / "_pre_norm" / "gravity").mkdir(parents=True, exist_ok=True)

        for sid, val in [("AB06", 1.0), ("AB20", 100.0)]:
            p = root / "data" / "normalized_csv" / "_pre_norm" / "gravity" / sid / "level"
            p.mkdir(parents=True, exist_ok=True)
            row = {c: val for c in IMU18}
            row.update(
                {
                    "subject_id": sid,
                    "session_id": "S1",
                    "activity": "levelground",
                    "file_id": "F1",
                    "sample_index": 0,
                    "sample_time_sec": 0.0,
                    "raw_time": 0.0,
                    "raw_label": "walk",
                    "main_class": 0,
                    "trans_class": -100,
                }
            )
            pd.DataFrame([row]).to_csv(p / "s1__f1.csv", index=False)

        paths = Paths(project_root=root)
        out = run_train_only_normalization(
            paths,
            ProcessingConfig(),
            train_subjects=("AB20",),
            out_tag="loso_test_AB06",
        )
        assert out["out_tag"] == "loso_test_AB06"
        row = next(r for r in out["rows"] if r["variant"] == "gravity_standard")
        assert row["train_segment_rows"]["levelground"] == 1

        scaler_path = root / "data" / "reports" / "scalers" / "loso_test_AB06" / "gravity_standard.json"
        assert scaler_path.exists()

        import json

        sc = json.loads(scaler_path.read_text(encoding="utf-8"))
        for c in IMU18:
            assert abs(float(sc["center"][c]) - 100.0) < 1e-6

        tagged_csv = (
            root
            / "data"
            / "normalized_csv"
            / "_split_aware"
            / "loso_test_AB06"
            / "gravity_standard"
            / "AB20"
            / "level"
            / "s1__f1.csv"
        )
        assert tagged_csv.exists()
