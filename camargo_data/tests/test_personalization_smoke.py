from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import Paths, ProcessingConfig
from data.branching import run_branch_pipeline
from data.windowing import run_window_npz_pipeline
from features.normalize import run_train_only_normalization
from training.engine import TrainConfig, train_single


def _build_clean_csv(root: Path, subject: str, rows: int = 220) -> Path:
    out_dir = root / subject / "levelground"
    out_dir.mkdir(parents=True, exist_ok=True)
    t = np.arange(rows, dtype=float) * 0.005
    main = np.zeros((rows,), dtype=int)
    seg = max(20, rows // 10)
    classes = [0, 1, 2, 3, 4]
    for i in range(rows):
        main[i] = classes[(i // seg) % len(classes)]
    trans = np.full((rows,), -100, dtype=int)
    marks = [30, 55, 80, 105, 130, 155, 180, 205]
    tcls = [0, 2, 4, 6, 8, 1, 3, 5]
    for m, tc in zip(marks, tcls):
        if m < rows:
            trans[m] = tc
    df = pd.DataFrame(
        {
            "subject_id": [subject] * rows,
            "session_id": ["S01"] * rows,
            "activity": ["levelground"] * rows,
            "file_id": ["F01"] * rows,
            "sample_index": np.arange(rows, dtype=int),
            "sample_time_sec": t,
            "raw_time": t,
            "raw_label": ["walk"] * rows,
            "main_class": main,
            "trans_class": trans,
        }
    )
    chans = [
        "foot_Accel_X", "foot_Accel_Y", "foot_Accel_Z",
        "foot_Gyro_X", "foot_Gyro_Y", "foot_Gyro_Z",
        "shank_Accel_X", "shank_Accel_Y", "shank_Accel_Z",
        "shank_Gyro_X", "shank_Gyro_Y", "shank_Gyro_Z",
        "thigh_Accel_X", "thigh_Accel_Y", "thigh_Accel_Z",
        "thigh_Gyro_X", "thigh_Gyro_Y", "thigh_Gyro_Z",
    ]
    rng = np.random.default_rng(11)
    x = rng.normal(0.0, 0.25, size=(rows, len(chans)))
    for i, c in enumerate(chans):
        df[c] = x[:, i]
    p = out_dir / "S01__F01.csv"
    df.to_csv(p, index=False)
    return p


def test_personalization_smoke_for_deep_and_classical_models(tmp_path: Path) -> None:
    project = tmp_path / "proj"
    (project / "data").mkdir(parents=True, exist_ok=True)
    (project / "runs").mkdir(parents=True, exist_ok=True)
    paths = Paths(project_root=project)
    _build_clean_csv(paths.clean_root, "AB06")
    _build_clean_csv(paths.clean_root, "AB20")
    _build_clean_csv(paths.clean_root, "AB25")

    cfg = ProcessingConfig(window_sizes=(64,), stride=10)
    run_branch_pipeline(paths, cfg)
    run_train_only_normalization(paths, cfg)
    run_window_npz_pipeline(paths, cfg)

    for model_name in ["lstm", "random_forest"]:
        out = train_single(
            npz_root=paths.npz_root,
            out_root=paths.runs_root,
            train_subjects={"AB06"},
            val_subjects={"AB20"},
            test_subjects={"AB25"},
            cfg=TrainConfig(
                dataset_name="gravity_standard_w64_s10",
                model_name=model_name,
                epochs=1,
                calibration_enabled=False,
                transition_calibration_enabled=False,
                personalization_duration_sec=0.5,
                personalization_epochs=1,
                personalization_lr_scale=0.1,
                split_id=f"{model_name}_personalize",
                protocol="fixed",
            ),
        )
        assert out["personalization"]["enabled"] is True
        assert out["personalization"]["n_adapt_windows"] > 0
        assert out["personalization"]["n_eval_windows"] > 0
