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
    rng = np.random.default_rng(17)
    x = rng.normal(0.0, 0.25, size=(rows, len(chans)))
    for i, c in enumerate(chans):
        df[c] = x[:, i]

    p = out_dir / "S01__F01.csv"
    df.to_csv(p, index=False)
    return p


def test_random_forest_baseline_smoke(tmp_path: Path) -> None:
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

    out = train_single(
        npz_root=paths.npz_root,
        out_root=paths.runs_root,
        train_subjects={"AB06"},
        val_subjects={"AB20"},
        test_subjects={"AB25"},
        cfg=TrainConfig(
            dataset_name="gravity_standard_w64_s10",
            model_name="random_forest",
            calibration_enabled=False,
            transition_calibration_enabled=False,
            split_id="rf_smoke",
            protocol="fixed",
        ),
    )

    assert out["model"] == "random_forest"
    assert "main" in out["test_metrics"]
    assert "onset" in out["test_metrics"]
    assert out["runtime"]["test_windows"] > 0
    assert out["runtime"]["test_inference_sec"] >= 0.0
    run_dir = paths.runs_root / "fixed" / "rf_smoke" / "gravity_standard_w64_s10" / "random_forest"
    assert (run_dir / "best_model.pkl").exists()
    assert (run_dir / "results.json").exists()


def test_random_forest_main_only_respects_experiment_tag_namespace(tmp_path: Path) -> None:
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

    out = train_single(
        npz_root=paths.npz_root,
        out_root=paths.runs_root,
        train_subjects={"AB06"},
        val_subjects={"AB20"},
        test_subjects={"AB25"},
        cfg=TrainConfig(
            dataset_name="gravity_standard_w64_s10",
            model_name="random_forest",
            experiment_tag="seg_mainonly_smoke",
            transition_task_enabled=False,
            calibration_enabled=False,
            transition_calibration_enabled=False,
            split_id="rf_main_only",
            protocol="fixed",
        ),
    )

    assert out["task_mode"] == "main_only"
    assert out["experiment_tag"] == "seg_mainonly_smoke"
    assert out["transition_training"]["enabled"] is False
    assert out["test_metrics"]["trans"] == {}
    assert out["test_metrics"]["onset"] == {}
    run_dir = paths.runs_root / "seg_mainonly_smoke" / "fixed" / "rf_main_only" / "gravity_standard_w64_s10" / "random_forest"
    assert (run_dir / "best_model.pkl").exists()
    assert (run_dir / "results.json").exists()


def test_deep_benchmark_models_smoke(tmp_path: Path) -> None:
    project = tmp_path / "proj"
    (project / "data").mkdir(parents=True, exist_ok=True)
    (project / "runs").mkdir(parents=True, exist_ok=True)

    paths = Paths(project_root=project)
    _build_clean_csv(paths.clean_root, "AB06")
    _build_clean_csv(paths.clean_root, "AB20")
    _build_clean_csv(paths.clean_root, "AB25")

    cfg = ProcessingConfig(window_sizes=(96,), stride=10)
    run_branch_pipeline(paths, cfg)
    run_train_only_normalization(paths, cfg)
    run_window_npz_pipeline(paths, cfg)

    for model_name in ["lstm", "cnn_lstm", "tcn", "wavenet"]:
        out = train_single(
            npz_root=paths.npz_root,
            out_root=paths.runs_root,
            train_subjects={"AB06"},
            val_subjects={"AB20"},
            test_subjects={"AB25"},
            cfg=TrainConfig(
                dataset_name="gravity_standard_w96_s10",
                model_name=model_name,
                epochs=1,
                batch_size=64,
                calibration_enabled=False,
                transition_calibration_enabled=False,
                split_id=f"{model_name}_smoke",
                protocol="fixed",
            ),
        )
        assert out["model"] == model_name
        assert "main" in out["test_metrics"]
        assert out["dataset_meta"]["window_size"] == 96
        assert out["checkpoint_selection"]["beta_transition"] == 0.1
        assert out["runtime"]["test_windows"] > 0
        assert out["runtime"]["test_inference_sec"] >= 0.0


def test_run_name_namespaces_runs_without_overwriting_model_slot(tmp_path: Path) -> None:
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

    out = train_single(
        npz_root=paths.npz_root,
        out_root=paths.runs_root,
        train_subjects={"AB06"},
        val_subjects={"AB20"},
        test_subjects={"AB25"},
        cfg=TrainConfig(
            dataset_name="gravity_standard_w64_s10",
            model_name="random_forest",
            run_name="rf_variant_start",
            experiment_tag="seg_time_ref_smoke",
            transition_label_mode="start",
            calibration_enabled=False,
            transition_calibration_enabled=False,
            split_id="fixed",
            protocol="fixed",
        ),
    )

    assert out["run_name"] == "rf_variant_start"
    run_dir = paths.runs_root / "seg_time_ref_smoke" / "fixed" / "fixed" / "gravity_standard_w64_s10" / "rf_variant_start"
    assert (run_dir / "best_model.pkl").exists()
    assert (run_dir / "results.json").exists()
