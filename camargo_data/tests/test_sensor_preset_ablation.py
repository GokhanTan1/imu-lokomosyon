from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from config import get_sensor_columns
from models.zoo import build_model
from training.dataset import CamargoNPZDataset


def test_sensor_preset_columns() -> None:
    assert len(get_sensor_columns("all")) == 18
    assert len(get_sensor_columns("foot")) == 6
    assert len(get_sensor_columns("shank")) == 6
    assert len(get_sensor_columns("thigh")) == 6
    assert len(get_sensor_columns("shank_thigh")) == 12


def test_dataset_applies_sensor_preset(tmp_path: Path) -> None:
    ds_root = tmp_path / "ds"
    ds_root.mkdir(parents=True, exist_ok=True)
    x = np.random.randn(2, 75, 18).astype(np.float32)
    np.savez_compressed(
        ds_root / "sample.npz",
        X=x,
        y_main_center=np.array([0, 1], dtype=np.int16),
        y_main_majority=np.array([1, 0], dtype=np.int16),
        y_trans_center=np.array([-100, 2], dtype=np.int16),
        is_near_transition_boundary=np.array([0, 1], dtype=np.int8),
        distance_to_nearest_transition_boundary=np.array([10, 1], dtype=np.int16),
        subject_id="AB06",
        file_id="F01",
        window_center_time=np.array([0.1, 0.2], dtype=np.float32),
    )
    ds = CamargoNPZDataset(ds_root, {"AB06"}, sensor_preset="shank")
    rec = ds[0]
    assert tuple(rec["x"].shape) == (75, 6)


def test_dataset_can_switch_main_label_mode(tmp_path: Path) -> None:
    ds_root = tmp_path / "ds"
    ds_root.mkdir(parents=True, exist_ok=True)
    x = np.random.randn(2, 75, 18).astype(np.float32)
    np.savez_compressed(
        ds_root / "sample.npz",
        X=x,
        y_main_center=np.array([0, 1], dtype=np.int16),
        y_main_majority=np.array([4, 3], dtype=np.int16),
        y_trans_center=np.array([-100, 2], dtype=np.int16),
        is_near_transition_boundary=np.array([0, 1], dtype=np.int8),
        distance_to_nearest_transition_boundary=np.array([10, 1], dtype=np.int16),
        subject_id="AB06",
        file_id="F01",
        window_center_time=np.array([0.1, 0.2], dtype=np.float32),
    )
    ds_center = CamargoNPZDataset(ds_root, {"AB06"}, main_label_mode="center")
    ds_majority = CamargoNPZDataset(ds_root, {"AB06"}, main_label_mode="majority")
    assert int(ds_center[0]["y_main"].item()) == 0
    assert int(ds_majority[0]["y_main"].item()) == 4


def test_dataset_can_read_materialized_start_transition_mode(tmp_path: Path) -> None:
    ds_root = tmp_path / "ds"
    ds_root.mkdir(parents=True, exist_ok=True)
    x = np.random.randn(2, 75, 18).astype(np.float32)
    np.savez_compressed(
        ds_root / "sample.npz",
        X=x,
        y_main_center=np.array([0, 1], dtype=np.int16),
        y_main_majority=np.array([1, 0], dtype=np.int16),
        y_trans_center=np.array([-100, 2], dtype=np.int16),
        y_trans_start=np.array([4, -100], dtype=np.int16),
        y_trans_shifted=np.array([5, 6], dtype=np.int16),
        transition_label_mode=np.array(["center", "center"], dtype=object),
        is_near_transition_boundary=np.array([0, 1], dtype=np.int8),
        distance_to_nearest_transition_boundary=np.array([10, 1], dtype=np.int16),
        subject_id="AB06",
        file_id="F01",
        window_center_time=np.array([0.1, 0.2], dtype=np.float32),
    )
    ds_start = CamargoNPZDataset(ds_root, {"AB06"}, transition_label_mode="start")
    ds_shifted = CamargoNPZDataset(ds_root, {"AB06"}, transition_label_mode="shifted")
    assert int(ds_start[0]["y_trans"].item()) == 4
    assert int(ds_shifted[1]["y_trans"].item()) == 6


def test_dataset_rejects_unmaterialized_transition_mode_mismatch(tmp_path: Path) -> None:
    ds_root = tmp_path / "ds"
    ds_root.mkdir(parents=True, exist_ok=True)
    x = np.random.randn(2, 75, 18).astype(np.float32)
    np.savez_compressed(
        ds_root / "sample.npz",
        X=x,
        y_main_center=np.array([0, 1], dtype=np.int16),
        y_main_majority=np.array([1, 0], dtype=np.int16),
        y_trans_center=np.array([-100, 2], dtype=np.int16),
        y_trans_selected=np.array([7, 8], dtype=np.int16),
        transition_label_mode=np.array(["majority", "majority"], dtype=object),
        is_near_transition_boundary=np.array([0, 1], dtype=np.int8),
        distance_to_nearest_transition_boundary=np.array([10, 1], dtype=np.int16),
        subject_id="AB06",
        file_id="F01",
        window_center_time=np.array([0.1, 0.2], dtype=np.float32),
    )
    ds_majority = CamargoNPZDataset(ds_root, {"AB06"}, transition_label_mode="majority")
    assert int(ds_majority[0]["y_trans"].item()) == 7

    ds_start = CamargoNPZDataset(ds_root, {"AB06"}, transition_label_mode="start")
    with pytest.raises(KeyError):
        _ = ds_start[0]


def test_models_build_with_reduced_channel_count() -> None:
    x = torch.randn(2, 75, 6)
    for name in ["lstm", "cnn_lstm", "tcn", "wavenet"]:
        model = build_model(name, win_size=75, in_ch=6)
        ym, yt = model(x)
        assert tuple(ym.shape) == (2, 5)
        assert tuple(yt.shape) == (2, 11)
