from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


BranchName = Literal["gravity", "nogravity"]
NormName = Literal["standard"]


IMU18 = [
    "foot_Accel_X", "foot_Accel_Y", "foot_Accel_Z",
    "foot_Gyro_X", "foot_Gyro_Y", "foot_Gyro_Z",
    "shank_Accel_X", "shank_Accel_Y", "shank_Accel_Z",
    "shank_Gyro_X", "shank_Gyro_Y", "shank_Gyro_Z",
    "thigh_Accel_X", "thigh_Accel_Y", "thigh_Accel_Z",
    "thigh_Gyro_X", "thigh_Gyro_Y", "thigh_Gyro_Z",
]

ACCEL_COLS = [c for c in IMU18 if "Accel" in c]
GYRO_COLS = [c for c in IMU18 if "Gyro" in c]

SENSOR_PRESETS: dict[str, tuple[str, ...]] = {
    "all": tuple(IMU18),
    "foot": tuple(c for c in IMU18 if c.startswith("foot_")),
    "shank": tuple(c for c in IMU18 if c.startswith("shank_")),
    "thigh": tuple(c for c in IMU18 if c.startswith("thigh_")),
    "shank_thigh": tuple(c for c in IMU18 if c.startswith("shank_") or c.startswith("thigh_")),
}


def get_sensor_columns(sensor_preset: str) -> tuple[str, ...]:
    key = str(sensor_preset).strip().lower()
    if key not in SENSOR_PRESETS:
        raise ValueError(f"Unknown sensor preset: {sensor_preset}")
    return SENSOR_PRESETS[key]

DATASET_NAMES = [
    "gravity_standard_w64_s10",
    "gravity_standard_w96_s10",
    "gravity_standard_w128_s10",
    "nogravity_standard_w64_s10",
    "nogravity_standard_w96_s10",
    "nogravity_standard_w128_s10",
    # stride ablation variants (w96 only, for 5.2 overlap analysis)
    "gravity_standard_w96_s32",
    "nogravity_standard_w96_s32",
    "gravity_standard_w96_s64",
    "nogravity_standard_w96_s64",
]


def parse_dataset_name(dataset_name: str) -> tuple[str, str, int, int]:
    known_branches = ("nogravity", "gravity")
    known_norms = ("standard",)
    for branch in known_branches:
        prefix = f"{branch}_"
        if not dataset_name.startswith(prefix):
            continue
        rest = dataset_name[len(prefix) :]
        for norm in known_norms:
            norm_prefix = f"{norm}_w"
            if not rest.startswith(norm_prefix):
                continue
            body = rest[len(norm_prefix) :]
            try:
                win_str, stride_str = body.split("_s", 1)
                return branch, norm, int(win_str), int(stride_str)
            except Exception as e:
                raise ValueError(f"Invalid dataset name format: {dataset_name}") from e
    raise ValueError(f"Unknown dataset name format: {dataset_name}")


@dataclass
class Paths:
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])

    @property
    def data_root(self) -> Path:
        return self.project_root / "data"

    @property
    def raw_root(self) -> Path:
        return self.data_root / "raw"

    @property
    def clean_root(self) -> Path:
        return self.data_root / "clean_csv"

    @property
    def normalized_root(self) -> Path:
        return self.data_root / "normalized_csv"

    @property
    def npz_root(self) -> Path:
        return self.data_root / "npz"

    @property
    def reports_root(self) -> Path:
        return self.data_root / "reports"

    @property
    def runs_root(self) -> Path:
        return self.project_root / "runs"


@dataclass
class ProcessingConfig:
    fs_hz: float = 200.0
    expected_dt_sec: float = 0.005
    strict_mode: bool = False
    drop_empty_labels: bool = True
    exact_trash_labels: set[str] = field(default_factory=lambda: {"idle", "stand"})
    prefix_trash_labels: tuple[str, ...] = ("turn", "labelerror")
    window_sizes: tuple[int, ...] = (64, 96, 128)
    stride: int = 10
    hp_cutoff_hz: float = 0.3
    hp_order: int = 4
    filter_mode: str = "causal_forward"
    lp_enabled: bool = False
    lp_cutoff_hz: float = 25.0
    lp_order: int = 4
    gyro_bias_mode: str = "none"
    gyro_bias_protocol: str = "benchmark_safe"
    gyro_bias_n_init: int = 200
    boundary_threshold_samples: int = 15
    transition_label_mode: str = "center"
    transition_buffer_samples: int = 10
    transition_shift_samples: int = 8
    audit_spike_z_thresh_accel: float = 50.0
    audit_spike_z_thresh_gyro: float = 25.0
    audit_spike_min_fraction: float = 0.001
    audit_spike_min_count: int = 3
    epsilon: float = 1e-8
    max_missing_ratio_threshold: float = 0.05  # files exceeding this per-channel ratio are warned/skipped


@dataclass
class SplitConfig:
    train_subjects: tuple[str, ...] = (
        "AB06", "AB07", "AB08", "AB09", "AB10", "AB11", "AB12", "AB13", "AB14", "AB15", "AB16", "AB17", "AB18", "AB19",
    )
    val_subjects: tuple[str, ...] = ("AB20", "AB21", "AB23", "AB24")
    test_subjects: tuple[str, ...] = ("AB25", "AB27", "AB28", "AB30")


@dataclass
class TrainingConfig:
    dataset_name: str
    model_name: str
    run_name: str | None = None
    experiment_tag: str | None = None
    main_label_mode: str = "center"
    sensor_preset: str = "all"
    personalization_duration_sec: float = 0.0
    personalization_epochs: int = 5
    personalization_lr_scale: float = 0.1
    seed: int = 42
    epochs: int = 100
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    lr_scheduler_patience: int = 5
    lr_scheduler_min_lr: float = 1e-5
    lambda_trans: float = 0.25
    transition_task_enabled: bool = True
    transition_label_mode: str = "center"
    transition_shift_samples: int = 8
    transition_buffer_samples: int = 10
    transition_focal_gamma: float = 2.0
    transition_boundary_weight: float = 2.0
    main_class_weight_mode: str = "balanced"
    transition_class_weight_mode: str = "inverse_freq"
    onset_postprocess_enabled: bool = True
    onset_min_run_length: int = 2
    onset_merge_gap: int = 1
    checkpoint_alpha: float = 0.5
    checkpoint_transition_beta: float = 0.1
    calibration_enabled: bool = True
    transition_calibration_enabled: bool = True
    calibration_max_iter: int = 200
    calibration_lr: float = 0.01
    normalization_tag: str | None = None
    split_id: str = "fixed"
    protocol: str = "fixed"
    early_stop_patience: int = 15
    num_workers: int = 4
    dataloader_prefetch_factor: int = 2
    dataloader_persistent_workers: bool = True
    pin_memory: bool = True
