from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import Paths, ProcessingConfig
from data.preprocess import UnitConfig, _gyro_bias_correct, _resolve_gyro_bias_mode, run_clean_label_pipeline


def test_gyro_bias_protocol_resolution() -> None:
    cfg_safe = ProcessingConfig(gyro_bias_protocol="benchmark_safe", gyro_bias_mode="initial_median")
    assert _resolve_gyro_bias_mode(cfg_safe) == "none"

    cfg_adapt = ProcessingConfig(gyro_bias_protocol="adaptation_like", gyro_bias_mode="initial_median")
    assert _resolve_gyro_bias_mode(cfg_adapt) == "initial_median"


def test_gyro_bias_correction_changes_gyro_columns() -> None:
    df = pd.DataFrame(
        {
            "foot_Gyro_X": [1.0, 2.0, 3.0],
            "foot_Gyro_Y": [2.0, 3.0, 4.0],
            "foot_Gyro_Z": [3.0, 4.0, 5.0],
            "shank_Gyro_X": [1.0, 1.0, 1.0],
            "shank_Gyro_Y": [0.0, 0.0, 0.0],
            "shank_Gyro_Z": [2.0, 2.0, 2.0],
            "thigh_Gyro_X": [1.0, 2.0, 2.0],
            "thigh_Gyro_Y": [3.0, 3.0, 3.0],
            "thigh_Gyro_Z": [4.0, 4.0, 4.0],
        }
    )
    out = _gyro_bias_correct(df, mode="initial_mean", n_init=2)
    assert not np.allclose(out.to_numpy(dtype=float), df.to_numpy(dtype=float))


def test_clean_pipeline_splits_ramp_segments_into_ra_rd(tmp_path: Path) -> None:
    project = tmp_path / "proj"
    raw_imu = project / "data" / "raw" / "AB06" / "S01" / "ramp" / "imu"
    raw_cond = project / "data" / "raw" / "AB06" / "S01" / "ramp" / "conditions"
    raw_imu.mkdir(parents=True, exist_ok=True)
    raw_cond.mkdir(parents=True, exist_ok=True)

    rows = 8
    imu = pd.DataFrame({"Header": np.arange(rows, dtype=float) * 0.005})
    for c in [
        "foot_Accel_X", "foot_Accel_Y", "foot_Accel_Z",
        "foot_Gyro_X", "foot_Gyro_Y", "foot_Gyro_Z",
        "shank_Accel_X", "shank_Accel_Y", "shank_Accel_Z",
        "shank_Gyro_X", "shank_Gyro_Y", "shank_Gyro_Z",
        "thigh_Accel_X", "thigh_Accel_Y", "thigh_Accel_Z",
        "thigh_Gyro_X", "thigh_Gyro_Y", "thigh_Gyro_Z",
    ]:
        imu[c] = np.linspace(0.0, 1.0, rows)
    imu.to_csv(raw_imu / "trial01.csv", index=False)

    cond = pd.DataFrame(
        {
            "Label": [
                "walk-rampascent",
                "rampascent",
                "rampascent-walk",
                "walk-rampdescent",
                "rampdescent",
                "rampdescent-walk",
                "rampdescent",
                "rampdescent-walk",
            ]
        }
    )
    cond.to_csv(raw_cond / "trial01.csv", index=False)

    paths = Paths(project_root=project)
    cfg = ProcessingConfig()
    out = run_clean_label_pipeline(paths, cfg, unit_cfg=UnitConfig())
    assert out["stats"]["files_ok"] == 2

    ra = project / "data" / "clean_csv" / "AB06" / "ramp_asc" / "S01__trial01__seg01.csv"
    rd = project / "data" / "clean_csv" / "AB06" / "ramp_desc" / "S01__trial01__seg02.csv"
    assert ra.exists()
    assert rd.exists()

    ra_df = pd.read_csv(ra)
    rd_df = pd.read_csv(rd)
    assert set(ra_df["activity"].astype(str).unique()) == {"ramp_asc"}
    assert set(rd_df["activity"].astype(str).unique()) == {"ramp_desc"}
    assert set(ra_df["activity_family"].astype(str).unique()) == {"ramp"}
    assert set(rd_df["activity_family"].astype(str).unique()) == {"ramp"}
