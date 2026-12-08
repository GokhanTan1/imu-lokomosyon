from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config import ACCEL_COLS, GYRO_COLS, IMU18, Paths, ProcessingConfig
from data.labels import map_raw_label, map_segment_activity, normalize_label
from data.layout import discover_raw_pairs
from utils.io import ensure_dir, write_csv, write_json, write_md


META_COLS = [
    "subject_id",
    "session_id",
    "activity",
    "activity_family",
    "file_id",
    "segment_id",
    "segment_type",
    "sample_index",
    "sample_time_sec",
    "raw_time",
    "raw_label",
    "main_class",
    "trans_class",
]


@dataclass
class UnitConfig:
    accel_input_unit: str = "g"
    accel_output_unit: str = "g"
    gyro_input_unit: str = "rad/s"
    gyro_output_unit: str = "rad/s"


def _convert_units(df: pd.DataFrame, units: UnitConfig) -> pd.DataFrame:
    out = df.copy()
    if units.accel_input_unit == "g" and units.accel_output_unit == "m/s^2":
        out.loc[:, ACCEL_COLS] = out[ACCEL_COLS].to_numpy(dtype=float) * 9.80665
    elif units.accel_input_unit == "m/s^2" and units.accel_output_unit == "g":
        out.loc[:, ACCEL_COLS] = out[ACCEL_COLS].to_numpy(dtype=float) / 9.80665

    if units.gyro_input_unit == "deg/s" and units.gyro_output_unit == "rad/s":
        out.loc[:, GYRO_COLS] = np.deg2rad(out[GYRO_COLS].to_numpy(dtype=float))
    elif units.gyro_input_unit == "rad/s" and units.gyro_output_unit == "deg/s":
        out.loc[:, GYRO_COLS] = np.rad2deg(out[GYRO_COLS].to_numpy(dtype=float))
    return out


def _fill_missing(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, dict[str, float]]:
    out = df.copy()
    ratios: dict[str, float] = {}
    for c in cols:
        s = pd.to_numeric(out[c], errors="coerce")
        ratios[c] = float(s.isna().mean())
        s = s.interpolate(method="linear", limit_direction="both").bfill().ffill()
        out[c] = s
    return out, ratios


def _gyro_bias_correct(df: pd.DataFrame, mode: str = "none", n_init: int = 200) -> pd.DataFrame:
    out = df.copy()
    if mode == "none":
        return out
    head = out[GYRO_COLS].iloc[: max(1, min(n_init, len(out)))].to_numpy(dtype=float)
    if mode == "initial_mean":
        b = np.mean(head, axis=0)
    elif mode == "initial_median":
        b = np.median(head, axis=0)
    else:
        raise ValueError(f"Unknown bias mode: {mode}")
    out.loc[:, GYRO_COLS] = out[GYRO_COLS].to_numpy(dtype=float) - b
    return out


def _resolve_gyro_bias_mode(cfg: ProcessingConfig) -> str:
    protocol = str(cfg.gyro_bias_protocol).strip().lower()
    mode = str(cfg.gyro_bias_mode).strip().lower()
    if protocol not in {"benchmark_safe", "adaptation_like"}:
        raise ValueError(f"Unknown gyro_bias_protocol: {cfg.gyro_bias_protocol}")
    if mode not in {"none", "initial_mean", "initial_median"}:
        raise ValueError(f"Unknown gyro_bias_mode: {cfg.gyro_bias_mode}")
    if protocol == "benchmark_safe":
        return "none"
    return mode


def _is_trash(label: object, cfg: ProcessingConfig) -> bool:
    s = normalize_label(label)
    if s == "":
        return cfg.drop_empty_labels
    if s in cfg.exact_trash_labels:
        return True
    return any(s.startswith(p) for p in cfg.prefix_trash_labels)


def run_clean_label_pipeline(paths: Paths, cfg: ProcessingConfig, unit_cfg: UnitConfig | None = None) -> dict:
    unit_cfg = unit_cfg or UnitConfig()
    ensure_dir(paths.clean_root)
    ensure_dir(paths.reports_root)

    pairs, pair_warnings = discover_raw_pairs(paths.raw_root)
    stats = Counter()
    rows_manifest: list[dict] = []
    qc_rows: list[dict] = []
    all_warnings: list[dict] = list(pair_warnings)
    effective_gyro_bias_mode = _resolve_gyro_bias_mode(cfg)

    for pair in pairs:
        try:
            imu = pd.read_csv(pair.imu_path)
            cond = pd.read_csv(pair.cond_path)

            n = min(len(imu), len(cond))
            if n == 0:
                stats["empty_files"] += 1
                continue
            if len(imu) != len(cond):
                stats["length_truncated"] += 1

            imu = imu.iloc[:n].reset_index(drop=True)
            cond = cond.iloc[:n].reset_index(drop=True)

            missing = [c for c in IMU18 if c not in imu.columns]
            if missing:
                all_warnings.append({
                    "type": "missing_imu18_clean",
                    "subject": pair.subject,
                    "session": pair.session,
                    "activity": pair.activity,
                    "stem": pair.stem,
                    "missing": missing,
                })
                stats["missing_imu18"] += 1
                if cfg.strict_mode:
                    continue

            use_cols = [c for c in IMU18 if c in imu.columns]
            if len(use_cols) < 18:
                continue

            x = imu[IMU18].copy()
            x, missing_ratio = _fill_missing(x, IMU18)
            max_ratio = max(missing_ratio.values()) if missing_ratio else 0.0
            if max_ratio > cfg.max_missing_ratio_threshold:
                all_warnings.append({
                    "type": "high_missing_ratio",
                    "stem": pair.stem,
                    "subject": pair.subject_id,
                    "max_missing_ratio": float(max_ratio),
                    "threshold": float(cfg.max_missing_ratio_threshold),
                    "channel_ratios": {k: v for k, v in missing_ratio.items() if v > 0},
                })
                stats["high_missing_ratio"] = stats.get("high_missing_ratio", 0) + 1
                if cfg.strict_mode:
                    continue
            x = _convert_units(x, unit_cfg)
            x = _gyro_bias_correct(x, mode=effective_gyro_bias_mode, n_init=cfg.gyro_bias_n_init)

            raw_time = pd.to_numeric(imu["Header"], errors="coerce") if "Header" in imu.columns else pd.Series(np.arange(n) * cfg.expected_dt_sec)
            sample_time = np.arange(n, dtype=float) * cfg.expected_dt_sec

            out_rows = []
            for i in range(n):
                raw_label = cond.at[i, "Label"] if "Label" in cond.columns else ""
                if _is_trash(raw_label, cfg):
                    continue
                mapped = map_raw_label(pair.activity, raw_label)
                segment_type = map_segment_activity(pair.activity, raw_label)
                if mapped is None:
                    continue
                if segment_type is None:
                    continue
                main_c, trans_c = mapped
                row = {
                    "subject_id": pair.subject,
                    "session_id": pair.session,
                    "activity": segment_type,
                    "activity_family": pair.activity,
                    "file_id": pair.stem,
                    "segment_id": -1,
                    "segment_type": segment_type,
                    "sample_index": i,
                    "sample_time_sec": float(sample_time[i]),
                    "raw_time": float(raw_time.iat[i]) if np.isfinite(raw_time.iat[i]) else np.nan,
                    "raw_label": str(raw_label),
                    "main_class": int(main_c),
                    "trans_class": int(trans_c),
                }
                for c in IMU18:
                    row[c] = float(x.at[i, c])
                out_rows.append(row)

            if not out_rows:
                stats["empty_after_clean"] += 1
                continue

            seg_start = 0
            segment_idx = 0
            while seg_start < len(out_rows):
                current_segment = str(out_rows[seg_start]["segment_type"])
                seg_end = seg_start + 1
                while seg_end < len(out_rows) and str(out_rows[seg_end]["segment_type"]) == current_segment:
                    seg_end += 1

                segment_idx += 1
                seg_file_id = f"{pair.stem}__seg{segment_idx:02d}"
                seg_rows = []
                for row in out_rows[seg_start:seg_end]:
                    row_copy = dict(row)
                    row_copy["segment_id"] = int(segment_idx)
                    row_copy["file_id"] = seg_file_id
                    seg_rows.append(row_copy)

                out_df = pd.DataFrame(seg_rows)
                out_dir = paths.clean_root / pair.subject / current_segment
                ensure_dir(out_dir)
                out_path = out_dir / f"{pair.session}__{seg_file_id}.csv"
                out_df.to_csv(out_path, index=False)

                qc_rows.append(
                    {
                        "subject": pair.subject,
                        "session": pair.session,
                        "activity": current_segment,
                        "stem": seg_file_id,
                        "rows_out": len(out_df),
                        "max_missing_ratio": float(max(missing_ratio.values()) if missing_ratio else 0.0),
                        "min_var": float(np.min(np.var(out_df[IMU18].to_numpy(dtype=float), axis=0))),
                    }
                )
                rows_manifest.append(
                    {
                        "subject": pair.subject,
                        "session": pair.session,
                        "activity": current_segment,
                        "stem": seg_file_id,
                        "clean_file": str(out_path.relative_to(paths.clean_root)),
                        "rows_out": int(len(out_df)),
                        "status": "ok",
                    }
                )
                stats["files_ok"] += 1
                stats["rows_out"] += len(out_df)
                seg_start = seg_end
        except Exception as e:
            stats["errors"] += 1
            all_warnings.append({"type": "clean_error", "stem": pair.stem, "error": str(e)})

    summary = {
        "raw_root": str(paths.raw_root),
        "clean_root": str(paths.clean_root),
        "stats": {k: int(v) for k, v in stats.items()},
        "warnings": len(all_warnings),
        "unit_config": unit_cfg.__dict__,
        "gyro_bias": {
            "protocol": cfg.gyro_bias_protocol,
            "requested_mode": cfg.gyro_bias_mode,
            "effective_mode": effective_gyro_bias_mode,
            "n_init": int(cfg.gyro_bias_n_init),
        },
    }

    write_csv(paths.reports_root / "clean_manifest.csv", rows_manifest)
    write_csv(paths.reports_root / "clean_qc.csv", qc_rows)
    write_json(paths.reports_root / "clean_summary.json", summary)
    write_json(paths.reports_root / "clean_warnings.json", {"warnings": all_warnings})
    write_md(
        paths.reports_root / "clean_report.md",
        "\n".join(
            [
                "# Clean + Label Report",
                "",
                f"- Files OK: **{summary['stats'].get('files_ok', 0)}**",
                f"- Rows out: **{summary['stats'].get('rows_out', 0)}**",
                f"- Errors: **{summary['stats'].get('errors', 0)}**",
                f"- Warnings: **{summary['warnings']}**",
                "",
                "Trunk/pelvis bilinçli şekilde dışlanmıştır; final feature tensor yalnızca 18 IMU kanalı içerir.",
            ]
        ),
    )
    return summary
