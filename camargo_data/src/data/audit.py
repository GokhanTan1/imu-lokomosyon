from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config import IMU18, Paths, ProcessingConfig
from data.layout import RawFilePair, discover_raw_pairs
from utils.io import write_csv, write_json, write_md


@dataclass
class PairAuditResult:
    pair: RawFilePair
    imu_rows: int
    cond_rows: int
    overlap_rows: int
    inferred_hz: float | None
    duplicated_timestamps: int
    missing_imu18: list[str]
    nans_ratio_max: float
    constant_channels: list[str]
    extreme_spike_channels: list[str]
    warning_count: int

    def to_row(self, raw_root: Path) -> dict:
        return {
            "subject": self.pair.subject,
            "session": self.pair.session,
            "activity": self.pair.activity,
            "stem": self.pair.stem,
            "imu_path": str(self.pair.imu_path.relative_to(raw_root)),
            "cond_path": str(self.pair.cond_path.relative_to(raw_root)),
            "imu_rows": self.imu_rows,
            "cond_rows": self.cond_rows,
            "overlap_rows": self.overlap_rows,
            "inferred_hz": self.inferred_hz,
            "duplicated_timestamps": self.duplicated_timestamps,
            "missing_imu18": ";".join(self.missing_imu18),
            "nans_ratio_max": self.nans_ratio_max,
            "constant_channels": ";".join(self.constant_channels),
            "extreme_spike_channels": ";".join(self.extreme_spike_channels),
            "warning_count": self.warning_count,
        }


def _infer_hz(ts: pd.Series) -> tuple[float | None, int]:
    x = pd.to_numeric(ts, errors="coerce").dropna().to_numpy(dtype=float)
    if len(x) < 5:
        return None, 0
    dup = int(np.sum(np.diff(x) <= 0))
    dx = np.diff(x)
    dx = dx[dx > 0]
    if len(dx) == 0:
        return None, dup
    dt = float(np.median(dx))
    if dt <= 0:
        return None, dup
    return 1.0 / dt, dup


def _extreme_spike_channels(df: pd.DataFrame, cols: list[str], cfg: ProcessingConfig) -> list[str]:
    bad: list[str] = []
    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if len(x) < 10:
            continue
        med = np.median(x)
        mad = np.median(np.abs(x - med))
        scale = 1.4826 * mad if mad > 1e-9 else np.std(x)
        if not np.isfinite(scale) or scale <= 1e-9:
            continue
        z = np.abs((x - med) / scale)
        thr = cfg.audit_spike_z_thresh_accel if "Accel" in c else cfg.audit_spike_z_thresh_gyro
        n_spikes = int(np.sum(z > float(thr)))
        min_required = max(int(cfg.audit_spike_min_count), int(np.ceil(len(x) * float(cfg.audit_spike_min_fraction))))
        if n_spikes >= min_required:
            bad.append(c)
    return bad


def audit_pair(pair: RawFilePair, cfg: ProcessingConfig) -> tuple[PairAuditResult, list[dict]]:
    warnings: list[dict] = []
    imu = pd.read_csv(pair.imu_path)
    cond = pd.read_csv(pair.cond_path)

    imu_rows = int(len(imu))
    cond_rows = int(len(cond))
    overlap = int(min(imu_rows, cond_rows))

    if imu_rows != cond_rows:
        warnings.append(
            {
                "type": "length_mismatch",
                "subject": pair.subject,
                "session": pair.session,
                "activity": pair.activity,
                "stem": pair.stem,
                "imu_rows": imu_rows,
                "cond_rows": cond_rows,
                "overlap_rows": overlap,
            }
        )

    ts_col = "Header" if "Header" in imu.columns else None
    inferred_hz, dup_ts = (None, 0) if ts_col is None else _infer_hz(imu[ts_col])
    if inferred_hz is not None and abs(inferred_hz - cfg.fs_hz) > 2.5:
        warnings.append(
            {
                "type": "sampling_rate_mismatch",
                "stem": pair.stem,
                "inferred_hz": inferred_hz,
                "target_hz": cfg.fs_hz,
            }
        )

    missing_imu18 = [c for c in IMU18 if c not in imu.columns]
    if missing_imu18:
        warnings.append(
            {
                "type": "missing_imu18",
                "stem": pair.stem,
                "missing": missing_imu18,
            }
        )

    present = [c for c in IMU18 if c in imu.columns]
    nans_ratio_max = 0.0
    constant_channels: list[str] = []
    for c in present:
        s = pd.to_numeric(imu[c], errors="coerce")
        miss = float(s.isna().mean())
        nans_ratio_max = max(nans_ratio_max, miss)
        arr = s.dropna().to_numpy(dtype=float)
        if len(arr) > 5 and float(np.nanstd(arr)) < 1e-9:
            constant_channels.append(c)

    if constant_channels:
        warnings.append({"type": "constant_channels", "stem": pair.stem, "channels": constant_channels})

    spike_channels = _extreme_spike_channels(imu, present, cfg)
    if spike_channels:
        warnings.append({"type": "extreme_spikes", "stem": pair.stem, "channels": spike_channels})

    return (
        PairAuditResult(
            pair=pair,
            imu_rows=imu_rows,
            cond_rows=cond_rows,
            overlap_rows=overlap,
            inferred_hz=inferred_hz,
            duplicated_timestamps=dup_ts,
            missing_imu18=missing_imu18,
            nans_ratio_max=nans_ratio_max,
            constant_channels=constant_channels,
            extreme_spike_channels=spike_channels,
            warning_count=len(warnings),
        ),
        warnings,
    )


def _build_markdown(summary: dict, rows: list[dict], warnings: list[dict]) -> str:
    lines: list[str] = []
    lines.append("# Camargo Raw Audit Report")
    lines.append("")
    lines.append("## Summary")
    lines.append(f"- Total pairs: **{summary['total_pairs']}**")
    lines.append(f"- Subjects: **{summary['n_subjects']}**")
    lines.append(f"- Activities: **{summary['activities']}**")
    lines.append(f"- Total warnings: **{summary['total_warnings']}**")
    lines.append("")
    lines.append("## Top Warning Types")
    lines.append("| warning_type | count |")
    lines.append("|---|---:|")
    for w, c in summary["warning_counts"].items():
        lines.append(f"| {w} | {c} |")
    lines.append("")
    lines.append("## First 20 Pair Rows")
    cols = ["subject", "session", "activity", "stem", "imu_rows", "cond_rows", "overlap_rows", "inferred_hz", "warning_count"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for r in rows[:20]:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    lines.append("")
    lines.append("## First 30 Warnings")
    for w in warnings[:30]:
        lines.append(f"- `{w.get('type')}` :: `{w}`")
    lines.append("")
    return "\n".join(lines)


def run_data_audit(paths: Paths, cfg: ProcessingConfig) -> dict:
    pairs, pairing_warnings = discover_raw_pairs(paths.raw_root)
    pair_rows: list[dict] = []
    all_warnings: list[dict] = list(pairing_warnings)

    subjects = set()
    activities = set()

    for p in pairs:
        subjects.add(p.subject)
        activities.add(p.activity)
        row, warn = audit_pair(p, cfg)
        pair_rows.append(row.to_row(paths.raw_root))
        all_warnings.extend(warn)

    warning_counts = Counter(w.get("type", "unknown") for w in all_warnings)

    summary = {
        "raw_root": str(paths.raw_root),
        "total_pairs": len(pairs),
        "n_subjects": len(subjects),
        "activities": sorted(activities),
        "total_warnings": len(all_warnings),
        "warning_counts": {k: int(v) for k, v in warning_counts.items()},
    }

    write_json(paths.reports_root / "audit_summary.json", summary)
    write_csv(paths.reports_root / "audit_summary.csv", pair_rows)
    write_json(paths.reports_root / "audit_warnings.json", {"warnings": all_warnings})
    write_md(paths.reports_root / "audit_report.md", _build_markdown(summary, pair_rows, all_warnings))
    return summary
