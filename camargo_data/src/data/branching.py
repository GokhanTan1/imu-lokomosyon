from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import ACCEL_COLS, IMU18, Paths, ProcessingConfig
from features.signal import apply_highpass_accel, apply_lowpass_all
from utils.io import ensure_dir, write_json, write_md


def run_branch_pipeline(paths: Paths, cfg: ProcessingConfig) -> dict:
    out_root = paths.normalized_root / "_pre_norm"
    ensure_dir(out_root)
    accel_idx = [IMU18.index(c) for c in ACCEL_COLS]

    n_files = 0
    for clean_file in sorted(paths.clean_root.rglob("*.csv")):
        df = pd.read_csv(clean_file)
        if not all(c in df.columns for c in IMU18):
            continue

        meta_cols = [c for c in df.columns if c not in IMU18]
        x = df[IMU18].to_numpy(dtype=np.float64)

        if cfg.lp_enabled:
            x = apply_lowpass_all(x, cfg.fs_hz, cfg.lp_cutoff_hz, cfg.lp_order, mode=cfg.filter_mode)

        x_gravity = x.copy()
        x_ng = apply_highpass_accel(x, accel_idx, cfg.fs_hz, cfg.hp_cutoff_hz, cfg.hp_order, mode=cfg.filter_mode)

        rel = clean_file.relative_to(paths.clean_root)
        for branch, arr in [
            ("gravity", x_gravity),
            ("nogravity", x_ng),
        ]:
            out_path = out_root / branch / rel
            ensure_dir(out_path.parent)
            out_df = pd.concat([df[meta_cols].reset_index(drop=True), pd.DataFrame(arr, columns=IMU18)], axis=1)
            out_df.to_csv(out_path, index=False)
        n_files += 1

    write_json(paths.reports_root / "branching_summary.json", {
        "source": str(paths.clean_root),
        "target": str(out_root),
        "files_processed": n_files,
        "hp_filter": {
            "type": "butterworth_highpass",
            "cutoff_hz": cfg.hp_cutoff_hz,
            "order": cfg.hp_order,
            "mode": cfg.filter_mode,
            "zero_phase": bool(cfg.filter_mode == "offline_zero_phase"),
            "note": "Approximate gravity suppression; not exact gravity vector subtraction.",
        },
    })
    write_md(
        paths.reports_root / "branching_report.md",
        "\n".join([
            "# Branching Report",
            "",
            "- gravity: cleaned signal with optional low-pass",
            f"- filter_mode: {cfg.filter_mode}",
            "- nogravity: accel high-pass approximation; deployment behavior depends on filter mode",
        ]),
    )
    return {"files_processed": n_files, "out_root": str(out_root)}
