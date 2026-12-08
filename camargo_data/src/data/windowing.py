from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import pandas as pd

from config import DATASET_NAMES, IMU18, Paths, ProcessingConfig
from utils.io import ensure_dir, write_csv, write_json


TransitionLabelMode = Literal["center", "start", "majority", "buffered-center", "shifted", "early-shifted", "late-shifted"]


ACTIVITY_CODE_MAP = {
    "levelground": 0,
    "ramp_asc": 1,
    "ramp_desc": 2,
    "stair_asc": 3,
    "stair_desc": 4,
}


def _safe_tag(tag: str) -> str:
    return str(tag).strip().replace("/", "__").replace(" ", "_")


def _sliding(x: np.ndarray, w: int, s: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    if n < w:
        return np.zeros((0, w, x.shape[1]), dtype=np.float32), np.zeros((0,), dtype=int)
    starts = np.arange(0, n - w + 1, s, dtype=int)
    sw = np.lib.stride_tricks.sliding_window_view(x, window_shape=w, axis=0)
    if sw.shape[1] == w:
        out = sw[::s]
    else:
        out = np.transpose(sw[::s], (0, 2, 1))
    return out.astype(np.float32), starts


def _majority(y: np.ndarray) -> int:
    vals, cnt = np.unique(y, return_counts=True)
    return int(vals[np.argmax(cnt)])


def _safe_take(y: np.ndarray, idx: int, default: int = -100) -> int:
    if idx < 0 or idx >= len(y):
        return int(default)
    return int(y[idx])


def _transition_target_for_window(
    ts: np.ndarray,
    center_abs: int,
    mode: TransitionLabelMode,
    shift_samples: int,
    buffer_samples: int,
    window_start: int,
    window_end: int,
) -> int:
    if mode == "center":
        return _safe_take(ts, center_abs)
    if mode == "start":
        return _safe_take(ts, window_start)
    if mode == "majority":
        seg = ts[window_start:window_end]
        tv = seg[seg >= 0]
        return _majority(tv) if len(tv) > 0 else -100
    if mode == "shifted":
        return _safe_take(ts, center_abs + shift_samples)
    if mode == "early-shifted":
        return _safe_take(ts, center_abs - abs(shift_samples))
    if mode == "late-shifted":
        return _safe_take(ts, center_abs + abs(shift_samples))
    # buffered-center
    lo = max(0, center_abs - buffer_samples)
    hi = min(len(ts), center_abs + buffer_samples + 1)
    seg = ts[lo:hi]
    tv = seg[seg >= 0]
    return _majority(tv) if len(tv) > 0 else _safe_take(ts, center_abs)


def _window_targets(
    df: pd.DataFrame,
    w: int,
    s: int,
    boundary_thr: int,
    transition_label_mode: TransitionLabelMode,
    transition_shift_samples: int,
    transition_buffer_samples: int,
) -> dict[str, np.ndarray]:
    ym = pd.to_numeric(df["main_class"], errors="coerce").fillna(-1).to_numpy(dtype=np.int16)
    yt = pd.to_numeric(df["trans_class"], errors="coerce").fillna(-100).to_numpy(dtype=np.int16)
    n = len(df)
    starts = np.arange(0, n - w + 1, s, dtype=int)
    centers = starts + (w - 1) // 2

    y_main_center = ym[centers]
    y_trans_center = yt[centers]
    y_trans_start = np.zeros((len(starts),), dtype=np.int16)
    y_trans_majority = np.zeros((len(starts),), dtype=np.int16)
    y_trans_buffered_center = np.zeros((len(starts),), dtype=np.int16)
    y_trans_shifted = np.zeros((len(starts),), dtype=np.int16)
    y_trans_early_shifted = np.zeros((len(starts),), dtype=np.int16)
    y_trans_late_shifted = np.zeros((len(starts),), dtype=np.int16)
    y_trans_selected = np.zeros((len(starts),), dtype=np.int16)

    y_main_majority = np.zeros((len(starts),), dtype=np.int16)
    y_trans_majority_if_any = np.zeros((len(starts),), dtype=np.int16)
    transition_ratio = np.zeros((len(starts),), dtype=np.float32)
    distance_to_boundary = np.zeros((len(starts),), dtype=np.int16)
    near_boundary = np.zeros((len(starts),), dtype=np.int8)

    trans_positions = np.where(yt >= 0)[0]

    for i, st in enumerate(starts):
        ed = st + w
        ms = ym[st:ed]
        ts = yt[st:ed]
        y_main_majority[i] = _majority(ms)

        y_trans_start[i] = _transition_target_for_window(
            yt,
            center_abs=int(centers[i]),
            mode="start",
            shift_samples=transition_shift_samples,
            buffer_samples=transition_buffer_samples,
            window_start=int(st),
            window_end=int(ed),
        )
        y_trans_majority[i] = _transition_target_for_window(
            yt,
            center_abs=int(centers[i]),
            mode="majority",
            shift_samples=transition_shift_samples,
            buffer_samples=transition_buffer_samples,
            window_start=int(st),
            window_end=int(ed),
        )
        y_trans_buffered_center[i] = _transition_target_for_window(
            yt,
            center_abs=int(centers[i]),
            mode="buffered-center",
            shift_samples=transition_shift_samples,
            buffer_samples=transition_buffer_samples,
            window_start=int(st),
            window_end=int(ed),
        )
        y_trans_shifted[i] = _transition_target_for_window(
            yt,
            center_abs=int(centers[i]),
            mode="shifted",
            shift_samples=transition_shift_samples,
            buffer_samples=transition_buffer_samples,
            window_start=int(st),
            window_end=int(ed),
        )
        y_trans_early_shifted[i] = _transition_target_for_window(
            yt,
            center_abs=int(centers[i]),
            mode="early-shifted",
            shift_samples=transition_shift_samples,
            buffer_samples=transition_buffer_samples,
            window_start=int(st),
            window_end=int(ed),
        )
        y_trans_late_shifted[i] = _transition_target_for_window(
            yt,
            center_abs=int(centers[i]),
            mode="late-shifted",
            shift_samples=transition_shift_samples,
            buffer_samples=transition_buffer_samples,
            window_start=int(st),
            window_end=int(ed),
        )
        y_trans_selected[i] = _transition_target_for_window(
            yt,
            center_abs=int(centers[i]),
            mode=transition_label_mode,
            shift_samples=transition_shift_samples,
            buffer_samples=transition_buffer_samples,
            window_start=int(st),
            window_end=int(ed),
        )

        tv = ts[ts >= 0]
        if len(tv) > 0:
            y_trans_majority_if_any[i] = _majority(tv)
            transition_ratio[i] = float(np.mean(ts >= 0))
        else:
            y_trans_majority_if_any[i] = -100
            transition_ratio[i] = 0.0

        c = centers[i]
        if len(trans_positions) == 0:
            d = 32767
        else:
            d = int(np.min(np.abs(trans_positions - c)))
        distance_to_boundary[i] = d
        near_boundary[i] = 1 if d <= boundary_thr else 0

    return {
        "y_main_center": y_main_center,
        "y_trans_center": y_trans_center,
        "y_trans_start": y_trans_start,
        "y_trans_majority": y_trans_majority,
        "y_trans_buffered_center": y_trans_buffered_center,
        "y_trans_shifted": y_trans_shifted,
        "y_trans_early_shifted": y_trans_early_shifted,
        "y_trans_late_shifted": y_trans_late_shifted,
        "y_trans_selected": y_trans_selected,
        "transition_label_mode": np.array([transition_label_mode] * len(starts), dtype=object),
        "y_main_majority": y_main_majority,
        "y_trans_majority_if_any": y_trans_majority_if_any,
        "transition_ratio": transition_ratio,
        "distance_to_nearest_transition_boundary": distance_to_boundary,
        "is_near_transition_boundary": near_boundary,
        "window_center_idx": centers.astype(np.int32),
    }


def run_window_npz_pipeline(
    paths: Paths,
    cfg: ProcessingConfig,
    source_normalized_root: Path | None = None,
    target_npz_root: Path | None = None,
    out_tag: str | None = None,
    dataset_names: Iterable[str] | None = None,
) -> dict:
    stats = Counter()
    global_rows: list[dict] = []
    source_root = source_normalized_root or paths.normalized_root
    target_root = target_npz_root or paths.npz_root
    safe_tag = _safe_tag(out_tag) if out_tag is not None else None
    selected_datasets = set(dataset_names) if dataset_names is not None else None

    for variant in ["gravity", "nogravity"]:
        for norm in ["standard"]:
            src_root = source_root / f"{variant}_{norm}"
            if not src_root.exists():
                continue
            for w in cfg.window_sizes:
                ds_name = f"{variant}_{norm}_w{w}_s{cfg.stride}"
                if ds_name not in DATASET_NAMES:
                    continue
                if selected_datasets is not None and ds_name not in selected_datasets:
                    continue

                dst_root = target_root / ds_name
                ensure_dir(dst_root)
                manifest_rows: list[dict] = []
                activity_window_counts: Counter[str] = Counter()
                activity_file_counts: Counter[str] = Counter()

                for csv_file in sorted(src_root.rglob("*.csv")):
                    df = pd.read_csv(csv_file)
                    if not all(c in df.columns for c in IMU18):
                        continue
                    activity_name = (
                        str(df["activity"].iloc[0]) if "activity" in df.columns and len(df) else str(csv_file.parent.name)
                    )
                    activity_family = (
                        str(df["activity_family"].iloc[0]) if "activity_family" in df.columns and len(df) else activity_name
                    )
                    segment_type = (
                        str(df["segment_type"].iloc[0]) if "segment_type" in df.columns and len(df) else activity_name
                    )
                    segment_id = -1
                    if "segment_id" in df.columns and len(df):
                        seg_ids = pd.to_numeric(df["segment_id"], errors="coerce")
                        if len(seg_ids) and np.isfinite(float(seg_ids.iloc[0])):
                            segment_id = int(seg_ids.iloc[0])
                    x = df[IMU18].to_numpy(dtype=np.float32)
                    xw, starts = _sliding(x, w=w, s=cfg.stride)
                    if len(xw) == 0:
                        stats["too_short"] += 1
                        continue

                    t = _window_targets(
                        df,
                        w=w,
                        s=cfg.stride,
                        boundary_thr=cfg.boundary_threshold_samples,
                        transition_label_mode=cfg.transition_label_mode,
                        transition_shift_samples=cfg.transition_shift_samples,
                        transition_buffer_samples=cfg.transition_buffer_samples,
                    )
                    rel = csv_file.relative_to(src_root)
                    out_path = (dst_root / rel).with_suffix(".npz")
                    ensure_dir(out_path.parent)

                    time_arr = pd.to_numeric(df["sample_time_sec"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                    centers = t["window_center_idx"]
                    np.savez_compressed(
                        out_path,
                        X=xw,
                        y_main_center=t["y_main_center"],
                        y_trans_center=t["y_trans_center"],
                        y_trans_start=t["y_trans_start"],
                        y_trans_majority=t["y_trans_majority"],
                        y_trans_buffered_center=t["y_trans_buffered_center"],
                        y_trans_shifted=t["y_trans_shifted"],
                        y_trans_early_shifted=t["y_trans_early_shifted"],
                        y_trans_late_shifted=t["y_trans_late_shifted"],
                        y_trans_selected=t["y_trans_selected"],
                        y_main_majority=t["y_main_majority"],
                        y_trans_majority_if_any=t["y_trans_majority_if_any"],
                        transition_ratio=t["transition_ratio"],
                        distance_to_nearest_transition_boundary=t["distance_to_nearest_transition_boundary"],
                        is_near_transition_boundary=t["is_near_transition_boundary"],
                        subject_id=df["subject_id"].iloc[0],
                        trial_id=df["session_id"].iloc[0],
                        file_id=df["file_id"].iloc[0],
                        activity_name=np.asarray(activity_name),
                        activity_family=np.asarray(activity_family),
                        segment_type=np.asarray(segment_type),
                        segment_id=np.int32(segment_id),
                        activity_code=ACTIVITY_CODE_MAP.get(activity_name, -1),
                        window_start_idx=starts.astype(np.int32),
                        window_center_idx=centers.astype(np.int32),
                        window_start_time=time_arr[starts],
                        window_center_time=time_arr[centers],
                    )

                    manifest_rows.append(
                        {
                            "dataset": ds_name,
                            "file": str(rel),
                            "npz": str(out_path.relative_to(dst_root)),
                            "windows": int(len(xw)),
                            "subject": str(df["subject_id"].iloc[0]),
                            "activity": activity_name,
                            "activity_family": activity_family,
                            "segment_type": segment_type,
                            "segment_id": int(segment_id),
                        }
                    )
                    activity_window_counts[activity_name] += int(len(xw))
                    activity_file_counts[activity_name] += 1
                    stats["files_ok"] += 1
                    stats["windows_total"] += len(xw)

                write_csv(dst_root / "manifest.csv", manifest_rows)
                ds_summary = {
                    "dataset": ds_name,
                    "transition_label_mode": cfg.transition_label_mode,
                    "files": len(manifest_rows),
                    "windows_total": int(sum(r["windows"] for r in manifest_rows)) if manifest_rows else 0,
                    "activity_window_counts": dict(sorted(activity_window_counts.items())),
                    "activity_file_counts": dict(sorted(activity_file_counts.items())),
                    "out_tag": safe_tag,
                    "source_root": str(src_root),
                    "target_root": str(dst_root),
                }
                write_json(dst_root / "dataset_summary.json", ds_summary)
                global_rows.append(ds_summary)

    csv_name = f"npz_global_summary__{safe_tag}.csv" if safe_tag is not None else "npz_global_summary.csv"
    json_name = f"npz_global_summary__{safe_tag}.json" if safe_tag is not None else "npz_global_summary.json"
    write_csv(paths.reports_root / csv_name, global_rows)
    payload = {"stats": {k: int(v) for k, v in stats.items()}, "datasets": len(global_rows), "out_tag": safe_tag}
    write_json(paths.reports_root / json_name, payload)
    return payload
