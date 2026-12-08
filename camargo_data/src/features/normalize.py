from __future__ import annotations

from collections import Counter
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from config import IMU18, Paths, ProcessingConfig, SplitConfig
from data.splits import fixed_split
from utils.io import ensure_dir, write_json, write_md


@dataclass
class ChannelScaler:
    name: str
    center: dict[str, float]
    scale: dict[str, float]


def _fit_standard(train_df: pd.DataFrame, eps: float) -> ChannelScaler:
    center = {}
    scale = {}
    for c in IMU18:
        x = pd.to_numeric(train_df[c], errors="coerce").to_numpy(dtype=float)
        mu = float(np.nanmean(x))
        sd = float(np.nanstd(x))
        center[c] = mu
        scale[c] = sd if np.isfinite(sd) and sd >= eps else 1.0
    return ChannelScaler(name="standard", center=center, scale=scale)


def _apply_scaler(df: pd.DataFrame, sc: ChannelScaler) -> pd.DataFrame:
    out = df.copy()
    for c in IMU18:
        out[c] = (pd.to_numeric(out[c], errors="coerce") - sc.center[c]) / sc.scale[c]
    return out


def _safe_tag(tag: str) -> str:
    return str(tag).strip().replace("/", "__").replace(" ", "_")


def _resolve_train_ids(train_subjects: Iterable[str] | None) -> tuple[str, ...]:
    if train_subjects is not None:
        picked = tuple(sorted({str(s).strip() for s in train_subjects if str(s).strip()}))
        if not picked:
            raise ValueError("train_subjects must contain at least one non-empty subject ID")
        return picked
    split = fixed_split(SplitConfig())
    return tuple(sorted(split.train))


def _variant_output_root(paths: Paths, variant: str, out_tag: str | None) -> Path:
    if out_tag is None:
        return paths.normalized_root / variant
    return paths.normalized_root / "_split_aware" / _safe_tag(out_tag) / variant


def _scaler_output_path(paths: Paths, variant: str, out_tag: str | None) -> Path:
    if out_tag is None:
        return paths.reports_root / "scalers" / f"{variant}.json"
    return paths.reports_root / "scalers" / _safe_tag(out_tag) / f"{variant}.json"


def _subject_from_branch_file(path: Path) -> str | None:
    parts = path.parts
    if len(parts) < 3:
        return None
    return str(parts[-3])


def run_train_only_normalization(
    paths: Paths,
    cfg: ProcessingConfig,
    train_subjects: Iterable[str] | None = None,
    out_tag: str | None = None,
) -> dict:
    pre_root = paths.normalized_root / "_pre_norm"
    if not pre_root.exists():
        raise FileNotFoundError(f"Pre-normalized branch root not found: {pre_root}")

    train_ids = set(_resolve_train_ids(train_subjects))
    safe_tag = _safe_tag(out_tag) if out_tag is not None else None

    summary_rows: list[dict] = []
    report_lines = [
        "# Train-only Normalization Report",
        "",
        "Main benchmark normalization is fit only on training subjects to prevent leakage.",
        f"- Output tag: **{safe_tag if safe_tag is not None else 'fixed'}**",
        f"- Train subjects: **{', '.join(sorted(train_ids))}**",
    ]
    for branch in ["gravity", "nogravity"]:
        branch_root = pre_root / branch
        if not branch_root.exists():
            continue

        train_frames = []
        train_segment_rows: Counter[str] = Counter()
        train_segment_files: Counter[str] = Counter()
        train_activity_family_rows: Counter[str] = Counter()
        for p in sorted(branch_root.rglob("*.csv")):
            subject_id = _subject_from_branch_file(p)
            if subject_id in train_ids:
                df_train = pd.read_csv(p)
                train_frames.append(df_train[IMU18])
                if len(df_train):
                    segment_name = (
                        str(df_train["segment_type"].iloc[0])
                        if "segment_type" in df_train.columns
                        else str(df_train["activity"].iloc[0])
                        if "activity" in df_train.columns
                        else str(p.parent.name)
                    )
                    train_segment_rows[segment_name] += int(len(df_train))
                    train_segment_files[segment_name] += 1
                    if "activity_family" in df_train.columns:
                        train_activity_family_rows[str(df_train["activity_family"].iloc[0])] += int(len(df_train))
        if not train_frames:
            continue
        train_df = pd.concat(train_frames, axis=0, ignore_index=True)

        scalers = {
            "standard": _fit_standard(train_df, cfg.epsilon),
        }

        for norm_name, sc in scalers.items():
            variant = f"{branch}_{norm_name}"
            out_root = _variant_output_root(paths, variant, safe_tag)
            ensure_dir(out_root)

            for p in sorted(branch_root.rglob("*.csv")):
                rel = p.relative_to(branch_root)
                df = pd.read_csv(p)
                out = _apply_scaler(df, sc)
                out_path = out_root / rel
                ensure_dir(out_path.parent)
                out.to_csv(out_path, index=False)

            scaler_path = _scaler_output_path(paths, variant, safe_tag)
            ensure_dir(scaler_path.parent)
            scaler_path.write_text(json.dumps({"name": sc.name, "center": sc.center, "scale": sc.scale}, indent=2), encoding="utf-8")

            summary_rows.append({
                "variant": variant,
                "train_subjects": sorted(train_ids),
                "n_train_rows": int(len(train_df)),
                "train_segment_rows": dict(sorted(train_segment_rows.items())),
                "train_segment_files": dict(sorted(train_segment_files.items())),
                "train_activity_family_rows": dict(sorted(train_activity_family_rows.items())),
                "out_tag": safe_tag,
                "normalized_root": str(out_root),
                "scaler_path": str(scaler_path),
            })
            report_lines.extend(
                [
                    "",
                    f"## {variant}",
                    f"- Train rows used for scaler fit: **{int(len(train_df))}**",
                    f"- Segment-row composition: `{json.dumps(dict(sorted(train_segment_rows.items())), ensure_ascii=False)}`",
                    f"- Segment-file composition: `{json.dumps(dict(sorted(train_segment_files.items())), ensure_ascii=False)}`",
                ]
            )
            if train_activity_family_rows:
                report_lines.append(
                    f"- Activity-family row composition: `{json.dumps(dict(sorted(train_activity_family_rows.items())), ensure_ascii=False)}`"
                )

    summary_payload = {"rows": summary_rows, "out_tag": safe_tag, "train_subjects": sorted(train_ids)}
    summary_name = f"normalize_summary__{safe_tag}.json" if safe_tag is not None else "normalize_summary.json"
    report_name = f"normalize_report__{safe_tag}.md" if safe_tag is not None else "normalize_report.md"
    write_json(paths.reports_root / summary_name, summary_payload)
    write_md(paths.reports_root / report_name, "\n".join(report_lines))
    return {"variants": len(summary_rows), "rows": summary_rows, "out_tag": safe_tag, "train_subjects": sorted(train_ids)}
