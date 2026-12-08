#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from config import DATASET_NAMES, IMU18, Paths, parse_dataset_name
from data.splits import fixed_split, fixed_split_from_preset, split_asset_tag
from config import SplitConfig


CORE_FIXED_PRESETS = ("14_4_4", "16_2_4", "18_2_2")
CORE_FIXED_DATASETS = tuple(
    ds for ds in DATASET_NAMES if parse_dataset_name(ds)[3] == 10
)


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _split_for_preset(preset: str):
    return fixed_split(SplitConfig()) if preset == "14_4_4" else fixed_split_from_preset(preset)


def _assert_same_subjects(label: str, actual: list[str] | tuple[str, ...], expected: tuple[str, ...]) -> None:
    a = tuple(sorted(str(x) for x in actual))
    e = tuple(sorted(str(x) for x in expected))
    if a != e:
        raise AssertionError(f"{label}: expected {e}, got {a}")


def _audit_scaler_file(path: Path) -> None:
    payload = _load_json(path)
    for key in ("center", "scale"):
        if key not in payload:
            raise AssertionError(f"{path}: missing {key}")
        missing = [c for c in IMU18 if c not in payload[key]]
        if missing:
            raise AssertionError(f"{path}: missing {key} channels {missing}")


def _audit_normalize_summary(paths: Paths, preset: str, tag: str, train_subjects: tuple[str, ...]) -> list[dict]:
    summary_path = paths.reports_root / f"normalize_summary__{tag}.json"
    summary = _load_json(summary_path)
    if summary.get("out_tag") != tag:
        raise AssertionError(f"{summary_path}: out_tag should be {tag!r}")
    _assert_same_subjects(f"{summary_path}: top-level train_subjects", summary.get("train_subjects", []), train_subjects)

    rows = summary.get("rows", [])
    if not rows:
        raise AssertionError(f"{summary_path}: no rows")
    variants = {row.get("variant") for row in rows}
    required_variants = {"gravity_standard", "nogravity_standard"}
    missing = sorted(required_variants - variants)
    if missing:
        raise AssertionError(f"{summary_path}: missing variants {missing}")

    for row in rows:
        variant = str(row.get("variant"))
        if row.get("out_tag") != tag:
            raise AssertionError(f"{summary_path}: row {variant} out_tag should be {tag!r}")
        _assert_same_subjects(f"{summary_path}: row {variant} train_subjects", row.get("train_subjects", []), train_subjects)
        scaler_path = Path(str(row.get("scaler_path", "")))
        if tag not in scaler_path.parts:
            raise AssertionError(f"{summary_path}: row {variant} scaler_path is not split-aware: {scaler_path}")
        _audit_scaler_file(scaler_path)
    return rows


def _manifest_subjects(manifest_path: Path) -> set[str]:
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    out: set[str] = set()
    with manifest_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = str(row.get("subject", "")).strip()
            if sid:
                out.add(sid)
    return out


def _audit_npz_dataset(paths: Paths, tag: str, dataset_name: str, expected_subjects: set[str]) -> None:
    ds_root = paths.npz_root / "_split_aware" / tag / dataset_name
    summary_path = ds_root / "dataset_summary.json"
    summary = _load_json(summary_path)
    if summary.get("dataset") != dataset_name:
        raise AssertionError(f"{summary_path}: dataset mismatch")
    if summary.get("out_tag") != tag:
        raise AssertionError(f"{summary_path}: out_tag should be {tag!r}")

    source_root = Path(str(summary.get("source_root", "")))
    target_root = Path(str(summary.get("target_root", "")))
    if tag not in source_root.parts or "_split_aware" not in source_root.parts:
        raise AssertionError(f"{summary_path}: source_root is not split-aware for {tag}: {source_root}")
    if tag not in target_root.parts or "_split_aware" not in target_root.parts:
        raise AssertionError(f"{summary_path}: target_root is not split-aware for {tag}: {target_root}")

    subjects = _manifest_subjects(ds_root / "manifest.csv")
    if subjects != expected_subjects:
        raise AssertionError(
            f"{ds_root / 'manifest.csv'}: expected subjects {sorted(expected_subjects)}, got {sorted(subjects)}"
        )


def _audit_run_artifacts(paths: Paths) -> list[str]:
    bad: list[str] = []
    expected_tags = {
        "fixed": "fixed__fixed",
        "fixed_16_2_4": "fixed__fixed_16_2_4",
        "fixed_18_2_2": "fixed__fixed_18_2_2",
    }
    for artifact_path in sorted(paths.runs_root.rglob("artifacts.json")):
        try:
            payload = _load_json(artifact_path)
        except Exception as exc:
            bad.append(f"{artifact_path}: unreadable ({exc})")
            continue
        cfg = payload.get("config_snapshot", {}).get("train_config", {})
        split = payload.get("split_manifest", {})
        protocol = split.get("protocol") or cfg.get("protocol")
        split_id = split.get("split_id") or cfg.get("split_id")
        if protocol != "fixed" or split_id not in expected_tags:
            continue
        expected = expected_tags[str(split_id)]
        actual = cfg.get("normalization_tag")
        if actual != expected:
            bad.append(f"{artifact_path}: split_id={split_id} expected normalization_tag={expected}, got {actual}")
            continue
        scaler = payload.get("scaler_manifest", {}).get("selected", "")
        if expected not in str(scaler):
            bad.append(f"{artifact_path}: scaler path does not include {expected}: {scaler}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit fixed split scaler/NPZ assets for subject-stat leakage")
    ap.add_argument("--datasets", nargs="+", default=list(CORE_FIXED_DATASETS), help="Dataset names to audit")
    ap.add_argument("--check-runs", action="store_true", help="Also fail on existing run artifacts with wrong normalization_tag")
    args = ap.parse_args()

    paths = Paths()
    report: list[dict] = []
    for preset in CORE_FIXED_PRESETS:
        split = _split_for_preset(preset)
        tag = split_asset_tag(split)
        expected_subjects = set(split.train + split.val + split.test)
        rows = _audit_normalize_summary(paths, preset, tag, split.train)
        for ds_name in args.datasets:
            _audit_npz_dataset(paths, tag, ds_name, expected_subjects)
        report.append(
            {
                "preset": preset,
                "tag": tag,
                "train_subjects": list(split.train),
                "val_subjects": list(split.val),
                "test_subjects": list(split.test),
                "scaler_rows": len(rows),
                "datasets_checked": list(args.datasets),
            }
        )

    bad_runs = _audit_run_artifacts(paths) if args.check_runs else []
    if bad_runs:
        raise AssertionError("Invalid run artifacts:\n" + "\n".join(bad_runs))

    print(json.dumps({"status": "ok", "fixed_split_audit": report, "bad_runs": bad_runs}, indent=2))


if __name__ == "__main__":
    main()
