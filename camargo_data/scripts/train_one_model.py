#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from config import Paths, ProcessingConfig, SplitConfig
from data.splits import (
    discover_subject_ids,
    fixed_split,
    fixed_split_from_preset,
    loso_splits,
    repeated_subject_holdout_splits,
    save_split_manifest,
    split_asset_tag,
    split_requires_isolated_assets,
)
from data.windowing import run_window_npz_pipeline
from features.normalize import run_train_only_normalization
from training.engine import TrainConfig, train_single


def main() -> None:
    ap = argparse.ArgumentParser(description="Camargo IMU tek model eğitimi (fixed/LOSO/repeated-holdout)")
    ap.add_argument("--dataset", required=False)
    ap.add_argument("--model", required=False)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--experiment-tag", default=None)
    ap.add_argument("--main-label-mode", choices=["center", "majority"], default="center")
    ap.add_argument("--sensor-preset", choices=["all", "foot", "shank", "thigh", "shank_thigh"], default="all")
    ap.add_argument("--fixed-split-preset", choices=["14_4_4", "18_2_2", "16_2_4", "6_2_4", "8_2_4", "10_2_4", "12_2_4"], default="14_4_4")
    ap.add_argument("--personalization-duration-sec", type=float, default=0.0)
    ap.add_argument("--personalization-epochs", type=int, default=5)
    ap.add_argument("--personalization-lr-scale", type=float, default=0.1)
    ap.add_argument("--protocol", choices=["fixed", "loso", "repeated_holdout"], default="fixed")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--dataloader-prefetch-factor", type=int, default=4)
    ap.add_argument(
        "--dataloader-persistent-workers",
        dest="dataloader_persistent_workers",
        action="store_true",
        help="Keep DataLoader workers alive across epochs",
    )
    ap.add_argument(
        "--no-dataloader-persistent-workers",
        dest="dataloader_persistent_workers",
        action="store_false",
        help="Restart DataLoader workers every epoch",
    )
    ap.set_defaults(dataloader_persistent_workers=None)
    ap.add_argument(
        "--pin-memory",
        dest="pin_memory",
        action="store_true",
        help="Use pinned host memory for CUDA DataLoader transfers",
    )
    ap.add_argument(
        "--no-pin-memory",
        dest="pin_memory",
        action="store_false",
        help="Disable pinned host memory",
    )
    ap.set_defaults(pin_memory=None)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lambda-trans", type=float, default=0.25)
    ap.add_argument("--transition-label-mode", choices=["center", "start", "majority", "buffered-center", "shifted", "early-shifted", "late-shifted"], default="center")
    ap.add_argument("--transition-shift-samples", type=int, default=8)
    ap.add_argument("--transition-buffer-samples", type=int, default=10)
    ap.add_argument("--main-class-weight-mode", choices=["none", "balanced"], default="balanced")
    ap.add_argument("--transition-class-weight-mode", choices=["none", "inverse_freq"], default="inverse_freq")
    ap.add_argument("--transition-focal-gamma", type=float, default=2.0)
    ap.add_argument("--transition-boundary-weight", type=float, default=2.0)
    ap.add_argument("--onset-min-run-length", type=int, default=2)
    ap.add_argument("--onset-merge-gap", type=int, default=1)
    ap.add_argument(
        "--onset-postprocess-enabled",
        dest="onset_postprocess_enabled",
        action="store_true",
        help="Apply sequence-level postprocessing before extracting onset events",
    )
    ap.add_argument(
        "--no-onset-postprocess",
        dest="onset_postprocess_enabled",
        action="store_false",
        help="Disable onset postprocessing and evaluate raw transition predictions",
    )
    ap.set_defaults(onset_postprocess_enabled=None)
    ap.add_argument("--checkpoint-alpha", type=float, default=0.5)
    ap.add_argument("--checkpoint-transition-beta", type=float, default=0.1)
    ap.add_argument(
        "--transition-task-enabled",
        dest="transition_task_enabled",
        action="store_true",
        help="Enable transition supervision and transition-head reporting",
    )
    ap.add_argument(
        "--no-transition-task",
        dest="transition_task_enabled",
        action="store_false",
        help="Disable transition supervision and run main-only training",
    )
    ap.set_defaults(transition_task_enabled=None)
    ap.add_argument(
        "--transition-calibration-enabled",
        dest="transition_calibration_enabled",
        action="store_true",
        help="Enable transition-head temperature calibration",
    )
    ap.add_argument(
        "--no-transition-calibration",
        dest="transition_calibration_enabled",
        action="store_false",
        help="Disable transition-head temperature calibration",
    )
    ap.set_defaults(transition_calibration_enabled=None)
    ap.add_argument("--val-rotate", type=int, default=1, help="LOSO val subject rotation index")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--val-count", type=int, default=4)
    ap.add_argument("--test-count", type=int, default=4)
    ap.add_argument(
        "--split-aware-normalization",
        dest="split_aware_normalization_enabled",
        action="store_true",
        help="Materialize split-specific normalized CSV/NPZ assets to avoid subject leakage in subject-independent protocols",
    )
    ap.add_argument(
        "--no-split-aware-normalization",
        dest="split_aware_normalization_enabled",
        action="store_false",
        help="Use shared prebuilt normalized/NPZ assets",
    )
    ap.set_defaults(split_aware_normalization_enabled=None)
    ap.add_argument("--config-json", default=None, help="Optional JSON config file; CLI args override file values")
    args = ap.parse_args()

    cfg_file = {}
    if args.config_json:
        cfg_file = json.loads(Path(args.config_json).read_text(encoding="utf-8"))

    argv = sys.argv[1:]

    def _explicit(name: str) -> bool:
        flags = [f"--{name.replace('_', '-')}"]
        if name.endswith("_enabled"):
            base = name[: -len("_enabled")].rstrip("_")
            flags.append(f"--no-{base.replace('_', '-')}")
        return any(tok == flag or tok.startswith(flag + "=") for tok in argv for flag in flags)

    def pick(name: str, default=None):
        v = getattr(args, name)
        if _explicit(name):
            return v
        if name in cfg_file:
            return cfg_file[name]
        return v if v is not None else default

    dataset_name = pick("dataset")
    model_name = pick("model")
    if not dataset_name or not model_name:
        raise ValueError("Both dataset and model must be provided via CLI or --config-json")

    paths = Paths()
    protocol = pick("protocol", "fixed")
    if protocol == "fixed":
        preset = pick("fixed_split_preset", "14_4_4")
        if preset == "14_4_4":
            splits = [fixed_split(SplitConfig())]
        else:
            splits = [fixed_split_from_preset(preset)]
    else:
        subjects = discover_subject_ids(paths.npz_root, dataset_name)
        if protocol == "loso":
            splits = loso_splits(subjects, val_rotate=pick("val_rotate", 1))
        else:
            splits = repeated_subject_holdout_splits(
                subjects,
                repeats=pick("repeats", 5),
                val_count=pick("val_count", 4),
                test_count=pick("test_count", 4),
                seed=pick("seed", 42),
            )

    all_out = []
    for split in splits:
        save_split_manifest(paths, split)
        split_aware_pref = pick("split_aware_normalization_enabled", None)
        requires_isolated_assets = split_requires_isolated_assets(split)
        if split_aware_pref is False and requires_isolated_assets:
            raise ValueError(
                f"{split.protocol}/{split.split_id} requires split-aware normalization/NPZ assets; "
                "shared normalized assets would mix scaler provenance across the declared split. "
                "Build/upload data/npz/_split_aware for this split or enable --split-aware-normalization."
            )
        split_aware_enabled = bool(split_aware_pref) if split_aware_pref is not None else requires_isolated_assets
        split_npz_root = paths.npz_root
        normalization_tag = None
        if split_aware_enabled:
            normalization_tag = split_asset_tag(split)
            split_npz_root = paths.npz_root / "_split_aware" / normalization_tag
            if not split_npz_root.exists():
                pre_norm_root = paths.normalized_root / "_pre_norm"
                if not pre_norm_root.exists():
                    raise FileNotFoundError(
                        f"Split-aware NPZ root not found: {split_npz_root}. "
                        f"Pre-normalized CSV root is also missing: {pre_norm_root}. "
                        f"Build/upload data/npz/_split_aware/{normalization_tag} before training this split."
                    )
                # Build on-the-fly only when not pre-generated locally and uploaded.
                proc_cfg = ProcessingConfig(
                    transition_label_mode=pick("transition_label_mode", "center"),
                    transition_shift_samples=pick("transition_shift_samples", 8),
                    transition_buffer_samples=pick("transition_buffer_samples", 10),
                )
                run_train_only_normalization(
                    paths,
                    proc_cfg,
                    train_subjects=split.train,
                    out_tag=normalization_tag,
                )
                run_window_npz_pipeline(
                    paths,
                    proc_cfg,
                    source_normalized_root=paths.normalized_root / "_split_aware" / normalization_tag,
                    target_npz_root=split_npz_root,
                    out_tag=normalization_tag,
                    dataset_names={dataset_name},
                )
        cfg = TrainConfig(
            dataset_name=dataset_name,
            model_name=model_name,
            run_name=pick("run_name", None),
            experiment_tag=pick("experiment_tag", None),
            main_label_mode=pick("main_label_mode", "center"),
            sensor_preset=pick("sensor_preset", "all"),
            personalization_duration_sec=pick("personalization_duration_sec", 0.0),
            personalization_epochs=pick("personalization_epochs", 5),
            personalization_lr_scale=pick("personalization_lr_scale", 0.1),
            seed=pick("seed", 42),
            epochs=pick("epochs", 40),
            batch_size=pick("batch_size", 256),
            num_workers=pick("num_workers", 8),
            dataloader_prefetch_factor=pick("dataloader_prefetch_factor", 4),
            dataloader_persistent_workers=bool(pick("dataloader_persistent_workers", True)),
            pin_memory=bool(pick("pin_memory", True)),
            lr=pick("lr", 1e-3),
            weight_decay=pick("weight_decay", 1e-4),
            lambda_trans=pick("lambda_trans", 0.25),
            transition_task_enabled=bool(pick("transition_task_enabled", True)),
            transition_label_mode=pick("transition_label_mode", "center"),
            transition_shift_samples=pick("transition_shift_samples", 8),
            transition_buffer_samples=pick("transition_buffer_samples", 10),
            main_class_weight_mode=pick("main_class_weight_mode", "balanced"),
            transition_class_weight_mode=pick("transition_class_weight_mode", "inverse_freq"),
            transition_focal_gamma=pick("transition_focal_gamma", 2.0),
            transition_boundary_weight=pick("transition_boundary_weight", 2.0),
            onset_postprocess_enabled=bool(pick("onset_postprocess_enabled", True)),
            onset_min_run_length=pick("onset_min_run_length", 2),
            onset_merge_gap=pick("onset_merge_gap", 1),
            checkpoint_alpha=pick("checkpoint_alpha", 0.5),
            checkpoint_transition_beta=pick("checkpoint_transition_beta", 0.1),
            transition_calibration_enabled=bool(pick("transition_calibration_enabled", True)),
            normalization_tag=normalization_tag,
            split_id=split.split_id,
            protocol=split.protocol,
        )
        out = train_single(
            npz_root=split_npz_root,
            out_root=paths.runs_root,
            train_subjects=set(split.train),
            val_subjects=set(split.val),
            test_subjects=set(split.test),
            cfg=cfg,
        )
        all_out.append(out)

    print(json.dumps({"n_runs": len(all_out), "protocol": protocol, "runs": all_out}, indent=2))


if __name__ == "__main__":
    main()
