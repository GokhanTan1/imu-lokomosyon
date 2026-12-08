#!/usr/bin/env python3
from __future__ import annotations

import argparse

from _bootstrap import bootstrap

bootstrap()

from config import Paths, ProcessingConfig
from data.windowing import run_window_npz_pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Build NPZ window datasets")
    ap.add_argument(
        "--transition-label-mode",
        choices=["center", "start", "majority", "buffered-center", "shifted", "early-shifted", "late-shifted"],
        default="center",
        help="Transition label mode to materialize into y_trans_selected",
    )
    ap.add_argument("--transition-shift-samples", type=int, default=8)
    ap.add_argument("--transition-buffer-samples", type=int, default=10)
    ap.add_argument(
        "--source-normalized-tag",
        default=None,
        help="Split-aware normalization tag; reads from data/normalized_csv/_split_aware/<tag>/",
    )
    ap.add_argument(
        "--target-npz-tag",
        default=None,
        help="Output tag; writes to data/npz/_split_aware/<tag>/",
    )
    ap.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Override stride (samples). Default: ProcessingConfig.stride (10). "
             "Target dataset name must be listed in DATASET_NAMES.",
    )
    args = ap.parse_args()

    paths = Paths()
    extra = {"stride": args.stride} if args.stride is not None else {}
    cfg = ProcessingConfig(
        transition_label_mode=args.transition_label_mode,
        transition_shift_samples=args.transition_shift_samples,
        transition_buffer_samples=args.transition_buffer_samples,
        **extra,
    )
    source_normalized_root = (
        paths.normalized_root / "_split_aware" / args.source_normalized_tag
        if args.source_normalized_tag else None
    )
    target_npz_root = (
        paths.npz_root / "_split_aware" / args.target_npz_tag
        if args.target_npz_tag else None
    )
    out = run_window_npz_pipeline(
        paths, cfg,
        source_normalized_root=source_normalized_root,
        target_npz_root=target_npz_root,
        out_tag=args.target_npz_tag,
    )
    out["transition_label_mode"] = args.transition_label_mode
    print(out)


if __name__ == "__main__":
    main()
