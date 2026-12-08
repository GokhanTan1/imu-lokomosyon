#!/usr/bin/env python3
from __future__ import annotations

import argparse

from _bootstrap import bootstrap

bootstrap()

from config import Paths, ProcessingConfig
from features.normalize import run_train_only_normalization


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit train-only scalers and normalize branch CSVs")
    ap.add_argument(
        "--train-subjects",
        nargs="+",
        default=None,
        help="Optional explicit train subject IDs for split-aware scaler fitting",
    )
    ap.add_argument(
        "--out-tag",
        default=None,
        help="Optional tag to materialize split-aware normalized outputs without overwriting fixed benchmark outputs",
    )
    args = ap.parse_args()

    out = run_train_only_normalization(
        Paths(),
        ProcessingConfig(),
        train_subjects=args.train_subjects,
        out_tag=args.out_tag,
    )
    print(out)


if __name__ == "__main__":
    main()
