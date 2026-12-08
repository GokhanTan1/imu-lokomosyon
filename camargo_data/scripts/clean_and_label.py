#!/usr/bin/env python3
from __future__ import annotations

import argparse

from _bootstrap import bootstrap

bootstrap()

from config import Paths, ProcessingConfig
from data.preprocess import run_clean_label_pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean + label Camargo raw CSV files")
    ap.add_argument("--gyro-bias-protocol", choices=["benchmark_safe", "adaptation_like"], default="benchmark_safe")
    ap.add_argument("--gyro-bias-mode", choices=["none", "initial_mean", "initial_median"], default="none")
    ap.add_argument("--gyro-bias-n-init", type=int, default=200)
    args = ap.parse_args()

    cfg = ProcessingConfig(
        gyro_bias_protocol=args.gyro_bias_protocol,
        gyro_bias_mode=args.gyro_bias_mode,
        gyro_bias_n_init=args.gyro_bias_n_init,
    )
    out = run_clean_label_pipeline(Paths(), cfg)
    print(out)


if __name__ == "__main__":
    main()
