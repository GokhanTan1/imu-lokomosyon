#!/usr/bin/env python3
from __future__ import annotations

import argparse

from _bootstrap import bootstrap

bootstrap()

from config import Paths, ProcessingConfig
from data.branching import run_branch_pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Build gravity / nogravity branches")
    ap.add_argument("--filter-mode", choices=["offline_zero_phase", "causal_forward"], default="causal_forward")
    args = ap.parse_args()

    out = run_branch_pipeline(Paths(), ProcessingConfig(filter_mode=args.filter_mode))
    print(out)


if __name__ == "__main__":
    main()
