#!/usr/bin/env python3
from __future__ import annotations

import argparse

from _bootstrap import bootstrap

bootstrap()

from config import Paths
from analysis.plots import make_paper_outputs
from analysis.stats import analyze_runs


def main() -> None:
    ap = argparse.ArgumentParser(description="Run analysis and optionally generate paper-ready figures/tables")
    ap.add_argument("--with-plots", action="store_true", help="Generate paper-ready plots and summary tables")
    ap.add_argument("--allow-empty", action="store_true", help="Allow analysis to complete even when no run artifacts exist")
    args = ap.parse_args()

    paths = Paths()
    analysis_dir = paths.runs_root / "_analysis"
    out = analyze_runs(paths.runs_root, analysis_dir, fail_on_empty=not args.allow_empty)
    if args.with_plots:
        out["paper_outputs"] = make_paper_outputs(paths.runs_root, analysis_dir)
    print(out)


if __name__ == "__main__":
    main()
