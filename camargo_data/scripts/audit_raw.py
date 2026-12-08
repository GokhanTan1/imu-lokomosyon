#!/usr/bin/env python3
from __future__ import annotations

import argparse

from _bootstrap import bootstrap

bootstrap()

from config import Paths, ProcessingConfig
from data.audit import run_data_audit


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit raw Camargo files")
    ap.parse_args()

    paths = Paths()
    cfg = ProcessingConfig()
    out = run_data_audit(paths, cfg)
    print(out)


if __name__ == "__main__":
    main()
