#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from config import Paths
from data.raw_setup import setup_raw_data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="Kaynak AB* klasörlerini içeren dizin")
    ap.add_argument("--copy", action="store_true", help="Symlink yerine fiziksel kopyalama yap")
    args = ap.parse_args()

    out = setup_raw_data(Paths(), Path(args.source), use_symlink=not args.copy)
    print(out)


if __name__ == "__main__":
    main()

