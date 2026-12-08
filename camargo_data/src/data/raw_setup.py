from __future__ import annotations

import shutil
from pathlib import Path

from config import Paths


def setup_raw_data(paths: Paths, source_dir: Path, use_symlink: bool = True) -> dict:
    raw_root = paths.raw_root
    raw_root.mkdir(parents=True, exist_ok=True)

    if not source_dir.exists():
        raise FileNotFoundError(f"Raw source not found: {source_dir}")

    copied = 0
    linked = 0
    skipped = 0

    for subj in sorted(p for p in source_dir.iterdir() if p.is_dir() and p.name.upper().startswith("AB")):
        dst = raw_root / subj.name
        if dst.exists():
            skipped += 1
            continue

        if use_symlink:
            dst.symlink_to(subj.resolve(), target_is_directory=True)
            linked += 1
        else:
            shutil.copytree(subj, dst)
            copied += 1

    return {
        "raw_root": str(raw_root),
        "source_dir": str(source_dir),
        "linked_subjects": linked,
        "copied_subjects": copied,
        "skipped_existing": skipped,
        "mode": "symlink" if use_symlink else "copy",
    }

