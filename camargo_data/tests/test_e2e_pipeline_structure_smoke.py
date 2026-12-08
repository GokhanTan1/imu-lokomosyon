from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_pipeline_scripts_expose_non_interactive_help() -> None:
    root = Path(__file__).resolve().parents[1]
    scripts = [
        "scripts/clean_and_label.py",
        "scripts/build_branches.py",
        "scripts/normalize_train_only.py",
        "scripts/build_npz.py",
        "scripts/audit_fixed_split_leakage.py",
        "scripts/train_one_model.py",
        "scripts/analyze_runs.py",
    ]
    for rel in scripts:
        cp = subprocess.run([sys.executable, str(root / rel), "--help"], cwd=root, capture_output=True, text=True)
        assert cp.returncode == 0
