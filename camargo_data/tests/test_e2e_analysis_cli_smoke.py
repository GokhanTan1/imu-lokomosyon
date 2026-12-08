from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_analyze_runs_cli_help_smoke() -> None:
    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, str(root / "scripts" / "analyze_runs.py"), "--help"]
    cp = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    assert cp.returncode == 0
    txt = (cp.stdout + cp.stderr).lower()
    assert "with-plots" in txt

