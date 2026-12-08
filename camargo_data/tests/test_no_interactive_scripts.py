from __future__ import annotations

from pathlib import Path


def test_scripts_do_not_use_interactive_input() -> None:
    root = Path(__file__).resolve().parents[1]
    scripts_dir = root / "scripts"
    for p in scripts_dir.glob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert "input(" not in text

