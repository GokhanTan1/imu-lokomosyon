from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def test_train_cli_requires_dataset_model_from_cli_or_config() -> None:
    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, str(root / "scripts" / "train_one_model.py"), "--protocol", "fixed"]
    cp = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    assert cp.returncode != 0
    assert "dataset" in (cp.stdout + cp.stderr).lower() or "model" in (cp.stdout + cp.stderr).lower()


def test_train_cli_config_json_parseable() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cfg.json"
        p.write_text(
            json.dumps(
                {
                    "dataset": "x",
                    "model": "y",
                    "checkpoint_transition_beta": 0.25,
                    "transition_label_mode": "start",
                    "transition_shift_samples": 6,
                    "transition_buffer_samples": 12,
                    "onset_postprocess_enabled": True,
                    "onset_min_run_length": 2,
                    "onset_merge_gap": 1,
                }
            ),
            encoding="utf-8",
        )
        obj = json.loads(p.read_text(encoding="utf-8"))
        assert obj["dataset"] == "x"
        assert obj["model"] == "y"
        assert obj["checkpoint_transition_beta"] == 0.25
        assert obj["transition_label_mode"] == "start"
        assert obj["transition_shift_samples"] == 6
        assert obj["transition_buffer_samples"] == 12
        assert obj["onset_postprocess_enabled"] is True
        assert obj["onset_min_run_length"] == 2
        assert obj["onset_merge_gap"] == 1
