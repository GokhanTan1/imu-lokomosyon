from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def test_experiment_sweep_dry_run_expands_matrix_and_flags() -> None:
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        manifest = td_path / "sweep.json"
        plan_out = td_path / "plan.json"
        manifest.write_text(
            json.dumps(
                {
                    "defaults": {
                        "dataset": "nogravity_standard_w96_s10",
                        "protocol": "loso",
                        "experiment_tag": "seg_mainonly_fixed",
                        "main_label_mode": "majority",
                        "transition_label_mode": "start",
                        "transition_shift_samples": 6,
                        "transition_buffer_samples": 12,
                        "checkpoint_transition_beta": 0.1,
                        "num_workers": 8,
                        "dataloader_prefetch_factor": 4,
                        "dataloader_persistent_workers": True,
                        "pin_memory": True,
                        "onset_postprocess_enabled": False,
                        "transition_calibration_enabled": False,
                        "transition_task_enabled": False,
                    },
                    "matrix": {
                        "model": ["tcn", "wavenet"],
                        "sensor_preset": ["all", "shank_thigh"],
                    },
                }
            ),
            encoding="utf-8",
        )
        cp = subprocess.run(
            [
                sys.executable,
                str(root / "scripts" / "run_experiment_sweep.py"),
                "--manifest",
                str(manifest),
                "--dry-run",
                "--plan-out",
                str(plan_out),
            ],
            cwd=root,
            capture_output=True,
            text=True,
        )
        assert cp.returncode == 0, cp.stderr
        payload = json.loads(cp.stdout)
        assert payload["n_runs"] == 4
        assert Path(payload["plan_out"]).exists()
        cmd0 = " ".join(payload["plans"][0]["command"])
        assert "--run-name run_001" in cmd0
        assert "--checkpoint-transition-beta 0.1" in cmd0
        assert "--num-workers 8" in cmd0
        assert "--dataloader-prefetch-factor 4" in cmd0
        assert "--dataloader-persistent-workers" in cmd0
        assert "--pin-memory" in cmd0
        assert "--experiment-tag seg_mainonly_fixed" in cmd0
        assert "--main-label-mode majority" in cmd0
        assert "--transition-label-mode start" in cmd0
        assert "--transition-shift-samples 6" in cmd0
        assert "--transition-buffer-samples 12" in cmd0
        assert "--no-onset-postprocess" in cmd0
        assert "--no-transition-calibration" in cmd0
        assert "--no-transition-task" in cmd0


def test_experiment_sweep_requires_at_least_one_enabled_run() -> None:
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as td:
        manifest = Path(td) / "empty_sweep.json"
        manifest.write_text(json.dumps({"runs": [{"model": "tcn", "enabled": False}]}), encoding="utf-8")
        cp = subprocess.run(
            [
                sys.executable,
                str(root / "scripts" / "run_experiment_sweep.py"),
                "--manifest",
                str(manifest),
                "--dry-run",
            ],
            cwd=root,
            capture_output=True,
            text=True,
        )
        assert cp.returncode != 0
        assert "enabled run" in (cp.stdout + cp.stderr).lower()


def test_experiment_sweep_rejects_leaky_fixed_preset_manifest() -> None:
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as td:
        manifest = Path(td) / "leaky_sweep.json"
        manifest.write_text(
            json.dumps(
                {
                    "defaults": {
                        "dataset": "nogravity_standard_w96_s10",
                        "model": "tcn",
                        "protocol": "fixed",
                        "fixed_split_preset": "18_2_2",
                        "split_aware_normalization_enabled": False,
                    },
                    "runs": [{"name": "bad_18_2_2"}],
                }
            ),
            encoding="utf-8",
        )
        cp = subprocess.run(
            [
                sys.executable,
                str(root / "scripts" / "run_experiment_sweep.py"),
                "--manifest",
                str(manifest),
                "--dry-run",
            ],
            cwd=root,
            capture_output=True,
            text=True,
        )
        assert cp.returncode != 0
        txt = (cp.stdout + cp.stderr).lower()
        assert "split_aware_normalization_enabled=false" in txt
        assert "fixed_split_preset=18_2_2" in txt
