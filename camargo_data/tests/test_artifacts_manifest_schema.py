from __future__ import annotations

import json
from pathlib import Path


def test_run_artifacts_json_contains_core_manifests() -> None:
    runs_root = Path(__file__).resolve().parents[1] / "runs"
    artifacts = sorted(runs_root.rglob("artifacts.json"))
    if not artifacts:
        # CI/yerel ortamda eğitim koşturulmadıysa test nötr geçsin
        return
    raw = json.loads(artifacts[0].read_text(encoding="utf-8"))
    for k in [
        "config_snapshot",
        "split_manifest",
        "scaler_manifest",
        "git_manifest",
        "seed_manifest",
    ]:
        assert k in raw

