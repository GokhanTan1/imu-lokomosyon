#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run(script: str, args: list[str] | None = None) -> None:
    args = args or []
    cmd = [sys.executable, script, *args]
    print("[RUN]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run full Camargo data pipeline")
    ap.add_argument("--source", default=None, help="AB* kaynak klasör yolu (opsiyonel)")
    ap.add_argument("--gyro-bias-protocol", choices=["benchmark_safe", "adaptation_like"], default="benchmark_safe")
    ap.add_argument("--gyro-bias-mode", choices=["none", "initial_mean", "initial_median"], default="none")
    ap.add_argument("--gyro-bias-n-init", type=int, default=200)
    ap.add_argument(
        "--transition-label-mode",
        choices=["center", "start", "majority", "buffered-center", "shifted", "early-shifted", "late-shifted"],
        default="center",
    )
    ap.add_argument("--transition-shift-samples", type=int, default=8)
    ap.add_argument("--transition-buffer-samples", type=int, default=10)
    ap.add_argument("--filter-mode", choices=["offline_zero_phase", "causal_forward"], default="causal_forward")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    if args.source:
        _run(str(root / "setup_raw.py"), ["--source", args.source])
    _run(str(root / "audit_raw.py"))
    _run(
        str(root / "clean_and_label.py"),
        [
            "--gyro-bias-protocol",
            args.gyro_bias_protocol,
            "--gyro-bias-mode",
            args.gyro_bias_mode,
            "--gyro-bias-n-init",
            str(args.gyro_bias_n_init),
        ],
    )
    _run(str(root / "build_branches.py"), ["--filter-mode", args.filter_mode])
    _run(str(root / "normalize_train_only.py"))
    _run(
        str(root / "build_npz.py"),
        [
            "--transition-label-mode",
            args.transition_label_mode,
            "--transition-shift-samples",
            str(args.transition_shift_samples),
            "--transition-buffer-samples",
            str(args.transition_buffer_samples),
        ],
    )
    print("Full data pipeline tamamlandı. Eğitim için train_one_model.py kullanın.")


if __name__ == "__main__":
    main()
