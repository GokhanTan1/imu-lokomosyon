#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/camargo_colab_18_2_2}"
MANIFEST="${MANIFEST:-sweeps/seg_fixed_multitask_core_18_2_2_start_0306.json}"
MODEL_FILTER="${MODEL_FILTER:-dl}"

cd "$PROJECT_ROOT"
mkdir -p "$DRIVE_ROOT"

LOG_PATH="${DRIVE_ROOT}/colab_run.log"
exec > >(tee -a "$LOG_PATH") 2>&1

echo "[COLAB] ===== $(date -Is) runner start ====="
echo "[COLAB] project=$PROJECT_ROOT"
echo "[COLAB] drive_root=$DRIVE_ROOT"

if [ ! -d "data/npz/_split_aware/fixed__fixed_18_2_2" ]; then
  echo "[COLAB ERROR] Missing data/npz/_split_aware/fixed__fixed_18_2_2" >&2
  exit 2
fi

mkdir -p runs "$DRIVE_ROOT/runs"

if [ -d "$DRIVE_ROOT/runs" ]; then
  echo "[COLAB] Restoring previous runs from $DRIVE_ROOT/runs"
  cp -a "$DRIVE_ROOT/runs/." runs/ 2>/dev/null || true
fi

echo "[COLAB] Installing project dependencies"
python -m pip install --disable-pip-version-check --no-deps -e .

python - <<'PY'
import importlib
import torch
for name in ("numpy", "pandas", "scipy", "sklearn", "matplotlib", "seaborn", "tqdm"):
    importlib.import_module(name)
print("[COLAB] torch", torch.__version__)
print("[COLAB] cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("[COLAB] gpu", torch.cuda.get_device_name(0))
PY

max_args=()
if [ -n "${MAX_RUNS:-}" ]; then
  max_args=(--max-runs "$MAX_RUNS")
fi

echo "[COLAB] Running manifest=$MANIFEST model_filter=$MODEL_FILTER"
PYTHONUNBUFFERED=1 python scripts/run_experiment_sweep.py \
  --manifest "$MANIFEST" \
  --model-filter "$MODEL_FILTER" \
  --sync-runs-to "$DRIVE_ROOT/runs" \
  "${max_args[@]}"

echo "[COLAB] Done. Synced outputs are under $DRIVE_ROOT/runs"
echo "[COLAB] ===== $(date -Is) runner end ====="
