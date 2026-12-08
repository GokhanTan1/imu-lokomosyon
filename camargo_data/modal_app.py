#!/usr/bin/env python3
"""
Modal H200 eğitim app — Camargo IMU Lokomosyon Tanıma

════════════════════════════════════════════════════════════════
VERİ YÜKLEMESİ (tek seferlik, Modal'a ilk geçişte):

  # 1. Volume'u v2 olarak oluştur (>50k dosya için v2 önerilir):
  modal volume create --version 2 camargo-npz
  modal volume create --version 2 camargo-runs

  # 2. NPZ verilerini volume köküne yükle:
  #    NOT: "modal volume put camargo-npz ./data/npz" YANLIŞ —
  #    volume içinde ekstra /npz/ katmanı oluşturur, kod patlar.
  #    Doğrusu: data/npz içindekiler doğrudan volume köküne gitmeli.
  cd data/npz
  modal volume put camargo-npz . /
  cd ../..

  # 3. Yapıyı doğrula — kökte dataset dizinleri görünmeli:
  modal volume ls camargo-npz /
  # Beklenen çıktı (örnek):
  #   _split_aware/
  #   gravity_standard_w64_s10/
  #   gravity_standard_w96_s10/
  #   ...
  #   nogravity_standard_w96_s10/
  # Eğer sadece "npz/" görüyorsan upload yanlış gitmiş — tekrarla.

ÇALIŞMA SIRASI (faz bağımlılıklarına dikkat):

  ── Faz 1a — zaman referansı ablation (ÖNCE koş) ──────────────
  modal run modal_app.py --manifest seg_time_reference_ablation_fixed_14_4_4.json
  modal run modal_app.py --manifest seg_time_reference_ablation_fixed_18_2_2.json
  modal run modal_app.py --manifest seg_time_reference_ablation_fixed_16_2_4.json

  ⛔ FAZ 1a SONRASI (manuel adım, ~5 dk):
     1. Ablation sonuçlarını incele (3 split × 5 model × 4 mode)
     2. Kazanan transition_label_mode'u belirle
     3. sweeps/seg_fixed_multitask_core.json → transition_label_mode güncelle
     4. sweeps/seg_fixed_mainonly_core.json  → transition_label_mode güncelle

  ── Faz 1b — pilot (1a ile PARALEL başlatılabilir) ────────────
  modal run modal_app.py --manifest seg_pilot_nogravity_w96_fixed_14_4_4.json
  modal run modal_app.py --manifest seg_pilot_nogravity_w96_fixed_18_2_2.json

  ── Faz 1c — core (SADECE 1a manuel adımı sonrası) ────────────
  modal run modal_app.py --manifest seg_fixed_multitask_core.json
  modal run modal_app.py --manifest seg_fixed_mainonly_core.json

  ── Faz 1d — analitik (1a ile PARALEL başlatılabilir) ─────────
  modal run modal_app.py --manifest seg_stride_ablation.json
  modal run modal_app.py --manifest seg_learning_curve.json
  modal run modal_app.py --manifest seg_seed_sensitivity.json

  ⛔ TÜM FAZ 1 SONRASI (manuel adım):
     1. En iyi 3 modeli ve en iyi dataset bağlamını belirle
     2. sweeps/seg_benchmark_main_loso.json → model listesi + dataset güncelle
     3. transition_label_mode da güncelle (1a kazananına göre)

  ── Faz 2 — LOSO (SADECE Faz 1 manuel adımı sonrası) ──────────
  modal run modal_app.py --manifest seg_benchmark_main_loso.json
    (1 çağrı = 3 model × 22 fold = 66 eğitim — timeout=86400 s ayarlı)

SONUÇLARI İNDİR:
  modal volume get camargo-runs / ./runs
════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import modal

# ── Dizin sabitleri ────────────────────────────────────────────────────
_LOCAL_ROOT = Path(__file__).parent
_APP_DIR = "/app"
_NPZ_MOUNT = f"{_APP_DIR}/data/npz"   # volume kökü buraya mount edilir
_RUNS_MOUNT = f"{_APP_DIR}/runs"
_SWEEPS_DIR = f"{_APP_DIR}/sweeps"
_SCRIPTS_DIR = f"{_APP_DIR}/scripts"

# ── Container image — kod burada bake edilir ───────────────────────────
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy>=1.26",
        "pandas>=2.1",
        "scipy>=1.11",
        "scikit-learn>=1.4",
        "matplotlib>=3.8",
        "seaborn>=0.13",
        "torch>=2.2",
        "tqdm>=4.66",
    )
    .add_local_dir(
        str(_LOCAL_ROOT),
        remote_path=_APP_DIR,
        ignore=[
            "data", "runs",
            ".git", ".github",
            "__pycache__", ".mypy_cache", ".pytest_cache",
            ".venv", ".claude",
            "figures",
            "*.pyc", "*.pdf", "*.tex", ".DS_Store",
        ],
    )
    .add_local_dir(
        str(_LOCAL_ROOT / "data" / "reports"),
        remote_path=f"{_APP_DIR}/data/reports",
    )
)

# ── Volume'lar ─────────────────────────────────────────────────────────
# NPZ girdileri — üst dokümana bakarak v2 olarak oluştur
npz_vol = modal.Volume.from_name("camargo-npz", create_if_missing=True)
# Eğitim çıktıları (indirmek için: modal volume get camargo-runs / ./runs)
runs_vol = modal.Volume.from_name("camargo-runs", create_if_missing=True)

# ── App ────────────────────────────────────────────────────────────────
app = modal.App("camargo-training", image=image)


@app.function(
    cpu=1.0,
    memory=1024,
    timeout=600,
    volumes={_NPZ_MOUNT: npz_vol},
)
def audit_npz_tag_remote(tag: str, datasets: list[str]) -> dict:
    """Split-aware NPZ volume denetimi — dosya varligi ve manifest subject kapsami."""
    import csv
    import json
    from pathlib import Path

    expected_subjects = {
        "fixed__fixed": {
            "AB06", "AB07", "AB08", "AB09", "AB10", "AB11", "AB12", "AB13", "AB14",
            "AB15", "AB16", "AB17", "AB18", "AB19", "AB20", "AB21", "AB23", "AB24",
            "AB25", "AB27", "AB28", "AB30",
        },
        "fixed__fixed_16_2_4": {
            "AB06", "AB07", "AB08", "AB09", "AB10", "AB11", "AB12", "AB13", "AB14",
            "AB15", "AB16", "AB17", "AB18", "AB19", "AB20", "AB21", "AB23", "AB24",
            "AB25", "AB27", "AB28", "AB30",
        },
        "fixed__fixed_18_2_2": {
            "AB06", "AB07", "AB08", "AB09", "AB10", "AB11", "AB12", "AB13", "AB14",
            "AB15", "AB16", "AB17", "AB18", "AB19", "AB20", "AB21", "AB23", "AB24",
            "AB25", "AB27", "AB28", "AB30",
        },
    }
    if tag not in expected_subjects:
        raise ValueError(f"Unknown fixed split-aware tag: {tag}")

    root = Path(_NPZ_MOUNT) / "_split_aware" / tag
    if not root.exists():
        raise FileNotFoundError(root)

    out: list[dict] = []
    for ds in datasets:
        ds_root = root / ds
        summary_path = ds_root / "dataset_summary.json"
        manifest_path = ds_root / "manifest.csv"
        if not summary_path.exists():
            raise FileNotFoundError(summary_path)
        if not manifest_path.exists():
            raise FileNotFoundError(manifest_path)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("dataset") != ds:
            raise AssertionError(f"{summary_path}: dataset mismatch")
        if summary.get("out_tag") != tag:
            raise AssertionError(f"{summary_path}: out_tag mismatch")
        subjects: set[str] = set()
        rows = 0
        with manifest_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows += 1
                sid = str(row.get("subject", "")).strip()
                if sid:
                    subjects.add(sid)
        if subjects != expected_subjects[tag]:
            raise AssertionError(
                f"{manifest_path}: expected subjects {sorted(expected_subjects[tag])}, got {sorted(subjects)}"
            )
        sample_npz = next(ds_root.rglob("*.npz"), None)
        if sample_npz is None:
            raise AssertionError(f"{ds_root}: no npz files found")
        out.append(
            {
                "dataset": ds,
                "manifest_rows": rows,
                "subjects": len(subjects),
                "sample_npz": str(sample_npz.relative_to(root)),
            }
        )
    return {"status": "ok", "tag": tag, "datasets": out}


@app.local_entrypoint()
def audit_npz(tag: str, datasets: str) -> None:
    """
    Split-aware NPZ volume denetimi.
    Kullanım:
      python3 -m modal run modal_app.py::audit_npz --tag fixed__fixed --datasets gravity_standard_w64_s10,...
    """
    ds_list = [d.strip() for d in datasets.split(",") if d.strip()]
    result = audit_npz_tag_remote.remote(tag, ds_list)
    print(result)


@app.function(
    gpu="a10g",
    cpu=8.0,
    memory=24576,
    timeout=86400,
    volumes={
        _NPZ_MOUNT: npz_vol,
        _RUNS_MOUNT: runs_vol,
    },
)
def run_sweep_gpu(manifest_name: str) -> int:
    """DL modelleri (lstm, cnn_lstm, tcn, wavenet) — A10G GPU."""
    manifest_path = f"{_SWEEPS_DIR}/{manifest_name}"
    cmd = [
        sys.executable, "-u",
        f"{_SCRIPTS_DIR}/run_experiment_sweep.py",
        "--manifest", manifest_path,
        "--model-filter", "dl",
    ]
    result = subprocess.run(cmd, cwd=_APP_DIR)
    runs_vol.commit()
    return result.returncode


@app.function(
    cpu=8.0,
    memory=24576,      # 24 GB — RF X_train ~5 GB, fit buffers 2-3x
    timeout=86400,
    volumes={
        _NPZ_MOUNT: npz_vol,
        _RUNS_MOUNT: runs_vol,
    },
)
def run_sweep_cpu(manifest_name: str) -> int:
    """RF modeli (random_forest) — CPU only, n_jobs=-1 ile 8 core kullanır."""
    manifest_path = f"{_SWEEPS_DIR}/{manifest_name}"
    cmd = [
        sys.executable, "-u",
        f"{_SCRIPTS_DIR}/run_experiment_sweep.py",
        "--manifest", manifest_path,
        "--model-filter", "rf",
    ]
    result = subprocess.run(cmd, cwd=_APP_DIR)
    runs_vol.commit()
    return result.returncode


@app.function(
    cpu=1.0,
    memory=512,
    timeout=300,
    volumes={_RUNS_MOUNT: runs_vol},
)
def delete_run_dirs(paths: list[str]) -> None:
    """Volume içindeki bozuk/eksik run dizinlerini siler."""
    import shutil
    for p in paths:
        full = f"{_RUNS_MOUNT}/{p.lstrip('/')}"
        target = __import__("pathlib").Path(full)
        if target.exists():
            shutil.rmtree(full)
            print(f"[CLEANUP] silindi: {full}", flush=True)
        else:
            print(f"[CLEANUP] zaten yok, atlandı: {full}", flush=True)
    runs_vol.commit()


@app.local_entrypoint()
def cleanup(paths: str) -> None:
    """
    Volume'daki bozuk run dizinlerini siler. paths = virgülle ayrılmış liste.
    Örnek:
      python3 -m modal run modal_app.py::cleanup --paths \
        "seg_mt_time_ref_ablation_14_4_4/fixed/fixed/nogravity_standard_w96_s10/run_002,seg_mt_time_ref_ablation_14_4_4/fixed/fixed/nogravity_standard_w96_s10/run_003"
    """
    path_list = [p.strip() for p in paths.split(",") if p.strip()]
    delete_run_dirs.remote(path_list)
    print(f"[OK] Cleanup tamamlandı: {path_list}")


@app.function(
    cpu=1.0,
    memory=512,
    timeout=600,
    volumes={_RUNS_MOUNT: runs_vol},
)
def delete_pkl_files() -> int:
    """Tüm best_model.pkl dosyalarını siler. results.json/.npy/artifacts.json'a dokunmaz."""
    from pathlib import Path
    root = Path(_RUNS_MOUNT)
    deleted = 0
    for pkl in sorted(root.glob("**/best_model.pkl")):
        pkl.unlink()
        print(f"[DELETE] {pkl.relative_to(root)}", flush=True)
        deleted += 1
    runs_vol.commit()
    print(f"[DONE] {deleted} pkl dosyası silindi.", flush=True)
    return deleted


@app.local_entrypoint()
def cleanup_pkl() -> None:
    """
    Volume'daki tüm best_model.pkl dosyalarını siler.
    results.json, .npy, artifacts.json dosyalarına dokunmaz.
    Kullanım:
      python3 -m modal run modal_app.py::cleanup_pkl
    """
    n = delete_pkl_files.remote()
    print(f"[OK] {n} pkl dosyası silindi.")


@app.function(
    cpu=1.0,
    memory=512,
    timeout=600,
    volumes={_RUNS_MOUNT: runs_vol},
)
def inspect_runs_remote(prefix: str) -> dict:
    """Runs volume altinda tamamlanan/eksik run durumunu ozetler."""
    from pathlib import Path

    root = Path(_RUNS_MOUNT) / prefix.strip("/")
    if not root.exists():
        return {"status": "missing", "prefix": prefix, "run_dirs": 0}

    run_dirs = sorted(p for p in root.rglob("run_*") if p.is_dir())
    complete = [p for p in run_dirs if (p / ".complete").exists()]
    results = [p for p in run_dirs if (p / "results.json").exists()]
    artifacts = [p for p in run_dirs if (p / "artifacts.json").exists()]
    by_dataset: dict[str, dict[str, int]] = {}
    for p in run_dirs:
        rel = p.relative_to(root)
        dataset = rel.parts[-2] if len(rel.parts) >= 2 else "unknown"
        rec = by_dataset.setdefault(dataset, {"run_dirs": 0, "complete": 0, "results": 0, "artifacts": 0})
        rec["run_dirs"] += 1
        rec["complete"] += int((p / ".complete").exists())
        rec["results"] += int((p / "results.json").exists())
        rec["artifacts"] += int((p / "artifacts.json").exists())

    incomplete = [
        str(p.relative_to(root))
        for p in run_dirs
        if not ((p / ".complete").exists() and (p / "results.json").exists() and (p / "artifacts.json").exists())
    ]
    return {
        "status": "ok",
        "prefix": prefix,
        "run_dirs": len(run_dirs),
        "complete": len(complete),
        "results": len(results),
        "artifacts": len(artifacts),
        "by_dataset": by_dataset,
        "incomplete": incomplete[:50],
    }


@app.local_entrypoint()
def inspect_runs(prefix: str) -> None:
    """
    Runs volume durumunu ozetler.
    Kullanım:
      python3 -m modal run modal_app.py::inspect_runs --prefix seg_mt_fixed_start_0306
    """
    print(inspect_runs_remote.remote(prefix))


@app.local_entrypoint()
def main(manifest: str) -> None:
    """
    DL (A10G) + RF (CPU) fire-and-forget: spawn eder, beklemeden çıkar.
    Bağlantı kesilse bile Modal'da çalışmaya devam ederler.

    Kullanım:
      python3 -m modal run --detach modal_app.py --manifest seg_time_reference_ablation_fixed_14_4_4.json

    Durum takibi:
      python3 -m modal app list
      python3 -m modal volume ls camargo-runs /
    """
    print(f"[LAUNCH] {manifest} — GPU (DL) + CPU (RF) spawn ediliyor...")
    dl_handle = run_sweep_gpu.spawn(manifest)
    rf_handle = run_sweep_cpu.spawn(manifest)
    print(f"[OK] Spawn edildi. Modal'da bağımsız çalışıyorlar.")
    print(f"     DL call: {dl_handle.object_id}")
    print(f"     RF call: {rf_handle.object_id}")
    print(f"     Takip: modal app list")
