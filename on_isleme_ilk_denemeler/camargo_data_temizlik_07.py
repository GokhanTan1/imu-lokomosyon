import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

# =========================================================
# AYARLAR
# =========================================================
INPUT_ROOT = Path("<yerel>/camargo_stage6_variants")
OUTPUT_ROOT = Path("<yerel>/camargo_stage7_normalized")

SOURCE_VARIANTS = ["gravity", "nogravity"]

META_COLS = ["TimeStamp", "SubjectID", "MainClass", "TransClass"]

IMU_COLS = [
    "foot_Accel_X", "foot_Accel_Y", "foot_Accel_Z",
    "foot_Gyro_X", "foot_Gyro_Y", "foot_Gyro_Z",
    "shank_Accel_X", "shank_Accel_Y", "shank_Accel_Z",
    "shank_Gyro_X", "shank_Gyro_Y", "shank_Gyro_Z",
    "thigh_Accel_X", "thigh_Accel_Y", "thigh_Accel_Z",
    "thigh_Gyro_X", "thigh_Gyro_Y", "thigh_Gyro_Z",
]

EPS = 1e-8


# =========================================================
# YARDIMCI
# =========================================================
def list_subject_dirs(root: Path):
    return sorted([d for d in root.iterdir() if d.is_dir() and d.name.upper().startswith("AB")])


def list_activity_dirs(subject_dir: Path):
    out = []
    for act in ["levelground", "ramp", "stair"]:
        d = subject_dir / act
        if d.exists() and d.is_dir():
            out.append((act, d))
    return out


def validate_columns(df: pd.DataFrame):
    missing = [c for c in META_COLS + IMU_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik kolonlar: {missing}")


def fill_nans_numeric(df: pd.DataFrame, cols):
    out = df.copy()
    for c in cols:
        s = pd.to_numeric(out[c], errors="coerce")
        s = s.interpolate(method="linear", limit_direction="both")
        s = s.bfill().ffill()
        out[c] = s
    return out


def standard_scale_per_file(df: pd.DataFrame, cols):
    out = df.copy()
    params = {}

    for c in cols:
        x = pd.to_numeric(out[c], errors="coerce").astype(float)
        mu = float(np.mean(x))
        sigma = float(np.std(x))

        if not np.isfinite(sigma) or sigma < EPS:
            sigma = 1.0

        out[c] = (x - mu) / sigma
        params[c] = {"mean": mu, "std": sigma}

    return out, params


def robust_scale_per_file(df: pd.DataFrame, cols):
    out = df.copy()
    params = {}

    for c in cols:
        x = pd.to_numeric(out[c], errors="coerce").astype(float)
        med = float(np.median(x))
        q1 = float(np.percentile(x, 25))
        q3 = float(np.percentile(x, 75))
        iqr = q3 - q1

        if not np.isfinite(iqr) or abs(iqr) < EPS:
            # fallback: MAD
            mad = float(np.median(np.abs(x - med)))
            if not np.isfinite(mad) or mad < EPS:
                scale = 1.0
            else:
                scale = 1.4826 * mad
        else:
            scale = iqr

        out[c] = (x - med) / scale
        params[c] = {"median": med, "scale": scale}

    return out, params


def save_df(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


# =========================================================
# ANA İŞLEM
# =========================================================
def build_stage7_normalized():
    print("\n--- AŞAMA-7: PER-FILE STANDARD + ROBUST NORMALIZATION ---")
    print(f"INPUT  : {INPUT_ROOT}")
    print(f"OUTPUT : {OUTPUT_ROOT}")

    if not INPUT_ROOT.exists():
        raise FileNotFoundError(f"INPUT_ROOT bulunamadı: {INPUT_ROOT}")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    manifest_rows = []

    for variant in SOURCE_VARIANTS:
        src_root = INPUT_ROOT / variant
        if not src_root.exists():
            print(f"[SKIP] Variant yok: {src_root}")
            continue

        std_root = OUTPUT_ROOT / f"{variant}_standard"
        rob_root = OUTPUT_ROOT / f"{variant}_robust"

        std_root.mkdir(parents=True, exist_ok=True)
        rob_root.mkdir(parents=True, exist_ok=True)

        for subject_dir in list_subject_dirs(src_root):
            for activity, act_dir in list_activity_dirs(subject_dir):
                for csv_file in sorted(act_dir.glob("*.csv")):
                    rel_path = csv_file.relative_to(src_root)

                    try:
                        df = pd.read_csv(csv_file)
                        validate_columns(df)

                        # önce NaN temizliği
                        df = fill_nans_numeric(df, IMU_COLS)

                        # Standard
                        df_std, std_params = standard_scale_per_file(df, IMU_COLS)
                        std_out = std_root / rel_path
                        save_df(df_std, std_out)

                        # Robust
                        df_rob, rob_params = robust_scale_per_file(df, IMU_COLS)
                        rob_out = rob_root / rel_path
                        save_df(df_rob, rob_out)

                        stats["files_ok"] += 1
                        stats[f"variant::{variant}"] += 1
                        stats[f"activity::{activity}"] += 1
                        stats["rows_total"] += len(df)

                        manifest_rows.append({
                            "source_variant": variant,
                            "file": str(rel_path),
                            "subject": subject_dir.name,
                            "activity": activity,
                            "rows": len(df),
                            "status": "ok"
                        })

                    except Exception as e:
                        stats["files_error"] += 1
                        manifest_rows.append({
                            "source_variant": variant,
                            "file": str(rel_path),
                            "subject": subject_dir.name,
                            "activity": activity,
                            "rows": -1,
                            "status": f"error: {e}"
                        })

    manifest_path = OUTPUT_ROOT / "stage7_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

    summary = {
        "input_root": str(INPUT_ROOT),
        "output_root": str(OUTPUT_ROOT),
        "files_ok": int(stats["files_ok"]),
        "files_error": int(stats["files_error"]),
        "rows_total": int(stats["rows_total"]),
        "gravity_files": int(stats["variant::gravity"]),
        "nogravity_files": int(stats["variant::nogravity"]),
        "levelground_files": int(stats["activity::levelground"]),
        "ramp_files": int(stats["activity::ramp"]),
        "stair_files": int(stats["activity::stair"]),
        "normalization_types": ["standard_per_file", "robust_per_file"],
        "imu_cols": IMU_COLS,
    }

    summary_path = OUTPUT_ROOT / "stage7_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    txt_path = OUTPUT_ROOT / "stage7_summary.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("--- AŞAMA-7 ÖZET ---\n")
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")

    print("\n--- AŞAMA-7 ÖZET ---")
    print(f"files_ok          : {summary['files_ok']}")
    print(f"files_error       : {summary['files_error']}")
    print(f"rows_total        : {summary['rows_total']}")
    print(f"gravity_files     : {summary['gravity_files']}")
    print(f"nogravity_files   : {summary['nogravity_files']}")
    print(f"levelground_files : {summary['levelground_files']}")
    print(f"ramp_files        : {summary['ramp_files']}")
    print(f"stair_files       : {summary['stair_files']}")
    print(f"\n[OK] Manifest : {manifest_path}")
    print(f"[OK] Summary  : {summary_path}")
    print("[OK] Oluşan klasörler:")
    print(f"  - {OUTPUT_ROOT / 'gravity_standard'}")
    print(f"  - {OUTPUT_ROOT / 'gravity_robust'}")
    print(f"  - {OUTPUT_ROOT / 'nogravity_standard'}")
    print(f"  - {OUTPUT_ROOT / 'nogravity_robust'}")
    print("AŞAMA-7 BİTTİ.")


if __name__ == "__main__":
    build_stage7_normalized()