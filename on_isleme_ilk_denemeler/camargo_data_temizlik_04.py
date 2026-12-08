import os
import shutil
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np

# =========================================================
# AYARLAR
# =========================================================
LEVELGROUND_INPUT_ROOT = Path("<yerel>/camargo_csvdeney_stage2_cleaned")
RAMP_STAIR_INPUT_ROOT = Path("<yerel>/camargo_csvdeney_stage3_cleaned")

OUTPUT_ROOT = Path("<yerel>/camargo_unified_stage4")

ACTIVITY_SOURCE_MAP = {
    "levelground": LEVELGROUND_INPUT_ROOT,
    "ramp": RAMP_STAIR_INPUT_ROOT,
    "stair": RAMP_STAIR_INPUT_ROOT,
}

FOLDERS_TO_PROCESS = ["conditions", "imu", "gcLeft", "gcRight"]
SAMPLING_INTERVAL_SEC = 0.005  # 200 Hz


# =========================================================
# YARDIMCI FONKSİYONLAR
# =========================================================
def find_case_insensitive_subdir(parent_path: Path, target_name: str) -> Path | None:
    direct = parent_path / target_name
    if direct.exists() and direct.is_dir():
        return direct

    if not parent_path.exists():
        return None

    for d in parent_path.iterdir():
        if d.is_dir() and d.name.lower() == target_name.lower():
            return d
    return None


def ensure_parent_dir(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def normalize_activity_name(name: str) -> str:
    return name.strip().lower()


def add_safe_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Header kolonunu BOZMAZ.
    Güvenli ve standart kolonlar ekler:
      - SampleIndex
      - SampleTimeSec
      - OriginalHeader (varsa)
    """
    df = df.copy()
    n = len(df)

    # Orijinal Header'ı koru
    if "Header" in df.columns:
        if "OriginalHeader" not in df.columns:
            df["OriginalHeader"] = df["Header"]

    # Her durumda standart örnek indeksini ekle
    df["SampleIndex"] = np.arange(n, dtype=int)
    df["SampleTimeSec"] = np.round(df["SampleIndex"] * SAMPLING_INTERVAL_SEC, 6)

    return df


def read_csv_safe(path: Path):
    try:
        return pd.read_csv(path)
    except Exception as e:
        raise RuntimeError(f"CSV okunamadı: {path} | {e}")


def build_trial_file_set(activity_dir: Path, filename: str):
    """
    Bir trial için mevcut kardeş dosyaları toplar.
    """
    paths = {}
    lengths = {}

    for folder_name in FOLDERS_TO_PROCESS:
        folder_path = find_case_insensitive_subdir(activity_dir, folder_name)
        if folder_path is None:
            continue

        fpath = folder_path / filename
        if not fpath.exists():
            continue

        df = read_csv_safe(fpath)
        paths[folder_name] = fpath
        lengths[folder_name] = len(df)

    return paths, lengths


def all_lengths_equal(lengths: dict) -> bool:
    if not lengths:
        return False
    vals = list(lengths.values())
    return all(v == vals[0] for v in vals)


def copy_and_standardize_trial(
    src_activity_dir: Path,
    dst_activity_dir: Path,
    filename: str,
    report_rows: list
):
    """
    Tek bir trial dosyasını:
    - source activity dir içinden bulur
    - bütün kardeş modaliteleri kontrol eder
    - güvenli zaman kolonları ekler
    - output'a yazar
    """
    paths, lengths = build_trial_file_set(src_activity_dir, filename)

    if "imu" not in paths or "conditions" not in paths:
        report_rows.append({
            "status": "skip_missing_core",
            "activity_dir": str(src_activity_dir),
            "filename": filename,
            "details": f"core files missing: found={list(paths.keys())}"
        })
        return False

    if not all_lengths_equal(lengths):
        report_rows.append({
            "status": "skip_length_mismatch",
            "activity_dir": str(src_activity_dir),
            "filename": filename,
            "details": str(lengths)
        })
        return False

    ref_len = list(lengths.values())[0]

    for folder_name, src_path in paths.items():
        df = read_csv_safe(src_path)
        df_out = add_safe_time_columns(df)

        dst_folder = dst_activity_dir / folder_name
        dst_path = dst_folder / filename
        ensure_parent_dir(dst_path)
        df_out.to_csv(dst_path, index=False)

    report_rows.append({
        "status": "ok",
        "activity_dir": str(src_activity_dir),
        "filename": filename,
        "details": f"len={ref_len}, copied={list(paths.keys())}"
    })
    return True


def collect_subject_date_activity_dirs(input_root: Path, activity: str):
    """
    input_root altında ABxx/date/activity yapısını bulur
    """
    activity = normalize_activity_name(activity)
    results = []

    if not input_root.exists():
        return results

    for subject_dir in sorted([d for d in input_root.iterdir() if d.is_dir() and d.name.upper().startswith("AB")]):
        for date_dir in sorted([d for d in subject_dir.iterdir() if d.is_dir()]):
            act_dir = date_dir / activity
            if act_dir.exists() and act_dir.is_dir():
                results.append((subject_dir.name, date_dir.name, act_dir))

    return results


# =========================================================
# ANA AŞAMA-4
# =========================================================
def build_unified_stage4():
    print("\n--- AŞAMA-4: BİRLEŞTİR + GÜVENLİ ZAMAN STANDARDİZASYONU ---")
    print(f"LEVELGROUND INPUT : {LEVELGROUND_INPUT_ROOT}")
    print(f"RAMP/STAIR INPUT  : {RAMP_STAIR_INPUT_ROOT}")
    print(f"OUTPUT            : {OUTPUT_ROOT}")
    print("\nKurallar:")
    print("- levelground stage2_cleaned'dan alınır")
    print("- ramp/stair stage3_cleaned'dan alınır")
    print("- Header ÜSTÜNE YAZILMAZ")
    print("- SampleIndex + SampleTimeSec eklenir")
    print("- OriginalHeader korunur")
    print("- Bu aşama gravity/no-gravity ayrımı için ortak kök üretir\n")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    report_rows = []
    stats = Counter()

    for activity, src_root in ACTIVITY_SOURCE_MAP.items():
        found_dirs = collect_subject_date_activity_dirs(src_root, activity)
        print(f"[{activity}] bulunan aktivite klasörü: {len(found_dirs)}")

        for subject_name, date_name, src_activity_dir in found_dirs:
            imu_dir = find_case_insensitive_subdir(src_activity_dir, "imu")
            if imu_dir is None:
                report_rows.append({
                    "status": "skip_no_imu_dir",
                    "activity_dir": str(src_activity_dir),
                    "filename": "",
                    "details": "imu dir missing"
                })
                stats["skip_no_imu_dir"] += 1
                continue

            filenames = sorted([p.name for p in imu_dir.glob("*.csv")])

            dst_activity_dir = OUTPUT_ROOT / subject_name / date_name / activity

            for fname in filenames:
                ok = copy_and_standardize_trial(
                    src_activity_dir=src_activity_dir,
                    dst_activity_dir=dst_activity_dir,
                    filename=fname,
                    report_rows=report_rows
                )
                if ok:
                    stats[f"{activity}_ok"] += 1
                    stats["total_ok"] += 1
                else:
                    stats[f"{activity}_skip"] += 1
                    stats["total_skip"] += 1

    # =====================================================
    # MANIFEST
    # =====================================================
    manifest_path = OUTPUT_ROOT / "stage4_unified_manifest.csv"
    report_df = pd.DataFrame(report_rows)
    report_df.to_csv(manifest_path, index=False)

    # =====================================================
    # ÖZET
    # =====================================================
    summary_path = OUTPUT_ROOT / "stage4_unified_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("--- AŞAMA-4 ÖZET ---\n")
        f.write(f"LEVELGROUND_INPUT_ROOT: {LEVELGROUND_INPUT_ROOT}\n")
        f.write(f"RAMP_STAIR_INPUT_ROOT : {RAMP_STAIR_INPUT_ROOT}\n")
        f.write(f"OUTPUT_ROOT           : {OUTPUT_ROOT}\n")
        f.write(f"SAMPLING_INTERVAL_SEC : {SAMPLING_INTERVAL_SEC}\n\n")

        for k in sorted(stats.keys()):
            f.write(f"{k}: {stats[k]}\n")

    print("\n--- AŞAMA-4 ÖZET ---")
    for k in sorted(stats.keys()):
        print(f"{k}: {stats[k]}")

    print(f"\n[OK] Manifest : {manifest_path}")
    print(f"[OK] Summary  : {summary_path}")
    print("[OK] Tek birleşik çalışma kökü üretildi.")
    print("AŞAMA-4 BİTTİ.")


if __name__ == "__main__":
    build_unified_stage4()