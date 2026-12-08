import shutil
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt


# =========================================================
# AYARLAR
# =========================================================
INPUT_ROOT = Path("<yerel>/camargo_stage5_split_final")
OUTPUT_ROOT = Path("<yerel>/camargo_stage6_variants")

FS = 200.0
DT = 1.0 / FS

# No-gravity için conservative başlangıç
HP_CUTOFF_HZ = 0.3
HP_ORDER = 4

META_COLS = ["TimeStamp", "SubjectID", "MainClass", "TransClass"]

ACCEL_COLS = [
    "foot_Accel_X", "foot_Accel_Y", "foot_Accel_Z",
    "shank_Accel_X", "shank_Accel_Y", "shank_Accel_Z",
    "thigh_Accel_X", "thigh_Accel_Y", "thigh_Accel_Z",
]

GYRO_COLS = [
    "foot_Gyro_X", "foot_Gyro_Y", "foot_Gyro_Z",
    "shank_Gyro_X", "shank_Gyro_Y", "shank_Gyro_Z",
    "thigh_Gyro_X", "thigh_Gyro_Y", "thigh_Gyro_Z",
]

ALL_IMU_COLS = ACCEL_COLS + GYRO_COLS

# SCOT için segment bazları
SCOT_GROUPS = {
    "Accel_X": ["foot_Accel_X", "shank_Accel_X", "thigh_Accel_X"],
    "Accel_Y": ["foot_Accel_Y", "shank_Accel_Y", "thigh_Accel_Y"],
    "Accel_Z": ["foot_Accel_Z", "shank_Accel_Z", "thigh_Accel_Z"],
    "Gyro_X":  ["foot_Gyro_X", "shank_Gyro_X", "thigh_Gyro_X"],
    "Gyro_Y":  ["foot_Gyro_Y", "shank_Gyro_Y", "thigh_Gyro_Y"],
    "Gyro_Z":  ["foot_Gyro_Z", "shank_Gyro_Z", "thigh_Gyro_Z"],
}

# Ortonormal SCOT matrisi
SCOT_T = np.array([
    [1 / np.sqrt(3),  1 / np.sqrt(3),  1 / np.sqrt(3)],
    [1 / np.sqrt(2),  0.0,            -1 / np.sqrt(2)],
    [1 / np.sqrt(6), -2 / np.sqrt(6),  1 / np.sqrt(6)],
], dtype=float)


# =========================================================
# YARDIMCI
# =========================================================
def list_subject_dirs(root: Path):
    return sorted([d for d in root.iterdir() if d.is_dir() and d.name.upper().startswith("AB")])


def list_activity_dirs(subject_dir: Path):
    acts = []
    for act in ["levelground", "ramp", "stair"]:
        d = subject_dir / act
        if d.exists() and d.is_dir():
            acts.append((act, d))
    return acts


def validate_columns(df: pd.DataFrame):
    missing = [c for c in META_COLS + ALL_IMU_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik kolonlar: {missing}")


def fill_nans_numeric(df: pd.DataFrame, cols):
    """
    Filtrelemeden önce NaN temizliği:
    - interpolate
    - bfill
    - ffill
    """
    out = df.copy()
    for c in cols:
        s = pd.to_numeric(out[c], errors="coerce")
        s = s.interpolate(method="linear", limit_direction="both")
        s = s.bfill().ffill()
        out[c] = s
    return out


def highpass_zero_phase(x: np.ndarray, fs: float, cutoff_hz: float, order: int):
    """
    Zero-phase Butterworth high-pass
    """
    if len(x) < max(15, 3 * (order + 1)):
        return x.copy()

    wn = cutoff_hz / (fs / 2.0)
    b, a = butter(order, wn, btype="highpass")
    return filtfilt(b, a, x, axis=0)


def build_nogravity_df(df: pd.DataFrame):
    """
    Sadece accel kolonlarına high-pass uygular.
    Gyro aynı kalır.
    """
    out = df.copy()

    # NaN temizliği
    out = fill_nans_numeric(out, ALL_IMU_COLS)

    accel_data = out[ACCEL_COLS].to_numpy(dtype=float)
    accel_hp = highpass_zero_phase(
        accel_data,
        fs=FS,
        cutoff_hz=HP_CUTOFF_HZ,
        order=HP_ORDER
    )

    out.loc[:, ACCEL_COLS] = accel_hp
    return out


def build_scot_df(df: pd.DataFrame):
    """
    SCOT dönüşümü uygular.
    18 kanal -> 18 kanal kalır.
    Kolon isimleri aynı tutulur.
    Her eksen/modalite grubu için:
      [foot, shank, thigh] -> [common, gradient, curvature]
    ama aynı 3 kolona geri yazılır.
    """
    out = df.copy()

    for group_name, cols in SCOT_GROUPS.items():
        X = out[cols].to_numpy(dtype=float)  # (N, 3)
        Y = X @ SCOT_T.T                     # (N, 3)

        # aynı kolon isimlerine geri yazıyoruz
        out.loc[:, cols] = Y

    return out


def save_df(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


# =========================================================
# ANA İŞLEM
# =========================================================
def build_stage6_variants():
    print("\n--- AŞAMA-6: GRAVITY / NOGRAVITY / A_SCOT ---")
    print(f"INPUT  : {INPUT_ROOT}")
    print(f"OUTPUT : {OUTPUT_ROOT}")
    print(f"FS     : {FS}")
    print(f"HP_CUT : {HP_CUTOFF_HZ} Hz")
    print(f"HP_ORD : {HP_ORDER}")

    if not INPUT_ROOT.exists():
        raise FileNotFoundError(f"INPUT_ROOT bulunamadı: {INPUT_ROOT}")

    gravity_root = OUTPUT_ROOT / "gravity"
    nogravity_root = OUTPUT_ROOT / "nogravity"
    a_root = OUTPUT_ROOT / "A_scot"

    gravity_root.mkdir(parents=True, exist_ok=True)
    nogravity_root.mkdir(parents=True, exist_ok=True)
    a_root.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    manifest_rows = []

    for subject_dir in list_subject_dirs(INPUT_ROOT):
        for activity, act_dir in list_activity_dirs(subject_dir):
            csv_files = sorted(act_dir.glob("*.csv"))

            for csv_file in csv_files:
                rel_path = csv_file.relative_to(INPUT_ROOT)

                try:
                    df = pd.read_csv(csv_file)
                    validate_columns(df)

                    # 1) gravity: aynen kopya
                    gravity_out = gravity_root / rel_path
                    save_df(df, gravity_out)

                    # 2) no-gravity
                    df_ng = build_nogravity_df(df)
                    nogravity_out = nogravity_root / rel_path
                    save_df(df_ng, nogravity_out)

                    # 3) A = no-gravity + SCOT
                    df_a = build_scot_df(df_ng)
                    a_out = a_root / rel_path
                    save_df(df_a, a_out)

                    stats["files_ok"] += 1
                    stats["rows_total"] += len(df)
                    stats[f"activity::{activity}"] += 1

                    manifest_rows.append({
                        "file": str(rel_path),
                        "subject": subject_dir.name,
                        "activity": activity,
                        "rows": len(df),
                        "status": "ok",
                    })

                except Exception as e:
                    stats["files_error"] += 1
                    manifest_rows.append({
                        "file": str(rel_path),
                        "subject": subject_dir.name,
                        "activity": activity,
                        "rows": -1,
                        "status": f"error: {e}",
                    })

    manifest_path = OUTPUT_ROOT / "stage6_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

    summary_path = OUTPUT_ROOT / "stage6_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("--- AŞAMA-6 ÖZET ---\n")
        f.write(f"INPUT_ROOT: {INPUT_ROOT}\n")
        f.write(f"OUTPUT_ROOT: {OUTPUT_ROOT}\n")
        f.write(f"FS: {FS}\n")
        f.write(f"HP_CUTOFF_HZ: {HP_CUTOFF_HZ}\n")
        f.write(f"HP_ORDER: {HP_ORDER}\n\n")

        f.write("META_COLS:\n")
        for c in META_COLS:
            f.write(f"  {c}\n")
        f.write("\n")

        f.write("ACCEL_COLS:\n")
        for c in ACCEL_COLS:
            f.write(f"  {c}\n")
        f.write("\n")

        f.write("GYRO_COLS:\n")
        for c in GYRO_COLS:
            f.write(f"  {c}\n")
        f.write("\n")

        for k in sorted(stats.keys()):
            f.write(f"{k}: {stats[k]}\n")

    print("\n--- AŞAMA-6 ÖZET ---")
    print(f"files_ok     : {stats['files_ok']}")
    print(f"files_error  : {stats['files_error']}")
    print(f"rows_total   : {stats['rows_total']}")
    print(f"levelground  : {stats['activity::levelground']}")
    print(f"ramp         : {stats['activity::ramp']}")
    print(f"stair        : {stats['activity::stair']}")
    print(f"\n[OK] Manifest : {manifest_path}")
    print(f"[OK] Summary  : {summary_path}")
    print("[OK] Veri kolları üretildi:")
    print(f"  - {gravity_root}")
    print(f"  - {nogravity_root}")
    print(f"  - {a_root}")
    print("AŞAMA-6 BİTTİ.")


if __name__ == "__main__":
    build_stage6_variants()