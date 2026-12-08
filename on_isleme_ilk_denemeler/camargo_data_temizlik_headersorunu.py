import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd


# =========================================================
# AYARLAR
# =========================================================
INPUT_ROOT = Path("<yerel>/camargo_stage7_normalized")
OUTPUT_ROOT = Path("<yerel>/camargo_stage8_windows")

SOURCE_VARIANTS = [
    "gravity_standard",
    "gravity_robust",
    "nogravity_standard",
    "nogravity_robust",
]

WINDOW_SIZES = [75, 100]

# Disk / veri hacmi açısından güvenli başlangıç
STRIDE = 10

META_COLS = ["TimeStamp", "SubjectID", "MainClass", "TransClass"]

IMU_COLS = [
    "foot_Accel_X", "foot_Accel_Y", "foot_Accel_Z",
    "foot_Gyro_X", "foot_Gyro_Y", "foot_Gyro_Z",
    "shank_Accel_X", "shank_Accel_Y", "shank_Accel_Z",
    "shank_Gyro_X", "shank_Gyro_Y", "shank_Gyro_Z",
    "thigh_Accel_X", "thigh_Accel_Y", "thigh_Accel_Z",
    "thigh_Gyro_X", "thigh_Gyro_Y", "thigh_Gyro_Z",
]

ACTIVITY_TO_CODE = {
    "levelground": 0,
    "ramp": 1,
    "stair": 2,
}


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


def sliding_windows(X: np.ndarray, window_size: int, stride: int):
    """
    X: (N, C)
    döner: (num_windows, window_size, C)
    """
    n = X.shape[0]
    if n < window_size:
        return None

    sw = np.lib.stride_tricks.sliding_window_view(X, window_shape=window_size, axis=0)
    # shape: (N-window+1, C, W) veya (N-window+1, W, C) olabilir;
    # güvenli hale getirelim
    if sw.ndim != 3:
        raise ValueError(f"Beklenmeyen sliding window shape: {sw.shape}")

    # sliding_window_view axis=0 için tipik çıktı (N-W+1, W, C) değil,
    # numpy sürümüne göre (N-W+1, C, W) de olabilir
    if sw.shape[1] == window_size and sw.shape[2] == X.shape[1]:
        out = sw[::stride]
    elif sw.shape[1] == X.shape[1] and sw.shape[2] == window_size:
        out = np.transpose(sw[::stride], (0, 2, 1))
    else:
        raise ValueError(f"Beklenmeyen sliding window shape: {sw.shape}")

    return out


def majority_label(arr_1d: np.ndarray):
    vals, counts = np.unique(arr_1d, return_counts=True)
    return vals[np.argmax(counts)]


def build_window_targets(main_y: np.ndarray, trans_y: np.ndarray, window_size: int, stride: int):
    n = len(main_y)
    if n < window_size:
        return None

    center_offset = (window_size - 1) // 2
    starts = np.arange(0, n - window_size + 1, stride)
    centers = starts + center_offset

    y_main_center = main_y[centers]
    y_trans_center = trans_y[centers]

    y_main_majority = np.empty(len(starts), dtype=np.int16)
    transition_ratio = np.empty(len(starts), dtype=np.float32)

    for i, s in enumerate(starts):
        e = s + window_size
        main_slice = main_y[s:e]
        trans_slice = trans_y[s:e]

        y_main_majority[i] = majority_label(main_slice)

        # transition kodları 6 ve üzeri
        transition_ratio[i] = np.mean(trans_slice >= 6)

    return {
        "starts": starts,
        "centers": centers,
        "y_main_center": y_main_center.astype(np.int16),
        "y_trans_center": y_trans_center.astype(np.int16),
        "y_main_majority": y_main_majority.astype(np.int16),
        "transition_ratio": transition_ratio.astype(np.float32),
    }


def save_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


# =========================================================
# ANA İŞLEM
# =========================================================
def build_stage8_windows():
    print("\n--- AŞAMA-8: WINDOWING (75 / 100) ---")
    print(f"INPUT  : {INPUT_ROOT}")
    print(f"OUTPUT : {OUTPUT_ROOT}")
    print(f"STRIDE : {STRIDE}")
    print(f"WINDOWS: {WINDOW_SIZES}")

    if not INPUT_ROOT.exists():
        raise FileNotFoundError(f"INPUT_ROOT bulunamadı: {INPUT_ROOT}")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    global_manifest_rows = []

    for variant in SOURCE_VARIANTS:
        variant_root = INPUT_ROOT / variant
        if not variant_root.exists():
            print(f"[SKIP] Variant yok: {variant_root}")
            continue

        print(f"\n>>> Variant: {variant}")

        for window_size in WINDOW_SIZES:
            combo_name = f"{variant}_w{window_size}_s{STRIDE}"
            combo_root = OUTPUT_ROOT / combo_name
            combo_root.mkdir(parents=True, exist_ok=True)

            stats = Counter()
            manifest_rows = []

            for subject_dir in list_subject_dirs(variant_root):
                for activity, act_dir in list_activity_dirs(subject_dir):
                    for csv_file in sorted(act_dir.glob("*.csv")):
                        try:
                            df = pd.read_csv(csv_file)
                            validate_columns(df)

                            X = df[IMU_COLS].to_numpy(dtype=np.float32)
                            y_main = pd.to_numeric(df["MainClass"], errors="coerce").fillna(-999).astype(np.int16).to_numpy()
                            y_trans = pd.to_numeric(df["TransClass"], errors="coerce").fillna(-999).astype(np.int16).to_numpy()

                            Xw = sliding_windows(X, window_size=window_size, stride=STRIDE)
                            if Xw is None:
                                stats["files_too_short"] += 1
                                manifest_rows.append({
                                    "variant": variant,
                                    "window_size": window_size,
                                    "stride": STRIDE,
                                    "subject": subject_dir.name,
                                    "activity": activity,
                                    "file": str(csv_file.relative_to(variant_root)),
                                    "rows": len(df),
                                    "num_windows": 0,
                                    "status": "too_short"
                                })
                                continue

                            targets = build_window_targets(
                                main_y=y_main,
                                trans_y=y_trans,
                                window_size=window_size,
                                stride=STRIDE
                            )

                            rel_parent = csv_file.parent.relative_to(variant_root)
                            shard_name = f"{csv_file.stem}.npz"
                            out_path = combo_root / rel_parent / shard_name

                            save_npz(
                                out_path,
                                X=Xw.astype(np.float32),
                                y_main_center=targets["y_main_center"],
                                y_trans_center=targets["y_trans_center"],
                                y_main_majority=targets["y_main_majority"],
                                transition_ratio=targets["transition_ratio"],
                                subject_id=np.array([subject_dir.name] * len(Xw)),
                                activity_code=np.array([ACTIVITY_TO_CODE[activity]] * len(Xw), dtype=np.int16),
                            )

                            stats["files_ok"] += 1
                            stats["rows_total"] += len(df)
                            stats["windows_total"] += len(Xw)
                            stats[f"activity::{activity}"] += 1

                            manifest_rows.append({
                                "variant": variant,
                                "window_size": window_size,
                                "stride": STRIDE,
                                "subject": subject_dir.name,
                                "activity": activity,
                                "file": str(csv_file.relative_to(variant_root)),
                                "rows": len(df),
                                "num_windows": len(Xw),
                                "status": "ok"
                            })

                        except Exception as e:
                            stats["files_error"] += 1
                            manifest_rows.append({
                                "variant": variant,
                                "window_size": window_size,
                                "stride": STRIDE,
                                "subject": subject_dir.name,
                                "activity": activity,
                                "file": str(csv_file.relative_to(variant_root)),
                                "rows": -1,
                                "num_windows": -1,
                                "status": f"error: {e}"
                            })

            manifest_path = combo_root / "manifest.csv"
            pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

            summary = {
                "variant": variant,
                "window_size": window_size,
                "stride": STRIDE,
                "files_ok": int(stats["files_ok"]),
                "files_error": int(stats["files_error"]),
                "files_too_short": int(stats["files_too_short"]),
                "rows_total": int(stats["rows_total"]),
                "windows_total": int(stats["windows_total"]),
                "levelground_files": int(stats["activity::levelground"]),
                "ramp_files": int(stats["activity::ramp"]),
                "stair_files": int(stats["activity::stair"]),
                "imu_cols": IMU_COLS,
            }

            with open(combo_root / "summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)

            with open(combo_root / "summary.txt", "w", encoding="utf-8") as f:
                f.write(f"--- {combo_name} SUMMARY ---\n")
                for k, v in summary.items():
                    f.write(f"{k}: {v}\n")

            global_manifest_rows.append(summary)

            print(f"[{combo_name}]")
            print(f"  files_ok      : {summary['files_ok']}")
            print(f"  files_error   : {summary['files_error']}")
            print(f"  too_short     : {summary['files_too_short']}")
            print(f"  rows_total    : {summary['rows_total']}")
            print(f"  windows_total : {summary['windows_total']}")

    global_manifest_path = OUTPUT_ROOT / "stage8_global_summary.csv"
    pd.DataFrame(global_manifest_rows).to_csv(global_manifest_path, index=False)

    print(f"\n[OK] Global summary: {global_manifest_path}")
    print("AŞAMA-8 BİTTİ.")


if __name__ == "__main__":
    build_stage8_windows()