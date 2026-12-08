import pandas as pd
from pathlib import Path

# =========================================================
# AYARLAR
# =========================================================
INPUT_ROOT = Path("<yerel>/camargo_labeled_stage5")
OUTPUT_ROOT = Path("<yerel>/camargo_stage5_collected")

ACTIVITIES = ["levelground", "ramp", "stair"]


# =========================================================
# YARDIMCI
# =========================================================
def find_case_insensitive_subdir(parent_path: Path, target_name: str):
    direct = parent_path / target_name
    if direct.exists() and direct.is_dir():
        return direct

    if not parent_path.exists():
        return None

    for d in parent_path.iterdir():
        if d.is_dir() and d.name.lower() == target_name.lower():
            return d

    return None


def normalize_label(val) -> str:
    if pd.isna(val):
        return ""
    return str(val).strip().lower()


def choose_raw_label_column(df: pd.DataFrame) -> pd.Series:
    """
    Öncelik:
    1) RawLabel
    2) Label
    """
    if "RawLabel" in df.columns:
        return df["RawLabel"].apply(normalize_label)
    if "Label" in df.columns:
        return df["Label"].apply(normalize_label)
    return pd.Series([""] * len(df), index=df.index)


def choose_timestamp_column(df_imu: pd.DataFrame, df_cond: pd.DataFrame) -> pd.Series:
    """
    Zaman damgası için öncelik:
    1) imu.Header
    2) conditions.Header
    3) imu.OriginalHeader
    4) conditions.OriginalHeader
    5) imu.SampleTimeSec
    6) conditions.SampleTimeSec
    7) satır indeksi
    """
    candidates = [
        (df_imu, "Header"),
        (df_cond, "Header"),
        (df_imu, "OriginalHeader"),
        (df_cond, "OriginalHeader"),
        (df_imu, "SampleTimeSec"),
        (df_cond, "SampleTimeSec"),
    ]

    for df, col in candidates:
        if col in df.columns:
            return df[col]

    return pd.Series(range(len(df_imu)), index=df_imu.index)


def map_main_label(raw_label: str) -> int:
    """
    0 = transition / ana sınıf dışı
    1 = levelground
    2 = rampascent
    3 = rampdescent
    4 = stairascent
    5 = stairdescent
    """
    s = normalize_label(raw_label)

    if s == "walk":
        return 1
    if s == "rampascent":
        return 2
    if s == "rampdescent":
        return 3
    if s == "stairascent":
        return 4
    if s == "stairdescent":
        return 5

    return 0


def map_trans_label(raw_label: str) -> int:
    """
    0  = transition değil
    6  = stand-walk
    7  = walk-rampascent
    8  = rampascent-walk
    9  = walk-rampdescent
    10 = rampdescent-walk
    11 = walk-stair*      (walk-stairascent, walk-stairdescent)
    12 = stair*-walk      (stairascent-walk, stairdescent-walk)
    """
    s = normalize_label(raw_label)

    if s == "stand-walk":
        return 6
    if s == "walk-rampascent":
        return 7
    if s == "rampascent-walk":
        return 8
    if s == "walk-rampdescent":
        return 9
    if s == "rampdescent-walk":
        return 10
    if s in ["walk-stairascent", "walk-stairdescent"]:
        return 11
    if s in ["stairascent-walk", "stairdescent-walk"]:
        return 12

    return 0


def collect_imu_columns(df_imu: pd.DataFrame) -> pd.DataFrame:
    """
    Çıkışta gereksiz tekrar olmasın diye zamanla ilgili kolonları IMU'dan çıkarıyoruz.
    """
    drop_cols = {"Header", "OriginalHeader", "SampleIndex", "SampleTimeSec", "Label", "RawLabel"}
    imu_cols = [c for c in df_imu.columns if c not in drop_cols]
    return df_imu[imu_cols].copy()


# =========================================================
# ANA BİRLEŞTİRME
# =========================================================
def merge_one_trial(subject_id: str, activity: str, trial_file: str,
                    imu_path: Path, cond_path: Path, out_path: Path):
    df_imu = pd.read_csv(imu_path)
    df_cond = pd.read_csv(cond_path)

    if len(df_imu) != len(df_cond):
        raise ValueError(f"Satır sayısı eşit değil: imu={len(df_imu)} cond={len(df_cond)}")

    raw_labels = choose_raw_label_column(df_cond)
    timestamps = choose_timestamp_column(df_imu, df_cond)
    imu_only = collect_imu_columns(df_imu)

    out_df = pd.DataFrame({
        "TimeStamp": timestamps,
        "SubjectID": subject_id,
        "TrialFile": trial_file,
        "Activity": activity,
        "Label": raw_labels.apply(map_main_label),
        "TransLabel": raw_labels.apply(map_trans_label),
    })

    out_df = pd.concat([out_df, imu_only.reset_index(drop=True)], axis=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    return {
        "rows": len(out_df),
        "main_rows": int((out_df["Label"] != 0).sum()),
        "trans_rows": int((out_df["TransLabel"] != 0).sum()),
    }


def collect_all():
    print("\n--- AŞAMA-5 TOPLAMA: IMU + ZAMAN + LABEL + SUBJECT + TRANSLABEL ---")
    print(f"INPUT : {INPUT_ROOT}")
    print(f"OUTPUT: {OUTPUT_ROOT}")

    if not INPUT_ROOT.exists():
        raise FileNotFoundError(f"INPUT_ROOT bulunamadı: {INPUT_ROOT}")

    merged_dir = OUTPUT_ROOT / "merged_trials"
    merged_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    total_trials = 0
    total_rows = 0
    total_main_rows = 0
    total_trans_rows = 0
    skipped = 0

    for subject_dir in sorted([d for d in INPUT_ROOT.iterdir() if d.is_dir() and d.name.upper().startswith("AB")]):
        for date_dir in sorted([d for d in subject_dir.iterdir() if d.is_dir()]):
            for activity in ACTIVITIES:
                act_dir = date_dir / activity
                if not act_dir.exists():
                    continue

                imu_dir = find_case_insensitive_subdir(act_dir, "imu")
                cond_dir = find_case_insensitive_subdir(act_dir, "conditions")

                if imu_dir is None or cond_dir is None:
                    continue

                for imu_file in sorted(imu_dir.glob("*.csv")):
                    cond_file = cond_dir / imu_file.name
                    if not cond_file.exists():
                        skipped += 1
                        manifest_rows.append({
                            "subject": subject_dir.name,
                            "date": date_dir.name,
                            "activity": activity,
                            "file": imu_file.name,
                            "status": "missing_conditions"
                        })
                        continue

                    out_name = f"{subject_dir.name}__{date_dir.name}__{activity}__{imu_file.stem}.csv"
                    out_path = merged_dir / out_name

                    try:
                        stats = merge_one_trial(
                            subject_id=subject_dir.name,
                            activity=activity,
                            trial_file=imu_file.name,
                            imu_path=imu_file,
                            cond_path=cond_file,
                            out_path=out_path
                        )

                        total_trials += 1
                        total_rows += stats["rows"]
                        total_main_rows += stats["main_rows"]
                        total_trans_rows += stats["trans_rows"]

                        manifest_rows.append({
                            "subject": subject_dir.name,
                            "date": date_dir.name,
                            "activity": activity,
                            "file": imu_file.name,
                            "output_file": out_name,
                            "rows": stats["rows"],
                            "main_rows": stats["main_rows"],
                            "trans_rows": stats["trans_rows"],
                            "status": "ok"
                        })

                    except Exception as e:
                        skipped += 1
                        manifest_rows.append({
                            "subject": subject_dir.name,
                            "date": date_dir.name,
                            "activity": activity,
                            "file": imu_file.name,
                            "status": f"error: {e}"
                        })

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = OUTPUT_ROOT / "stage5_collected_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    summary_path = OUTPUT_ROOT / "stage5_collected_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("--- AŞAMA-5 TOPLAMA ÖZETİ ---\n")
        f.write(f"INPUT_ROOT: {INPUT_ROOT}\n")
        f.write(f"OUTPUT_ROOT: {OUTPUT_ROOT}\n\n")
        f.write(f"Toplam trial: {total_trials}\n")
        f.write(f"Toplam satır: {total_rows}\n")
        f.write(f"Toplam ana label satırı: {total_main_rows}\n")
        f.write(f"Toplam transition satırı: {total_trans_rows}\n")
        f.write(f"Atlanan/hatalı trial: {skipped}\n")

    print("\n--- ÖZET ---")
    print(f"Toplam trial              : {total_trials}")
    print(f"Toplam satır              : {total_rows}")
    print(f"Toplam ana label satırı   : {total_main_rows}")
    print(f"Toplam transition satırı  : {total_trans_rows}")
    print(f"Atlanan/hatalı trial      : {skipped}")
    print(f"\n[OK] Manifest : {manifest_path}")
    print(f"[OK] Summary  : {summary_path}")
    print(f"[OK] Birleşik trial klasörü: {merged_dir}")
    print("AŞAMA-5 toplama bitti.")


if __name__ == "__main__":
    collect_all()