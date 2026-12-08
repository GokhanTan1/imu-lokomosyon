import pandas as pd
from pathlib import Path
from collections import Counter

# =========================================================
# AYARLAR
# =========================================================
INPUT_ROOT = Path("<yerel>/camargo_unified_stage4")
OUTPUT_ROOT = Path("<yerel>/camargo_stage5_split_final")

ACTIVITIES = ["levelground", "ramp", "stair"]
DT = 0.005  # 200 Hz

# Eğer trunk 18 kolon adlarını biliyorsan buraya yaz.
# Boş bırakılırsa kod otomatik seçer.
TRUNK_IMU_COLUMNS = []

AUTO_SELECT_18_NUMERIC_IMU_COLS = True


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
    return str(val).strip().lower().replace(" ", "")


def build_sync_timestamp(n: int) -> pd.Series:
    return pd.Series([round(i * DT, 6) for i in range(n)], name="TimeStamp")


def choose_imu_columns(df_imu: pd.DataFrame):
    """
    Sadece trunk dışı 18 eksen IMU seç.
    trunkAcc / trunkGyro dahil hiçbir trunk kolonu alınmaz.
    """

    banned_exact = {
        "Header", "OriginalHeader", "SampleIndex", "SampleTimeSec",
        "Label", "RawLabel",
        "subject", "file", "trialStarts", "trialEnds",
        "transLegAscent_1", "transLegAscent_2",
        "transLegDescent_1", "transLegDescent_2",
        "rampIncline"
    }

    selected = []

    for c in df_imu.columns:
        c_low = c.lower().replace(" ", "")

        # metadata at
        if c in banned_exact:
            continue

        # trunk geçen her şeyi at
        if "trunk" in c_low:
            continue

        # sadece numeric kolon al
        if pd.api.types.is_numeric_dtype(df_imu[c]):
            selected.append(c)

    if len(selected) != 18:
        raise ValueError(
            f"Trunk dışı tam 18 numeric IMU kolonu bekleniyordu, bulunan={len(selected)} | kolonlar={selected}"
        )

    return selected

# =========================================================
# LABEL KODLAMA
# =========================================================
def map_levelground_codes(label: str):
    s = normalize_label(label)

    if s == "walk":
        return 0, 0
    if s == "stand-walk":
        return 0, 6
    if s == "walk-stand":
        return 0, 7

    return None


def map_ramp_ascent_codes(label: str):
    s = normalize_label(label)

    if s == "walk-rampascent":
        return 1, 8
    if s == "rampascent":
        return 1, 1
    if s == "rampascent-walk":
        return 1, 9

    return None


def map_ramp_descent_codes(label: str):
    s = normalize_label(label)

    if s == "walk-rampdescent":
        return 2, 10
    if s == "rampdescent":
        return 2, 2
    if s == "rampdescent-walk":
        return 2, 11

    return None


def map_stair_ascent_codes(label: str):
    s = normalize_label(label)

    if s == "walk-stairascent":
        return 3, 12
    if s == "stairascent":
        return 3, 3
    if s == "stairascent-walk":
        return 3, 13

    return None


def map_stair_descent_codes(label: str):
    s = normalize_label(label)

    if s == "walk-stairdescent":
        return 4, 14
    if s == "stairdescent":
        return 4, 4
    if s == "stairdescent-walk":
        return 4, 15

    return None


# =========================================================
# TEK DOSYA ÜRETİMİ
# =========================================================
def build_output_df(subject_id: str, df_imu_part: pd.DataFrame, labels_part: pd.Series, code_func):
    """
    labels_part'taki her satırı code_func ile kodlar.
    Geçerli olmayan satırlar atılır.
    Zaman damgası 0'dan yeniden kurulur.
    """
    coded_rows = []
    keep_indices = []

    for idx, raw_label in labels_part.items():
        codes = code_func(raw_label)
        if codes is None:
            continue
        keep_indices.append(idx)
        coded_rows.append(codes)

    if len(keep_indices) == 0:
        return None

    df_imu_keep = df_imu_part.loc[keep_indices].reset_index(drop=True)
    codes_df = pd.DataFrame(coded_rows, columns=["MainClass", "TransClass"])

    imu_cols = choose_imu_columns(df_imu_keep)
    out_df = pd.DataFrame({
        "TimeStamp": build_sync_timestamp(len(df_imu_keep)),
        "SubjectID": subject_id,
        "MainClass": codes_df["MainClass"],
        "TransClass": codes_df["TransClass"],
    })

    out_df = pd.concat([out_df, df_imu_keep[imu_cols].reset_index(drop=True)], axis=1)
    return out_df


def save_df_if_not_empty(df: pd.DataFrame, out_path: Path):
    if df is None or df.empty:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return True


# =========================================================
# ANA İŞLEM
# =========================================================
def process_levelground_trial(subject_id: str, date_name: str, file_name: str,
                              df_imu: pd.DataFrame, df_cond: pd.DataFrame,
                              out_dir: Path, stats: Counter):
    if "Label" not in df_cond.columns:
        stats["missing_label"] += 1
        return

    labels = df_cond["Label"].apply(normalize_label)

    out_df = build_output_df(subject_id, df_imu, labels, map_levelground_codes)

    out_name = f"{date_name}__{Path(file_name).stem}.csv"
    if save_df_if_not_empty(out_df, out_dir / out_name):
        stats["levelground_files"] += 1
        stats["rows_total"] += len(out_df)
        for v, c in out_df["MainClass"].value_counts().items():
            stats[f"main::{v}"] += int(c)
        for v, c in out_df["TransClass"].value_counts().items():
            stats[f"trans::{v}"] += int(c)


def process_ramp_trial(subject_id: str, date_name: str, file_name: str,
                       df_imu: pd.DataFrame, df_cond: pd.DataFrame,
                       out_dir: Path, stats: Counter):
    if "Label" not in df_cond.columns:
        stats["missing_label"] += 1
        return

    labels = df_cond["Label"].apply(normalize_label)

    out_df_ra = build_output_df(subject_id, df_imu, labels, map_ramp_ascent_codes)
    out_df_rd = build_output_df(subject_id, df_imu, labels, map_ramp_descent_codes)

    out_name_ra = f"{date_name}__{Path(file_name).stem}__RA.csv"
    out_name_rd = f"{date_name}__{Path(file_name).stem}__RD.csv"

    if save_df_if_not_empty(out_df_ra, out_dir / out_name_ra):
        stats["ramp_ascent_files"] += 1
        stats["rows_total"] += len(out_df_ra)
        for v, c in out_df_ra["MainClass"].value_counts().items():
            stats[f"main::{v}"] += int(c)
        for v, c in out_df_ra["TransClass"].value_counts().items():
            stats[f"trans::{v}"] += int(c)

    if save_df_if_not_empty(out_df_rd, out_dir / out_name_rd):
        stats["ramp_descent_files"] += 1
        stats["rows_total"] += len(out_df_rd)
        for v, c in out_df_rd["MainClass"].value_counts().items():
            stats[f"main::{v}"] += int(c)
        for v, c in out_df_rd["TransClass"].value_counts().items():
            stats[f"trans::{v}"] += int(c)


def process_stair_trial(subject_id: str, date_name: str, file_name: str,
                        df_imu: pd.DataFrame, df_cond: pd.DataFrame,
                        out_dir: Path, stats: Counter):
    if "Label" not in df_cond.columns:
        stats["missing_label"] += 1
        return

    labels = df_cond["Label"].apply(normalize_label)

    out_df_sa = build_output_df(subject_id, df_imu, labels, map_stair_ascent_codes)
    out_df_sd = build_output_df(subject_id, df_imu, labels, map_stair_descent_codes)

    out_name_sa = f"{date_name}__{Path(file_name).stem}__SA.csv"
    out_name_sd = f"{date_name}__{Path(file_name).stem}__SD.csv"

    if save_df_if_not_empty(out_df_sa, out_dir / out_name_sa):
        stats["stair_ascent_files"] += 1
        stats["rows_total"] += len(out_df_sa)
        for v, c in out_df_sa["MainClass"].value_counts().items():
            stats[f"main::{v}"] += int(c)
        for v, c in out_df_sa["TransClass"].value_counts().items():
            stats[f"trans::{v}"] += int(c)

    if save_df_if_not_empty(out_df_sd, out_dir / out_name_sd):
        stats["stair_descent_files"] += 1
        stats["rows_total"] += len(out_df_sd)
        for v, c in out_df_sd["MainClass"].value_counts().items():
            stats[f"main::{v}"] += int(c)
        for v, c in out_df_sd["TransClass"].value_counts().items():
            stats[f"trans::{v}"] += int(c)


def build_stage5_split_final():
    print("\n--- AŞAMA-5: SPLIT + OFSET DÜZELTME + TEK TABLO ---")
    print(f"INPUT : {INPUT_ROOT}")
    print(f"OUTPUT: {OUTPUT_ROOT}")
    print(f"DT    : {DT}\n")

    if not INPUT_ROOT.exists():
        raise FileNotFoundError(f"INPUT_ROOT bulunamadı: {INPUT_ROOT}")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    manifest_rows = []
    selected_imu_cols_reference = None

    subject_dirs = sorted([d for d in INPUT_ROOT.iterdir() if d.is_dir() and d.name.upper().startswith("AB")])

    for subject_dir in subject_dirs:
        for date_dir in sorted([d for d in subject_dir.iterdir() if d.is_dir()]):
            for activity in ACTIVITIES:
                act_dir = date_dir / activity
                if not act_dir.exists():
                    continue

                imu_dir = find_case_insensitive_subdir(act_dir, "imu")
                cond_dir = find_case_insensitive_subdir(act_dir, "conditions")

                if imu_dir is None or cond_dir is None:
                    continue

                out_activity_dir = OUTPUT_ROOT / subject_dir.name / activity
                out_activity_dir.mkdir(parents=True, exist_ok=True)

                for imu_file in sorted(imu_dir.glob("*.csv")):
                    cond_file = cond_dir / imu_file.name
                    if not cond_file.exists():
                        stats["missing_conditions"] += 1
                        manifest_rows.append({
                            "subject": subject_dir.name,
                            "date": date_dir.name,
                            "activity": activity,
                            "file": imu_file.name,
                            "status": "missing_conditions"
                        })
                        continue

                    try:
                        df_imu = pd.read_csv(imu_file)
                        df_cond = pd.read_csv(cond_file)

                        if len(df_imu) != len(df_cond):
                            stats["length_mismatch"] += 1
                            manifest_rows.append({
                                "subject": subject_dir.name,
                                "date": date_dir.name,
                                "activity": activity,
                                "file": imu_file.name,
                                "status": f"length_mismatch imu={len(df_imu)} cond={len(df_cond)}"
                            })
                            continue

                        if selected_imu_cols_reference is None:
                            selected_imu_cols_reference = choose_imu_columns(df_imu)

                        if activity == "levelground":
                            before = stats["rows_total"]
                            process_levelground_trial(
                                subject_dir.name, date_dir.name, imu_file.name,
                                df_imu, df_cond, out_activity_dir, stats
                            )
                            produced_rows = stats["rows_total"] - before
                            manifest_rows.append({
                                "subject": subject_dir.name,
                                "date": date_dir.name,
                                "activity": activity,
                                "file": imu_file.name,
                                "status": "ok",
                                "produced_rows": produced_rows
                            })

                        elif activity == "ramp":
                            before_ra = stats["ramp_ascent_files"]
                            before_rd = stats["ramp_descent_files"]
                            process_ramp_trial(
                                subject_dir.name, date_dir.name, imu_file.name,
                                df_imu, df_cond, out_activity_dir, stats
                            )
                            manifest_rows.append({
                                "subject": subject_dir.name,
                                "date": date_dir.name,
                                "activity": activity,
                                "file": imu_file.name,
                                "status": "ok",
                                "produced_RA": stats["ramp_ascent_files"] - before_ra,
                                "produced_RD": stats["ramp_descent_files"] - before_rd
                            })

                        elif activity == "stair":
                            before_sa = stats["stair_ascent_files"]
                            before_sd = stats["stair_descent_files"]
                            process_stair_trial(
                                subject_dir.name, date_dir.name, imu_file.name,
                                df_imu, df_cond, out_activity_dir, stats
                            )
                            manifest_rows.append({
                                "subject": subject_dir.name,
                                "date": date_dir.name,
                                "activity": activity,
                                "file": imu_file.name,
                                "status": "ok",
                                "produced_SA": stats["stair_ascent_files"] - before_sa,
                                "produced_SD": stats["stair_descent_files"] - before_sd
                            })

                    except Exception as e:
                        stats["errors"] += 1
                        manifest_rows.append({
                            "subject": subject_dir.name,
                            "date": date_dir.name,
                            "activity": activity,
                            "file": imu_file.name,
                            "status": f"error: {e}"
                        })

    manifest_path = OUTPUT_ROOT / "stage5_split_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

    summary_path = OUTPUT_ROOT / "stage5_split_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("--- AŞAMA-5 SPLIT ÖZET ---\n")
        f.write(f"INPUT_ROOT: {INPUT_ROOT}\n")
        f.write(f"OUTPUT_ROOT: {OUTPUT_ROOT}\n")
        f.write(f"DT: {DT}\n\n")

        if selected_imu_cols_reference is not None:
            f.write("Kullanılan 18 IMU kolonu:\n")
            for c in selected_imu_cols_reference:
                f.write(f"  {c}\n")
            f.write("\n")

        for k in sorted(stats.keys()):
            f.write(f"{k}: {stats[k]}\n")

    print("\n--- AŞAMA-5 ÖZET ---")
    print(f"rows_total           : {stats['rows_total']}")
    print(f"levelground_files    : {stats['levelground_files']}")
    print(f"ramp_ascent_files    : {stats['ramp_ascent_files']}")
    print(f"ramp_descent_files   : {stats['ramp_descent_files']}")
    print(f"stair_ascent_files   : {stats['stair_ascent_files']}")
    print(f"stair_descent_files  : {stats['stair_descent_files']}")
    print(f"errors               : {stats['errors']}")
    print(f"missing_conditions   : {stats['missing_conditions']}")
    print(f"length_mismatch      : {stats['length_mismatch']}")

    if selected_imu_cols_reference is not None:
        print("\nKullanılan 18 IMU kolonu:")
        for c in selected_imu_cols_reference:
            print(f"  {c}")

    print(f"\n[OK] Manifest : {manifest_path}")
    print(f"[OK] Summary  : {summary_path}")
    print("AŞAMA-5 BİTTİ.")


if __name__ == "__main__":
    build_stage5_split_final()