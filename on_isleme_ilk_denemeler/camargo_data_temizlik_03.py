import os
from collections import Counter
from pathlib import Path
import pandas as pd

# =========================================================
# AYARLAR
# =========================================================
INPUT_ROOT = Path("<yerel>/camargo_csvdeney")
OUTPUT_ROOT = INPUT_ROOT.parent / f"{INPUT_ROOT.name}_stage3_cleaned"

TARGET_ACTIVITIES = ["ramp", "stair"]
MASTER_FOLDER = "conditions"
SLAVE_FOLDERS = ["imu", "gcLeft", "gcRight"]

EXACT_TRASH = ["idle", "stand"]
PARTIAL_TRASH = ["labelerror"]

DROP_EMPTY_LABELS = True


def normalize_label(val) -> str:
    if pd.isna(val):
        return ""
    return str(val).strip().lower()


def is_trash_label(val) -> bool:
    s = normalize_label(val)

    if s == "":
        return DROP_EMPTY_LABELS

    if s in EXACT_TRASH:
        return True

    for p in PARTIAL_TRASH:
        if s.startswith(p):
            return True

    return False


def find_case_insensitive_subdir(parent_path: Path, target_name: str):
    direct = parent_path / target_name
    if direct.exists() and direct.is_dir():
        return direct

    for d in parent_path.iterdir():
        if d.is_dir() and d.name.lower() == target_name.lower():
            return d

    return None


def make_output_path(input_path: Path, input_root: Path, output_root: Path) -> Path:
    relative = input_path.relative_to(input_root)
    return output_root / relative


def ensure_parent_dir(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def clean_ramp_stair_sync_safe():
    print("\n--- AŞAMA-3: RAMP + STAIR SENKRON TEMİZLİK (OFFSET-GÜVENLİ) ---")
    print(f"INPUT : {INPUT_ROOT}")
    print(f"OUTPUT: {OUTPUT_ROOT}")

    if not INPUT_ROOT.exists():
        raise FileNotFoundError(f"INPUT_ROOT bulunamadı: {INPUT_ROOT}")

    processed_files = 0
    unchanged_files = 0
    skipped_files = 0
    risk_files = 0

    total_rows_before = 0
    total_rows_after = 0

    removed_label_counter = Counter()
    kept_label_counter = Counter()

    matched_condition_folders = 0
    matched_csv_files = 0

    file_reports = []

    for root, _, files in os.walk(INPUT_ROOT):
        current_folder = os.path.basename(root).lower()
        parent_path = Path(os.path.dirname(root))
        activity = parent_path.name.lower()

        if current_folder == MASTER_FOLDER and activity in TARGET_ACTIVITIES:
            matched_condition_folders += 1
            print(f">> KLASÖR BULUNDU: {root}")

            for fname in files:
                if not fname.lower().endswith(".csv"):
                    continue

                matched_csv_files += 1
                cond_path = Path(root) / fname

                try:
                    df_cond = pd.read_csv(cond_path)

                    if df_cond.empty:
                        skipped_files += 1
                        print(f"  [SKIP] {fname}: boş dosya")
                        continue

                    if "Label" not in df_cond.columns:
                        skipped_files += 1
                        print(f"  [SKIP] {fname}: 'Label' kolonu yok")
                        continue

                    original_len = len(df_cond)
                    total_rows_before += original_len

                    labels_norm = df_cond["Label"].apply(normalize_label)
                    remove_mask = df_cond["Label"].apply(is_trash_label)
                    keep_mask = ~remove_mask

                    removed_labels_this_file = labels_norm[remove_mask]
                    kept_labels_this_file = labels_norm[keep_mask]

                    removed_counts_this_file = Counter(removed_labels_this_file)
                    kept_counts_this_file = Counter(kept_labels_this_file)

                    df_cond_clean = df_cond[keep_mask].reset_index(drop=True)
                    cleaned_len = len(df_cond_clean)
                    total_rows_after += cleaned_len

                    out_cond_path = make_output_path(cond_path, INPUT_ROOT, OUTPUT_ROOT)
                    ensure_parent_dir(out_cond_path)
                    df_cond_clean.to_csv(out_cond_path, index=False)

                    synced = 0
                    slave_risk = False

                    for slave in SLAVE_FOLDERS:
                        slave_dir = find_case_insensitive_subdir(parent_path, slave)
                        if slave_dir is None:
                            continue

                        slave_path = slave_dir / fname
                        if not slave_path.exists():
                            continue

                        df_slave = pd.read_csv(slave_path)

                        if len(df_slave) != original_len:
                            risk_files += 1
                            slave_risk = True
                            print(
                                f"  [RİSK] {fname} -> {slave}: "
                                f"satır sayısı uyuşmuyor ({len(df_slave)} vs {original_len}), atlandı."
                            )
                            continue

                        df_slave_clean = df_slave[keep_mask].reset_index(drop=True)
                        out_slave_path = make_output_path(slave_path, INPUT_ROOT, OUTPUT_ROOT)
                        ensure_parent_dir(out_slave_path)
                        df_slave_clean.to_csv(out_slave_path, index=False)
                        synced += 1

                    if cleaned_len == original_len:
                        unchanged_files += 1
                    else:
                        processed_files += 1

                    removed_label_counter.update(removed_counts_this_file)
                    kept_label_counter.update(kept_counts_this_file)

                    file_reports.append({
                        "file": str(cond_path.relative_to(INPUT_ROOT)),
                        "activity": activity,
                        "rows_before": original_len,
                        "rows_after": cleaned_len,
                        "rows_removed": original_len - cleaned_len,
                        "synced_files": synced,
                        "risk_in_slaves": slave_risk,
                        "removed_label_breakdown": dict(removed_counts_this_file)
                    })

                except Exception as e:
                    skipped_files += 1
                    print(f"  [HATA] {fname}: {e}")

    report_rows = []
    for fr in file_reports:
        base = {
            "file": fr["file"],
            "activity": fr["activity"],
            "rows_before": fr["rows_before"],
            "rows_after": fr["rows_after"],
            "rows_removed": fr["rows_removed"],
            "synced_files": fr["synced_files"],
            "risk_in_slaves": fr["risk_in_slaves"],
        }

        breakdown = fr["removed_label_breakdown"]
        if breakdown:
            for lbl, cnt in breakdown.items():
                row = base.copy()
                row["removed_label"] = lbl
                row["removed_count"] = cnt
                report_rows.append(row)
        else:
            row = base.copy()
            row["removed_label"] = ""
            row["removed_count"] = 0
            report_rows.append(row)

    report_df = pd.DataFrame(report_rows)
    report_path = OUTPUT_ROOT / "stage3_ramp_stair_cleaning_report.csv"
    ensure_parent_dir(report_path)
    report_df.to_csv(report_path, index=False)

    print("\n--- DEBUG ÖZET ---")
    print(f"Bulunan target conditions klasörü: {matched_condition_folders}")
    print(f"Bulunan target CSV dosyası:        {matched_csv_files}")

    print("\n--- AŞAMA-3 ÖZET ---")
    print(f"İşlenen (değişen) dosya: {processed_files}")
    print(f"Değişmeden kopyalanan:   {unchanged_files}")
    print(f"Atlanan/hatalı dosya:    {skipped_files}")
    print(f"Riskli slave dosya:      {risk_files}")
    print(f"Toplam satır önce:       {total_rows_before}")
    print(f"Toplam satır sonra:      {total_rows_after}")
    print(f"Toplam silinen satır:    {total_rows_before - total_rows_after}")

    if removed_label_counter:
        print("\nSilinen label dağılımı:")
        for lbl, cnt in removed_label_counter.most_common():
            print(f"  {lbl}: {cnt}")

    if kept_label_counter:
        print("\nKalan label dağılımı:")
        for lbl, cnt in kept_label_counter.most_common():
            print(f"  {lbl}: {cnt}")

    print(f"\n[OK] Rapor CSV : {report_path}")
    print("AŞAMA-3 BİTTİ.")


if __name__ == "__main__":
    clean_ramp_stair_sync_safe()