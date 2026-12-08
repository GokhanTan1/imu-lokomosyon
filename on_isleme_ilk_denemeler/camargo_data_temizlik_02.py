import os
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd

# =========================================================
# AYARLAR
# =========================================================
INPUT_ROOT = Path("<yerel>/camargo_csvdeney")
OUTPUT_ROOT = INPUT_ROOT.parent / f"{INPUT_ROOT.name}_stage2_cleaned"

TARGET_ACTIVITY = "levelground"
MASTER_FOLDER = "conditions"
SLAVE_FOLDERS = ["imu", "gcLeft", "gcRight"]

# Tam eşleşme ile silinecek etiketler
EXACT_TRASH = ["idle", "stand"]

# Başlangıcı böyleyse silinecek etiketler
PARTIAL_TRASH = ["turn", "labelerror"]

# stand-walk korunsun mu?
KEEP_STAND_WALK = True

# Boş / NaN label silinsin mi?
DROP_EMPTY_LABELS = True


# =========================================================
# YARDIMCI FONKSİYONLAR
# =========================================================
def normalize_label(val) -> str:
    if pd.isna(val):
        return ""
    return str(val).strip().lower()


def is_trash_label(val) -> bool:
    """
    True  -> satır silinsin
    False -> satır kalsın
    """
    s = normalize_label(val)

    if s == "":
        return DROP_EMPTY_LABELS

    if KEEP_STAND_WALK and s == "stand-walk":
        return False

    if s in EXACT_TRASH:
        return True

    for p in PARTIAL_TRASH:
        if s.startswith(p):
            return True

    return False


def find_case_insensitive_subdir(parent_path: Path, target_name: str) -> Path | None:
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


# =========================================================
# ANA TEMİZLİK
# =========================================================
def clean_levelground_sync_safe():
    print("\n--- AŞAMA-2: LEVELGROUND SENKRON TEMİZLİK (GÜVENLİ SÜRÜM) ---")
    print(f"INPUT : {INPUT_ROOT}")
    print(f"OUTPUT: {OUTPUT_ROOT}")
    print(f"KEEP_STAND_WALK = {KEEP_STAND_WALK}")
    print(f"Kural: {EXACT_TRASH} + prefix {PARTIAL_TRASH} + empty labels temizlenir.\n")

    if not INPUT_ROOT.exists():
        raise FileNotFoundError(f"INPUT_ROOT bulunamadı: {INPUT_ROOT}")

    processed_files = 0
    unchanged_files = 0
    skipped_files = 0
    risk_files = 0

    total_rows_before = 0
    total_rows_after = 0

    removed_label_counter = Counter()
    file_reports = []

    for root, _, files in os.walk(INPUT_ROOT):
        current_folder = os.path.basename(root).lower()
        parent_path = Path(os.path.dirname(root))
        parent_folder = parent_path.name.lower()

        # sadece .../levelground/conditions klasöründe çalış
        if current_folder == MASTER_FOLDER and parent_folder == TARGET_ACTIVITY:
            print(f">> KLASÖR: {root}")

            for fname in files:
                if not fname.lower().endswith(".csv"):
                    continue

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

                    # Etiket bazlı silinen sayıları raporla
                    removed_labels_this_file = labels_norm[remove_mask]
                    removed_counts_this_file = Counter(removed_labels_this_file)

                    # hiçbir şey silinmiyorsa bile output'a kopya olarak yaz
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
                                f"satır sayısı uymuyor ({len(df_slave)} vs {original_len}), atlandı."
                            )
                            continue

                        df_slave_clean = df_slave[keep_mask].reset_index(drop=True)
                        out_slave_path = make_output_path(slave_path, INPUT_ROOT, OUTPUT_ROOT)
                        ensure_parent_dir(out_slave_path)
                        df_slave_clean.to_csv(out_slave_path, index=False)
                        synced += 1

                    if cleaned_len == original_len:
                        unchanged_files += 1
                        print(f"  [COPY] {fname}: değişiklik yok ({original_len} satır, synced={synced})")
                    else:
                        processed_files += 1
                        removed_n = original_len - cleaned_len
                        removed_label_counter.update(removed_counts_this_file)
                        print(
                            f"  [OK] {fname}: {original_len} -> {cleaned_len} "
                            f"(silinen={removed_n}, synced={synced})"
                        )

                    file_reports.append({
                        "file": str(cond_path.relative_to(INPUT_ROOT)),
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

    # Rapor CSV
    report_rows = []
    for fr in file_reports:
        base = {
            "file": fr["file"],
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
    report_path = OUTPUT_ROOT / "stage2_levelground_cleaning_report.csv"
    ensure_parent_dir(report_path)
    report_df.to_csv(report_path, index=False)

    # Özet TXT
    summary_path = OUTPUT_ROOT / "stage2_levelground_cleaning_summary.txt"
    ensure_parent_dir(summary_path)

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("--- AŞAMA-2 ÖZET ---\n")
        f.write(f"INPUT_ROOT: {INPUT_ROOT}\n")
        f.write(f"OUTPUT_ROOT: {OUTPUT_ROOT}\n")
        f.write(f"TARGET_ACTIVITY: {TARGET_ACTIVITY}\n")
        f.write(f"KEEP_STAND_WALK: {KEEP_STAND_WALK}\n")
        f.write(f"EXACT_TRASH: {EXACT_TRASH}\n")
        f.write(f"PARTIAL_TRASH: {PARTIAL_TRASH}\n\n")
        f.write(f"İşlenen (değişen) dosya: {processed_files}\n")
        f.write(f"Değişmeden kopyalanan:   {unchanged_files}\n")
        f.write(f"Atlanan/hatalı dosya:    {skipped_files}\n")
        f.write(f"Riskli slave dosya:      {risk_files}\n")
        f.write(f"Toplam satır önce:       {total_rows_before}\n")
        f.write(f"Toplam satır sonra:      {total_rows_after}\n")
        f.write(f"Toplam silinen satır:    {total_rows_before - total_rows_after}\n\n")
        f.write("Silinen label dağılımı:\n")
        for lbl, cnt in removed_label_counter.most_common():
            f.write(f"  {lbl}: {cnt}\n")

    print("\n--- AŞAMA-2 ÖZET ---")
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

    print(f"\n[OK] Rapor CSV : {report_path}")
    print(f"[OK] Özet TXT  : {summary_path}")
    print("[OK] Temizlenmiş dosyalar ayrı klasöre yazıldı.")
    print("AŞAMA-2 BİTTİ.")


if __name__ == "__main__":
    clean_levelground_sync_safe()