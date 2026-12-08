import os
import shutil
import random
import pandas as pd
from pathlib import Path

# --- AYARLAR ---
ROOT_DIR = Path("<yerel>/camargo_csvdeney")

# Yedek klasörü (aynı dizinde isim farklı)
BACKUP_DIR = ROOT_DIR.parent / (ROOT_DIR.name + "__SNAPSHOT_BACKUP")

DATA_TYPES = ['conditions', 'imu', 'gcLeft', 'gcRight']
ACTIVITIES = ['levelground', 'ramp', 'stair']


# ---------------------------
# 1) Snapshot Backup
# ---------------------------
def snapshot_backup():
    print(f"\n[1/3] SNAPSHOT YEDEK ALINIYOR")
    print(f"ROOT   : {ROOT_DIR}")
    print(f"BACKUP : {BACKUP_DIR}")

    if not ROOT_DIR.exists():
        raise FileNotFoundError(f"ROOT_DIR yok: {ROOT_DIR}")

    # Daha önce alınmış yedek varsa dokunma
    if BACKUP_DIR.exists():
        print("[SKIP] Backup klasörü zaten var. Yeniden kopyalamıyorum.")
        return

    # copytree (python 3.8+)
    shutil.copytree(ROOT_DIR, BACKUP_DIR)
    print("[OK] Snapshot yedek alındı.")


# ---------------------------
# 2) Dataset Integrity Audit (Counts)
# ---------------------------
def count_csv_in_dir(path: Path) -> int:
    if not path.exists():
        return 0
    return len([f for f in path.iterdir() if f.is_file() and f.suffix.lower() == ".csv"])

def audit_dataset_integrity():
    print(f"\n[2/3] VERİ SETİ TUTARLILIK DENETİMİ: {ROOT_DIR}\n")

    total_stats = {act: 0 for act in ACTIVITIES}
    mismatches = 0

    for root, dirs, files in os.walk(ROOT_DIR):
        current_folder = os.path.basename(root).lower()

        if current_folder in ACTIVITIES:
            root_path = Path(root)

            counts = {}
            for dtype in DATA_TYPES:
                target_path = root_path / dtype

                # büyük/küçük harf toleransı
                if not target_path.exists():
                    found = None
                    for d in root_path.iterdir():
                        if d.is_dir() and d.name.lower() == dtype.lower():
                            found = d
                            break
                    if found is None:
                        counts[dtype] = 0
                        continue
                    target_path = found

                counts[dtype] = count_csv_in_dir(target_path)

            ref_count = counts['conditions']
            if all(c == 0 for c in counts.values()):
                continue

            is_consistent = True
            error_msg = []

            if ref_count == 0:
                is_consistent = False
                error_msg.append("Conditions klasörü BOŞ veya YOK!")

            for dtype in ['imu', 'gcLeft', 'gcRight']:
                if counts[dtype] != ref_count:
                    is_consistent = False
                    error_msg.append(f"{dtype} ({counts[dtype]}) != conditions ({ref_count})")

            parent_name = os.path.basename(os.path.dirname(root))
            grandparent_name = os.path.basename(os.path.dirname(os.path.dirname(root)))
            location_str = f"{grandparent_name} / {parent_name} / {current_folder.upper()}"

            if is_consistent:
                total_stats[current_folder] += ref_count
            else:
                mismatches += 1
                print(f" [!!! HATA !!!] {location_str}")
                print(f"    Detay: {counts}")
                print(f"    Sebep: {', '.join(error_msg)}")
                print("-" * 40)

    print("\n" + "="*40)
    print("DENETİM SONUCU RAPORU")
    print("="*40)

    if mismatches == 0:
        print("MÜKEMMEL! Hiçbir klasörde dosya sayısı uyuşmazlığı yok.")
        print("Bütün veri setlerin (Conditions, IMU, gcLeft, gcRight) tam senkronize.")
    else:
        print(f"DİKKAT: Toplam {mismatches} klasörde dosya sayısı UYUŞMAZLIĞI bulundu!")

    print("-" * 40)
    print("SAĞLAM (KULLANILABİLİR) VERİ SAYILARI:")
    print(f"LevelGround : {total_stats['levelground']} adet")
    print(f"Ramp        : {total_stats['ramp']} adet")
    print(f"Stair       : {total_stats['stair']} adet")
    print(f"TOPLAM      : {sum(total_stats.values())} adet tam set")
    print("="*40)


# ---------------------------
# 3) Quick Schema Check (Header/Label)
# ---------------------------
def quick_schema_check(n_samples_per_activity=3):
    print(f"\n[3/3] HIZLI ŞEMA KONTROLÜ (Rastgele örnekler)")

    # activity -> (conditions paths, imu paths)
    samples = {act: {"conditions": [], "imu": []} for act in ACTIVITIES}

    for root, _, files in os.walk(ROOT_DIR):
        base = os.path.basename(root).lower()
        if base in ["conditions", "imu"]:
            parent = os.path.basename(os.path.dirname(root)).lower()
            if parent in ACTIVITIES:
                for f in files:
                    if f.lower().endswith(".csv"):
                        samples[parent][base].append(Path(root) / f)

    for act in ACTIVITIES:
        print(f"\n--- {act.upper()} ---")

        for dtype in ["conditions", "imu"]:
            pool = samples[act][dtype]
            if not pool:
                print(f"  [WARN] {dtype} dosyası bulunamadı.")
                continue

            chosen = random.sample(pool, min(n_samples_per_activity, len(pool)))
            for p in chosen:
                try:
                    df = pd.read_csv(p, nrows=5)
                    cols = set(df.columns)
                    has_header = "Header" in cols
                    has_label = "Label" in cols
                    print(f"  {dtype:10s} | {p.name:30s} | Header={has_header} | Label={has_label} | cols={len(cols)}")
                except Exception as e:
                    print(f"  [ERR] {dtype} {p.name}: {e}")


if __name__ == "__main__":
    snapshot_backup()
    audit_dataset_integrity()
    quick_schema_check(n_samples_per_activity=3)
    print("\nAŞAMA-1 TAMAM. Şimdi Aşama-2'ye geçebiliriz.")