import os
import shutil
import pandas as pd
from pathlib import Path

RAW_DIR = Path("<yerel>/camargo_DS_raw18")
GC_DIR  = Path("<yerel>/camargo_DS_gc18")

# Güvenlik: önce yedek al
MAKE_BACKUP = True
BACKUP_ROOT = Path("<yerel>/_reports") / "backup_before_label_remap_13"

def backup_file(src: Path, base: Path):
    rel = src.relative_to(base)
    dst = BACKUP_ROOT / base.name / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(src, dst)

def remap_for_suffix(suffix: str):
    """
    suffix: 'RA', 'RD', 'SA', 'SD'
    Input labels: 0..8 (your current 9-class outputs)
    Output labels: 0..12 (desired 13-class)
    """
    if suffix == "RA":
        return {0:0, 1:1, 2:2, 4:3}     # 1-2-4 -> 1-2-3
    if suffix == "RD":
        return {0:0, 1:4, 3:5, 4:6}     # 1-3-4 -> 4-5-6
    if suffix == "SA":
        return {0:0, 5:7, 6:8, 8:9}     # 5-6-8 -> 7-8-9
    if suffix == "SD":
        return {0:0, 5:10, 7:11, 8:12}  # 5-7-8 -> 10-11-12
    return None

def detect_suffix(filename: str):
    for s in ("RA","RD","SA","SD"):
        if filename.endswith(f"_{s}.csv"):
            return s
    return None

def process_base(base: Path):
    processed = 0
    skipped = 0
    failed = 0

    for p in base.rglob("*.csv"):
        if not p.is_file():
            continue

        suffix = detect_suffix(p.name)

        # levelground (non_split) dosyaları: Label 0 kalacak, dokunma
        if suffix is None:
            skipped += 1
            continue

        mapping = remap_for_suffix(suffix)
        if mapping is None:
            skipped += 1
            continue

        try:
            df = pd.read_csv(p)
            if df.empty or "Label" not in df.columns:
                skipped += 1
                continue

            # yedek
            if MAKE_BACKUP:
                backup_file(p, base)

            lab = pd.to_numeric(df["Label"], errors="coerce")
            if lab.isna().any():
                raise ValueError("Label numeric değil (NaN var).")

            uniq = set(lab.unique().tolist())

            # yalnızca beklenen label setine izin ver
            # RA: {1,2,4} (+ belki 0); RD: {1,3,4}; SA:{5,6,8}; SD:{5,7,8}
            allowed = set(mapping.keys())
            if not uniq.issubset(allowed):
                # Bu dosyada beklenmeyen label var → güvenlik için dokunma
                raise ValueError(f"Beklenmeyen label(lar): {sorted(list(uniq - allowed))}, mevcut={sorted(list(uniq))}, allowed={sorted(list(allowed))}")

            df["Label"] = lab.map(mapping).astype(int)
            df.to_csv(p, index=False, float_format="%.6f")
            processed += 1

            if processed % 500 == 0:
                print(f"  ... {base.name}: {processed} dosya remap edildi ...")

        except Exception as e:
            failed += 1
            print(f"[FAIL] {base.name}/{p}: {e}")

    return processed, skipped, failed

def main():
    if MAKE_BACKUP:
        BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
        print(f"Backup: {BACKUP_ROOT}")

    print("\n--- REMAP RAW ---")
    p1, s1, f1 = process_base(RAW_DIR)
    print(f"[RAW] processed={p1}, skipped={s1}, failed={f1}")

    print("\n--- REMAP GC ---")
    p2, s2, f2 = process_base(GC_DIR)
    print(f"[GC ] processed={p2}, skipped={s2}, failed={f2}")

    print("\nDONE.")
    print("Not: levelground (non_split) dosyalarına dokunulmadı; onların Label=0 kalır.")

if __name__ == "__main__":
    main()