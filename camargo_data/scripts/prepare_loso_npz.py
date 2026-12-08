#!/usr/bin/env python3
"""
LOSO fold-spesifik NPZ ön-hazırlık scripti.

Faz 2 başlamadan önce tüm (veya belirli) LOSO fold'ları için fold-özgü
normalizasyon istatistikleri ve NPZ dosyalarını üretir.  Her fold, yalnızca
o fold'un eğitim denekleri üzerinden hesaplanan scaler ile normalize edilir;
test deneğinin verisi scaler'a dahil edilmez (sızıntı yok).

Üretilen NPZ'ler:
  data/npz/_split_aware/loso__loso_test_<SUBJECT>/<dataset>/

Bu dizinler mevcutsa (--force verilmemişse) o fold atlanır.

Örnek kullanım:
  # Tüm 22 fold, tek dataset:
  python prepare_loso_npz.py --dataset nogravity_standard_w96_s10

  # Seçili fold'lar:
  python prepare_loso_npz.py --dataset nogravity_standard_w96_s10 --subjects AB06 AB07

  # Tüm fold'lar + birden fazla dataset:
  python prepare_loso_npz.py \\
      --dataset nogravity_standard_w96_s10 nogravity_standard_w96_s32

  # Var olanları yeniden oluştur:
  python prepare_loso_npz.py --dataset nogravity_standard_w96_s10 --force
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from config import DATASET_NAMES, Paths, ProcessingConfig
from data.splits import discover_subject_ids, loso_splits
from data.windowing import run_window_npz_pipeline
from features.normalize import run_train_only_normalization


def main() -> None:
    ap = argparse.ArgumentParser(
        description="LOSO fold-spesifik normalizasyon + NPZ ön-hazırlık",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument(
        "--dataset",
        nargs="+",
        required=True,
        metavar="DATASET",
        help="Üretilecek dataset variant(ları). Örn: nogravity_standard_w96_s10",
    )
    ap.add_argument(
        "--subjects",
        nargs="*",
        default=None,
        metavar="SUBJ",
        help="Sadece bu test denekleri için üret. Verilmezse tüm fold'lar.",
    )
    ap.add_argument(
        "--val-rotate",
        type=int,
        default=1,
        help="LOSO doğrulama deneği rotasyon indeksi (train_one_model.py ile aynı değer)",
    )
    ap.add_argument(
        "--transition-label-mode",
        default="center",
        help="ProcessingConfig.transition_label_mode (eğitim sweep'i ile aynı değer)",
    )
    ap.add_argument(
        "--transition-shift-samples",
        type=int,
        default=8,
    )
    ap.add_argument(
        "--transition-buffer-samples",
        type=int,
        default=10,
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Mevcut NPZ dizini olsa bile yeniden oluştur",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Gerçekten oluşturma; ne yapılacağını göster",
    )
    args = ap.parse_args()

    # ── doğrulama ──────────────────────────────────────────────────────────
    for ds in args.dataset:
        if ds not in DATASET_NAMES:
            ap.error(
                f"Bilinmeyen dataset: {ds!r}\n"
                f"Geçerli değerler: {', '.join(DATASET_NAMES)}"
            )

    paths = Paths()

    # ── tüm denek ID'lerini keşfet ─────────────────────────────────────────
    # Herhangi bir dataset'in NPZ köküne bak; subject dizinleri orada.
    all_subjects = discover_subject_ids(paths.npz_root, args.dataset[0])
    if not all_subjects:
        sys.exit(
            f"Denek bulunamadı: {paths.npz_root / args.dataset[0]}\n"
            "Önce build_npz.py çalıştırın."
        )

    # ── fold listesi ───────────────────────────────────────────────────────
    splits = loso_splits(all_subjects, val_rotate=args.val_rotate)

    if args.subjects:
        requested = set(args.subjects)
        unknown = requested - set(all_subjects)
        if unknown:
            ap.error(f"Bilinmeyen denek(ler): {', '.join(sorted(unknown))}")
        splits = [s for s in splits if s.test[0] in requested]

    # ── ProcessingConfig ───────────────────────────────────────────────────
    proc_cfg = ProcessingConfig(
        transition_label_mode=args.transition_label_mode,
        transition_shift_samples=args.transition_shift_samples,
        transition_buffer_samples=args.transition_buffer_samples,
    )

    # ── plan ───────────────────────────────────────────────────────────────
    total = len(splits) * len(args.dataset)
    print(
        f"[prepare_loso_npz] {len(splits)} fold × {len(args.dataset)} dataset "
        f"= {total} görev",
        flush=True,
    )
    print(
        f"  dataset(lar): {', '.join(args.dataset)}\n"
        f"  val_rotate  : {args.val_rotate}\n"
        f"  force       : {args.force}\n"
        f"  dry_run     : {args.dry_run}",
        flush=True,
    )

    results: list[dict] = []
    skipped = 0
    built = 0
    failed = 0

    for fold_idx, split in enumerate(splits, start=1):
        test_subject = split.test[0]
        normalization_tag = f"{split.protocol}__{split.split_id}"

        for ds_name in args.dataset:
            split_npz_root = paths.npz_root / "_split_aware" / normalization_tag / ds_name
            tag_label = f"fold {fold_idx:02d}/{len(splits)} test={test_subject} ds={ds_name}"

            if split_npz_root.exists() and not args.force:
                print(f"[SKIP]  {tag_label}  (mevcut, --force yok)", flush=True)
                skipped += 1
                results.append(
                    {"fold": fold_idx, "test": test_subject, "dataset": ds_name,
                     "status": "skipped", "tag": normalization_tag}
                )
                continue

            if args.dry_run:
                print(f"[DRY]   {tag_label}  → {split_npz_root}", flush=True)
                results.append(
                    {"fold": fold_idx, "test": test_subject, "dataset": ds_name,
                     "status": "dry_run", "tag": normalization_tag,
                     "train": list(split.train), "val": list(split.val)}
                )
                continue

            print(
                f"[BUILD] {tag_label}\n"
                f"        train={list(split.train)}\n"
                f"        val={list(split.val)}",
                flush=True,
            )
            t0 = time.time()
            try:
                # 1) Fold-özgü scaler'ı eğitim denekleri üzerinden hesapla
                norm_out = run_train_only_normalization(
                    paths,
                    proc_cfg,
                    train_subjects=split.train,
                    out_tag=normalization_tag,
                )
                # 2) NPZ'leri fold-özgü normalized CSV'den üret
                npz_out = run_window_npz_pipeline(
                    paths,
                    proc_cfg,
                    source_normalized_root=(
                        paths.normalized_root / "_split_aware" / normalization_tag
                    ),
                    target_npz_root=paths.npz_root / "_split_aware" / normalization_tag,
                    out_tag=normalization_tag,
                    dataset_names={ds_name},
                )
                elapsed = time.time() - t0
                print(
                    f"[OK]    {tag_label}  ({elapsed:.1f}s)",
                    flush=True,
                )
                built += 1
                results.append(
                    {"fold": fold_idx, "test": test_subject, "dataset": ds_name,
                     "status": "built", "tag": normalization_tag,
                     "elapsed_sec": round(elapsed, 1),
                     "norm_rows": norm_out.get("rows", []),
                     "npz_windows": npz_out.get("total_windows", None)}
                )
            except Exception as exc:
                elapsed = time.time() - t0
                print(
                    f"[FAIL]  {tag_label}  ({elapsed:.1f}s): {exc}",
                    flush=True,
                )
                failed += 1
                results.append(
                    {"fold": fold_idx, "test": test_subject, "dataset": ds_name,
                     "status": "failed", "tag": normalization_tag,
                     "error": str(exc)}
                )

    # ── özet ───────────────────────────────────────────────────────────────
    summary = {
        "total": total,
        "built": built,
        "skipped": skipped,
        "failed": failed,
        "dry_run": args.dry_run,
        "results": results,
    }

    out_path = (
        paths.runs_root / "_sweeps" / "loso_npz_prep__summary.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n[DONE] built={built} skipped={skipped} failed={failed}\n"
        f"       özet: {out_path}",
        flush=True,
    )

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
