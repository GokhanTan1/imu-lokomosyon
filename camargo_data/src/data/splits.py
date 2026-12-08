from __future__ import annotations

import json
import os
import random
import itertools
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from config import Paths, SplitConfig
from utils.io import ensure_dir


@dataclass
class SubjectSplit:
    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]
    split_id: str = "fixed"
    protocol: str = "fixed"


def split_asset_tag(split: SubjectSplit) -> str:
    return f"{split.protocol}__{split.split_id}"


def split_requires_isolated_assets(split: SubjectSplit) -> bool:
    return split.protocol != "fixed" or split.split_id != "fixed"


def fixed_split(cfg: SplitConfig) -> SubjectSplit:
    s = SubjectSplit(
        train=cfg.train_subjects,
        val=cfg.val_subjects,
        test=cfg.test_subjects,
        split_id="fixed",
        protocol="fixed",
    )
    all_ids = list(s.train + s.val + s.test)
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Subject leakage risk: split sets are not disjoint")
    return s


def fixed_split_from_preset(name: str) -> SubjectSplit:
    key = str(name).strip().lower()
    if key == "14_4_4":
        return fixed_split(SplitConfig())
    if key == "18_2_2":
        cfg = SplitConfig(
            train_subjects=(
                "AB06", "AB07", "AB08", "AB09", "AB10", "AB11", "AB12", "AB13", "AB14", "AB15", "AB16", "AB17", "AB18", "AB19",
                "AB20", "AB21", "AB25", "AB27",
            ),
            val_subjects=("AB23", "AB24"),
            test_subjects=("AB28", "AB30"),
        )
        s = SubjectSplit(
            train=cfg.train_subjects,
            val=cfg.val_subjects,
            test=cfg.test_subjects,
            split_id="fixed_18_2_2",
            protocol="fixed",
        )
        all_ids = list(s.train + s.val + s.test)
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("Subject leakage risk: split sets are not disjoint")
        return s
    if key == "16_2_4":
        # Controlled split: same test set as 14-4-4 (AB25/AB27/AB28/AB30),
        # 2 extra train subjects vs 14-4-4 (AB20, AB21 moved from val to train).
        # Isolates the effect of more training data from changing the test set.
        cfg = SplitConfig(
            train_subjects=(
                "AB06", "AB07", "AB08", "AB09", "AB10", "AB11", "AB12", "AB13", "AB14", "AB15", "AB16", "AB17", "AB18", "AB19",
                "AB20", "AB21",
            ),
            val_subjects=("AB23", "AB24"),
            test_subjects=("AB25", "AB27", "AB28", "AB30"),
        )
        s = SubjectSplit(
            train=cfg.train_subjects,
            val=cfg.val_subjects,
            test=cfg.test_subjects,
            split_id="fixed_16_2_4",
            protocol="fixed",
        )
        all_ids = list(s.train + s.val + s.test)
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("Subject leakage risk: split sets are not disjoint")
        return s
    # Learning curve presets — fixed test/val, growing train set (same pool as 16-2-4)
    _LC_VAL  = ("AB23", "AB24")
    _LC_TEST = ("AB25", "AB27", "AB28", "AB30")
    _LC_POOL = ("AB06", "AB07", "AB08", "AB09", "AB10", "AB11",
                "AB12", "AB13", "AB14", "AB15", "AB16", "AB17",
                "AB18", "AB19", "AB20", "AB21")
    _lc_sizes = {"6_2_4": 6, "8_2_4": 8, "10_2_4": 10, "12_2_4": 12}
    if key in _lc_sizes:
        n = _lc_sizes[key]
        train = _LC_POOL[:n]
        s = SubjectSplit(
            train=train,
            val=_LC_VAL,
            test=_LC_TEST,
            split_id=f"fixed_{key}",
            protocol="fixed",
        )
        all_ids = list(s.train + s.val + s.test)
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("Subject leakage risk: split sets are not disjoint")
        return s
    raise ValueError(f"Unknown fixed split preset: {name}")


def discover_subject_ids(npz_root: Path, dataset_name: str) -> tuple[str, ...]:
    ds_root = npz_root / dataset_name
    if not ds_root.exists():
        raise FileNotFoundError(f"Dataset not found for split discovery: {ds_root}")
    out: set[str] = set()
    for p in sorted(ds_root.rglob("*.npz")):
        try:
            import numpy as np

            with np.load(p, allow_pickle=True) as z:
                out.add(str(z["subject_id"]))
        except Exception:
            continue
    if not out:
        raise ValueError(f"No subject IDs discovered in: {ds_root}")
    return tuple(sorted(out))


def loso_splits(subject_ids: tuple[str, ...], val_rotate: int = 1) -> list[SubjectSplit]:
    sids = list(sorted(set(subject_ids)))
    if len(sids) < 3:
        raise ValueError("LOSO requires at least 3 subjects (train/val/test disjoint)")
    out: list[SubjectSplit] = []
    for i, test_sid in enumerate(sids):
        rem = [s for s in sids if s != test_sid]
        val_sid = rem[(i + max(0, int(val_rotate) - 1)) % len(rem)]
        train = tuple(sorted(s for s in rem if s != val_sid))
        out.append(
            SubjectSplit(
                train=train,
                val=(val_sid,),
                test=(test_sid,),
                split_id=f"loso_test_{test_sid}",
                protocol="loso",
            )
        )
    return out


def repeated_subject_holdout_splits(
    subject_ids: tuple[str, ...],
    repeats: int,
    val_count: int,
    test_count: int,
    seed: int = 42,
    max_attempts_per_repeat: int = 200,
) -> list[SubjectSplit]:
    sids = list(sorted(set(subject_ids)))
    if repeats <= 0:
        raise ValueError("repeats must be > 0")
    if val_count <= 0 or test_count <= 0:
        raise ValueError("val_count and test_count must be > 0")
    if val_count + test_count >= len(sids):
        raise ValueError("Not enough subjects for repeated holdout with disjoint train/val/test")
    if max_attempts_per_repeat <= 0:
        raise ValueError("max_attempts_per_repeat must be > 0")
    # mutlak benzersizlik: tüm olası ayrık (train, val, test) imzalarını üret.
    # split sayısı bunun üstünde istenirse açıkça hata ver.
    all_sigs: list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = []
    for test in itertools.combinations(sids, test_count):
        rem = [s for s in sids if s not in test]
        for val in itertools.combinations(rem, val_count):
            train = tuple(sorted(s for s in rem if s not in val))
            all_sigs.append((train, tuple(sorted(val)), tuple(sorted(test))))
    if repeats > len(all_sigs):
        raise ValueError(
            f"Requested repeats={repeats} exceeds unique split capacity={len(all_sigs)} "
            f"for n_subjects={len(sids)}, val_count={val_count}, test_count={test_count}"
        )
    rng = random.Random(seed)
    rng.shuffle(all_sigs)
    out: list[SubjectSplit] = []
    for r, picked in enumerate(all_sigs[:repeats], start=1):
        train, val, test = picked
        out.append(
            SubjectSplit(
                train=train,
                val=val,
                test=test,
                split_id=f"holdout_r{r:02d}",
                protocol="repeated_holdout",
            )
        )
    return out


def save_split_manifest(paths: Paths, split: SubjectSplit) -> Path:
    out = paths.reports_root / "splits" / f"{split.protocol}__{split.split_id}.json"
    ensure_dir(out.parent)
    text = json.dumps(asdict(split), indent=2)
    fd, tmp = tempfile.mkstemp(dir=out.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, out)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return out
