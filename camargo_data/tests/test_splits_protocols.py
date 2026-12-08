from __future__ import annotations

from config import SplitConfig
from data.splits import (
    fixed_split,
    fixed_split_from_preset,
    loso_splits,
    repeated_subject_holdout_splits,
    split_asset_tag,
    split_requires_isolated_assets,
)


def test_fixed_split_asset_policy_marks_only_default_fixed_as_shared_safe() -> None:
    default = fixed_split(SplitConfig())
    controlled = fixed_split_from_preset("16_2_4")
    expanded = fixed_split_from_preset("18_2_2")

    assert split_requires_isolated_assets(default) is False
    assert split_requires_isolated_assets(controlled) is True
    assert split_requires_isolated_assets(expanded) is True

    assert split_asset_tag(controlled) == "fixed__fixed_16_2_4"
    assert split_asset_tag(expanded) == "fixed__fixed_18_2_2"


def test_fixed_18_2_2_moves_ab25_ab27_to_train_not_test() -> None:
    split = fixed_split_from_preset("18_2_2")

    assert {"AB25", "AB27"}.issubset(set(split.train))
    assert set(split.test) == {"AB28", "AB30"}


def test_loso_splits_are_disjoint_and_cover_subjects() -> None:
    sids = ("AB01", "AB02", "AB03", "AB04")
    splits = loso_splits(sids)
    assert len(splits) == len(sids)
    test_ids = {sp.test[0] for sp in splits}
    assert test_ids == set(sids)
    for sp in splits:
        assert set(sp.train).isdisjoint(set(sp.val))
        assert set(sp.train).isdisjoint(set(sp.test))
        assert set(sp.val).isdisjoint(set(sp.test))


def test_repeated_holdout_disjointness() -> None:
    sids = ("AB01", "AB02", "AB03", "AB04", "AB05", "AB06")
    splits = repeated_subject_holdout_splits(sids, repeats=3, val_count=1, test_count=2, seed=7)
    assert len(splits) == 3
    for sp in splits:
        assert len(sp.val) == 1
        assert len(sp.test) == 2
        assert len(sp.train) == 3
        assert set(sp.train).isdisjoint(set(sp.val))
        assert set(sp.train).isdisjoint(set(sp.test))
        assert set(sp.val).isdisjoint(set(sp.test))


def test_repeated_holdout_prefers_unique_split_signatures() -> None:
    sids = ("AB01", "AB02", "AB03", "AB04", "AB05", "AB06", "AB07")
    splits = repeated_subject_holdout_splits(sids, repeats=5, val_count=1, test_count=2, seed=11)
    sigs = {(tuple(sp.train), tuple(sp.val), tuple(sp.test)) for sp in splits}
    assert len(sigs) == len(splits)


def test_repeated_holdout_raises_if_repeats_exceed_unique_capacity() -> None:
    sids = ("AB01", "AB02", "AB03", "AB04")
    # test_count=1, val_count=1 için unique kapasite: C(4,1)*C(3,1)=12
    try:
        repeated_subject_holdout_splits(sids, repeats=13, val_count=1, test_count=1, seed=1)
        assert False, "expected ValueError"
    except ValueError as e:
        assert "unique split capacity" in str(e)
