from __future__ import annotations

import pytest

from config import parse_dataset_name


def test_parse_dataset_name_handles_regular_branch() -> None:
    branch, norm, win, stride = parse_dataset_name("nogravity_standard_w64_s10")
    assert branch == "nogravity"
    assert norm == "standard"
    assert win == 64
    assert stride == 10


def test_parse_dataset_name_rejects_removed_a_scot_branch() -> None:
    with pytest.raises(ValueError):
        parse_dataset_name("a_scot_robust_w150_s10")
