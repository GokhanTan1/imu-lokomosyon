from __future__ import annotations

from data.labels import map_raw_label, map_segment_activity


def test_label_mapping_level() -> None:
    assert map_raw_label("levelground", "walk") == (0, -100)
    assert map_raw_label("levelground", "stand-walk") == (0, 0)


def test_label_mapping_ramp_stair() -> None:
    assert map_raw_label("ramp", "walk-rampascent") == (1, 2)
    assert map_raw_label("stair", "stairdescent-walk") == (4, 9)


def test_segment_activity_mapping() -> None:
    assert map_segment_activity("ramp", "walk-rampascent") == "ramp_asc"
    assert map_segment_activity("ramp", "rampdescent") == "ramp_desc"
    assert map_segment_activity("stair", "stairascent-walk") == "stair_asc"
    assert map_segment_activity("stair", "walk-stairdescent") == "stair_desc"
