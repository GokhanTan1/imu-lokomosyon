from __future__ import annotations

from typing import Optional, Tuple


MAIN_MAP = {
    "level": 0,
    "ramp-asc": 1,
    "ramp-desc": 2,
    "stair-asc": 3,
    "stair-desc": 4,
}

TRANSITIONS = {
    "stand-walk": 0,
    "walk-stand": 1,
    "walk-ramp-asc": 2,
    "ramp-asc-walk": 3,
    "walk-ramp-desc": 4,
    "ramp-desc-walk": 5,
    "walk-stair-asc": 6,
    "stair-asc-walk": 7,
    "walk-stair-desc": 8,
    "stair-desc-walk": 9,
}


SEGMENT_ACTIVITY_MAP = {
    "levelground": {
        "walk": "levelground",
        "stand-walk": "levelground",
        "walk-stand": "levelground",
    },
    "ramp": {
        "rampascent": "ramp_asc",
        "walk-rampascent": "ramp_asc",
        "rampascent-walk": "ramp_asc",
        "rampdescent": "ramp_desc",
        "walk-rampdescent": "ramp_desc",
        "rampdescent-walk": "ramp_desc",
    },
    "stair": {
        "stairascent": "stair_asc",
        "walk-stairascent": "stair_asc",
        "stairascent-walk": "stair_asc",
        "stairdescent": "stair_desc",
        "walk-stairdescent": "stair_desc",
        "stairdescent-walk": "stair_desc",
    },
}


def normalize_label(x: object) -> str:
    if x is None:
        return ""
    return str(x).strip().lower().replace("_", "").replace(" ", "")


def map_segment_activity(activity: str, raw_label: object) -> Optional[str]:
    act = str(activity).strip().lower()
    s = normalize_label(raw_label)
    return SEGMENT_ACTIVITY_MAP.get(act, {}).get(s)


def map_raw_label(activity: str, raw_label: object) -> Optional[Tuple[int, int]]:
    s = normalize_label(raw_label)
    if activity == "levelground":
        if s == "walk":
            return 0, -100
        if s == "stand-walk":
            return 0, 0
        if s == "walk-stand":
            return 0, 1
        return None

    if activity == "ramp":
        mapping = {
            "rampascent": (1, -100),
            "walk-rampascent": (1, 2),
            "rampascent-walk": (1, 3),
            "rampdescent": (2, -100),
            "walk-rampdescent": (2, 4),
            "rampdescent-walk": (2, 5),
        }
        return mapping.get(s)

    if activity == "stair":
        mapping = {
            "stairascent": (3, -100),
            "walk-stairascent": (3, 6),
            "stairascent-walk": (3, 7),
            "stairdescent": (4, -100),
            "walk-stairdescent": (4, 8),
            "stairdescent-walk": (4, 9),
        }
        return mapping.get(s)
    return None
