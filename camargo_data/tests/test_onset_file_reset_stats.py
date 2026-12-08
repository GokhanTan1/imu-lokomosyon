from __future__ import annotations

import numpy as np

from analysis.stats import _extract_onset_events


def test_stats_extract_onset_events_resets_at_file_boundaries() -> None:
    y = np.array([-100, 2, 2, 2, 2, -100], dtype=int)
    t = np.array([0.00, 0.05, 0.10, 0.00, 0.05, 0.10], dtype=float)
    s = np.array(["AB01"] * 6, dtype=object)
    f = np.array(["F1", "F1", "F1", "F2", "F2", "F2"], dtype=object)

    without_file_reset = _extract_onset_events(y, t, s)
    with_file_reset = _extract_onset_events(y, t, s, file_ids=f)

    assert len(without_file_reset) == 1
    assert len(with_file_reset) == 2
