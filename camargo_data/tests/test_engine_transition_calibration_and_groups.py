from __future__ import annotations

import numpy as np

from training.engine import (
    _calibration_metrics_from_logits,
    _decode_transition_predictions,
    _encode_transition_targets,
    _onset_metrics,
    _postprocess_transition_predictions_for_onset,
    _transition_group_report,
    _transition_group_confusion,
)


def test_transition_group_confusion_shapes() -> None:
    y_true = [0, 1, 2, 6, 7, 9, 3, 4]
    y_pred = [1, 0, 2, 6, 8, 9, 5, 4]
    out = _transition_group_confusion(y_true, y_pred)
    assert out["group_names"] == ["level", "ramp", "stair"]
    cm = np.asarray(out["confusion_matrix"], dtype=float)
    cmn = np.asarray(out["confusion_matrix_normalized"], dtype=float)
    assert cm.shape == (3, 3)
    assert cmn.shape == (3, 3)


def test_transition_group_report_surfaces_support_and_active_only_metrics() -> None:
    y_true = [0, 1, 2, 3, 4, 5, 6, 7]
    y_pred = [0, 1, 2, 4, 4, 5, 7, 7]

    out = _transition_group_report(y_true, y_pred)

    assert out["level"]["group_class_indices"] == [0, 1]
    assert out["level"]["active_class_indices"] == [0, 1]
    assert out["ramp"]["active_class_indices"] == [2, 3, 4, 5]
    assert out["stair"]["inactive_class_indices"] == [8, 9]
    assert len(out["stair"]["support_per_class"]) == 10
    assert np.isfinite(float(out["stair"]["macro_f1_active_only"]))


def test_calibration_metrics_ignore_masked_transition_targets() -> None:
    logits = np.array(
        [
            [1.0] * 11,
            [2.0] * 11,
            [0.5] * 11,
        ],
        dtype=float,
    )
    y_true = np.array([-100, 3, 10], dtype=int)
    out = _calibration_metrics_from_logits(logits, y_true)
    assert np.isfinite(float(out["nll"]))
    assert np.isfinite(float(out["ece"]))
    assert np.isfinite(float(out["brier"]))


def test_transition_encode_decode_round_trip_explicit_no_transition() -> None:
    y_true = np.array([-100, 2, 9, -100], dtype=int)
    encoded = _encode_transition_targets(y_true)
    decoded = _decode_transition_predictions(encoded)

    assert encoded.tolist() == [10, 2, 9, 10]
    assert decoded.tolist() == [-100, 2, 9, -100]


def test_onset_metrics_reset_at_file_boundaries() -> None:
    y_true = [-100, 2, 2, 2, 2, -100]
    y_pred = [-100, 2, 2, 2, 2, -100]
    times = [0.00, 0.05, 0.10, 0.00, 0.05, 0.10]
    groups = ["AB01::F1", "AB01::F1", "AB01::F1", "AB01::F2", "AB01::F2", "AB01::F2"]

    no_reset = _onset_metrics(y_true, y_pred, times, tolerances_ms=(100,))
    with_reset = _onset_metrics(y_true, y_pred, times, group_keys=groups, tolerances_ms=(100,))

    assert no_reset["n_gt"] == 1
    assert with_reset["n_gt"] == 2
    assert no_reset["n_pred"] == 1
    assert with_reset["n_pred"] == 2


def test_onset_postprocess_merges_short_negative_gap_and_reduces_fp() -> None:
    y_true = np.array([-100, 2, 2, 2, -100], dtype=int)
    y_pred = np.array([-100, 2, -100, 2, -100], dtype=int)
    groups = ["AB01::F1"] * len(y_true)
    times = [0.00, 0.05, 0.10, 0.15, 0.20]

    raw = _onset_metrics(y_true.tolist(), y_pred.tolist(), times, group_keys=groups, tolerances_ms=(100,))
    proc = _onset_metrics(
        y_true.tolist(),
        y_pred.tolist(),
        times,
        group_keys=groups,
        tolerances_ms=(100,),
        apply_postprocess_to_pred=True,
        onset_min_run_length=2,
        onset_merge_gap=1,
    )
    smoothed = _postprocess_transition_predictions_for_onset(y_pred, groups=groups, min_run_length=2, merge_gap=1)

    assert raw["n_pred"] == 2
    assert proc["n_pred_raw"] == 2
    assert proc["n_pred"] == 1
    assert raw["tolerance"]["100"]["fp"] == 1
    assert proc["tolerance"]["100"]["fp"] == 0
    assert smoothed.tolist() == [-100, 2, 2, 2, -100]


def test_onset_metrics_report_wrong_class_near_miss_diagnostics() -> None:
    y_true = [-100, 2, 2, -100]
    y_pred = [-100, 3, 3, -100]
    times = [0.00, 0.05, 0.10, 0.15]
    groups = ["AB01::F1"] * 4

    out = _onset_metrics(y_true, y_pred, times, group_keys=groups, tolerances_ms=(100,))
    tol = out["tolerance"]["100"]

    assert tol["same_class_match_count"] == 0
    assert tol["any_class_match_count"] == 1
    assert tol["wrong_class_near_miss_count"] == 1
    assert tol["exact_match_count"] == 0
