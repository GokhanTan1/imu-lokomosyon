from __future__ import annotations

import numpy as np

from features.signal import apply_highpass_accel, apply_lowpass_all


def test_lowpass_filter_modes_preserve_shape() -> None:
    x = np.random.randn(128, 6).astype(np.float64)
    y_off = apply_lowpass_all(x, fs_hz=200.0, cutoff_hz=25.0, order=4, mode="offline_zero_phase")
    y_cau = apply_lowpass_all(x, fs_hz=200.0, cutoff_hz=25.0, order=4, mode="causal_forward")
    assert y_off.shape == x.shape
    assert y_cau.shape == x.shape


def test_highpass_filter_modes_differ_on_step_signal() -> None:
    x = np.zeros((128, 6), dtype=np.float64)
    x[32:, 0] = 1.0
    y_off = apply_highpass_accel(x, [0], fs_hz=200.0, cutoff_hz=0.3, order=4, mode="offline_zero_phase")
    y_cau = apply_highpass_accel(x, [0], fs_hz=200.0, cutoff_hz=0.3, order=4, mode="causal_forward")
    assert y_off.shape == x.shape
    assert y_cau.shape == x.shape
    assert not np.allclose(y_off[:, 0], y_cau[:, 0])
