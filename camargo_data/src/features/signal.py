from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, lfilter


def _ensure_2d(x: np.ndarray) -> np.ndarray:
    return x[:, None] if x.ndim == 1 else x


def _butter_coeffs(fs_hz: float, cutoff_hz: float, order: int, btype: str):
    wn = float(cutoff_hz) / (float(fs_hz) / 2.0)
    return butter(order, wn, btype=btype)


def zero_phase_filter(
    x: np.ndarray,
    fs_hz: float,
    cutoff_hz: float,
    order: int,
    btype: str,
) -> np.ndarray:
    x = _ensure_2d(x)
    if len(x) < max(20, 3 * (order + 1)):
        return x.copy()
    b, a = _butter_coeffs(fs_hz, cutoff_hz, order, btype)
    y = filtfilt(b, a, x, axis=0)
    return y


def causal_filter(
    x: np.ndarray,
    fs_hz: float,
    cutoff_hz: float,
    order: int,
    btype: str,
) -> np.ndarray:
    x = _ensure_2d(x)
    if len(x) < 2:
        return x.copy()
    b, a = _butter_coeffs(fs_hz, cutoff_hz, order, btype)
    return lfilter(b, a, x, axis=0)


def apply_highpass_accel(
    arr: np.ndarray,
    accel_idx: list[int],
    fs_hz: float,
    cutoff_hz: float,
    order: int,
    mode: str = "offline_zero_phase",
) -> np.ndarray:
    out = arr.copy()
    if not accel_idx:
        return out
    if mode == "offline_zero_phase":
        out[:, accel_idx] = zero_phase_filter(out[:, accel_idx], fs_hz, cutoff_hz, order, "highpass")
    elif mode == "causal_forward":
        out[:, accel_idx] = causal_filter(out[:, accel_idx], fs_hz, cutoff_hz, order, "highpass")
    else:
        raise ValueError(f"Unknown filter mode: {mode}")
    return out


def apply_lowpass_all(
    arr: np.ndarray,
    fs_hz: float,
    cutoff_hz: float,
    order: int,
    mode: str = "offline_zero_phase",
) -> np.ndarray:
    if mode == "offline_zero_phase":
        return zero_phase_filter(arr, fs_hz, cutoff_hz, order, "lowpass")
    if mode == "causal_forward":
        return causal_filter(arr, fs_hz, cutoff_hz, order, "lowpass")
    raise ValueError(f"Unknown filter mode: {mode}")
