from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from config import IMU18, get_sensor_columns


@dataclass
class SampleIndex:
    npz_path: Path
    idx: int
    window_center_time: float


class CamargoNPZDataset(Dataset):
    def __init__(
        self,
        root: Path,
        subjects: set[str],
        transition_label_mode: str = "center",
        main_label_mode: str = "center",
        sensor_preset: str = "all",
        subject_time_max_sec: dict[str, float] | None = None,
        subject_time_min_exclusive_sec: dict[str, float] | None = None,
    ):
        self.root = root
        self.subjects = subjects
        self.transition_label_mode = transition_label_mode
        self.main_label_mode = str(main_label_mode).strip().lower()
        if self.main_label_mode not in {"center", "majority"}:
            raise ValueError(f"Unknown main_label_mode: {main_label_mode}")
        self.sensor_preset = sensor_preset
        self.sensor_columns = get_sensor_columns(sensor_preset)
        self.sensor_indices = [IMU18.index(c) for c in self.sensor_columns]
        self.subject_time_max_sec = {str(k): float(v) for k, v in (subject_time_max_sec or {}).items()}
        self.subject_time_min_exclusive_sec = {str(k): float(v) for k, v in (subject_time_min_exclusive_sec or {}).items()}
        self.samples: list[SampleIndex] = []
        self._cache: dict[Path, dict[str, np.ndarray]] = {}
        self._build_index()

    def _load_npz(self, path: Path) -> dict[str, np.ndarray]:
        if path not in self._cache:
            with np.load(path, allow_pickle=True) as z:
                self._cache[path] = {k: z[k] for k in z.files}
        return self._cache[path]

    def _build_index(self) -> None:
        subject_offsets: dict[str, float] = {}
        for p in sorted(self.root.rglob("*.npz")):
            z = self._load_npz(p)
            sid = str(z["subject_id"])
            if sid not in self.subjects:
                continue
            n = len(z["X"])
            base_times = np.asarray(z.get("window_center_time", np.arange(n, dtype=float)), dtype=float)
            offset = float(subject_offsets.get(sid, 0.0))
            times = base_times + offset
            if n > 0:
                step = float(np.median(np.diff(base_times))) if len(base_times) > 1 else 0.0
                subject_offsets[sid] = float(times[-1] + max(step, 0.0))
            for i in range(n):
                t = float(times[i]) if len(times) else float(i)
                tmax = self.subject_time_max_sec.get(sid)
                if tmax is not None and t > tmax:
                    continue
                tmin = self.subject_time_min_exclusive_sec.get(sid)
                if tmin is not None and t <= tmin:
                    continue
                self.samples.append(SampleIndex(npz_path=p, idx=i, window_center_time=t))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        z = self._load_npz(s.npz_path)
        i = s.idx
        if self.main_label_mode == "center":
            y_main = z["y_main_center"][i]
        else:
            if "y_main_majority" not in z:
                raise KeyError("NPZ sample does not contain y_main_majority")
            y_main = z["y_main_majority"][i]
        trans_key = f"y_trans_{self.transition_label_mode.replace('-', '_')}"
        if trans_key in z:
            y_trans = z[trans_key][i]
        elif "y_trans_selected" in z and self.transition_label_mode != "center":
            stored_mode = None
            if "transition_label_mode" in z:
                raw_mode = z["transition_label_mode"]
                if np.ndim(raw_mode) == 0:
                    stored_mode = str(raw_mode)
                elif len(raw_mode) > 0:
                    stored_mode = str(raw_mode[0])
            if stored_mode == self.transition_label_mode:
                y_trans = z["y_trans_selected"][i]
            else:
                raise KeyError(
                    f"NPZ sample does not contain {trans_key} and stored selected mode is {stored_mode!r}, requested {self.transition_label_mode!r}"
                )
        else:
            y_trans = z["y_trans_center"][i]
        return {
            "x": torch.tensor(z["X"][i][:, self.sensor_indices], dtype=torch.float32),
            "y_main": torch.tensor(y_main, dtype=torch.long),
            "y_trans": torch.tensor(y_trans, dtype=torch.long),
            "near_boundary": torch.tensor(z["is_near_transition_boundary"][i], dtype=torch.float32),
            "dist_boundary": torch.tensor(z["distance_to_nearest_transition_boundary"][i], dtype=torch.long),
            "subject": str(z["subject_id"]),
            "file_id": str(z["file_id"]),
            "window_center_time": torch.tensor(float(s.window_center_time), dtype=torch.float32),
        }
