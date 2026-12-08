from __future__ import annotations

import io
import json
import math
import os
import pickle
import subprocess
import tempfile
import time
import hashlib
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import TrainingConfig, get_sensor_columns, parse_dataset_name
from evaluation.metrics import brier_multiclass, classification_metrics, ece_score
from models.common import count_params
from models.zoo import build_model
from training.dataset import CamargoNPZDataset
from utils.device import get_best_device
from utils.io import ensure_dir
from utils.seed import set_global_seed


warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", message="A single label was found in 'y_true' and 'y_pred'.*")
warnings.filterwarnings("ignore", message="invalid value encountered in scalar divide", category=RuntimeWarning)


TrainConfig = TrainingConfig


def _atomic_write_json(path: Path, data: dict) -> None:
    text = json.dumps(data, indent=2)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _run_root_with_experiment_tag(out_root: Path, cfg: TrainConfig) -> Path:
    if getattr(cfg, "experiment_tag", None):
        return out_root / str(cfg.experiment_tag)
    return out_root


def _run_leaf_name(cfg: TrainConfig) -> str:
    v = str(getattr(cfg, "run_name", "") or "").strip()
    if v:
        return v
    mode = str(getattr(cfg, "transition_label_mode", "") or "").strip()
    seed = getattr(cfg, "seed", 42)
    seed_suffix = f"__s{seed}" if int(seed) != 42 else ""
    if mode:
        return f"{cfg.model_name}__{mode}{seed_suffix}"
    return f"{cfg.model_name}{seed_suffix}"


def _build_transition_class_weights(ds: CamargoNPZDataset, mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = np.zeros((11,), dtype=float)
    for i in range(len(ds)):
        y = int(ds[i]["y_trans"].item())
        cls = 10 if y < 0 else y
        if 0 <= cls < 11:
            counts[cls] += 1.0
    if not np.any(counts > 0):
        return None
    inv = np.zeros_like(counts)
    m = counts > 0
    inv[m] = 1.0 / counts[m]
    inv[m] = inv[m] * (m.sum() / np.sum(inv[m]))
    return torch.tensor(inv, dtype=torch.float32)


def _build_main_class_weights(ds: CamargoNPZDataset, mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = np.zeros((5,), dtype=float)
    for i in range(len(ds)):
        y = int(ds[i]["y_main"].item())
        if 0 <= y < 5:
            counts[y] += 1.0
    if not np.any(counts > 0):
        return None
    inv = np.zeros_like(counts)
    m = counts > 0
    inv[m] = 1.0 / counts[m]
    inv[m] = inv[m] * (m.sum() / np.sum(inv[m]))
    return torch.tensor(inv, dtype=torch.float32)


def _transition_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor | None,
    focal_gamma: float,
    near_boundary: torch.Tensor,
    boundary_weight: float,
) -> torch.Tensor:
    # targets are pre-mapped (-100 → 10) by caller; all values are in [0,10]
    if logits.shape[0] == 0:
        return torch.zeros((), device=logits.device, dtype=logits.dtype)
    ce = nn.functional.cross_entropy(logits, targets, weight=class_weights, reduction="none")
    nb = near_boundary
    if boundary_weight > 1.0:
        sw = torch.where(nb > 0.5, torch.full_like(nb, float(boundary_weight)), torch.ones_like(nb))
        ce = ce * sw
    if focal_gamma > 0:
        pt = torch.exp(-ce)
        ce = ((1.0 - pt) ** focal_gamma) * ce
    return ce.mean()


def _subject_f1_summary(y_true: list[int], y_pred: list[int], subjects: list[str]) -> dict:
    if not y_true or not y_pred or not subjects:
        return {"mean": math.nan, "std": math.nan, "median": math.nan, "best": math.nan, "worst": math.nan, "per_subject": {}}
    by_sub: dict[str, list[tuple[int, int]]] = {}
    for yt, yp, sid in zip(y_true, y_pred, subjects):
        by_sub.setdefault(str(sid), []).append((int(yt), int(yp)))
    per: dict[str, float] = {}
    vals: list[float] = []
    for sid, pairs in by_sub.items():
        yt = [p[0] for p in pairs]
        yp = [p[1] for p in pairs]
        f1 = float(classification_metrics(yt, yp, n_classes=5)["macro_f1"])
        per[sid] = f1
        vals.append(f1)
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": float(np.mean(arr)) if len(arr) else math.nan,
        "std": float(np.std(arr)) if len(arr) else math.nan,
        "median": float(np.median(arr)) if len(arr) else math.nan,
        "best": float(np.max(arr)) if len(arr) else math.nan,
        "worst": float(np.min(arr)) if len(arr) else math.nan,
        "per_subject": per,
    }


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.clip(np.sum(e, axis=1, keepdims=True), 1e-12, None)


def _fit_temperature(logits: np.ndarray, y_true: np.ndarray, max_iter: int = 200, lr: float = 0.01) -> float:
    if len(logits) == 0:
        return 1.0
    y_arr = np.asarray(y_true, dtype=int)
    m = (y_arr >= 0) & (y_arr < logits.shape[1])
    if not np.any(m):
        return 1.0
    device = "cpu"
    l = torch.tensor(logits[m], dtype=torch.float32, device=device)
    y = torch.tensor(y_arr[m], dtype=torch.long, device=device)
    log_t = torch.tensor([0.0], dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([log_t], lr=lr)
    for _ in range(max_iter):
        t = torch.exp(log_t).clamp(min=1e-3, max=100.0)
        loss = F.cross_entropy(l / t, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return float(torch.exp(log_t.detach()).cpu().item())


def _calibration_metrics_from_logits(logits: np.ndarray, y_true: np.ndarray) -> dict:
    if len(logits) == 0:
        return {"nll": math.nan, "ece": math.nan, "brier": math.nan}
    y = np.asarray(y_true, dtype=int)
    m = (y >= 0) & (y < logits.shape[1])
    if not np.any(m):
        return {"nll": math.nan, "ece": math.nan, "brier": math.nan}
    probs = _softmax_np(logits[m])
    y = y[m]
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    nll = float(-np.mean(np.log(p_true)))
    return {
        "nll": nll,
        "ece": float(ece_score(probs, y)),
        "brier": float(brier_multiclass(probs, y)),
    }


def _distance_bucket(d: int) -> str:
    if d <= 10:
        return "d_00_10"
    if d <= 20:
        return "d_11_20"
    if d <= 40:
        return "d_21_40"
    return "d_41_plus"


def _boundary_stratified_report(
    y_true: list[int],
    y_pred: list[int],
    y_trans_true: list[int],
    near_boundary: list[int],
    dists: list[int],
) -> dict:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    ytt = np.asarray(y_trans_true, dtype=int)
    nb = np.asarray(near_boundary, dtype=int)
    ds = np.asarray(dists, dtype=int)
    out = {}
    m_near = nb > 0
    m_far = ~m_near
    if np.any(m_near):
        out["near_boundary"] = classification_metrics(yt[m_near].tolist(), yp[m_near].tolist(), n_classes=5)
    if np.any(m_far):
        out["far_boundary"] = classification_metrics(yt[m_far].tolist(), yp[m_far].tolist(), n_classes=5)
    m_trans = ytt >= 0
    m_steady = ytt < 0
    if np.any(m_trans):
        out["transition_windows"] = classification_metrics(yt[m_trans].tolist(), yp[m_trans].tolist(), n_classes=5)
    if np.any(m_steady):
        out["steady_windows"] = classification_metrics(yt[m_steady].tolist(), yp[m_steady].tolist(), n_classes=5)
    dist_groups: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(ds.tolist()):
        dist_groups[_distance_bucket(int(d))].append(i)
    out["distance_buckets"] = {}
    for k, idxs in dist_groups.items():
        if not idxs:
            continue
        out["distance_buckets"][k] = classification_metrics(yt[idxs].tolist(), yp[idxs].tolist(), n_classes=5)
    return out


def _group_keys_for_onset(subjects: list[str], file_ids: list[str] | None = None) -> list[str]:
    if file_ids is None or len(file_ids) != len(subjects):
        return [str(s) for s in subjects]
    return [f"{str(s)}::{str(fid)}" for s, fid in zip(subjects, file_ids)]


def _contiguous_group_spans(groups: np.ndarray) -> list[tuple[int, int]]:
    if len(groups) == 0:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    prev = str(groups[0])
    for i in range(1, len(groups)):
        cur = str(groups[i])
        if cur != prev:
            spans.append((start, i))
            start = i
            prev = cur
    spans.append((start, len(groups)))
    return spans


def _run_segments(y: np.ndarray) -> list[tuple[int, int, int]]:
    if len(y) == 0:
        return []
    out: list[tuple[int, int, int]] = []
    start = 0
    prev = int(y[0])
    for i in range(1, len(y)):
        cur = int(y[i])
        if cur != prev:
            out.append((prev, start, i))
            start = i
            prev = cur
    out.append((prev, start, len(y)))
    return out


def _postprocess_transition_predictions_for_onset(
    y_pred: np.ndarray,
    groups: list[str] | np.ndarray | None = None,
    min_run_length: int = 1,
    merge_gap: int = 0,
) -> np.ndarray:
    arr = np.asarray(y_pred, dtype=int).copy()
    if len(arr) == 0:
        return arr.astype(np.int16)
    if int(min_run_length) <= 1 and int(merge_gap) <= 0:
        return arr.astype(np.int16)
    if groups is None or len(groups) != len(arr):
        group_arr = np.asarray(["__all__"] * len(arr), dtype=object).astype(str)
    else:
        group_arr = np.asarray(groups, dtype=object).astype(str)

    out = arr.copy()
    for st, ed in _contiguous_group_spans(group_arr):
        seg_raw = arr[st:ed].copy()
        pos_mask = (seg_raw >= 0).astype(np.int8)
        if int(merge_gap) > 0:
            runs = _run_segments(pos_mask)
            for i in range(1, len(runs) - 1):
                lbl, rs, re = runs[i]
                if int(lbl) != 0:
                    continue
                if (re - rs) > int(merge_gap):
                    continue
                prev_lbl = runs[i - 1][0]
                next_lbl = runs[i + 1][0]
                if int(prev_lbl) == 1 and int(next_lbl) == 1:
                    pos_mask[rs:re] = 1
        if int(min_run_length) > 1:
            runs = _run_segments(pos_mask)
            for lbl, rs, re in runs:
                if int(lbl) == 1 and (re - rs) < int(min_run_length):
                    pos_mask[rs:re] = 0

        seg_out = np.full_like(seg_raw, -100)
        runs = _run_segments(pos_mask)
        for lbl, rs, re in runs:
            if int(lbl) != 1:
                continue
            vals = seg_raw[rs:re]
            vals = vals[vals >= 0]
            if len(vals) == 0:
                continue
            u, c = np.unique(vals, return_counts=True)
            dominant = int(u[np.argmax(c)])
            seg_out[rs:re] = dominant
        out[st:ed] = seg_out
    return out.astype(np.int16)


def _extract_onsets(y_trans: np.ndarray, times: np.ndarray, groups: list[str] | np.ndarray | None = None) -> list[tuple[str, int, float, int]]:
    events: list[tuple[str, int, float, int]] = []
    prev = -100
    prev_group = None
    group_arr = np.asarray(groups if groups is not None else ["__all__"] * len(y_trans), dtype=object).astype(str)
    for i, (yt, t, g) in enumerate(zip(y_trans.tolist(), times.tolist(), group_arr.tolist())):
        if g != prev_group:
            prev = -100
            prev_group = g
        if yt >= 0 and prev < 0:
            events.append((str(g), i, float(t), int(yt)))
        prev = yt
    return events


def _match_onset_events(
    gt_events: list[tuple[str, int, float, int]],
    pr_events: list[tuple[str, int, float, int]],
    tol_ms: int,
    require_same_class: bool,
) -> list[tuple[int, int, float, int, int]]:
    used_pred: set[int] = set()
    matches: list[tuple[int, int, float, int, int]] = []
    for gt_idx, (gt_group, _, gt_t, gt_c) in enumerate(gt_events):
        best_j: int | None = None
        best_abs_dt: float | None = None
        best_pred_class: int | None = None
        for j, (pr_group, _, pr_t, pr_c) in enumerate(pr_events):
            if j in used_pred:
                continue
            if pr_group != gt_group:
                continue
            if require_same_class and pr_c != gt_c:
                continue
            dt_ms = abs((pr_t - gt_t) * 1000.0)
            if dt_ms <= tol_ms and (best_abs_dt is None or dt_ms < best_abs_dt):
                best_abs_dt = float(dt_ms)
                best_j = j
                best_pred_class = int(pr_c)
        if best_j is not None and best_abs_dt is not None and best_pred_class is not None:
            used_pred.add(best_j)
            matches.append((gt_idx, best_j, best_abs_dt, int(gt_c), best_pred_class))
    return matches


def _onset_metrics(
    y_trans_true: list[int],
    y_trans_pred: list[int],
    times_sec: list[float],
    group_keys: list[str] | None = None,
    tolerances_ms: tuple[int, ...] = (50, 100, 150),
    apply_postprocess_to_pred: bool = False,
    onset_min_run_length: int = 1,
    onset_merge_gap: int = 0,
) -> dict:
    yt = np.asarray(y_trans_true, dtype=int)
    yp_raw = np.asarray(y_trans_pred, dtype=int)
    ts = np.asarray(times_sec, dtype=float)
    group_arr = np.asarray(group_keys if group_keys is not None else ["__all__"] * len(yt), dtype=object).astype(str)
    yp = _postprocess_transition_predictions_for_onset(
        yp_raw,
        groups=group_arr,
        min_run_length=onset_min_run_length,
        merge_gap=onset_merge_gap,
    ) if apply_postprocess_to_pred else yp_raw.copy()
    gt_events = _extract_onsets(yt, ts, groups=group_keys)
    pr_events_raw = _extract_onsets(yp_raw, ts, groups=group_keys)
    pr_events = _extract_onsets(yp, ts, groups=group_keys)

    if len(gt_events) == 0 and len(pr_events) == 0:
        return {
            "n_gt": 0,
            "n_pred": 0,
            "n_pred_raw": int(len(pr_events_raw)),
            "timing_mae_ms": math.nan,
            "postprocess": {
                "enabled": bool(apply_postprocess_to_pred),
                "min_run_length": int(onset_min_run_length),
                "merge_gap": int(onset_merge_gap),
            },
            "tolerance": {},
        }

    out_tol = {}
    for tol in tolerances_ms:
        same_matches = _match_onset_events(gt_events, pr_events, tol_ms=int(tol), require_same_class=True)
        any_matches = _match_onset_events(gt_events, pr_events, tol_ms=int(tol), require_same_class=False)
        tp = len(same_matches)
        delays = [float(dt) for _, _, dt, _, _ in same_matches]
        fp = len(pr_events) - tp
        fn = len(gt_events) - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        wrong_class_near_miss = sum(1 for _, _, _, gt_c, pr_c in any_matches if pr_c != gt_c)
        exact_match_count = sum(1 for _, _, dt, _, _ in same_matches if abs(dt) <= 1e-9)
        out_tol[str(tol)] = {
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "same_class_match_count": int(tp),
            "any_class_match_count": int(len(any_matches)),
            "wrong_class_near_miss_count": int(wrong_class_near_miss),
            "exact_match_count": int(exact_match_count),
            "matched_event_count": int(len(same_matches)),
            "timing_mae_ms": float(np.mean(delays)) if delays else math.nan,
            "timing_median_ms": float(np.median(delays)) if delays else math.nan,
            "timing_p95_ms": float(np.percentile(delays, 95)) if delays else math.nan,
        }

    return {
        "n_gt": int(len(gt_events)),
        "n_pred": int(len(pr_events)),
        "n_pred_raw": int(len(pr_events_raw)),
        "postprocess": {
            "enabled": bool(apply_postprocess_to_pred),
            "min_run_length": int(onset_min_run_length),
            "merge_gap": int(onset_merge_gap),
        },
        "timing_mae_ms": float(np.mean([v["timing_mae_ms"] for v in out_tol.values() if np.isfinite(v["timing_mae_ms"]) ]))
        if any(np.isfinite(v["timing_mae_ms"]) for v in out_tol.values())
        else math.nan,
        "tolerance": out_tol,
    }


def _onset_metrics_by_subject(
    y_trans_true: list[int],
    y_trans_pred: list[int],
    times_sec: list[float],
    subjects: list[str],
    file_ids: list[str] | None = None,
    tolerances_ms: tuple[int, ...] = (50, 100, 150),
    apply_postprocess_to_pred: bool = False,
    onset_min_run_length: int = 1,
    onset_merge_gap: int = 0,
) -> dict[str, dict]:
    if not (len(y_trans_true) == len(y_trans_pred) == len(times_sec) == len(subjects)):
        return {}
    if file_ids is not None and len(file_ids) != len(subjects):
        return {}
    out: dict[str, dict] = {}
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, sid in enumerate(subjects):
        buckets[str(sid)].append(i)
    for sid, idxs in buckets.items():
        yt = [int(y_trans_true[i]) for i in idxs]
        yp = [int(y_trans_pred[i]) for i in idxs]
        ts = [float(times_sec[i]) for i in idxs]
        fids = [str(file_ids[i]) for i in idxs] if file_ids is not None else None
        out[sid] = _onset_metrics(
            yt,
            yp,
            ts,
            group_keys=fids,
            tolerances_ms=tolerances_ms,
            apply_postprocess_to_pred=apply_postprocess_to_pred,
            onset_min_run_length=onset_min_run_length,
            onset_merge_gap=onset_merge_gap,
        )
    return out


def _transition_group_report(y_true: list[int], y_pred: list[int]) -> dict:
    if not y_true:
        return {}
    groups = {
        "level": [0, 1],
        "ramp": [2, 3, 4, 5],
        "stair": [6, 7, 8, 9],
    }
    out = {}
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    for name, cls in groups.items():
        m = np.isin(yt, cls)
        if not np.any(m):
            continue
        metrics = classification_metrics(yt[m].tolist(), yp[m].tolist(), n_classes=10)
        support = np.asarray(metrics.get("support_per_class", [0] * 10), dtype=int)
        active = [int(c) for c in cls if 0 <= int(c) < len(support) and int(support[int(c)]) > 0]
        inactive = [int(c) for c in cls if int(c) not in active]
        active_f1 = [float(metrics["per_class_f1"][c]) for c in active]
        active_precision = [float(metrics["per_class_precision"][c]) for c in active]
        active_recall = [float(metrics["per_class_recall"][c]) for c in active]
        metrics["group_class_indices"] = [int(c) for c in cls]
        metrics["active_class_indices"] = active
        metrics["inactive_class_indices"] = inactive
        metrics["macro_f1_active_only"] = float(np.mean(active_f1)) if active_f1 else math.nan
        metrics["precision_macro_active_only"] = float(np.mean(active_precision)) if active_precision else math.nan
        metrics["recall_macro_active_only"] = float(np.mean(active_recall)) if active_recall else math.nan
        out[name] = metrics
    return out


def _transition_group_confusion(y_true: list[int], y_pred: list[int]) -> dict:
    if not y_true:
        return {}
    gmap = {
        0: 0,
        1: 0,
        2: 1,
        3: 1,
        4: 1,
        5: 1,
        6: 2,
        7: 2,
        8: 2,
        9: 2,
    }
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    m = (yt >= 0) & (yt <= 9) & (yp >= 0) & (yp <= 9)
    if not np.any(m):
        return {}
    ytg = np.asarray([gmap[int(v)] for v in yt[m]], dtype=int)
    ypg = np.asarray([gmap[int(v)] for v in yp[m]], dtype=int)
    names = ["level", "ramp", "stair"]
    cm = np.zeros((3, 3), dtype=int)
    for a, b in zip(ytg.tolist(), ypg.tolist()):
        cm[a, b] += 1
    cmn = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1.0, None)
    return {
        "group_names": names,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cmn.tolist(),
        "metrics": classification_metrics(ytg.tolist(), ypg.tolist(), n_classes=3),
    }


def _git_commit_hash(project_root: Path) -> str | None:
    try:
        cp = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        v = cp.stdout.strip()
        return v if v else None
    except Exception:
        return None


def _file_sha256(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def _load_json_if_exists(path: Path) -> dict | None:
    try:
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _dataset_to_numpy(ds: CamargoNPZDataset) -> dict[str, np.ndarray | list[str]]:
    xs: list[np.ndarray] = []
    ym: list[int] = []
    yt: list[int] = []
    subjects: list[str] = []
    file_ids: list[str] = []
    near_boundary: list[int] = []
    dist_boundary: list[int] = []
    times: list[float] = []
    for i in range(len(ds)):
        rec = ds[i]
        xs.append(rec["x"].detach().cpu().numpy().astype(np.float32).reshape(-1))
        ym.append(int(rec["y_main"].item()))
        yt.append(int(rec["y_trans"].item()))
        subjects.append(str(rec["subject"]))
        file_ids.append(str(rec["file_id"]))
        near_boundary.append(int(float(rec["near_boundary"].item()) > 0.5))
        dist_boundary.append(int(rec["dist_boundary"].item()))
        times.append(float(rec["window_center_time"].item()))
    x_arr = np.stack(xs, axis=0) if xs else np.zeros((0, 0), dtype=np.float32)
    return {
        "X": x_arr,
        "y_main": np.asarray(ym, dtype=np.int16),
        "y_trans": np.asarray(yt, dtype=np.int16),
        "subjects": subjects,
        "file_ids": file_ids,
        "near_boundary": np.asarray(near_boundary, dtype=np.int8),
        "dist_boundary": np.asarray(dist_boundary, dtype=np.int16),
        "window_center_time": np.asarray(times, dtype=np.float32),
    }


def _encode_transition_targets(y_trans: np.ndarray) -> np.ndarray:
    arr = np.asarray(y_trans, dtype=int).copy()
    arr[arr < 0] = 10
    return arr.astype(np.int16)


def _decode_transition_predictions(y_pred: np.ndarray) -> np.ndarray:
    arr = np.asarray(y_pred, dtype=int).copy()
    arr[arr == 10] = -100
    return arr.astype(np.int16)


def _personalization_time_maps(subjects: set[str], duration_sec: float) -> tuple[dict[str, float], dict[str, float]]:
    if float(duration_sec) <= 0.0:
        return {}, {}
    out = {str(s): float(duration_sec) for s in sorted(subjects)}
    return out, out


def _predict_proba_full(clf: RandomForestClassifier, x: np.ndarray, n_classes: int) -> np.ndarray:
    if len(x) == 0:
        return np.zeros((0, n_classes), dtype=np.float32)
    probs = clf.predict_proba(x)
    out = np.zeros((len(x), n_classes), dtype=np.float32)
    for j, cls in enumerate(np.asarray(clf.classes_, dtype=int).tolist()):
        if 0 <= int(cls) < n_classes:
            out[:, int(cls)] = probs[:, j]
    denom = np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)
    return out / denom


def _rf_node_count(clf: RandomForestClassifier) -> int:
    total = 0
    for est in getattr(clf, "estimators_", []):
        total += int(getattr(getattr(est, "tree_", None), "node_count", 0))
    return total


def _evaluate_random_forest(
    main_clf: RandomForestClassifier,
    trans_clf: RandomForestClassifier | None,
    pack: dict[str, np.ndarray | list[str]],
) -> tuple[dict, dict]:
    x = np.asarray(pack["X"], dtype=np.float32)
    y_main_true = np.asarray(pack["y_main"], dtype=np.int16)
    y_trans_all_true = np.asarray(pack["y_trans"], dtype=np.int16)
    subjects = [str(s) for s in pack["subjects"]]
    file_ids = [str(fid) for fid in pack.get("file_ids", [""] * len(subjects))]
    near_boundary = np.asarray(pack["near_boundary"], dtype=np.int8)
    dist_boundary = np.asarray(pack["dist_boundary"], dtype=np.int16)
    times = np.asarray(pack["window_center_time"], dtype=np.float32)

    y_main_pred = main_clf.predict(x).astype(np.int16) if len(x) else np.zeros((0,), dtype=np.int16)
    if trans_clf is not None:
        y_trans_pred_enc = trans_clf.predict(x).astype(np.int16) if len(x) else np.zeros((0,), dtype=np.int16)
        y_trans_all_pred = _decode_transition_predictions(y_trans_pred_enc)
        trans_probs = _predict_proba_full(trans_clf, x, n_classes=11)
    else:
        y_trans_all_pred = np.full(y_trans_all_true.shape, -100, dtype=np.int16)
        trans_probs = np.zeros((0, 11), dtype=np.float32)

    m = y_trans_all_true >= 0
    y_trans_true = y_trans_all_true[m].astype(np.int16)
    y_trans_pred = y_trans_all_pred[m].astype(np.int16)

    main_probs = _predict_proba_full(main_clf, x, n_classes=5)
    raw = {
        "ym_true": y_main_true.tolist(),
        "ym_pred": y_main_pred.tolist(),
        "yt_true": y_trans_true.tolist(),
        "yt_pred": y_trans_pred.tolist(),
        "yt_all_true": y_trans_all_true.tolist(),
        "yt_all_pred": y_trans_all_pred.tolist(),
        "ym_subjects": subjects,
        "file_ids": file_ids,
        "near_boundary": near_boundary.tolist(),
        "dist_boundary": dist_boundary.tolist(),
        "window_center_time": times.astype(float).tolist(),
        "ym_logits": np.log(np.clip(main_probs, 1e-12, 1.0)).astype(np.float32),
        "yt_logits": np.log(np.clip(trans_probs, 1e-12, 1.0)).astype(np.float32),
    }
    _n_total = int(len(y_trans_all_true))
    _n_trans = int(m.sum())
    out = {
        "loss": math.nan,
        "main": classification_metrics(y_main_true.tolist(), y_main_pred.tolist(), n_classes=5) if len(y_main_true) else {},
        "trans": classification_metrics(y_trans_true.tolist(), y_trans_pred.tolist(), n_classes=10) if (trans_clf is not None and len(y_trans_true)) else {},
        "trans_window_counts": {"n_total": _n_total, "n_trans": _n_trans, "ratio": _n_trans / _n_total if _n_total else 0.0},
    }
    out["main_subject"] = _subject_f1_summary(y_main_true.tolist(), y_main_pred.tolist(), subjects)
    out["main_boundary_stratified"] = _boundary_stratified_report(
        y_true=y_main_true.tolist(),
        y_pred=y_main_pred.tolist(),
        y_trans_true=y_trans_all_true.tolist(),
        near_boundary=near_boundary.tolist(),
        dists=dist_boundary.tolist(),
    ) if len(y_main_true) else {}
    return out, raw


def _train_single_random_forest(
    npz_root: Path,
    out_root: Path,
    train_subjects: set[str],
    val_subjects: set[str],
    test_subjects: set[str],
    cfg: TrainConfig,
) -> dict:
    set_global_seed(cfg.seed)
    ds_root = npz_root / cfg.dataset_name
    if not ds_root.exists():
        raise FileNotFoundError(f"Dataset not found: {ds_root}")

    branch, norm, win, stride = parse_dataset_name(cfg.dataset_name)
    sensor_columns = get_sensor_columns(cfg.sensor_preset)
    tr_ds = CamargoNPZDataset(ds_root, train_subjects, transition_label_mode=cfg.transition_label_mode, main_label_mode=cfg.main_label_mode, sensor_preset=cfg.sensor_preset)
    va_ds = CamargoNPZDataset(ds_root, val_subjects, transition_label_mode=cfg.transition_label_mode, main_label_mode=cfg.main_label_mode, sensor_preset=cfg.sensor_preset)
    te_ds = CamargoNPZDataset(ds_root, test_subjects, transition_label_mode=cfg.transition_label_mode, main_label_mode=cfg.main_label_mode, sensor_preset=cfg.sensor_preset)
    tr_pack = _dataset_to_numpy(tr_ds)
    va_pack = _dataset_to_numpy(va_ds)
    te_pack = _dataset_to_numpy(te_ds)

    x_train = np.asarray(tr_pack["X"], dtype=np.float32)
    if len(x_train) == 0:
        raise ValueError(f"No training samples found for random forest run: {cfg.dataset_name}")
    y_main_train = np.asarray(tr_pack["y_main"], dtype=np.int16)
    y_trans_train = _encode_transition_targets(np.asarray(tr_pack["y_trans"], dtype=np.int16))

    adapt_max, eval_min = _personalization_time_maps(test_subjects, cfg.personalization_duration_sec)
    n_adapt_windows = 0
    eval_pack = te_pack
    if adapt_max:
        pe_ds = CamargoNPZDataset(
            ds_root,
            test_subjects,
            transition_label_mode=cfg.transition_label_mode,
            main_label_mode=cfg.main_label_mode,
            sensor_preset=cfg.sensor_preset,
            subject_time_max_sec=adapt_max,
        )
        ev_ds = CamargoNPZDataset(
            ds_root,
            test_subjects,
            transition_label_mode=cfg.transition_label_mode,
            main_label_mode=cfg.main_label_mode,
            sensor_preset=cfg.sensor_preset,
            subject_time_min_exclusive_sec=eval_min,
        )
        p_pack = _dataset_to_numpy(pe_ds)
        if len(np.asarray(p_pack["X"])) > 0 and len(ev_ds) > 0:
            n_adapt_windows = int(len(np.asarray(p_pack["X"])))
            x_train = np.concatenate([x_train, np.asarray(p_pack["X"], dtype=np.float32)], axis=0)
            y_main_train = np.concatenate([y_main_train, np.asarray(p_pack["y_main"], dtype=np.int16)], axis=0)
            y_trans_train = np.concatenate(
                [y_trans_train, _encode_transition_targets(np.asarray(p_pack["y_trans"], dtype=np.int16))],
                axis=0,
            )
            eval_pack = _dataset_to_numpy(ev_ds)

    main_clf = RandomForestClassifier(
        n_estimators=200,
        criterion="gini",
        class_weight="balanced_subsample",
        random_state=cfg.seed,
        n_jobs=-1,
    )
    trans_clf = None
    if cfg.transition_task_enabled:
        trans_clf = RandomForestClassifier(
            n_estimators=200,
            criterion="gini",
            class_weight="balanced_subsample",
            random_state=cfg.seed,
            n_jobs=-1,
        )

    run_dir = _run_root_with_experiment_tag(out_root, cfg) / cfg.protocol / cfg.split_id / cfg.dataset_name / _run_leaf_name(cfg)
    ensure_dir(run_dir)
    results_path = run_dir / "results.json"
    if (run_dir / ".complete").exists() and results_path.exists():
        print(f"[SKIP] run already complete, skipping: {run_dir}", flush=True)
        return json.loads(results_path.read_text(encoding="utf-8"))
    t0 = time.time()
    main_clf.fit(x_train, y_main_train)
    if trans_clf is not None:
        trans_clf.fit(x_train, y_trans_train)
    _buf = io.BytesIO()
    pickle.dump(main_clf, _buf)
    if trans_clf is not None:
        pickle.dump(trans_clf, _buf)
    rf_size_mb = _buf.tell() / 1e6
    del _buf
    _, va_raw = _evaluate_random_forest(main_clf, trans_clf, va_pack)
    t_inf0 = time.perf_counter()
    te_m, te_raw = _evaluate_random_forest(main_clf, trans_clf, eval_pack)
    test_inference_sec = time.perf_counter() - t_inf0
    elapsed = time.time() - t0

    calib = {
        "enabled": False,
        "transition_enabled": False,
        "temperature": 1.0,
        "temperature_transition": 1.0,
        "val_uncalibrated": {"main": {}},
        "test_uncalibrated": {"main": {}},
        "test_calibrated": {"main": {}},
        "note": "temperature scaling not applicable to tree-based models",
    }
    if False:  # RF: temperature scaling on log(predict_proba) is not principled
        v_logits = np.asarray(va_raw.get("ym_logits", np.zeros((0, 5))), dtype=float)
        v_true = np.asarray(va_raw.get("ym_true", []), dtype=int)
        t_logits = np.asarray(te_raw.get("ym_logits", np.zeros((0, 5))), dtype=float)
        t_true = np.asarray(te_raw.get("ym_true", []), dtype=int)
        temp = _fit_temperature(v_logits, v_true, max_iter=cfg.calibration_max_iter, lr=cfg.calibration_lr)
        calib["temperature"] = float(temp)
        calib["val_uncalibrated"]["main"] = _calibration_metrics_from_logits(v_logits, v_true)
        calib["test_uncalibrated"]["main"] = _calibration_metrics_from_logits(t_logits, t_true)
        calib["test_calibrated"]["main"] = _calibration_metrics_from_logits(t_logits / max(temp, 1e-6), t_true)
        if cfg.transition_task_enabled and cfg.transition_calibration_enabled:
            vv_logits = np.asarray(va_raw.get("yt_logits", np.zeros((0, 11))), dtype=float)
            vv_true = np.asarray(va_raw.get("yt_all_true", []), dtype=int)
            tt_logits = np.asarray(te_raw.get("yt_logits", np.zeros((0, 11))), dtype=float)
            tt_true = np.asarray(te_raw.get("yt_all_true", []), dtype=int)
            ttemp = _fit_temperature(vv_logits, vv_true, max_iter=cfg.calibration_max_iter, lr=cfg.calibration_lr)
            calib["temperature_transition"] = float(ttemp)
            calib["val_uncalibrated"]["transition"] = _calibration_metrics_from_logits(vv_logits, vv_true)
            calib["test_uncalibrated"]["transition"] = _calibration_metrics_from_logits(tt_logits, tt_true)
            calib["test_calibrated"]["transition"] = _calibration_metrics_from_logits(tt_logits / max(ttemp, 1e-6), tt_true)

    te_m["main_boundary_stratified"] = _boundary_stratified_report(
        y_true=te_raw["ym_true"],
        y_pred=te_raw["ym_pred"],
        y_trans_true=te_raw["yt_all_true"],
        near_boundary=te_raw["near_boundary"],
        dists=te_raw["dist_boundary"],
    )
    if cfg.transition_task_enabled:
        te_m["onset_raw"] = _onset_metrics(
            y_trans_true=te_raw["yt_all_true"],
            y_trans_pred=te_raw["yt_all_pred"],
            times_sec=te_raw["window_center_time"],
            group_keys=_group_keys_for_onset(te_raw["ym_subjects"], te_raw.get("file_ids")),
            tolerances_ms=(50, 100, 150),
        )
        te_m["onset"] = _onset_metrics(
            y_trans_true=te_raw["yt_all_true"],
            y_trans_pred=te_raw["yt_all_pred"],
            times_sec=te_raw["window_center_time"],
            group_keys=_group_keys_for_onset(te_raw["ym_subjects"], te_raw.get("file_ids")),
            tolerances_ms=(50, 100, 150),
            apply_postprocess_to_pred=cfg.onset_postprocess_enabled,
            onset_min_run_length=cfg.onset_min_run_length,
            onset_merge_gap=cfg.onset_merge_gap,
        )
        te_m["onset_by_subject_raw"] = _onset_metrics_by_subject(
            y_trans_true=te_raw["yt_all_true"],
            y_trans_pred=te_raw["yt_all_pred"],
            times_sec=te_raw["window_center_time"],
            subjects=te_raw["ym_subjects"],
            file_ids=te_raw.get("file_ids"),
            tolerances_ms=(50, 100, 150),
        )
        te_m["onset_by_subject"] = _onset_metrics_by_subject(
            y_trans_true=te_raw["yt_all_true"],
            y_trans_pred=te_raw["yt_all_pred"],
            times_sec=te_raw["window_center_time"],
            subjects=te_raw["ym_subjects"],
            file_ids=te_raw.get("file_ids"),
            tolerances_ms=(50, 100, 150),
            apply_postprocess_to_pred=cfg.onset_postprocess_enabled,
            onset_min_run_length=cfg.onset_min_run_length,
            onset_merge_gap=cfg.onset_merge_gap,
        )
        te_m["transition_group_report"] = _transition_group_report(te_raw["yt_true"], te_raw["yt_pred"])
        te_m["transition_group_confusion"] = _transition_group_confusion(te_raw["yt_true"], te_raw["yt_pred"])
    else:
        te_m["onset_raw"] = {}
        te_m["onset"] = {}
        te_m["onset_by_subject_raw"] = {}
        te_m["onset_by_subject"] = {}
        te_m["transition_group_report"] = {}
        te_m["transition_group_confusion"] = {}

    with (run_dir / "best_model.pkl").open("wb") as f:
        pickle.dump({"main": main_clf, "transition": trans_clf}, f)
    np.save(run_dir / "test_ym_true.npy", np.array(te_raw["ym_true"], dtype=np.int16))
    np.save(run_dir / "test_ym_pred.npy", np.array(te_raw["ym_pred"], dtype=np.int16))
    np.save(run_dir / "test_ym_subject.npy", np.array(te_raw["ym_subjects"], dtype=object))
    np.save(run_dir / "test_yt_all_true.npy", np.array(te_raw["yt_all_true"], dtype=np.int16))
    np.save(run_dir / "test_yt_all_pred.npy", np.array(te_raw["yt_all_pred"], dtype=np.int16))
    np.save(run_dir / "test_window_center_time.npy", np.array(te_raw["window_center_time"], dtype=np.float32))
    np.save(run_dir / "test_window_subject.npy", np.array(te_raw["ym_subjects"], dtype=object))
    np.save(run_dir / "test_window_file_id.npy", np.array(te_raw.get("file_ids", []), dtype=object))

    scaler_root = Path("data/reports/scalers")
    normalize_summary_rel = Path("data/reports/normalize_summary.json")
    if cfg.normalization_tag:
        scaler_root = scaler_root / str(cfg.normalization_tag)
        normalize_summary_rel = Path("data/reports") / f"normalize_summary__{cfg.normalization_tag}.json"
    selected_scaler = scaler_root / f"{branch}_{norm}.json"
    scaler_abs = (Path(__file__).resolve().parents[2] / selected_scaler).resolve()
    normalize_summary_abs = (Path(__file__).resolve().parents[2] / normalize_summary_rel).resolve()
    artifacts = {
        "config_snapshot": {
            "train_config": cfg.__dict__,
            "train_subjects": sorted(train_subjects),
            "val_subjects": sorted(val_subjects),
            "test_subjects": sorted(test_subjects),
            "sensor_preset": cfg.sensor_preset,
            "sensor_columns": list(sensor_columns),
        },
        "split_manifest": {
            "protocol": cfg.protocol,
            "split_id": cfg.split_id,
            "train_subjects": sorted(train_subjects),
            "val_subjects": sorted(val_subjects),
            "test_subjects": sorted(test_subjects),
        },
        "scaler_manifest": {
            "dataset": cfg.dataset_name,
            "candidates": [str(selected_scaler)],
            "selected": str(selected_scaler),
            "selected_exists": bool(scaler_abs.exists()),
            "selected_size_bytes": int(scaler_abs.stat().st_size) if scaler_abs.exists() else None,
            "selected_sha256": _file_sha256(scaler_abs) if scaler_abs.exists() else None,
            "normalize_summary_path": str(normalize_summary_rel),
            "normalize_summary_exists": bool(normalize_summary_abs.exists()),
        },
        "git_manifest": {
            "commit": _git_commit_hash(Path(__file__).resolve().parents[2]),
        },
        "seed_manifest": {
            "seed": int(cfg.seed),
        },
        "preprocess_manifest": _load_json_if_exists(Path(__file__).resolve().parents[2] / "data/reports/clean_summary.json"),
    }
    _atomic_write_json(run_dir / "artifacts.json", artifacts)

    result = {
        "dataset": cfg.dataset_name,
        "model": cfg.model_name,
        "run_name": cfg.run_name,
        "protocol": cfg.protocol,
        "split_id": cfg.split_id,
        "experiment_tag": cfg.experiment_tag,
        "task_mode": "multitask" if cfg.transition_task_enabled else "main_only",
        "n_params": int(_rf_node_count(main_clf) + (_rf_node_count(trans_clf) if trans_clf is not None else 0)),
        "device": "cpu",
        "best_epoch": 1,
        "history": [],
        "main_training": {
            "label_mode": cfg.main_label_mode,
        },
        "transition_training": {
            "enabled": bool(cfg.transition_task_enabled),
            "label_mode": cfg.transition_label_mode,
            "shift_samples": int(cfg.transition_shift_samples),
            "buffer_samples": int(cfg.transition_buffer_samples),
            "class_weight_mode": "balanced_subsample" if cfg.transition_task_enabled else "none",
            "focal_gamma": cfg.transition_focal_gamma,
            "boundary_weight": cfg.transition_boundary_weight,
        },
        "checkpoint_selection": {
            "alpha": cfg.checkpoint_alpha,
            "beta_transition": 0.0,
            "rule": "random_forest_single_fit",
        },
        "dataset_meta": {
            "branch": branch,
            "normalization": norm,
            "window_size": win,
            "stride": stride,
            "experiment_tag": cfg.experiment_tag,
            "task_mode": "multitask" if cfg.transition_task_enabled else "main_only",
            "transition_task_enabled": bool(cfg.transition_task_enabled),
            "main_label_mode": cfg.main_label_mode,
            "sensor_preset": cfg.sensor_preset,
            "sensor_columns": list(sensor_columns),
        },
        "personalization": {
            "enabled": bool(cfg.personalization_duration_sec > 0.0),
            "duration_sec": float(cfg.personalization_duration_sec),
            "epochs": int(cfg.personalization_epochs),
            "lr_scale": float(cfg.personalization_lr_scale),
            "n_adapt_windows": int(n_adapt_windows),
            "n_eval_windows": int(len(te_raw["ym_true"])),
        },
        "runtime": {
            "device": "cpu",
            "train_split_windows": int(len(tr_pack["y_main"])),
            "adapt_windows": int(n_adapt_windows),
            "test_windows": int(len(te_raw["ym_true"])),
            "test_inference_sec": float(test_inference_sec),
            "test_latency_ms_per_window": float((test_inference_sec / max(len(te_raw["ym_true"]), 1)) * 1000.0) if len(te_raw["ym_true"]) else math.nan,
            "test_throughput_windows_per_sec": float(len(te_raw["ym_true"]) / max(test_inference_sec, 1e-12)) if len(te_raw["ym_true"]) else math.nan,
            "rf_model_size_mb": float(rf_size_mb),
        },
        "calibration": calib,
        "test_metrics": te_m,
        "elapsed_sec": elapsed,
    }
    _atomic_write_json(run_dir / "results.json", result)
    (run_dir / ".complete").touch()
    return result


def _one_epoch(
    model: nn.Module,
    loader: DataLoader,
    opt: torch.optim.Optimizer | None,
    crit_main: nn.Module,
    transition_task_enabled: bool,
    trans_class_weights: torch.Tensor | None,
    trans_focal_gamma: float,
    trans_boundary_weight: float,
    device: str,
    lambda_trans: float,
    grad_clip: float,
) -> tuple[dict, dict]:
    is_train = opt is not None
    model.train() if is_train else model.eval()
    ymt, ymp, ytt, ytp = [], [], [], []
    yta, ypa = [], []
    ym_subjects: list[str] = []
    ym_file_ids: list[str] = []
    ym_nb: list[int] = []
    ym_db: list[int] = []
    ym_times: list[float] = []
    ym_logits: list[np.ndarray] = []
    yt_logits: list[np.ndarray] = []
    losses = []
    for b in loader:
        x = b["x"].to(device)
        ym = b["y_main"].to(device)
        yt = b["y_trans"].to(device)
        yt_loss = yt.clone()
        yt_loss[yt_loss < 0] = 10
        near_boundary = b["near_boundary"].to(device)
        with torch.set_grad_enabled(is_train):
            lm, lt = model(x)
            loss_m = crit_main(lm, ym)
            if transition_task_enabled:
                loss_t = _transition_loss(
                    logits=lt,
                    targets=yt_loss,
                    class_weights=trans_class_weights,
                    focal_gamma=trans_focal_gamma,
                    near_boundary=near_boundary,
                    boundary_weight=trans_boundary_weight,
                )
                loss = loss_m + lambda_trans * loss_t
            else:
                loss = loss_m
            if is_train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
        loss_val = float(loss.detach().cpu().item())
        if is_train and not math.isfinite(loss_val):
            raise RuntimeError(f"NaN/Inf loss at training step {len(losses)}: {loss_val}")
        losses.append(loss_val)
        ymt.extend(ym.detach().cpu().tolist())
        ymp.extend(lm.argmax(1).detach().cpu().tolist())
        ym_subjects.extend([str(s) for s in b["subject"]])
        ym_file_ids.extend([str(s) for s in b["file_id"]])
        ym_nb.extend((near_boundary.detach().cpu().numpy() > 0.5).astype(int).tolist())
        ym_db.extend(b["dist_boundary"].detach().cpu().numpy().astype(int).tolist())
        ym_times.extend(b["window_center_time"].detach().cpu().numpy().astype(float).tolist())
        ym_logits.append(lm.detach().cpu().numpy())
        yt_all = yt.detach().cpu().tolist()
        if transition_task_enabled:
            yt_logits.append(lt.detach().cpu().numpy())
            yp_all = _decode_transition_predictions(lt.argmax(1).detach().cpu().numpy().astype(np.int16)).tolist()
        else:
            yp_all = [-100] * len(yt_all)
        yta.extend(yt_all)
        ypa.extend(yp_all)
        m = yt >= 0
        if transition_task_enabled and m.any():
            ytt.extend(yt[m].detach().cpu().tolist())
            ytp.extend(_decode_transition_predictions(lt.argmax(1)[m].detach().cpu().numpy().astype(np.int16)).tolist())

    _n_total = int(len(yta))
    _n_trans = int(len(ytt))
    out = {
        "loss": float(np.mean(losses)) if losses else np.nan,
        "main": classification_metrics(ymt, ymp, n_classes=5) if len(ymt) else {},
        "trans": classification_metrics(ytt, ytp, n_classes=10) if (transition_task_enabled and len(ytt)) else {},
        "trans_window_counts": {"n_total": _n_total, "n_trans": _n_trans, "ratio": _n_trans / _n_total if _n_total else 0.0},
    }
    out["main_subject"] = _subject_f1_summary(ymt, ymp, ym_subjects)
    out["main_boundary_stratified"] = _boundary_stratified_report(
        y_true=ymt,
        y_pred=ymp,
        y_trans_true=yta,
        near_boundary=ym_nb,
        dists=ym_db,
    ) if len(ymt) else {}
    raw = {
        "ym_true": ymt,
        "ym_pred": ymp,
        "yt_true": ytt,
        "yt_pred": ytp,
        "yt_all_true": yta,
        "yt_all_pred": ypa,
        "ym_subjects": ym_subjects,
        "file_ids": ym_file_ids,
        "near_boundary": ym_nb,
        "dist_boundary": ym_db,
        "window_center_time": ym_times,
        "ym_logits": np.concatenate(ym_logits, axis=0) if ym_logits else np.zeros((0, 5), dtype=np.float32),
        "yt_logits": np.concatenate(yt_logits, axis=0) if yt_logits else np.zeros((0, 11), dtype=np.float32),
    }
    return out, raw


def _loader_kwargs(cfg: TrainConfig, device: str, shuffle: bool) -> dict:
    num_workers = max(0, int(cfg.num_workers))
    kwargs = {
        "batch_size": int(cfg.batch_size),
        "shuffle": bool(shuffle),
        "num_workers": num_workers,
        "pin_memory": bool(cfg.pin_memory and str(device).startswith("cuda")),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = bool(cfg.dataloader_persistent_workers)
        kwargs["prefetch_factor"] = max(1, int(cfg.dataloader_prefetch_factor))
    return kwargs


def train_single(
    npz_root: Path,
    out_root: Path,
    train_subjects: set[str],
    val_subjects: set[str],
    test_subjects: set[str],
    cfg: TrainConfig,
) -> dict:
    if str(cfg.model_name).strip().lower() in {"random_forest", "rf"}:
        return _train_single_random_forest(
            npz_root=npz_root,
            out_root=out_root,
            train_subjects=train_subjects,
            val_subjects=val_subjects,
            test_subjects=test_subjects,
            cfg=cfg,
        )
    set_global_seed(cfg.seed)
    ds_root = npz_root / cfg.dataset_name
    if not ds_root.exists():
        raise FileNotFoundError(f"Dataset not found: {ds_root}")

    branch, norm, win, stride = parse_dataset_name(cfg.dataset_name)
    sensor_columns = get_sensor_columns(cfg.sensor_preset)
    model = build_model(cfg.model_name, win_size=win, in_ch=len(sensor_columns))
    device = get_best_device()
    model = model.to(device)

    tr_ds = CamargoNPZDataset(ds_root, train_subjects, transition_label_mode=cfg.transition_label_mode, main_label_mode=cfg.main_label_mode, sensor_preset=cfg.sensor_preset)
    va_ds = CamargoNPZDataset(ds_root, val_subjects, transition_label_mode=cfg.transition_label_mode, main_label_mode=cfg.main_label_mode, sensor_preset=cfg.sensor_preset)
    adapt_max, eval_min = _personalization_time_maps(test_subjects, cfg.personalization_duration_sec)
    te_ds = CamargoNPZDataset(
        ds_root,
        test_subjects,
        transition_label_mode=cfg.transition_label_mode,
        main_label_mode=cfg.main_label_mode,
        sensor_preset=cfg.sensor_preset,
        subject_time_min_exclusive_sec=eval_min if adapt_max else None,
    )
    pe_ds = CamargoNPZDataset(
        ds_root,
        test_subjects,
        transition_label_mode=cfg.transition_label_mode,
        main_label_mode=cfg.main_label_mode,
        sensor_preset=cfg.sensor_preset,
        subject_time_max_sec=adapt_max if adapt_max else None,
    ) if adapt_max else None

    tr_ld = DataLoader(tr_ds, **_loader_kwargs(cfg, device, shuffle=True))
    va_ld = DataLoader(va_ds, **_loader_kwargs(cfg, device, shuffle=False))
    te_ld = DataLoader(te_ds, **_loader_kwargs(cfg, device, shuffle=False))
    pe_ld = DataLoader(pe_ds, **_loader_kwargs(cfg, device, shuffle=True)) if pe_ds is not None and len(pe_ds) > 0 and len(te_ds) > 0 else None

    _main_w = _build_main_class_weights(tr_ds, cfg.main_class_weight_mode)
    if _main_w is not None:
        _main_w = _main_w.to(device)
    crit_main = nn.CrossEntropyLoss(weight=_main_w)
    trans_class_weights = _build_transition_class_weights(tr_ds, cfg.transition_class_weight_mode) if cfg.transition_task_enabled else None
    if trans_class_weights is not None:
        trans_class_weights = trans_class_weights.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=cfg.lr_scheduler_patience, factor=0.5, min_lr=cfg.lr_scheduler_min_lr)

    run_dir = _run_root_with_experiment_tag(out_root, cfg) / cfg.protocol / cfg.split_id / cfg.dataset_name / _run_leaf_name(cfg)
    ensure_dir(run_dir)
    results_path = run_dir / "results.json"
    if (run_dir / ".complete").exists() and results_path.exists():
        print(f"[SKIP] run already complete, skipping: {run_dir}", flush=True)
        return json.loads(results_path.read_text(encoding="utf-8"))

    best = -1.0
    best_state = None
    best_epoch = 0
    patience = 0
    history = []
    t0 = time.time()
    best_val_raw = None
    for ep in range(1, cfg.epochs + 1):
        tr_m, _ = _one_epoch(
            model,
            tr_ld,
            opt,
            crit_main,
            cfg.transition_task_enabled,
            trans_class_weights,
            cfg.transition_focal_gamma,
            cfg.transition_boundary_weight,
            device,
            cfg.lambda_trans,
            cfg.grad_clip,
        )
        va_m, va_raw = _one_epoch(
            model,
            va_ld,
            None,
            crit_main,
            cfg.transition_task_enabled,
            trans_class_weights,
            cfg.transition_focal_gamma,
            cfg.transition_boundary_weight,
            device,
            cfg.lambda_trans,
            cfg.grad_clip,
        )
        va_sub = va_m.get("main_subject", {})
        mean_f1 = float(va_sub.get("mean", np.nan))
        std_f1 = float(va_sub.get("std", np.nan))
        trans_macro_f1 = float(va_m.get("trans", {}).get("macro_f1", np.nan)) if cfg.transition_task_enabled else float("nan")
        transition_bonus = float(cfg.checkpoint_transition_beta) * trans_macro_f1 if np.isfinite(trans_macro_f1) else 0.0
        if np.isfinite(mean_f1):
            score = mean_f1 - float(cfg.checkpoint_alpha) * (std_f1 if np.isfinite(std_f1) else 0.0) + transition_bonus
        else:
            score = float(va_m["main"]["macro_f1"]) + transition_bonus
        sch.step(score)
        history.append(
            {
                "epoch": ep,
                "train_loss": tr_m["loss"],
                "val_loss": va_m["loss"],
                "val_main_macro_f1": float(va_m["main"].get("macro_f1", np.nan)),
                "val_trans_macro_f1": trans_macro_f1,
                "val_subject_mean_f1": mean_f1,
                "val_subject_std_f1": std_f1,
                "checkpoint_transition_bonus": float(transition_bonus),
                "checkpoint_score": float(score),
            }
        )
        print(
            (
                f"[EPOCH {ep:03d}/{cfg.epochs:03d}] "
                f"train_loss={tr_m['loss']:.4f} "
                f"val_loss={va_m['loss']:.4f} "
                f"val_macro_f1={float(va_m['main'].get('macro_f1', np.nan)):.4f} "
                f"val_trans_f1={trans_macro_f1:.4f} "
                f"val_subject_mean_f1={mean_f1:.4f} "
                f"checkpoint_score={float(score):.4f}"
            ),
            flush=True,
        )
        if score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = ep
            best_val_raw = va_raw
            patience = 0
            print(f"[BEST] epoch={ep} checkpoint_score={float(score):.4f}", flush=True)
        else:
            patience += 1
            print(f"[PATIENCE] {patience}/{cfg.early_stop_patience}", flush=True)
        if patience >= cfg.early_stop_patience:
            print(f"[EARLY STOP] epoch={ep}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        warnings.warn(
            "best_state is None — all epochs produced invalid scores; using last epoch weights.",
            RuntimeWarning,
            stacklevel=2,
        )

    n_adapt_windows = len(pe_ds) if pe_ds is not None else 0
    if pe_ld is not None:
        opt_p = torch.optim.AdamW(
            model.parameters(),
            lr=max(float(cfg.lr) * float(cfg.personalization_lr_scale), 1e-6),
            weight_decay=cfg.weight_decay,
        )
        for _ in range(max(1, int(cfg.personalization_epochs))):
            _one_epoch(
                model,
                pe_ld,
                opt_p,
                crit_main,
                cfg.transition_task_enabled,
                trans_class_weights,
                cfg.transition_focal_gamma,
                cfg.transition_boundary_weight,
                device,
                cfg.lambda_trans,
                cfg.grad_clip,
            )

    t_inf0 = time.perf_counter()
    te_m, te_raw = _one_epoch(
        model,
        te_ld,
        None,
        crit_main,
        cfg.transition_task_enabled,
        trans_class_weights,
        cfg.transition_focal_gamma,
        cfg.transition_boundary_weight,
        device,
        cfg.lambda_trans,
        cfg.grad_clip,
    )
    test_inference_sec = time.perf_counter() - t_inf0
    elapsed = time.time() - t0

    # calibration: fit temperature on validation logits, report calibrated/uncalibrated metrics on test
    calib = {
        "enabled": bool(cfg.calibration_enabled),
        "transition_enabled": bool(cfg.transition_task_enabled and cfg.transition_calibration_enabled),
        "temperature": 1.0,
        "temperature_transition": 1.0,
        "val_uncalibrated": {"main": {}},
        "test_uncalibrated": {"main": {}},
        "test_calibrated": {"main": {}},
    }
    if cfg.calibration_enabled and best_val_raw is not None:
        v_logits = np.asarray(best_val_raw.get("ym_logits", np.zeros((0, 5))), dtype=float)
        v_true = np.asarray(best_val_raw.get("ym_true", []), dtype=int)
        t_logits = np.asarray(te_raw.get("ym_logits", np.zeros((0, 5))), dtype=float)
        t_true = np.asarray(te_raw.get("ym_true", []), dtype=int)
        temp = _fit_temperature(v_logits, v_true, max_iter=cfg.calibration_max_iter, lr=cfg.calibration_lr)
        calib["temperature"] = float(temp)
        calib["val_uncalibrated"]["main"] = _calibration_metrics_from_logits(v_logits, v_true)
        calib["test_uncalibrated"]["main"] = _calibration_metrics_from_logits(t_logits, t_true)
        calib["test_calibrated"]["main"] = _calibration_metrics_from_logits(t_logits / max(temp, 1e-6), t_true)

        if cfg.transition_task_enabled and cfg.transition_calibration_enabled:
            vv_logits = np.asarray(best_val_raw.get("yt_logits", np.zeros((0, 11))), dtype=float)
            vv_true = _encode_transition_targets(np.asarray(best_val_raw.get("yt_all_true", []), dtype=int))
            tt_logits = np.asarray(te_raw.get("yt_logits", np.zeros((0, 11))), dtype=float)
            tt_true = _encode_transition_targets(np.asarray(te_raw.get("yt_all_true", []), dtype=int))
            ttemp = _fit_temperature(vv_logits, vv_true, max_iter=cfg.calibration_max_iter, lr=cfg.calibration_lr)
            calib["temperature_transition"] = float(ttemp)
            calib["val_uncalibrated"]["transition"] = _calibration_metrics_from_logits(vv_logits, vv_true)
            calib["test_uncalibrated"]["transition"] = _calibration_metrics_from_logits(tt_logits, tt_true)
            calib["test_calibrated"]["transition"] = _calibration_metrics_from_logits(tt_logits / max(ttemp, 1e-6), tt_true)

    # boundary-aware metrics
    te_m["main_boundary_stratified"] = _boundary_stratified_report(
        y_true=te_raw["ym_true"],
        y_pred=te_raw["ym_pred"],
        y_trans_true=te_raw["yt_all_true"],
        near_boundary=te_raw["near_boundary"],
        dists=te_raw["dist_boundary"],
    )

    # onset / timing (transition head)
    if cfg.transition_task_enabled:
        te_m["onset_raw"] = _onset_metrics(
            y_trans_true=te_raw["yt_all_true"],
            y_trans_pred=te_raw["yt_all_pred"],
            times_sec=te_raw["window_center_time"],
            group_keys=_group_keys_for_onset(te_raw["ym_subjects"], te_raw.get("file_ids")),
            tolerances_ms=(50, 100, 150),
        )
        te_m["onset"] = _onset_metrics(
            y_trans_true=te_raw["yt_all_true"],
            y_trans_pred=te_raw["yt_all_pred"],
            times_sec=te_raw["window_center_time"],
            group_keys=_group_keys_for_onset(te_raw["ym_subjects"], te_raw.get("file_ids")),
            tolerances_ms=(50, 100, 150),
            apply_postprocess_to_pred=cfg.onset_postprocess_enabled,
            onset_min_run_length=cfg.onset_min_run_length,
            onset_merge_gap=cfg.onset_merge_gap,
        )
        te_m["onset_by_subject_raw"] = _onset_metrics_by_subject(
            y_trans_true=te_raw["yt_all_true"],
            y_trans_pred=te_raw["yt_all_pred"],
            times_sec=te_raw["window_center_time"],
            subjects=te_raw["ym_subjects"],
            file_ids=te_raw.get("file_ids"),
            tolerances_ms=(50, 100, 150),
        )
        te_m["onset_by_subject"] = _onset_metrics_by_subject(
            y_trans_true=te_raw["yt_all_true"],
            y_trans_pred=te_raw["yt_all_pred"],
            times_sec=te_raw["window_center_time"],
            subjects=te_raw["ym_subjects"],
            file_ids=te_raw.get("file_ids"),
            tolerances_ms=(50, 100, 150),
            apply_postprocess_to_pred=cfg.onset_postprocess_enabled,
            onset_min_run_length=cfg.onset_min_run_length,
            onset_merge_gap=cfg.onset_merge_gap,
        )
        te_m["transition_group_report"] = _transition_group_report(te_raw["yt_true"], te_raw["yt_pred"])
        te_m["transition_group_confusion"] = _transition_group_confusion(te_raw["yt_true"], te_raw["yt_pred"])
    else:
        te_m["onset_raw"] = {}
        te_m["onset"] = {}
        te_m["onset_by_subject_raw"] = {}
        te_m["onset_by_subject"] = {}
        te_m["transition_group_report"] = {}
        te_m["transition_group_confusion"] = {}

    torch.save(model.state_dict(), run_dir / "best_model.pt")
    np.save(run_dir / "test_ym_true.npy", np.array(te_raw["ym_true"], dtype=np.int16))
    np.save(run_dir / "test_ym_pred.npy", np.array(te_raw["ym_pred"], dtype=np.int16))
    np.save(run_dir / "test_ym_subject.npy", np.array(te_raw["ym_subjects"], dtype=object))
    np.save(run_dir / "test_yt_all_true.npy", np.array(te_raw["yt_all_true"], dtype=np.int16))
    np.save(run_dir / "test_yt_all_pred.npy", np.array(te_raw["yt_all_pred"], dtype=np.int16))
    np.save(run_dir / "test_window_center_time.npy", np.array(te_raw["window_center_time"], dtype=np.float32))
    np.save(run_dir / "test_window_subject.npy", np.array(te_raw["ym_subjects"], dtype=object))
    np.save(run_dir / "test_window_file_id.npy", np.array(te_raw.get("file_ids", []), dtype=object))

    # artifact manifests
    scaler_root = Path("data/reports/scalers")
    normalize_summary_rel = Path("data/reports/normalize_summary.json")
    if cfg.normalization_tag:
        scaler_root = scaler_root / str(cfg.normalization_tag)
        normalize_summary_rel = Path("data/reports") / f"normalize_summary__{cfg.normalization_tag}.json"
    selected_scaler = scaler_root / f"{branch}_{norm}.json"
    scaler_candidates = [selected_scaler]
    scaler_abs = (Path(__file__).resolve().parents[2] / selected_scaler).resolve()
    normalize_summary_abs = (Path(__file__).resolve().parents[2] / normalize_summary_rel).resolve()
    artifacts = {
        "config_snapshot": {
            "train_config": cfg.__dict__,
            "train_subjects": sorted(train_subjects),
            "val_subjects": sorted(val_subjects),
            "test_subjects": sorted(test_subjects),
            "sensor_preset": cfg.sensor_preset,
            "sensor_columns": list(sensor_columns),
        },
        "split_manifest": {
            "protocol": cfg.protocol,
            "split_id": cfg.split_id,
            "train_subjects": sorted(train_subjects),
            "val_subjects": sorted(val_subjects),
            "test_subjects": sorted(test_subjects),
        },
        "scaler_manifest": {
            "dataset": cfg.dataset_name,
            "candidates": [str(p) for p in scaler_candidates],
            "selected": str(selected_scaler),
            "selected_exists": bool(scaler_abs.exists()),
            "selected_size_bytes": int(scaler_abs.stat().st_size) if scaler_abs.exists() else None,
            "selected_sha256": _file_sha256(scaler_abs) if scaler_abs.exists() else None,
            "normalize_summary_path": str(normalize_summary_rel),
            "normalize_summary_exists": bool(normalize_summary_abs.exists()),
        },
        "git_manifest": {
            "commit": _git_commit_hash(Path(__file__).resolve().parents[2]),
        },
        "seed_manifest": {
            "seed": int(cfg.seed),
        },
        "preprocess_manifest": _load_json_if_exists(Path(__file__).resolve().parents[2] / "data/reports/clean_summary.json"),
    }
    _atomic_write_json(run_dir / "artifacts.json", artifacts)

    result = {
        "dataset": cfg.dataset_name,
        "model": cfg.model_name,
        "run_name": cfg.run_name,
        "protocol": cfg.protocol,
        "split_id": cfg.split_id,
        "experiment_tag": cfg.experiment_tag,
        "task_mode": "multitask" if cfg.transition_task_enabled else "main_only",
        "n_params": count_params(model),
        "device": device,
        "best_epoch": best_epoch,
        "history": history,
        "main_training": {
            "label_mode": cfg.main_label_mode,
        },
        "transition_training": {
            "enabled": bool(cfg.transition_task_enabled),
            "label_mode": cfg.transition_label_mode,
            "shift_samples": int(cfg.transition_shift_samples),
            "buffer_samples": int(cfg.transition_buffer_samples),
            "class_weight_mode": cfg.transition_class_weight_mode if cfg.transition_task_enabled else "none",
            "focal_gamma": cfg.transition_focal_gamma,
            "boundary_weight": cfg.transition_boundary_weight,
        },
        "onset_evaluation": {
            "postprocess_enabled": bool(cfg.onset_postprocess_enabled),
            "min_run_length": int(cfg.onset_min_run_length),
            "merge_gap": int(cfg.onset_merge_gap),
        },
        "checkpoint_selection": {
            "alpha": cfg.checkpoint_alpha,
            "beta_transition": cfg.checkpoint_transition_beta,
            "rule": "mean_subject_f1_minus_alpha_std_plus_beta_transition_macro_f1",
        },
        "dataset_meta": {
            "branch": branch,
            "normalization": norm,
            "window_size": win,
            "stride": stride,
            "experiment_tag": cfg.experiment_tag,
            "task_mode": "multitask" if cfg.transition_task_enabled else "main_only",
            "transition_task_enabled": bool(cfg.transition_task_enabled),
            "main_label_mode": cfg.main_label_mode,
            "sensor_preset": cfg.sensor_preset,
            "sensor_columns": list(sensor_columns),
        },
        "personalization": {
            "enabled": bool(cfg.personalization_duration_sec > 0.0),
            "duration_sec": float(cfg.personalization_duration_sec),
            "epochs": int(cfg.personalization_epochs),
            "lr_scale": float(cfg.personalization_lr_scale),
            "n_adapt_windows": int(n_adapt_windows),
            "n_eval_windows": int(len(te_raw["ym_true"])),
        },
        "runtime": {
            "device": device,
            "train_split_windows": int(len(tr_ds)),
            "adapt_windows": int(n_adapt_windows),
            "test_windows": int(len(te_raw["ym_true"])),
            "test_inference_sec": float(test_inference_sec),
            "test_latency_ms_per_window": float((test_inference_sec / max(len(te_raw["ym_true"]), 1)) * 1000.0) if len(te_raw["ym_true"]) else math.nan,
            "test_throughput_windows_per_sec": float(len(te_raw["ym_true"]) / max(test_inference_sec, 1e-12)) if len(te_raw["ym_true"]) else math.nan,
        },
        "calibration": calib,
        "test_metrics": te_m,
        "elapsed_sec": elapsed,
    }
    _atomic_write_json(run_dir / "results.json", result)
    (run_dir / ".complete").touch()
    return result
