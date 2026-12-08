from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


def _load_json_if_exists(path: Path) -> dict | None:
    try:
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def bootstrap_ci(values: list[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 42) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": math.nan, "low": math.nan, "high": math.nan}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        s = rng.choice(arr, size=len(arr), replace=True)
        means.append(float(np.mean(s)))
    return {
        "mean": float(np.mean(arr)),
        "low": float(np.percentile(means, 100 * alpha / 2)),
        "high": float(np.percentile(means, 100 * (1 - alpha / 2))),
    }


def wilcoxon_paired(a: list[float], b: list[float]) -> dict[str, float]:
    if len(a) < 3 or len(b) < 3:
        return {"statistic": math.nan, "p_value": math.nan}
    try:
        stat, p = scipy_stats.wilcoxon(a, b)
        return {"statistic": float(stat), "p_value": float(p)}
    except Exception:
        return {"statistic": math.nan, "p_value": math.nan}


def mcnemar_test(y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray) -> dict[str, float]:
    ca = y_pred_a == y_true
    cb = y_pred_b == y_true
    b01 = int(((~ca) & cb).sum())
    b10 = int((ca & (~cb)).sum())
    if (b01 + b10) == 0:
        return {"chi2": 0.0, "p_value": 1.0, "b01": b01, "b10": b10}
    chi2 = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
    p = float(1 - scipy_stats.chi2.cdf(chi2, df=1))
    return {"chi2": float(chi2), "p_value": p, "b01": b01, "b10": b10}


def _run_key(row: dict) -> tuple[str, str, str, str, str]:
    return (
        str(row.get("protocol", "fixed")),
        str(row.get("dataset", "")),
        str(row.get("comparison_group", "{}")),
        str(row.get("split_id", "fixed")),
        str(row.get("model", "")),
    )


def _subject_scores_for_run(results_path: Path) -> dict[str, float]:
    try:
        raw = json.loads(results_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    ms = raw.get("test_metrics", {}).get("main_subject", {}).get("per_subject", {})
    out: dict[str, float] = {}
    for k, v in ms.items():
        try:
            out[str(k)] = float(v)
        except Exception:
            continue
    return out


def _onset_f1_for_run(results_path: Path, tol_ms: str = "100") -> float:
    try:
        raw = json.loads(results_path.read_text(encoding="utf-8"))
    except Exception:
        return math.nan
    onset = raw.get("test_metrics", {}).get("onset", {}).get("tolerance", {})
    rec = onset.get(str(tol_ms), {}) if isinstance(onset, dict) else {}
    try:
        return float(rec.get("f1", math.nan))
    except Exception:
        return math.nan


def _onset_subject_scores_for_run(results_path: Path, tol_ms: str = "100") -> dict[str, float]:
    try:
        raw = json.loads(results_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    per = raw.get("test_metrics", {}).get("onset_by_subject", {})
    out: dict[str, float] = {}
    if not isinstance(per, dict):
        return out
    for sid, rec in per.items():
        try:
            f1 = float(rec.get("tolerance", {}).get(str(tol_ms), {}).get("f1", math.nan))
        except Exception:
            f1 = math.nan
        if np.isfinite(f1):
            out[str(sid)] = f1
    return out


def _extract_onset_events(
    y_trans: np.ndarray,
    times: np.ndarray,
    subjects: np.ndarray,
    file_ids: np.ndarray | None = None,
) -> list[tuple[str, float, int]]:
    events: list[tuple[str, float, int]] = []
    prev = -100
    prev_key = None
    if file_ids is None or len(file_ids) != len(subjects):
        keys = subjects.astype(str).tolist()
    else:
        keys = [f"{str(sid)}::{str(fid)}" for sid, fid in zip(subjects.astype(str).tolist(), file_ids.astype(str).tolist())]
    for yt, t, key in zip(y_trans.tolist(), times.tolist(), keys):
        if key != prev_key:
            prev = -100
            prev_key = key
        if int(yt) >= 0 and prev < 0:
            events.append((str(key), float(t), int(yt)))
        prev = int(yt)
    return events


def _event_timing_mae_for_run(results_path: Path, tol_ms: int = 100) -> float:
    try:
        raw = json.loads(results_path.read_text(encoding="utf-8"))
    except Exception:
        raw = {}
    onset_tol = raw.get("test_metrics", {}).get("onset", {}).get("tolerance", {}) if isinstance(raw, dict) else {}
    rec = onset_tol.get(str(tol_ms), {}) if isinstance(onset_tol, dict) else {}
    try:
        matched = int(rec.get("matched_event_count", rec.get("tp", 0)))
    except Exception:
        matched = 0
    try:
        timing = float(rec.get("timing_mae_ms", math.nan))
    except Exception:
        timing = math.nan
    if matched > 0 and np.isfinite(timing):
        return timing

    p = results_path.parent
    yt_p = p / "test_yt_all_true.npy"
    yp_p = p / "test_yt_all_pred.npy"
    tt_p = p / "test_window_center_time.npy"
    ss_p = p / "test_window_subject.npy"
    ff_p = p / "test_window_file_id.npy"
    if not (yt_p.exists() and yp_p.exists() and tt_p.exists() and ss_p.exists()):
        return math.nan
    try:
        yt = np.load(yt_p)
        yp = np.load(yp_p)
        ts = np.load(tt_p)
        ss = np.load(ss_p, allow_pickle=True)
        ff = np.load(ff_p, allow_pickle=True) if ff_p.exists() else None
    except Exception:
        return math.nan
    if not (len(yt) == len(yp) == len(ts) == len(ss)):
        return math.nan

    gt = _extract_onset_events(np.asarray(yt, dtype=int), np.asarray(ts, dtype=float), np.asarray(ss, dtype=object), None if ff is None else np.asarray(ff, dtype=object))
    pr = _extract_onset_events(np.asarray(yp, dtype=int), np.asarray(ts, dtype=float), np.asarray(ss, dtype=object), None if ff is None else np.asarray(ff, dtype=object))
    if not gt or not pr:
        return math.nan
    used: set[int] = set()
    delays: list[float] = []
    for sid, gt_t, gt_c in gt:
        best_j = None
        best_dt = None
        for j, (psid, pr_t, pr_c) in enumerate(pr):
            if j in used:
                continue
            if sid != psid or gt_c != pr_c:
                continue
            dt = abs((pr_t - gt_t) * 1000.0)
            if dt <= tol_ms and (best_dt is None or dt < best_dt):
                best_dt = dt
                best_j = j
        if best_j is not None and best_dt is not None:
            used.add(best_j)
            delays.append(float(best_dt))
    return float(np.mean(delays)) if delays else math.nan


def _gyro_bias_protocol_for_run(results_path: Path) -> str | None:
    try:
        raw = json.loads(results_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    proto = raw.get("artifacts", {}).get("preprocess_manifest", {}).get("gyro_bias", {}).get("protocol")
    if proto is None:
        # artifacts.json ayrı dosyada tutuluyor olabilir
        ap = results_path.parent / "artifacts.json"
        try:
            a = json.loads(ap.read_text(encoding="utf-8"))
            proto = a.get("preprocess_manifest", {}).get("gyro_bias", {}).get("protocol")
        except Exception:
            return None
    return str(proto) if proto is not None else None


def _distance_bucket_scores_for_run(results_path: Path) -> dict[str, float]:
    try:
        raw = json.loads(results_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    db = raw.get("test_metrics", {}).get("main_boundary_stratified", {}).get("distance_buckets", {})
    out: dict[str, float] = {}
    if not isinstance(db, dict):
        return out
    for k, v in db.items():
        if not isinstance(v, dict):
            continue
        try:
            f1 = float(v.get("macro_f1", math.nan))
        except Exception:
            f1 = math.nan
        if np.isfinite(f1):
            out[str(k)] = f1
    return out


def _scalarize(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except Exception:
        return str(value)


def _run_metadata(results_path: Path, raw: dict) -> dict[str, object]:
    artifacts = _load_json_if_exists(results_path.parent / "artifacts.json") or {}
    cfg = artifacts.get("config_snapshot", {}).get("train_config", {}) if isinstance(artifacts, dict) else {}
    dataset_meta = raw.get("dataset_meta", {}) if isinstance(raw.get("dataset_meta", {}), dict) else {}
    main_training = raw.get("main_training", {}) if isinstance(raw.get("main_training", {}), dict) else {}
    transition_training = raw.get("transition_training", {}) if isinstance(raw.get("transition_training", {}), dict) else {}
    personalization = raw.get("personalization", {}) if isinstance(raw.get("personalization", {}), dict) else {}
    calibration = raw.get("calibration", {}) if isinstance(raw.get("calibration", {}), dict) else {}
    runtime = raw.get("runtime", {}) if isinstance(raw.get("runtime", {}), dict) else {}

    main_label_mode = main_training.get("label_mode") or cfg.get("main_label_mode") or dataset_meta.get("main_label_mode") or "center"
    transition_label_mode = transition_training.get("label_mode") or cfg.get("transition_label_mode") or "center"
    sensor_preset = dataset_meta.get("sensor_preset") or cfg.get("sensor_preset") or "all"
    feature_representation = dataset_meta.get("feature_representation")
    classical_classifier = dataset_meta.get("classical_classifier")
    personalization_enabled = personalization.get("enabled")
    personalization_duration_sec = personalization.get("duration_sec")
    transition_calibration_enabled = calibration.get("transition_enabled")
    normalization_tag = cfg.get("normalization_tag")
    experiment_tag = raw.get("experiment_tag") or cfg.get("experiment_tag")
    transition_task_enabled = transition_training.get("enabled")
    if transition_task_enabled is None:
        transition_task_enabled = dataset_meta.get("transition_task_enabled")
    if transition_task_enabled is None:
        transition_task_enabled = cfg.get("transition_task_enabled")
    if transition_task_enabled is None:
        transition_task_enabled = True
    task_mode = raw.get("task_mode") or ("multitask" if bool(transition_task_enabled) else "main_only")

    if isinstance(cfg, dict) and cfg:
        comparison_cfg = {
            str(k): _scalarize(v)
            for k, v in cfg.items()
            if str(k) not in {"model_name", "dataset_name", "protocol", "split_id"}
        }
    else:
        comparison_cfg = {
            "main_label_mode": _scalarize(main_label_mode),
            "transition_label_mode": _scalarize(transition_label_mode),
            "sensor_preset": _scalarize(sensor_preset),
            "feature_representation": _scalarize(feature_representation),
            "classical_classifier": _scalarize(classical_classifier),
            "personalization_duration_sec": _scalarize(personalization_duration_sec),
            "transition_calibration_enabled": _scalarize(transition_calibration_enabled),
            "normalization_tag": _scalarize(normalization_tag),
            "experiment_tag": _scalarize(experiment_tag),
            "transition_task_enabled": _scalarize(transition_task_enabled),
            "task_mode": _scalarize(task_mode),
        }

    return {
        "main_label_mode": str(main_label_mode) if main_label_mode is not None else None,
        "transition_label_mode": str(transition_label_mode) if transition_label_mode is not None else None,
        "sensor_preset": str(sensor_preset) if sensor_preset is not None else None,
        "feature_representation": str(feature_representation) if feature_representation is not None else None,
        "classical_classifier": str(classical_classifier) if classical_classifier is not None else None,
        "personalization_enabled": personalization_enabled,
        "personalization_duration_sec": personalization_duration_sec,
        "transition_calibration_enabled": transition_calibration_enabled,
        "normalization_tag": str(normalization_tag) if normalization_tag is not None else None,
        "experiment_tag": str(experiment_tag) if experiment_tag is not None else None,
        "transition_task_enabled": transition_task_enabled,
        "task_mode": str(task_mode) if task_mode is not None else None,
        "comparison_group": json.dumps(comparison_cfg, sort_keys=True, ensure_ascii=False),
    }


def analyze_runs(runs_root: Path, out_dir: Path, fail_on_empty: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for rp in sorted(runs_root.rglob("results.json")):
        try:
            raw = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            continue
        tm = raw.get("test_metrics", {})
        main = tm.get("main", {})
        trans = tm.get("trans", {})
        main_sub = tm.get("main_subject", {})
        meta = _run_metadata(rp, raw)
        runtime = raw.get("runtime", {}) if isinstance(raw.get("runtime", {}), dict) else {}
        rows.append(
            {
                "protocol": raw.get("protocol", "fixed"),
                "dataset": raw.get("dataset"),
                "split_id": raw.get("split_id", "fixed"),
                "model": raw.get("model"),
                "n_params": raw.get("n_params"),
                "best_epoch": raw.get("best_epoch"),
                "main_macro_f1": main.get("macro_f1"),
                "main_acc": main.get("accuracy"),
                "main_bal_acc": main.get("balanced_accuracy"),
                "main_mcc": main.get("mcc"),
                "main_kappa": main.get("kappa"),
                "main_subject_mean_f1": main_sub.get("mean"),
                "main_subject_std_f1": main_sub.get("std"),
                "main_subject_median_f1": main_sub.get("median"),
                "main_subject_best_f1": main_sub.get("best"),
                "main_subject_worst_f1": main_sub.get("worst"),
                "trans_macro_f1": trans.get("macro_f1"),
                "calib_test_main_nll": raw.get("calibration", {}).get("test_calibrated", {}).get("main", {}).get("nll"),
                "calib_test_main_ece": raw.get("calibration", {}).get("test_calibrated", {}).get("main", {}).get("ece"),
                "calib_test_main_brier": raw.get("calibration", {}).get("test_calibrated", {}).get("main", {}).get("brier"),
                "elapsed_sec": raw.get("elapsed_sec"),
                "runtime_device": runtime.get("device") or raw.get("device"),
                "runtime_test_windows": runtime.get("test_windows"),
                "runtime_test_inference_sec": runtime.get("test_inference_sec"),
                "runtime_test_latency_ms_per_window": runtime.get("test_latency_ms_per_window"),
                "runtime_test_throughput_windows_per_sec": runtime.get("test_throughput_windows_per_sec"),
                "results_path": str(rp),
                **meta,
            }
        )

    if fail_on_empty and not rows:
        raise RuntimeError(f"No results.json files found under runs root: {runs_root}")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "all_runs.csv", index=False)

    metadata_group_cols = [
        "protocol",
        "dataset",
        "model",
        "main_label_mode",
        "transition_label_mode",
        "sensor_preset",
        "feature_representation",
        "classical_classifier",
        "personalization_enabled",
        "personalization_duration_sec",
        "transition_calibration_enabled",
        "normalization_tag",
        "experiment_tag",
        "transition_task_enabled",
        "task_mode",
    ]
    if not df.empty:
        meta_summary = (
            df.groupby(metadata_group_cols, dropna=False)["main_macro_f1"]
            .agg(["count", "mean", "std", "median", "min", "max"])
            .reset_index()
        )
    else:
        meta_summary = pd.DataFrame(columns=[*metadata_group_cols, "count", "mean", "std", "median", "min", "max"])
    meta_summary.to_csv(out_dir / "metadata_slice_summary.csv", index=False)

    # paired Wilcoxon on fold-level (protocol, dataset, split_id)
    wilcoxon_fold_rows = []
    if not df.empty:
        table = {_run_key(r): r for r in rows}
        models = sorted(df["model"].dropna().unique().tolist())
        protocols = sorted(df["protocol"].dropna().unique().tolist())
        datasets = sorted(df["dataset"].dropna().unique().tolist())
        groups = sorted(df["comparison_group"].dropna().unique().tolist())
        split_ids = sorted(df["split_id"].dropna().unique().tolist())
        fold_metrics = [
            "main_macro_f1",
            "main_bal_acc",
            "main_mcc",
            "calib_test_main_nll",
            "calib_test_main_ece",
            "calib_test_main_brier",
        ]
        for metric in fold_metrics:
            for a, b in itertools.combinations(models, 2):
                sa, sb = [], []
                for pr in protocols:
                    for ds in datasets:
                        for cg in groups:
                            for sp in split_ids:
                                ra = table.get((pr, ds, cg, sp, a))
                                rb = table.get((pr, ds, cg, sp, b))
                                if ra and rb:
                                    try:
                                        va = float(ra.get(metric))
                                        vb = float(rb.get(metric))
                                    except Exception:
                                        continue
                                    if np.isfinite(va) and np.isfinite(vb):
                                        sa.append(va)
                                        sb.append(vb)
                w = wilcoxon_paired(sa, sb)
                wilcoxon_fold_rows.append(
                    {
                        "model_a": a,
                        "model_b": b,
                        "unit": "fold",
                        "metric": metric,
                        "n_pairs": len(sa),
                        "mean_a": float(np.nanmean(sa)) if sa else math.nan,
                        "mean_b": float(np.nanmean(sb)) if sb else math.nan,
                        **w,
                    }
                )

    # paired Wilcoxon on subject-level values
    wilcoxon_subject_rows = []
    if not df.empty:
        models = sorted(df["model"].dropna().unique().tolist())
        protocols = sorted(df["protocol"].dropna().unique().tolist())
        datasets = sorted(df["dataset"].dropna().unique().tolist())
        groups = sorted(df["comparison_group"].dropna().unique().tolist())
        split_ids = sorted(df["split_id"].dropna().unique().tolist())

        row_lookup = {_run_key(r): r for r in rows}
        for a, b in itertools.combinations(models, 2):
            sa: list[float] = []
            sb: list[float] = []
            for pr in protocols:
                for ds in datasets:
                    for cg in groups:
                        for sp in split_ids:
                            ra = row_lookup.get((pr, ds, cg, sp, a))
                            rb = row_lookup.get((pr, ds, cg, sp, b))
                            if not (ra and rb):
                                continue
                            sa_sub = _subject_scores_for_run(Path(str(ra["results_path"])))
                            sb_sub = _subject_scores_for_run(Path(str(rb["results_path"])))
                            common = sorted(set(sa_sub).intersection(sb_sub))
                            for sid in common:
                                sa.append(float(sa_sub[sid]))
                                sb.append(float(sb_sub[sid]))
            w = wilcoxon_paired(sa, sb)
            wilcoxon_subject_rows.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "unit": "subject",
                    "metric": "main_macro_f1",
                    "n_pairs": len(sa),
                    "mean_a": float(np.nanmean(sa)) if sa else math.nan,
                    "mean_b": float(np.nanmean(sb)) if sb else math.nan,
                    **w,
                }
            )

    pd.DataFrame(wilcoxon_fold_rows + wilcoxon_subject_rows).to_csv(out_dir / "wilcoxon_pairwise.csv", index=False)

    bootstrap_rows = []
    if not df.empty:
        for _, r in df.iterrows():
            rp = Path(str(r["results_path"]))
            ss = _subject_scores_for_run(rp)
            vals = [float(v) for v in ss.values() if np.isfinite(float(v))]
            ci = bootstrap_ci(vals) if vals else {"mean": math.nan, "low": math.nan, "high": math.nan}
            bootstrap_rows.append(
                {
                    "protocol": r.get("protocol"),
                    "dataset": r.get("dataset"),
                    "split_id": r.get("split_id"),
                    "model": r.get("model"),
                    "unit": "subject",
                    "n": len(vals),
                    "metric": "main_macro_f1",
                    "mean": ci["mean"],
                    "ci_low": ci["low"],
                    "ci_high": ci["high"],
                }
            )
        # fold-level bootstrap CI (unit-of-analysis: fold)
        for (pr, ds, cg, model), g in df.groupby(["protocol", "dataset", "comparison_group", "model"], dropna=False):
            vals = [float(v) for v in g["main_macro_f1"].tolist() if np.isfinite(float(v))]
            ci = bootstrap_ci(vals) if vals else {"mean": math.nan, "low": math.nan, "high": math.nan}
            bootstrap_rows.append(
                {
                    "protocol": pr,
                    "dataset": ds,
                    "split_id": "all",
                    "comparison_group": cg,
                    "model": model,
                    "unit": "fold",
                    "n": len(vals),
                    "metric": "main_macro_f1",
                    "mean": ci["mean"],
                    "ci_low": ci["low"],
                    "ci_high": ci["high"],
                }
            )
    pd.DataFrame(bootstrap_rows).to_csv(out_dir / "bootstrap_subject_ci.csv", index=False)

    mcnemar_rows = []
    if not df.empty:
        protocols = sorted(df["protocol"].dropna().unique().tolist())
        for pr in protocols:
            pr_df = df[df["protocol"] == pr]
            datasets = sorted(pr_df["dataset"].dropna().unique().tolist())
            for ds in datasets:
                dsd = pr_df[pr_df["dataset"] == ds]
                groups = sorted(dsd["comparison_group"].dropna().unique().tolist())
                split_ids = sorted(dsd["split_id"].dropna().unique().tolist())
                for cg in groups:
                    for sp in split_ids:
                        fold_df = dsd[(dsd["split_id"] == sp) & (dsd["comparison_group"] == cg)]
                        models = sorted(fold_df["model"].dropna().unique().tolist())
                        for a, b in itertools.combinations(models, 2):
                            ra = fold_df[fold_df["model"] == a].iloc[0].to_dict()
                            rb = fold_df[fold_df["model"] == b].iloc[0].to_dict()
                            pa = Path(str(ra["results_path"])).parent
                            pb = Path(str(rb["results_path"])).parent
                            yta = pa / "test_ym_true.npy"
                            ypa = pa / "test_ym_pred.npy"
                            ysa = pa / "test_ym_subject.npy"
                            ytb = pb / "test_ym_true.npy"
                            ypb = pb / "test_ym_pred.npy"
                            ysb = pb / "test_ym_subject.npy"
                            if not (yta.exists() and ypa.exists() and ytb.exists() and ypb.exists() and ysa.exists() and ysb.exists()):
                                continue
                            ta = np.load(yta)
                            pa_ = np.load(ypa)
                            sa = np.load(ysa, allow_pickle=True)
                            tb = np.load(ytb)
                            pb_ = np.load(ypb)
                            sb = np.load(ysb, allow_pickle=True)
                            if len(ta) != len(tb) or len(sa) != len(sb):
                                continue
                            if not np.array_equal(ta, tb):
                                continue
                            if not np.array_equal(sa.astype(str), sb.astype(str)):
                                continue
                            m = mcnemar_test(ta, pa_, pb_)
                            mcnemar_rows.append(
                                {
                                    "protocol": pr,
                                    "dataset": ds,
                                    "comparison_group": cg,
                                    "split_id": sp,
                                    "model_a": a,
                                    "model_b": b,
                                    "unit": "paired_predictions",
                                    **m,
                                }
                            )

    pd.DataFrame(mcnemar_rows).to_csv(out_dir / "mcnemar_pairwise.csv", index=False)

    # onset significance: fold-level + subject-level paired Wilcoxon on onset F1 @ tolerance 100ms
    onset_rows = []
    if not df.empty:
        table = {_run_key(r): r for r in rows}
        models = sorted(df["model"].dropna().unique().tolist())
        protocols = sorted(df["protocol"].dropna().unique().tolist())
        datasets = sorted(df["dataset"].dropna().unique().tolist())
        groups = sorted(df["comparison_group"].dropna().unique().tolist())
        split_ids = sorted(df["split_id"].dropna().unique().tolist())
        for a, b in itertools.combinations(models, 2):
            sa, sb = [], []
            for pr in protocols:
                for ds in datasets:
                    for cg in groups:
                        for sp in split_ids:
                            ra = table.get((pr, ds, cg, sp, a))
                            rb = table.get((pr, ds, cg, sp, b))
                            if not (ra and rb):
                                continue
                            fa = _onset_f1_for_run(Path(str(ra["results_path"])), tol_ms="100")
                            fb = _onset_f1_for_run(Path(str(rb["results_path"])), tol_ms="100")
                            if np.isfinite(fa) and np.isfinite(fb):
                                sa.append(float(fa))
                                sb.append(float(fb))
            w = wilcoxon_paired(sa, sb)
            onset_rows.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "unit": "fold",
                    "metric": "onset_f1_tol100ms",
                    "n_pairs": len(sa),
                    "mean_a": float(np.nanmean(sa)) if sa else math.nan,
                    "mean_b": float(np.nanmean(sb)) if sb else math.nan,
                    **w,
                }
            )

            sa_sub: list[float] = []
            sb_sub: list[float] = []
            for pr in protocols:
                for ds in datasets:
                    for cg in groups:
                        for sp in split_ids:
                            ra = table.get((pr, ds, cg, sp, a))
                            rb = table.get((pr, ds, cg, sp, b))
                            if not (ra and rb):
                                continue
                            pa = _onset_subject_scores_for_run(Path(str(ra["results_path"])), tol_ms="100")
                            pb = _onset_subject_scores_for_run(Path(str(rb["results_path"])), tol_ms="100")
                            common = sorted(set(pa).intersection(pb))
                            for sid in common:
                                sa_sub.append(float(pa[sid]))
                                sb_sub.append(float(pb[sid]))
            w_sub = wilcoxon_paired(sa_sub, sb_sub)
            onset_rows.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "unit": "subject",
                    "metric": "onset_f1_tol100ms",
                    "n_pairs": len(sa_sub),
                    "mean_a": float(np.nanmean(sa_sub)) if sa_sub else math.nan,
                    "mean_b": float(np.nanmean(sb_sub)) if sb_sub else math.nan,
                    **w_sub,
                }
            )
    pd.DataFrame(onset_rows).to_csv(out_dir / "onset_wilcoxon_pairwise.csv", index=False)

    # event-level timing MAE significance (paired, fold-level)
    onset_timing_rows = []
    if not df.empty:
        table = {_run_key(r): r for r in rows}
        models = sorted(df["model"].dropna().unique().tolist())
        protocols = sorted(df["protocol"].dropna().unique().tolist())
        datasets = sorted(df["dataset"].dropna().unique().tolist())
        groups = sorted(df["comparison_group"].dropna().unique().tolist())
        split_ids = sorted(df["split_id"].dropna().unique().tolist())
        for a, b in itertools.combinations(models, 2):
            sa, sb = [], []
            for pr in protocols:
                for ds in datasets:
                    for cg in groups:
                        for sp in split_ids:
                            ra = table.get((pr, ds, cg, sp, a))
                            rb = table.get((pr, ds, cg, sp, b))
                            if not (ra and rb):
                                continue
                            ma = _event_timing_mae_for_run(Path(str(ra["results_path"])), tol_ms=100)
                            mb = _event_timing_mae_for_run(Path(str(rb["results_path"])), tol_ms=100)
                            if np.isfinite(ma) and np.isfinite(mb):
                                sa.append(float(ma))
                                sb.append(float(mb))
            w = wilcoxon_paired(sa, sb)
            onset_timing_rows.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "unit": "fold",
                    "metric": "onset_timing_mae_ms_tol100",
                    "n_pairs": len(sa),
                    "mean_a": float(np.nanmean(sa)) if sa else math.nan,
                    "mean_b": float(np.nanmean(sb)) if sb else math.nan,
                    **w,
                }
            )
    pd.DataFrame(onset_timing_rows).to_csv(out_dir / "onset_timing_wilcoxon_pairwise.csv", index=False)

    # distance-bucket paired significance (macro-f1, fold-level)
    distance_rows = []
    if not df.empty:
        table = {_run_key(r): r for r in rows}
        models = sorted(df["model"].dropna().unique().tolist())
        protocols = sorted(df["protocol"].dropna().unique().tolist())
        datasets = sorted(df["dataset"].dropna().unique().tolist())
        groups = sorted(df["comparison_group"].dropna().unique().tolist())
        split_ids = sorted(df["split_id"].dropna().unique().tolist())
        for a, b in itertools.combinations(models, 2):
            bucket_pairs: dict[str, tuple[list[float], list[float]]] = {}
            for pr in protocols:
                for ds in datasets:
                    for cg in groups:
                        for sp in split_ids:
                            ra = table.get((pr, ds, cg, sp, a))
                            rb = table.get((pr, ds, cg, sp, b))
                            if not (ra and rb):
                                continue
                            da = _distance_bucket_scores_for_run(Path(str(ra["results_path"])))
                            dbb = _distance_bucket_scores_for_run(Path(str(rb["results_path"])))
                            for bk in sorted(set(da).intersection(dbb)):
                                sa, sb = bucket_pairs.setdefault(bk, ([], []))
                                sa.append(float(da[bk]))
                                sb.append(float(dbb[bk]))
            for bk, (sa, sb) in bucket_pairs.items():
                w = wilcoxon_paired(sa, sb)
                distance_rows.append(
                    {
                        "model_a": a,
                        "model_b": b,
                        "unit": "fold",
                        "metric": "distance_bucket_macro_f1",
                        "bucket": bk,
                        "n_pairs": len(sa),
                        "mean_a": float(np.nanmean(sa)) if sa else math.nan,
                        "mean_b": float(np.nanmean(sb)) if sb else math.nan,
                        **w,
                    }
                )
    pd.DataFrame(distance_rows).to_csv(out_dir / "distance_bucket_wilcoxon_pairwise.csv", index=False)

    # gyro-bias protocol ablation summary (benchmark_safe vs adaptation_like)
    gyro_rows = []
    if not df.empty:
        for _, r in df.iterrows():
            rp = Path(str(r["results_path"]))
            proto = _gyro_bias_protocol_for_run(rp)
            if proto is None:
                continue
            try:
                val = float(r.get("main_macro_f1"))
            except Exception:
                continue
            if not np.isfinite(val):
                continue
            gyro_rows.append(
                {
                    "protocol": r.get("protocol"),
                    "dataset": r.get("dataset"),
                    "comparison_group": r.get("comparison_group"),
                    "split_id": r.get("split_id"),
                    "model": r.get("model"),
                    "gyro_bias_protocol": str(proto),
                    "main_macro_f1": val,
                }
            )
    gdf = pd.DataFrame(gyro_rows)
    if not gdf.empty:
        gsum = (
            gdf.groupby(["dataset", "model", "gyro_bias_protocol"], dropna=True)["main_macro_f1"]
            .agg(["count", "mean", "std", "median", "min", "max"])
            .reset_index()
        )
    else:
        gsum = pd.DataFrame(columns=["dataset", "model", "gyro_bias_protocol", "count", "mean", "std", "median", "min", "max"])
    gsum.to_csv(out_dir / "gyro_bias_ablation.csv", index=False)

    gyro_sig_rows = []
    if not gdf.empty:
        for (ds, model, cg), gg in gdf.groupby(["dataset", "model", "comparison_group"], dropna=False):
            safe = gg[gg["gyro_bias_protocol"].astype(str) == "benchmark_safe"]
            adap = gg[gg["gyro_bias_protocol"].astype(str) == "adaptation_like"]
            if safe.empty or adap.empty:
                continue
            safe_map = {(str(r["protocol"]), str(r["split_id"])): float(r["main_macro_f1"]) for _, r in safe.iterrows()}
            adap_map = {(str(r["protocol"]), str(r["split_id"])): float(r["main_macro_f1"]) for _, r in adap.iterrows()}
            common = sorted(set(safe_map).intersection(adap_map))
            sa = [safe_map[k] for k in common if np.isfinite(safe_map[k]) and np.isfinite(adap_map[k])]
            sb = [adap_map[k] for k in common if np.isfinite(safe_map[k]) and np.isfinite(adap_map[k])]
            w = wilcoxon_paired(sa, sb)
            gyro_sig_rows.append(
                {
                    "dataset": ds,
                    "model": model,
                    "comparison_group": cg,
                    "protocol_a": "benchmark_safe",
                    "protocol_b": "adaptation_like",
                    "unit": "fold",
                    "metric": "main_macro_f1",
                    "n_pairs": len(sa),
                    "mean_a": float(np.nanmean(sa)) if sa else math.nan,
                    "mean_b": float(np.nanmean(sb)) if sb else math.nan,
                    **w,
                }
            )
    pd.DataFrame(
        gyro_sig_rows,
        columns=[
            "dataset",
            "model",
            "protocol_a",
            "protocol_b",
            "unit",
            "metric",
            "n_pairs",
            "mean_a",
            "mean_b",
            "statistic",
            "p_value",
        ],
    ).to_csv(out_dir / "gyro_bias_wilcoxon_pairwise.csv", index=False)

    summary = {
        "records": int(len(df)),
        "datasets": sorted(df["dataset"].dropna().unique().tolist()) if not df.empty else [],
        "models": sorted(df["model"].dropna().unique().tolist()) if not df.empty else [],
        "diagnostics": {
            "wilcoxon_rows": int(len(wilcoxon_fold_rows) + len(wilcoxon_subject_rows)),
            "mcnemar_rows": int(len(mcnemar_rows)),
            "bootstrap_rows": int(len(bootstrap_rows)),
            "onset_rows": int(len(onset_rows)),
            "onset_timing_rows": int(len(onset_timing_rows)),
            "gyro_ablation_rows": int(len(gyro_rows)),
            "gyro_wilcoxon_rows": int(len(gyro_sig_rows)),
            "metadata_slice_rows": int(len(meta_summary)),
        },
        "method_notes": [
            "onset_timing_wilcoxon uses window-center event proxy; interpret with annotation granularity.",
            "gyro_bias_wilcoxon requires paired benchmark_safe/adaptation_like runs for same dataset/model/split.",
            "bootstrap_subject_ci.csv contains both subject and fold units (see 'unit' column).",
        ],
        "outputs": {
            "all_runs_csv": str(out_dir / "all_runs.csv"),
            "metadata_slice_summary_csv": str(out_dir / "metadata_slice_summary.csv"),
            "wilcoxon_csv": str(out_dir / "wilcoxon_pairwise.csv"),
            "mcnemar_csv": str(out_dir / "mcnemar_pairwise.csv"),
            "bootstrap_subject_ci_csv": str(out_dir / "bootstrap_subject_ci.csv"),
            "onset_wilcoxon_csv": str(out_dir / "onset_wilcoxon_pairwise.csv"),
            "onset_timing_wilcoxon_csv": str(out_dir / "onset_timing_wilcoxon_pairwise.csv"),
            "distance_bucket_wilcoxon_csv": str(out_dir / "distance_bucket_wilcoxon_pairwise.csv"),
            "gyro_bias_ablation_csv": str(out_dir / "gyro_bias_ablation.csv"),
            "gyro_bias_wilcoxon_csv": str(out_dir / "gyro_bias_wilcoxon_pairwise.csv"),
        },
    }
    (out_dir / "analysis_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
