from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _load_results(runs_root: Path) -> list[dict]:
    out = []
    for p in sorted(runs_root.rglob("results.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


def make_paper_outputs(runs_root: Path, analysis_dir: Path) -> dict:
    analysis_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = analysis_dir / "figures"
    tab_dir = analysis_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    all_runs = analysis_dir / "all_runs.csv"
    if all_runs.exists():
        df = pd.read_csv(all_runs)
    else:
        rows = []
        for r in _load_results(runs_root):
            tm = r.get("test_metrics", {})
            rows.append(
                {
                    "protocol": r.get("protocol", "fixed"),
                    "dataset": r.get("dataset"),
                    "split_id": r.get("split_id", "fixed"),
                    "model": r.get("model"),
                    "main_macro_f1": tm.get("main", {}).get("macro_f1"),
                    "main_bal_acc": tm.get("main", {}).get("balanced_accuracy"),
                    "main_mcc": tm.get("main", {}).get("mcc"),
                }
            )
        df = pd.DataFrame(rows)

    outputs: dict[str, str] = {}

    if not df.empty:
        def _ci95(x: pd.Series) -> tuple[float, float]:
            arr = x.dropna().to_numpy(dtype=float)
            if len(arr) == 0:
                return (float("nan"), float("nan"))
            return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))

        model_cmp = (
            df.groupby("model", dropna=True)["main_macro_f1"]
            .agg(["count", "mean", "std", "median", "min", "max"])
            .reset_index()
            .sort_values("mean", ascending=False)
        )
        ci = df.groupby("model", dropna=True)["main_macro_f1"].apply(_ci95)
        model_cmp["ci95_low"] = model_cmp["model"].map(lambda m: ci.get(m, (float("nan"), float("nan")))[0])
        model_cmp["ci95_high"] = model_cmp["model"].map(lambda m: ci.get(m, (float("nan"), float("nan")))[1])
        p = tab_dir / "model_comparison.csv"
        model_cmp.to_csv(p, index=False)
        outputs["model_comparison_csv"] = str(p)

        plt.figure(figsize=(8, 4))
        ax = sns.barplot(data=model_cmp, x="model", y="mean", color="#4C78A8")
        y = model_cmp["mean"].to_numpy(dtype=float)
        lo = model_cmp["ci95_low"].to_numpy(dtype=float)
        hi = model_cmp["ci95_high"].to_numpy(dtype=float)
        yerr = np.vstack([np.clip(y - lo, 0.0, None), np.clip(hi - y, 0.0, None)])
        ax.errorbar(np.arange(len(model_cmp)), y, yerr=yerr, fmt="none", ecolor="black", capsize=3, lw=1)
        plt.xticks(rotation=30, ha="right")
        plt.ylabel("Macro F1 (mean)")
        plt.title("Model Comparison")
        plt.tight_layout()
        p = fig_dir / "model_comparison.png"
        plt.savefig(p, dpi=160)
        plt.close()
        outputs["model_comparison_png"] = str(p)

        loso = df[df["protocol"] == "loso"].copy()
        if not loso.empty:
            loso_tab = (
                loso.groupby(["dataset", "model"], dropna=True)["main_macro_f1"]
                .agg(["count", "mean", "std", "median", "min", "max"])
                .reset_index()
                .sort_values(["dataset", "mean"], ascending=[True, False])
            )
            p = tab_dir / "loso_summary.csv"
            loso_tab.to_csv(p, index=False)
            outputs["loso_summary_csv"] = str(p)

    # Per-subject boxplots
    subj_rows = []
    trans_cm = np.zeros((10, 10), dtype=float)
    trans_group_cm = np.zeros((3, 3), dtype=float)
    trans_group_names: list[str] | None = None
    boundary_rows = []
    distance_rows = []
    for r in _load_results(runs_root):
        tm = r.get("test_metrics", {})
        ms = tm.get("main_subject", {}).get("per_subject", {})
        for sid, score in ms.items():
            subj_rows.append(
                {
                    "protocol": r.get("protocol", "fixed"),
                    "dataset": r.get("dataset"),
                    "model": r.get("model"),
                    "subject": sid,
                    "main_macro_f1": float(score),
                }
            )

        cm = tm.get("trans", {}).get("confusion_matrix")
        if isinstance(cm, list):
            arr = np.asarray(cm, dtype=float)
            if arr.shape == (10, 10):
                trans_cm += arr

        group_block = tm.get("transition_group_confusion", {})
        gcm = group_block.get("confusion_matrix")
        names = group_block.get("group_names")
        if trans_group_names is None and isinstance(names, list) and len(names) == 3:
            trans_group_names = [str(v) for v in names]
        if isinstance(gcm, list):
            arrg = np.asarray(gcm, dtype=float)
            if arrg.shape == (3, 3):
                trans_group_cm += arrg

        b = tm.get("main_boundary_stratified", {})
        for split_name in ["near_boundary", "far_boundary", "transition_windows", "steady_windows"]:
            if split_name in b:
                boundary_rows.append(
                    {
                        "protocol": r.get("protocol", "fixed"),
                        "dataset": r.get("dataset"),
                        "model": r.get("model"),
                        "split": split_name,
                        "macro_f1": b[split_name].get("macro_f1"),
                        "balanced_accuracy": b[split_name].get("balanced_accuracy"),
                        "mcc": b[split_name].get("mcc"),
                    }
                )
        db = b.get("distance_buckets", {}) if isinstance(b, dict) else {}
        if isinstance(db, dict):
            for bucket, m in db.items():
                distance_rows.append(
                    {
                        "protocol": r.get("protocol", "fixed"),
                        "dataset": r.get("dataset"),
                        "model": r.get("model"),
                        "bucket": str(bucket),
                        "macro_f1": m.get("macro_f1") if isinstance(m, dict) else np.nan,
                        "balanced_accuracy": m.get("balanced_accuracy") if isinstance(m, dict) else np.nan,
                        "mcc": m.get("mcc") if isinstance(m, dict) else np.nan,
                    }
                )

    if subj_rows:
        sdf = pd.DataFrame(subj_rows)
        p = tab_dir / "per_subject_scores.csv"
        sdf.to_csv(p, index=False)
        outputs["per_subject_scores_csv"] = str(p)

        plt.figure(figsize=(10, 4))
        sns.boxplot(data=sdf, x="model", y="main_macro_f1")
        plt.xticks(rotation=35, ha="right")
        plt.title("Per-Subject Macro F1 Distribution")
        plt.tight_layout()
        p = fig_dir / "per_subject_boxplot.png"
        plt.savefig(p, dpi=160)
        plt.close()
        outputs["per_subject_boxplot_png"] = str(p)

    if np.sum(trans_cm) > 0:
        cmn = trans_cm / np.clip(trans_cm.sum(axis=1, keepdims=True), 1.0, None)
        p = tab_dir / "transition_confusion_matrix.csv"
        pd.DataFrame(cmn).to_csv(p, index=False)
        outputs["transition_confusion_csv"] = str(p)

        plt.figure(figsize=(7, 6))
        sns.heatmap(cmn, cmap="mako", vmin=0.0, vmax=1.0)
        plt.title("Transition Confusion (Normalized)")
        plt.xlabel("Pred")
        plt.ylabel("True")
        plt.tight_layout()
        p = fig_dir / "transition_confusion.png"
        plt.savefig(p, dpi=160)
        plt.close()
        outputs["transition_confusion_png"] = str(p)

    if np.sum(trans_group_cm) > 0:
        gcmn = trans_group_cm / np.clip(trans_group_cm.sum(axis=1, keepdims=True), 1.0, None)
        group_names = trans_group_names or ["level", "ramp", "stair"]
        p = tab_dir / "transition_group_confusion_matrix.csv"
        pd.DataFrame(gcmn, index=group_names, columns=group_names).to_csv(p)
        outputs["transition_group_confusion_csv"] = str(p)

        plt.figure(figsize=(5, 4))
        sns.heatmap(gcmn, cmap="mako", vmin=0.0, vmax=1.0, xticklabels=group_names, yticklabels=group_names)
        plt.title("Transition Group Confusion")
        plt.xlabel("Pred")
        plt.ylabel("True")
        plt.tight_layout()
        p = fig_dir / "transition_group_confusion.png"
        plt.savefig(p, dpi=160)
        plt.close()
        outputs["transition_group_confusion_png"] = str(p)

    if boundary_rows:
        bdf = pd.DataFrame(boundary_rows)
        bsum = (
            bdf.groupby(["split"], dropna=True)["macro_f1"]
            .agg(["count", "mean", "std", "median", "min", "max"])
            .reset_index()
        )
        bci = bdf.groupby(["split"], dropna=True)["macro_f1"].apply(
            lambda x: (float(np.percentile(x.dropna(), 2.5)), float(np.percentile(x.dropna(), 97.5)))
            if len(x.dropna())
            else (float("nan"), float("nan"))
        )
        bsum["ci95_low"] = bsum["split"].map(lambda s: bci.get(s, (float("nan"), float("nan")))[0])
        bsum["ci95_high"] = bsum["split"].map(lambda s: bci.get(s, (float("nan"), float("nan")))[1])
        p = tab_dir / "boundary_aware_performance.csv"
        bsum.to_csv(p, index=False)
        outputs["boundary_aware_performance_csv"] = str(p)

        plt.figure(figsize=(9, 4))
        ax = sns.barplot(data=bsum, x="split", y="mean", errorbar=None)
        y = bsum["mean"].to_numpy(dtype=float)
        lo = bsum["ci95_low"].to_numpy(dtype=float)
        hi = bsum["ci95_high"].to_numpy(dtype=float)
        yerr = np.vstack([np.clip(y - lo, 0.0, None), np.clip(hi - y, 0.0, None)])
        ax.errorbar(np.arange(len(bsum)), y, yerr=yerr, fmt="none", ecolor="black", capsize=3, lw=1)
        plt.title("Boundary-Aware Performance")
        plt.tight_layout()
        p = fig_dir / "boundary_aware_performance.png"
        plt.savefig(p, dpi=160)
        plt.close()
        outputs["boundary_aware_performance_png"] = str(p)

    if distance_rows:
        ddf = pd.DataFrame(distance_rows)
        dsum = (
            ddf.groupby(["bucket"], dropna=True)["macro_f1"]
            .agg(["count", "mean", "std", "median", "min", "max"])
            .reset_index()
        )
        dci = ddf.groupby(["bucket"], dropna=True)["macro_f1"].apply(
            lambda x: (float(np.percentile(x.dropna(), 2.5)), float(np.percentile(x.dropna(), 97.5)))
            if len(x.dropna())
            else (float("nan"), float("nan"))
        )
        dsum["ci95_low"] = dsum["bucket"].map(lambda s: dci.get(s, (float("nan"), float("nan")))[0])
        dsum["ci95_high"] = dsum["bucket"].map(lambda s: dci.get(s, (float("nan"), float("nan")))[1])
        p = tab_dir / "distance_stratified_performance.csv"
        dsum.to_csv(p, index=False)
        outputs["distance_stratified_performance_csv"] = str(p)

        plt.figure(figsize=(9, 4))
        ax = sns.barplot(data=dsum, x="bucket", y="mean", errorbar=None)
        y = dsum["mean"].to_numpy(dtype=float)
        lo = dsum["ci95_low"].to_numpy(dtype=float)
        hi = dsum["ci95_high"].to_numpy(dtype=float)
        yerr = np.vstack([np.clip(y - lo, 0.0, None), np.clip(hi - y, 0.0, None)])
        ax.errorbar(np.arange(len(dsum)), y, yerr=yerr, fmt="none", ecolor="black", capsize=3, lw=1)
        plt.title("Distance-Stratified Performance")
        plt.tight_layout()
        p = fig_dir / "distance_stratified_performance.png"
        plt.savefig(p, dpi=160)
        plt.close()
        outputs["distance_stratified_performance_png"] = str(p)

    return outputs
