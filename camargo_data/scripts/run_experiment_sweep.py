#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


BOOL_FLAG_MAP: dict[str, tuple[str, str]] = {
    "transition_calibration_enabled": ("--transition-calibration-enabled", "--no-transition-calibration"),
    "split_aware_normalization_enabled": ("--split-aware-normalization", "--no-split-aware-normalization"),
    "transition_task_enabled": ("--transition-task-enabled", "--no-transition-task"),
    "onset_postprocess_enabled": ("--onset-postprocess-enabled", "--no-onset-postprocess"),
    "dataloader_persistent_workers": ("--dataloader-persistent-workers", "--no-dataloader-persistent-workers"),
    "pin_memory": ("--pin-memory", "--no-pin-memory"),
}

RESERVED_RUN_KEYS = {"name", "enabled", "notes"}


def _expand_matrix(matrix: dict) -> list[dict]:
    if not matrix:
        return []
    if not isinstance(matrix, dict):
        raise ValueError("matrix must be a JSON object")
    keys: list[str] = []
    values: list[list] = []
    for key, opts in matrix.items():
        if not isinstance(opts, list) or not opts:
            raise ValueError(f"matrix field '{key}' must be a non-empty list")
        keys.append(str(key))
        values.append(list(opts))
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def _collect_runs(payload: dict) -> list[dict]:
    defaults = payload.get("defaults", {})
    if defaults is None:
        defaults = {}
    if not isinstance(defaults, dict):
        raise ValueError("defaults must be a JSON object")

    runs: list[dict] = []
    for generated in _expand_matrix(payload.get("matrix", {})):
        runs.append({**defaults, **generated})

    explicit_runs = payload.get("runs", [])
    if explicit_runs is None:
        explicit_runs = []
    if not isinstance(explicit_runs, list):
        raise ValueError("runs must be a JSON array")
    for rec in explicit_runs:
        if not isinstance(rec, dict):
            raise ValueError("each runs[] item must be a JSON object")
        runs.append({**defaults, **rec})

    runs = [r for r in runs if bool(r.get("enabled", True))]
    if not runs:
        raise ValueError("manifest must define at least one enabled run via matrix or runs")

    # Tag each run with its 1-based position in the full unfiltered list so that
    # model-filter splits (rf vs dl) use non-overlapping run_NNN names.
    for i, r in enumerate(runs, start=1):
        r["_orig_index"] = i

    return runs


def _cli_args_from_run(run_cfg: dict) -> list[str]:
    args: list[str] = []
    for key in sorted(run_cfg):
        if key in RESERVED_RUN_KEYS:
            if key == "name" and run_cfg.get(key) is not None:
                args.extend(["--run-name", str(run_cfg[key])])
            continue
        value = run_cfg[key]
        if value is None:
            continue
        if key in BOOL_FLAG_MAP:
            on_flag, off_flag = BOOL_FLAG_MAP[key]
            args.append(on_flag if bool(value) else off_flag)
            continue
        if isinstance(value, bool):
            raise ValueError(f"unsupported boolean manifest field without explicit flag mapping: {key}")
        if isinstance(value, (list, dict)):
            raise ValueError(f"manifest field '{key}' must be scalar when used in a run")
        args.extend([f"--{key.replace('_', '-')}", str(value)])
    return args


def _default_plan_path(manifest_path: Path) -> Path:
    root = Path(__file__).resolve().parents[1]
    return root / "runs" / "_sweeps" / f"{manifest_path.stem}__plan.json"


def _copy_tree_incremental(src: Path, dst: Path) -> None:
    """Copy src into dst, skipping files that already match by size and mtime."""
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.rglob("*"):
        rel = p.relative_to(src)
        target = dst / rel
        if p.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            same = (
                target.exists()
                and target.stat().st_size == p.stat().st_size
                and target.stat().st_mtime >= p.stat().st_mtime
            )
        except OSError:
            same = False
        if not same:
            shutil.copy2(p, target)


_RF_MODELS: frozenset[str] = frozenset({"random_forest", "rf"})


def _apply_model_filter(runs: list[dict], model_filter: str) -> list[dict]:
    if model_filter == "all":
        return runs
    if model_filter == "rf":
        return [r for r in runs if str(r.get("model", "")).lower() in _RF_MODELS]
    if model_filter == "dl":
        return [r for r in runs if str(r.get("model", "")).lower() not in _RF_MODELS]
    raise ValueError(f"Unknown model_filter: {model_filter}")


def _validate_leakage_policy(run_cfg: dict) -> None:
    protocol = str(run_cfg.get("protocol", "fixed")).strip().lower()
    split_aware = run_cfg.get("split_aware_normalization_enabled", None)
    if split_aware is not False:
        return
    if protocol != "fixed":
        raise ValueError(
            f"{run_cfg.get('name') or run_cfg.get('model') or 'run'}: "
            f"protocol={protocol} cannot use split_aware_normalization_enabled=false"
        )
    preset = str(run_cfg.get("fixed_split_preset", "14_4_4")).strip().lower()
    if preset != "14_4_4":
        raise ValueError(
            f"{run_cfg.get('name') or run_cfg.get('model') or 'run'}: "
            f"fixed_split_preset={preset} cannot use split_aware_normalization_enabled=false"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a manifest-defined experiment sweep over train_one_model.py")
    ap.add_argument("--manifest", required=True, help="Path to JSON sweep manifest")
    ap.add_argument("--dry-run", action="store_true", help="Only materialize and print planned commands")
    ap.add_argument("--max-runs", type=int, default=None, help="Optional cap for planned/executed runs")
    ap.add_argument("--plan-out", default=None, help="Optional output JSON path for the resolved sweep plan")
    ap.add_argument(
        "--sync-runs-to",
        default=None,
        help="Optional directory to incrementally mirror local runs/ after each executed run",
    )
    ap.add_argument(
        "--model-filter", choices=["all", "rf", "dl"], default="all",
        help="rf=only random_forest, dl=no random_forest, all=no filter (default)"
    )
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    manifest_path = Path(args.manifest).resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    runs = _collect_runs(payload)
    runs = _apply_model_filter(runs, args.model_filter)
    if not runs:
        print(f"[SWEEP] model-filter='{args.model_filter}': 0 matching run — nothing to do.", flush=True)
        sys.exit(0)
    if args.max_runs is not None:
        runs = runs[: max(0, int(args.max_runs))]

    train_script = root / "scripts" / "train_one_model.py"
    sync_runs_to = Path(args.sync_runs_to).expanduser().resolve() if args.sync_runs_to else None
    plans: list[dict] = []
    for i, run_cfg in enumerate(runs, start=1):
        # Use original index from unfiltered list so RF (run_001-004) and DL
        # (run_005-020) write to non-overlapping directories.
        orig_idx = run_cfg.pop("_orig_index", i)
        name = str(run_cfg.get("name") or f"run_{orig_idx:03d}")
        effective_run_cfg = {**run_cfg, "name": name}
        _validate_leakage_policy(effective_run_cfg)
        cmd = [sys.executable, "-u", str(train_script), *_cli_args_from_run(effective_run_cfg)]
        plans.append(
            {
                "index": i,
                "name": name,
                "command": cmd,
                "config": {k: v for k, v in effective_run_cfg.items() if k not in RESERVED_RUN_KEYS},
            }
        )

    executed = 0
    for plan in plans:
        if args.dry_run:
            continue
        print(
            f"[SWEEP RUN {plan['index']:03d}/{len(plans):03d}] {plan['name']} :: {' '.join(plan['command'])}",
            flush=True,
        )
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        try:
            subprocess.run(plan["command"], cwd=root, check=True, env=env)
            executed += 1
        except subprocess.CalledProcessError as exc:
            print(
                f"[SWEEP ERROR] run {plan['index']:03d}/{len(plans):03d} failed (exit {exc.returncode}), continuing: {plan['name']}",
                flush=True,
            )
        finally:
            if sync_runs_to is not None:
                print(f"[SWEEP SYNC] mirroring runs/ -> {sync_runs_to}", flush=True)
                _copy_tree_incremental(root / "runs", sync_runs_to)

    failed = len(plans) - executed if not args.dry_run else 0

    out_path = Path(args.plan_out).resolve() if args.plan_out else _default_plan_path(manifest_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "manifest": str(manifest_path),
        "dry_run": bool(args.dry_run),
        "n_runs": len(plans),
        "executed": executed,
        "failed": failed,
        "cwd": str(root),
        "plans": plans,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if sync_runs_to is not None and not args.dry_run:
        _copy_tree_incremental(root / "runs", sync_runs_to)
    summary["plan_out"] = str(out_path)
    print(json.dumps(summary, indent=2))

    if failed > 0:
        print(
            f"[SWEEP] {failed}/{len(plans)} run başarısız oldu — yukarıdaki [SWEEP ERROR] satırlarına bak.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
