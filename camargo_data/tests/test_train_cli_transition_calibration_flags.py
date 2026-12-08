from __future__ import annotations

import argparse


def test_transition_calibration_flag_parser_defaults_to_none() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transition-calibration-enabled", dest="transition_calibration_enabled", action="store_true")
    ap.add_argument("--no-transition-calibration", dest="transition_calibration_enabled", action="store_false")
    ap.set_defaults(transition_calibration_enabled=None)
    args = ap.parse_args([])
    assert args.transition_calibration_enabled is None


def test_transition_calibration_flag_parser_enable_disable() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transition-calibration-enabled", dest="transition_calibration_enabled", action="store_true")
    ap.add_argument("--no-transition-calibration", dest="transition_calibration_enabled", action="store_false")
    ap.set_defaults(transition_calibration_enabled=None)
    a1 = ap.parse_args(["--transition-calibration-enabled"])
    a2 = ap.parse_args(["--no-transition-calibration"])
    assert a1.transition_calibration_enabled is True
    assert a2.transition_calibration_enabled is False


def test_transition_task_flag_parser_defaults_to_none() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transition-task-enabled", dest="transition_task_enabled", action="store_true")
    ap.add_argument("--no-transition-task", dest="transition_task_enabled", action="store_false")
    ap.set_defaults(transition_task_enabled=None)
    args = ap.parse_args([])
    assert args.transition_task_enabled is None


def test_transition_task_flag_parser_enable_disable() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transition-task-enabled", dest="transition_task_enabled", action="store_true")
    ap.add_argument("--no-transition-task", dest="transition_task_enabled", action="store_false")
    ap.set_defaults(transition_task_enabled=None)
    a1 = ap.parse_args(["--transition-task-enabled"])
    a2 = ap.parse_args(["--no-transition-task"])
    assert a1.transition_task_enabled is True
    assert a2.transition_task_enabled is False
