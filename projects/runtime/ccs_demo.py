#!/usr/bin/env python3
"""Run a clearly labeled synthetic end-to-end CCS routing demonstration.

This demo wires empirical-calibration and cost-selection components together.
Its fixture is synthetic and must never be presented as measured model quality.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from reliability_calibration import calibrate_groups
from scheduler import attach_calibrated_reliability, choose_route


EVIDENCE_LABEL = "SYNTHETIC_DEMO_NOT_EMPIRICAL"


def run_demo(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict) or not isinstance(data.get("scenarios"), list):
        raise ValueError("input must contain a scenarios array")
    minimum_trials = data.get("minimum_trials", 30)
    confidence_level = data.get("confidence_level", 0.95)
    outcomes = data.get("outcomes")
    if not isinstance(outcomes, list):
        raise ValueError("input must contain an outcomes array")

    calibration = calibrate_groups(
        outcomes,
        confidence_level=confidence_level,
        minimum_trials=minimum_trials,
    )
    reports = []
    seen_classes: set[str] = set()
    for index, scenario in enumerate(data["scenarios"]):
        if not isinstance(scenario, dict):
            raise ValueError(f"scenario {index} must be a JSON object")
        task_class = scenario.get("task_class")
        if not isinstance(task_class, str) or not task_class.strip():
            raise ValueError(f"scenario {index} requires a task_class")
        task_class = task_class.strip()
        if task_class in seen_classes:
            raise ValueError(f"duplicate scenario task_class: {task_class}")
        seen_classes.add(task_class)
        candidates = scenario.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"scenario {task_class!r} requires non-empty candidates")
        attached, excluded = attach_calibrated_reliability(
            candidates, calibration, task_class
        )
        result = choose_route(
            attached,
            minimum_reliability=scenario.get("minimum_reliability"),
            error_impact=scenario.get("error_impact"),
        )
        result.update({
            "task_class": task_class,
            "calibration_exclusions": excluded,
            "scenario_note": scenario.get("note", ""),
        })
        reports.append(result)

    return {
        "evidence_label": EVIDENCE_LABEL,
        "warning": (
            "All outcomes and costs in this demonstration are synthetic. "
            "This output validates software wiring only; it is not evidence "
            "of model accuracy, real inference cost, or production readiness."
        ),
        "calibration": calibration,
        "scenarios": reports,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the synthetic CCS routing demo")
    parser.add_argument("--input", default="fixtures/ccs_synthetic_demo.json")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    try:
        data = json.loads(Path(args.input).read_text(encoding="utf-8"))
        report = run_demo(data)
        rendered = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
