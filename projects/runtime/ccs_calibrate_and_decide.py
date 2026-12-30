#!/usr/bin/env python3
"""Build an offline CCS decision from paired calibration measurements and labels."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from reliability_calibration import calibrate_groups
from route_costing import cost_routes
from scheduler import attach_calibrated_reliability, choose_route


def build_ccs_decision(
    measurements: list[dict[str, Any]],
    outcomes: list[dict[str, Any]],
    cost_model: dict[str, Any],
    task_class: str,
    minimum_reliability: float,
    error_impact: float,
    confidence_level: float = 0.95,
    minimum_trials: int = 30,
) -> dict[str, Any]:
    if not isinstance(task_class, str) or not task_class.strip():
        raise ValueError("task_class must be non-empty")
    task_class = task_class.strip()

    measured: dict[tuple[str, str], dict[str, Any]] = {}
    for index, row in enumerate(measurements):
        if not isinstance(row, dict):
            raise ValueError(f"measurement {index} must be an object")
        if row.get("task_class") != task_class:
            continue
        task_id, route = row.get("task_id"), row.get("route")
        if not isinstance(task_id, str) or not task_id.strip() or not isinstance(route, str) or not route.strip():
            raise ValueError(f"measurement {index} requires task_id and route")
        key = (task_id.strip(), route.strip())
        if key in measured:
            raise ValueError(f"duplicate measurement for task_id={key[0]!r}, route={key[1]!r}")
        measured[key] = row

    labeled: dict[tuple[str, str], dict[str, Any]] = {}
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"successes": 0, "trials": 0})
    evaluator_ids = set()
    rubric_versions = set()
    for index, row in enumerate(outcomes):
        if not isinstance(row, dict):
            raise ValueError(f"outcome {index} must be an object")
        if row.get("task_class") != task_class:
            continue
        task_id, route = row.get("task_id"), row.get("route")
        if not isinstance(task_id, str) or not task_id.strip() or not isinstance(route, str) or not route.strip():
            raise ValueError(f"outcome {index} requires task_id and route")
        outcome = row.get("outcome")
        if outcome not in {"success", "failure"}:
            raise ValueError(f"outcome {index}: outcome must be success or failure")
        evaluator_id, rubric = row.get("evaluator_id"), row.get("rubric_version")
        if not isinstance(evaluator_id, str) or not evaluator_id.strip():
            raise ValueError(f"outcome {index}: evaluator_id is required")
        if not isinstance(rubric, str) or not rubric.strip():
            raise ValueError(f"outcome {index}: rubric_version is required")
        key = (task_id.strip(), route.strip())
        if key in labeled:
            raise ValueError(f"duplicate outcome for task_id={key[0]!r}, route={key[1]!r}")
        labeled[key] = row
        counts[key[1]]["trials"] += 1
        counts[key[1]]["successes"] += int(outcome == "success")
        evaluator_ids.add(evaluator_id.strip())
        rubric_versions.add(rubric.strip())

    if not measured or not labeled:
        raise ValueError("no task-class-matched measurements and independent outcomes were supplied")
    if set(measured) != set(labeled):
        missing_labels = sorted(f"{task_id}:{route}" for task_id, route in set(measured) - set(labeled))
        missing_measurements = sorted(f"{task_id}:{route}" for task_id, route in set(labeled) - set(measured))
        raise ValueError(
            f"measurement/outcome task pairs must match exactly; missing_labels={missing_labels}, "
            f"missing_measurements={missing_measurements}"
        )
    routes = sorted(counts)
    if len(routes) < 2:
        raise ValueError("CCS calibration requires at least two measured routes")
    task_sets = {
        route: {task_id for task_id, route_name in measured if route_name == route}
        for route in routes
    }
    first_set = next(iter(task_sets.values()))
    if any(task_set != first_set for task_set in task_sets.values()):
        raise ValueError("all candidate routes must be measured on the same task IDs")

    calibration_rows = [
        {
            "route": route,
            "task_class": task_class,
            "successes": counts[route]["successes"],
            "trials": counts[route]["trials"],
        }
        for route in routes
    ]
    calibration = calibrate_groups(
        calibration_rows,
        confidence_level=confidence_level,
        minimum_trials=minimum_trials,
    )
    measured_rows = list(measured.values())
    cost_report = cost_routes(measured_rows, cost_model, task_class=task_class)
    if cost_report["rejected_measurement_count"]:
        raise ValueError(
            "cost estimation rejected one or more paired measurements; refusing to mix "
            "partial cost evidence with full reliability calibration"
        )
    expected_trials = {route: counts[route]["trials"] for route in routes}
    observed_cost_samples = {row["name"]: row["sample_count"] for row in cost_report["candidates"]}
    if observed_cost_samples != expected_trials:
        raise ValueError("cost and reliability evidence do not cover the same route/task samples")
    attached, exclusions = attach_calibrated_reliability(
        cost_report["candidates"], calibration, task_class
    )
    decision = choose_route(attached, minimum_reliability, error_impact)
    return {
        "schema": "offline-ccs-decision-v1",
        "status": "OFFLINE_CCS_DECISION",
        "task_class": task_class,
        "matched_task_count": len(first_set),
        "routes": routes,
        "evaluator_ids": sorted(evaluator_ids),
        "rubric_versions": sorted(rubric_versions),
        "cost_model_version": cost_report["cost_model_version"],
        "normalized_unit": cost_report["normalized_unit"],
        "cost_estimates": cost_report["candidates"],
        "reliability_calibration": calibration,
        "calibration_exclusions": exclusions,
        "scheduler_decision": decision,
        "limitations": [
            "This is an offline decision report; it does not execute the selected route.",
            "Outcomes must be independently judged on a calibration split using a rubric fixed before inference.",
            "All routes must use the same frozen task IDs and exact task class.",
            "Wilson bounds and normalized costs are valid only for the measured route versions and operating conditions.",
            "No eligible route causes abstention; no reliability floor is lowered automatically.",
            "The fixed-hybrid policy and automatic live-chat CCS orchestration are not implemented.",
        ],
    }


def _read_jsonl(path: str | Path, label: str) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label} line {line_number}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{label} line {line_number}: record must be an object")
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create an offline CCS decision from measured paired calibration runs")
    parser.add_argument("--measurements", required=True)
    parser.add_argument("--outcomes", required=True, help="Independent calibration labels JSONL")
    parser.add_argument("--cost-model", required=True)
    parser.add_argument("--task-class", required=True)
    parser.add_argument("--minimum-reliability", type=float, required=True)
    parser.add_argument("--error-impact", type=float, required=True)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--minimum-trials", type=int, default=30)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    try:
        cost_model = json.loads(Path(args.cost_model).read_text(encoding="utf-8"))
        report = build_ccs_decision(
            _read_jsonl(args.measurements, "measurement"),
            _read_jsonl(args.outcomes, "outcome"),
            cost_model,
            args.task_class,
            args.minimum_reliability,
            args.error_impact,
            args.confidence_level,
            args.minimum_trials,
        )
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
