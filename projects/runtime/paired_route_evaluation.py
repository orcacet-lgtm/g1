#!/usr/bin/env python3
"""Compare independently labeled paired route attempts without inventing outcomes."""
from __future__ import annotations
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


VALID_OUTCOMES = {"success", "failure"}


def _read_jsonl(path: str | Path, label: str) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label} line {line_no}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{label} line {line_no}: each record must be an object")
        rows.append(row)
    return rows


def evaluate_paired_routes(
    measurements: list[dict[str, Any]],
    outcomes: list[dict[str, Any]],
    route_a: str,
    route_b: str,
) -> dict[str, Any]:
    if not route_a or not route_b or route_a == route_b:
        raise ValueError("route_a and route_b must be distinct non-empty names")
    measured: dict[tuple[str, str], dict[str, Any]] = {}
    for index, row in enumerate(measurements):
        task_id, route, task_class = row.get("task_id"), row.get("route"), row.get("task_class")
        if not all(isinstance(v, str) and v.strip() for v in (task_id, route, task_class)):
            continue
        if route not in {route_a, route_b}:
            continue
        key = (task_id, route)
        if key in measured:
            raise ValueError(f"duplicate measurement for task_id={task_id!r}, route={route!r}")
        duration = row.get("duration_ms")
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(float(duration)) or duration < 0:
            raise ValueError(f"measurement {index}: duration_ms must be finite and non-negative")
        measured[key] = row

    labeled: dict[tuple[str, str], dict[str, Any]] = {}
    rubric_versions = set()
    evaluators = set()
    for index, row in enumerate(outcomes):
        task_id, route, task_class = row.get("task_id"), row.get("route"), row.get("task_class")
        if not all(isinstance(v, str) and v.strip() for v in (task_id, route, task_class)):
            raise ValueError(f"outcome {index}: task_id, route, and task_class are required")
        if route not in {route_a, route_b}:
            continue
        outcome = row.get("outcome")
        if outcome not in VALID_OUTCOMES:
            raise ValueError(f"outcome {index}: outcome must be success or failure")
        evaluator_id, rubric = row.get("evaluator_id"), row.get("rubric_version")
        if not isinstance(evaluator_id, str) or not evaluator_id.strip():
            raise ValueError(f"outcome {index}: evaluator_id is required")
        if not isinstance(rubric, str) or not rubric.strip():
            raise ValueError(f"outcome {index}: rubric_version is required")
        key = (task_id, route)
        if key in labeled:
            raise ValueError(f"duplicate outcome for task_id={task_id!r}, route={route!r}")
        labeled[key] = row
        rubric_versions.add(rubric)
        evaluators.add(evaluator_id)

    task_ids = sorted({task_id for task_id, _ in measured} | {task_id for task_id, _ in labeled})
    paired = []
    exclusions = []
    for task_id in task_ids:
        keys = [(task_id, route_a), (task_id, route_b)]
        if not all(key in measured and key in labeled for key in keys):
            exclusions.append({"task_id": task_id, "reason": "missing_measurement_or_independent_outcome"})
            continue
        classes = {measured[key].get("task_class") for key in keys} | {labeled[key].get("task_class") for key in keys}
        if len(classes) != 1:
            exclusions.append({"task_id": task_id, "reason": "task_class_mismatch"})
            continue
        paired.append({
            "task_id": task_id,
            "task_class": next(iter(classes)),
            "a_success": labeled[keys[0]]["outcome"] == "success",
            "b_success": labeled[keys[1]]["outcome"] == "success",
            "a_duration_ms": float(measured[keys[0]]["duration_ms"]),
            "b_duration_ms": float(measured[keys[1]]["duration_ms"]),
        })

    if not paired:
        return {
            "schema": "paired-route-evaluation-v1",
            "status": "INSUFFICIENT_PAIRED_DATA",
            "routes": [route_a, route_b],
            "paired_tasks": 0,
            "excluded_tasks": exclusions,
            "limitations": ["No complete pairs with matching task class, measurements, and independent outcomes were available."],
        }

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        a_wins = sum(r["a_success"] and not r["b_success"] for r in rows)
        b_wins = sum(r["b_success"] and not r["a_success"] for r in rows)
        return {
            "paired_tasks": n,
            "route_a_successes": sum(r["a_success"] for r in rows),
            "route_b_successes": sum(r["b_success"] for r in rows),
            "route_a_success_rate": sum(r["a_success"] for r in rows) / n,
            "route_b_success_rate": sum(r["b_success"] for r in rows) / n,
            "paired_success_rate_difference_b_minus_a": (sum(r["b_success"] for r in rows) - sum(r["a_success"] for r in rows)) / n,
            "a_only_successes": a_wins,
            "b_only_successes": b_wins,
            "route_a_mean_duration_ms": sum(r["a_duration_ms"] for r in rows) / n,
            "route_b_mean_duration_ms": sum(r["b_duration_ms"] for r in rows) / n,
        }

    groups = defaultdict(list)
    for row in paired:
        groups[row["task_class"]].append(row)
    return {
        "schema": "paired-route-evaluation-v1",
        "status": "PAIRED_DESCRIPTIVE_RESULTS",
        "routes": [route_a, route_b],
        "paired_tasks": len(paired),
        "excluded_tasks": exclusions,
        "overall": summarize(paired),
        "by_task_class": {name: summarize(rows) for name, rows in sorted(groups.items())},
        "evaluator_ids": sorted(evaluators),
        "rubric_versions": sorted(rubric_versions),
        "limitations": [
            "Outcomes must be independently judged against a rubric fixed before evaluation.",
            "Descriptive paired rates are not a statistical significance test or a reliability calibration bound.",
            "Only complete pairs with matching task classes are included; exclusions are reported.",
            "Duration is observed wall time, not monetary or normalized cost.",
            "No automatic scheduler eligibility or adapter promotion follows from this report.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate two routes on the same independently labeled tasks")
    parser.add_argument("--measurements", required=True, help="Privacy-minimized route_measurements.jsonl")
    parser.add_argument("--outcomes", required=True, help="Independent outcome labels JSONL")
    parser.add_argument("--route-a", required=True)
    parser.add_argument("--route-b", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    try:
        report = evaluate_paired_routes(
            _read_jsonl(args.measurements, "measurement"),
            _read_jsonl(args.outcomes, "outcome"),
            args.route_a, args.route_b,
        )
        rendered = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0 if report["paired_tasks"] else 2
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
