#!/usr/bin/env python3
"""Transparent cost-driven route selection prototype.

The scheduler consumes externally measured reliability lower bounds and
normalized cost estimates. It does not estimate model reliability itself.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


COST_FIELDS = ("compute_cost", "latency_cost", "retrieval_cost", "opportunity_cost")


def _number(value: Any, field: str, *, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    if maximum is not None and number > maximum:
        raise ValueError(f"{field} must be no greater than {maximum}")
    return number


def normalize_candidate(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("each candidate must be a JSON object")
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("candidate name must be a non-empty string")
    reliability = _number(raw.get("reliability_lower_bound"), "reliability_lower_bound", maximum=1.0)
    if "reliability_lower_bound" not in raw:
        raise ValueError("candidate is missing reliability_lower_bound")
    candidate = {"name": name.strip(), "reliability_lower_bound": reliability}
    for field in COST_FIELDS:
        candidate[field] = _number(raw.get(field, 0.0), field)
    return candidate


def choose_route(
    raw_candidates: list[dict[str, Any]],
    minimum_reliability: float,
    error_impact: float,
) -> dict[str, Any]:
    """Minimize estimated total cost among routes meeting the reliability floor.

    Total cost = compute + latency + retrieval + opportunity
               + (1 - reliability lower bound) * error impact.

    All cost inputs must use the same normalized unit. The caller is responsible
    for calibrating reliability and costing assumptions using held-out evidence.
    """
    threshold = _number(minimum_reliability, "minimum_reliability", maximum=1.0)
    impact = _number(error_impact, "error_impact")
    if not raw_candidates:
        return {
            "policy": "minimum-expected-cost-subject-to-reliability",
            "minimum_reliability": threshold,
            "error_impact": impact,
            "selected_route": "abstain",
            "abstained": True,
            "reason": "No candidate processing route was supplied.",
            "candidates": [],
        }

    candidates = [normalize_candidate(row) for row in raw_candidates]
    names = [row["name"] for row in candidates]
    if len(names) != len(set(names)):
        raise ValueError("candidate names must be unique")

    evaluated = []
    for candidate in candidates:
        expected_error_cost = (1.0 - candidate["reliability_lower_bound"]) * impact
        direct_cost = sum(candidate[field] for field in COST_FIELDS)
        total_cost = direct_cost + expected_error_cost
        evaluated.append({
            **candidate,
            "expected_error_cost": expected_error_cost,
            "direct_cost": direct_cost,
            "estimated_total_cost": total_cost,
            "meets_reliability_floor": candidate["reliability_lower_bound"] >= threshold,
        })

    feasible = [row for row in evaluated if row["meets_reliability_floor"]]
    evaluated.sort(key=lambda row: (
        row["estimated_total_cost"],
        -row["reliability_lower_bound"],
        row["name"],
    ))
    if not feasible:
        reason = "No route meets the required reliability floor; abstain rather than lower the threshold."
        selected = "abstain"
        abstained = True
    else:
        best = min(feasible, key=lambda row: (
            row["estimated_total_cost"],
            -row["reliability_lower_bound"],
            row["name"],
        ))
        selected = best["name"]
        abstained = False
        reason = "Selected the lowest estimated total-cost route among routes meeting the reliability floor."

    return {
        "policy": "minimum-expected-cost-subject-to-reliability",
        "minimum_reliability": threshold,
        "error_impact": impact,
        "selected_route": selected,
        "abstained": abstained,
        "reason": reason,
        "candidates": evaluated,
        "warning": (
            "This is a deterministic policy prototype, not a calibrated scheduler. "
            "Reliability lower bounds and cost estimates must be measured externally."
        ),
    }


def attach_calibrated_reliability(
    cost_candidates: list[dict[str, Any]],
    calibration_report: dict[str, Any],
    task_class: str,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Attach only eligible reliability bounds calibrated for the exact task class."""
    if not isinstance(task_class, str) or not task_class.strip():
        raise ValueError("task_class must be a non-empty string")
    if not isinstance(calibration_report, dict) or not isinstance(calibration_report.get("groups"), list):
        raise ValueError("calibration report must contain a groups array")
    groups: dict[str, dict[str, Any]] = {}
    for row in calibration_report["groups"]:
        if not isinstance(row, dict):
            raise ValueError("each calibration group must be a JSON object")
        if row.get("task_class") != task_class:
            continue
        route = row.get("route")
        if not isinstance(route, str) or not route.strip():
            raise ValueError("calibration group route must be a non-empty string")
        if route in groups:
            raise ValueError(f"duplicate calibration for route {route!r} and task class {task_class!r}")
        groups[route] = row

    attached = []
    excluded = []
    seen = set()
    for candidate in cost_candidates:
        if not isinstance(candidate, dict):
            raise ValueError("each cost candidate must be a JSON object")
        name = candidate.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("cost candidate name must be a non-empty string")
        name = name.strip()
        if name in seen:
            raise ValueError(f"duplicate cost candidate name: {name}")
        seen.add(name)
        group = groups.get(name)
        if group is None:
            excluded.append({"route": name, "reason": "No calibration exists for the requested task class."})
            continue
        bound = group.get("wilson_lower_bound")
        if group.get("eligible_for_ccs_input") is not True or isinstance(bound, bool) or not isinstance(bound, (int, float)):
            excluded.append({"route": name, "reason": "Calibration is ineligible or has no numeric Wilson lower bound."})
            continue
        if not math.isfinite(float(bound)) or not 0 <= float(bound) <= 1:
            raise ValueError(f"calibrated reliability for route {name!r} must be between 0 and 1")
        attached.append({**candidate, "reliability_lower_bound": float(bound)})
    return attached, excluded


def load_input(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("candidates"), list):
        raise ValueError("input JSON must contain a 'candidates' array")
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CCS cost-driven route selection prototype")
    parser.add_argument("--input", required=True, help="JSON file containing route candidates")
    parser.add_argument("--minimum-reliability", required=True, type=float)
    parser.add_argument("--error-impact", required=True, type=float)
    parser.add_argument("--calibration", default=None, help="Optional reliability_calibration.py report JSON")
    parser.add_argument("--task-class", default=None, help="Exact task class to match in the calibration report")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        data = load_input(args.input)
        if bool(args.calibration) != bool(args.task_class):
            raise ValueError("--calibration and --task-class must be supplied together")
        calibration_exclusions = []
        if args.calibration:
            calibration_report = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
            candidates, calibration_exclusions = attach_calibrated_reliability(
                data["candidates"], calibration_report, args.task_class
            )
            result = choose_route(candidates, args.minimum_reliability, args.error_impact)
            result["calibration_task_class"] = args.task_class
            result["calibration_confidence_level"] = calibration_report.get("confidence_level")
            result["calibration_minimum_trials"] = calibration_report.get("minimum_trials")
            result["calibration_exclusions"] = calibration_exclusions
        else:
            result = choose_route(data["candidates"], args.minimum_reliability, args.error_impact)
            result["warning"] = (
                "No calibration report was supplied. Reliability lower bounds in the input "
                "must be independently measured and task-matched before this result is trusted."
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
