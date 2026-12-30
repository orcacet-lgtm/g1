#!/usr/bin/env python3
"""Interactive, auditable CCS decision runner.

The operator supplies a task, task class, calibrated reliability report, and
normalized route-cost estimates. This tool does not run models or measure costs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from scheduler import attach_calibrated_reliability, choose_route

COST_FIELDS = ("compute_cost", "latency_cost", "retrieval_cost", "opportunity_cost")


def _finite_nonnegative(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    return value


def build_decision_report(
    *, task: str, task_class: str, minimum_reliability: float,
    error_impact: float, cost_unit: str, cost_candidates: list[dict[str, Any]],
    calibration_report: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be non-empty")
    if not isinstance(task_class, str) or not task_class.strip():
        raise ValueError("task_class must be non-empty")
    if not isinstance(cost_unit, str) or not cost_unit.strip():
        raise ValueError("cost_unit must describe the shared normalized cost unit")
    if not isinstance(cost_candidates, list) or not cost_candidates:
        raise ValueError("at least one route cost candidate is required")

    normalized = []
    for index, raw in enumerate(cost_candidates):
        if not isinstance(raw, dict):
            raise ValueError(f"candidate {index} must be an object")
        name = raw.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"candidate {index} requires a route name")
        row = {"name": name.strip()}
        for field in COST_FIELDS:
            row[field] = _finite_nonnegative(raw.get(field, 0.0), f"{name}.{field}")
        normalized.append(row)

    attached, excluded = attach_calibrated_reliability(
        normalized, calibration_report, task_class.strip()
    )
    decision = choose_route(attached, minimum_reliability, error_impact)
    return {
        "report_schema": "ccs-interactive-decision-v1",
        "evidence_status": "OPERATOR_INPUTS_AND_CALIBRATION_REPORT",
        "task": task.strip(),
        "task_class": task_class.strip(),
        "cost_unit": cost_unit.strip(),
        "policy": decision["policy"],
        "minimum_reliability": decision["minimum_reliability"],
        "error_impact": decision["error_impact"],
        "selected_route": decision["selected_route"],
        "abstained": decision["abstained"],
        "reason": decision["reason"],
        "calibration": {
            "method": calibration_report.get("calibration"),
            "confidence_level": calibration_report.get("confidence_level"),
            "minimum_trials": calibration_report.get("minimum_trials"),
            "task_class_match": task_class.strip(),
        },
        "eligible_route_costs_and_scores": decision["candidates"],
        "excluded_routes": excluded,
        "limitations": [
            "This tool does not execute a model or measure inference cost.",
            "Route costs are operator-supplied estimates in one declared normalized unit.",
            "Reliability is imported only from the exact task-class calibration group.",
            "Calibration eligibility does not guarantee representative data or eliminate distribution shift.",
            "A route with missing or ineligible calibration is excluded; the reliability floor is never lowered automatically.",
            "Synthetic or illustrative calibration must not be treated as empirical model evidence.",
        ],
    }


def _ask(prompt: str, *, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    value = input(f"{prompt}{suffix}: ").strip()
    return value if value else (default or "")


def _ask_float(prompt: str, default: float | None = None) -> float:
    while True:
        raw = _ask(prompt, default=str(default) if default is not None else None)
        try:
            value = float(raw)
            if not math.isfinite(value) or value < 0:
                raise ValueError
            return value
        except ValueError:
            print("请输入有限的非负数字。", file=sys.stderr)


def collect_interactive() -> tuple[dict[str, Any], dict[str, Any]]:
    print("CCS 交互式决策器（不会运行模型；成本由操作者输入）")
    task = _ask("任务描述")
    task_class = _ask("精确任务类别（必须与校准报告一致）")
    calibration_path = Path(_ask("可靠性校准 JSON 文件路径"))
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    minimum = _ask_float("最低可靠性门槛（0-1）", 0.9)
    if minimum > 1:
        raise ValueError("最低可靠性门槛必须不大于 1")
    impact = _ask_float("错误影响成本（与路线成本使用同一单位）", 10)
    unit = _ask("统一成本单位说明", "normalized-cost-unit")
    candidates = []
    print("逐条输入路线；路线名称留空结束。成本均使用同一单位。")
    while True:
        name = _ask("路线名称")
        if not name:
            break
        row = {"name": name}
        for field in COST_FIELDS:
            row[field] = _ask_float(field, 0)
        candidates.append(row)
    return ({
        "task": task, "task_class": task_class,
        "minimum_reliability": minimum, "error_impact": impact,
        "cost_unit": unit, "cost_candidates": candidates,
    }, calibration)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interactive CCS decision report")
    parser.add_argument("--input", help="JSON input file; omit for interactive prompts")
    parser.add_argument("--output", help="Optional path to save the full JSON report")
    args = parser.parse_args(argv)
    try:
        if args.input:
            data = json.loads(Path(args.input).read_text(encoding="utf-8"))
            calibration_path = data.pop("calibration_file")
            calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
        else:
            data, calibration = collect_interactive()
        report = build_decision_report(**data, calibration_report=calibration)
        rendered = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0
    except (OSError, json.JSONDecodeError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
