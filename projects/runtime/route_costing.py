#!/usr/bin/env python3
"""Convert observed route timings into explicitly assumption-based normalized costs."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _finite_nonnegative(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    return number


def cost_routes(
    measurements: list[dict[str, Any]],
    model: dict[str, Any],
    task_class: str | None = None,
) -> dict[str, Any]:
    if not isinstance(model, dict) or model.get("schema") != "route-cost-model-v1":
        raise ValueError("cost model schema must be route-cost-model-v1")
    version = model.get("version")
    unit = model.get("normalized_unit")
    if not isinstance(version, str) or not version.strip() or not isinstance(unit, str) or not unit.strip():
        raise ValueError("cost model version and normalized_unit are required")
    device_rates = model.get("device_cost_per_second")
    if not isinstance(device_rates, dict) or not device_rates:
        raise ValueError("device_cost_per_second must be a non-empty object")
    rates = {str(key): _finite_nonnegative(value, f"device rate {key}") for key, value in device_rates.items()}
    retrieval_rate = _finite_nonnegative(model.get("retrieval_cpu_cost_per_second"), "retrieval_cpu_cost_per_second")
    latency_rate = _finite_nonnegative(model.get("latency_cost_per_second"), "latency_cost_per_second")
    opportunity_rate = _finite_nonnegative(model.get("opportunity_cost_per_task", 0.0), "opportunity_cost_per_task")
    if task_class is not None and (
        not isinstance(task_class, str) or not task_class.strip()
    ):
        raise ValueError("task_class must be non-empty when provided")

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    signatures: dict[tuple[str, str], set[tuple[Any, ...]]] = defaultdict(set)
    rejected = 0
    for index, row in enumerate(measurements):
        if not isinstance(row, dict):
            rejected += 1
            continue
        route = row.get("route")
        row_task_class = row.get("task_class")
        metadata = row.get("metadata")
        if not isinstance(route, str) or not route.strip() or not isinstance(row_task_class, str) or not row_task_class.strip():
            rejected += 1
            continue
        if task_class is not None and row_task_class.strip() != task_class.strip():
            continue
        if not isinstance(metadata, dict):
            rejected += 1
            continue
        try:
            duration_seconds = _finite_nonnegative(row.get("duration_ms"), f"measurement {index} duration_ms") / 1000.0
            generation_seconds = _finite_nonnegative(metadata.get("generation_seconds"), f"measurement {index} generation_seconds")
            device = metadata.get("device")
            if not isinstance(device, str) or not device.strip():
                raise ValueError("device is required")
            device_key = "cuda" if device.startswith("cuda") else "cpu" if device == "cpu" else device
            if device_key not in rates:
                raise ValueError(f"no configured rate for device {device_key!r}")
            if "retrieval_seconds" not in metadata:
                raise ValueError("retrieval_seconds is required by the current telemetry schema")
            retrieval_seconds = _finite_nonnegative(
                metadata.get("retrieval_seconds"), f"measurement {index} retrieval_seconds"
            )
            signature = (
                metadata.get("backend"),
                metadata.get("base_model"),
                metadata.get("base_revision"),
                metadata.get("adapter_enabled"),
                metadata.get("adapter_fingerprint"),
                metadata.get("compute_dtype"),
                device_key,
            )
            key = (route.strip(), row_task_class.strip())
            signatures[key].add(signature)
            groups[key].append({
                "compute_cost": generation_seconds * rates[device_key],
                "latency_cost": duration_seconds * latency_rate,
                "retrieval_cost": retrieval_seconds * retrieval_rate,
                "opportunity_cost": opportunity_rate,
                "duration_seconds": duration_seconds,
            })
        except ValueError:
            rejected += 1

    grouped_candidates = []
    for key, rows in sorted(groups.items()):
        if len(signatures[key]) != 1:
            raise ValueError(
                f"mixed model/device signatures for route {key[0]!r} and task class {key[1]!r}; "
                "use distinct route names"
            )
        count = len(rows)
        grouped_candidates.append({
            "name": key[0],
            "task_class": key[1],
            "sample_count": count,
            "compute_cost": sum(row["compute_cost"] for row in rows) / count,
            "latency_cost": sum(row["latency_cost"] for row in rows) / count,
            "retrieval_cost": sum(row["retrieval_cost"] for row in rows) / count,
            "opportunity_cost": sum(row["opportunity_cost"] for row in rows) / count,
            "mean_duration_seconds": sum(row["duration_seconds"] for row in rows) / count,
        })

    classes = sorted({row["task_class"] for row in grouped_candidates})
    scheduler_ready = bool(grouped_candidates) and rejected == 0 and (
        task_class is not None or len(classes) == 1
    )
    candidates = grouped_candidates if scheduler_ready else []
    return {
        "schema": "normalized-route-costs-v1",
        "status": (
            "COST_ESTIMATES_AVAILABLE" if scheduler_ready
            else "REJECTED_MEASUREMENTS_PRESENT" if grouped_candidates and rejected
            else "TASK_CLASS_REQUIRED_FOR_SCHEDULER" if grouped_candidates
            else "INSUFFICIENT_DATA"
        ),
        "scheduler_ready": scheduler_ready,
        "task_class": (
            task_class.strip() if task_class is not None
            else classes[0] if len(classes) == 1 else None
        ),
        "groups": grouped_candidates,
        "cost_model_version": version,
        "normalized_unit": unit,
        "candidates": candidates,
        "rejected_measurement_count": rejected,
        "limitations": [
            "Costs are normalized estimates derived from observed timings and operator-supplied rates, not monetary charges.",
            "Latency cost is separate from compute cost and may double-count resource time if configured carelessly.",
            "Device rates and cost-model version must be fixed before held-out evaluation.",
            "Groups with mixed model revisions, adapters, backends, or devices are rejected rather than pooled.",
            "Reliability is not inferred; join only independently calibrated, exact-task-class Wilson bounds in the scheduler.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build normalized route costs from observed runtime measurements")
    parser.add_argument("--measurements", required=True)
    parser.add_argument("--cost-model", required=True)
    parser.add_argument("--task-class", default=None, help="Filter to one exact task class for scheduler-ready output")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    try:
        measurements = []
        for line_number, line in enumerate(Path(args.measurements).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                measurements.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"measurement line {line_number}: invalid JSON") from exc
        model = json.loads(Path(args.cost_model).read_text(encoding="utf-8"))
        report = cost_routes(measurements, model, args.task_class)
        rendered = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0 if report["scheduler_ready"] else 2
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
