#!/usr/bin/env python3
"""Compute conservative empirical reliability bounds for CCS route candidates.

Uses the Wilson score interval. Groups must be defined for the relevant task
class; pooled results across materially different task classes are misleading.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist
from typing import Any


def _integer(value: Any, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def wilson_lower_bound(successes: int, trials: int, confidence_level: float = 0.95) -> float:
    successes = _integer(successes, "successes")
    trials = _integer(trials, "trials", 1)
    if successes > trials:
        raise ValueError("successes cannot exceed trials")
    if isinstance(confidence_level, bool) or not isinstance(confidence_level, (int, float)):
        raise ValueError("confidence_level must be a number")
    confidence_level = float(confidence_level)
    if not math.isfinite(confidence_level) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    z = NormalDist().inv_cdf(0.5 + confidence_level / 2.0)
    p = successes / trials
    z2 = z * z
    denominator = 1.0 + z2 / trials
    center = p + z2 / (2.0 * trials)
    margin = z * math.sqrt((p * (1.0 - p) / trials) + (z2 / (4.0 * trials * trials)))
    return max(0.0, (center - margin) / denominator)


def calibrate_groups(
    rows: list[dict[str, Any]],
    confidence_level: float = 0.95,
    minimum_trials: int = 30,
) -> dict[str, Any]:
    minimum_trials = _integer(minimum_trials, "minimum_trials", 1)
    if isinstance(confidence_level, bool) or not isinstance(confidence_level, (int, float)):
        raise ValueError("confidence_level must be a number")
    confidence_level = float(confidence_level)
    if not math.isfinite(confidence_level) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    if not isinstance(rows, list):
        raise ValueError("outcomes must be a JSON array")
    output = []
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"outcome row {index} must be a JSON object")
        route = row.get("route")
        task_class = row.get("task_class")
        if not isinstance(route, str) or not route.strip():
            raise ValueError(f"outcome row {index}: route must be non-empty")
        if not isinstance(task_class, str) or not task_class.strip():
            raise ValueError(f"outcome row {index}: task_class must be non-empty")
        key = (route.strip(), task_class.strip())
        if key in seen:
            raise ValueError(f"duplicate route/task_class group: {key}")
        seen.add(key)
        trials = _integer(row.get("trials"), "trials", 1)
        successes = _integer(row.get("successes"), "successes")
        if successes > trials:
            raise ValueError("successes cannot exceed trials")
        eligible = trials >= minimum_trials
        bound = wilson_lower_bound(successes, trials, confidence_level) if eligible else None
        output.append({
            "route": key[0],
            "task_class": key[1],
            "successes": successes,
            "trials": trials,
            "observed_success_rate": successes / trials,
            "confidence_level": float(confidence_level),
            "wilson_lower_bound": bound,
            "eligible_for_ccs_input": eligible,
            "reason": (
                "Meets the configured minimum sample count; still requires held-out, representative trials."
                if eligible else
                f"Insufficient evidence: {trials} trials is below the minimum of {minimum_trials}."
            ),
        })
    return {
        "calibration": "wilson-score-lower-bound",
        "interval": "two-sided",
        "confidence_level": float(confidence_level),
        "minimum_trials": minimum_trials,
        "groups": output,
        "limitations": [
            "The bound assumes representative, sufficiently independent Bernoulli trials.",
            "Success criteria must be fixed before evaluation and independently judged.",
            "Calibrate separately by task class and operating conditions; do not pool unlike tasks.",
            "Meeting the sample-count gate does not prove absence of distribution shift.",
            "Do not treat ineligible groups as scheduler reliability inputs.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate CCS route reliability lower bounds")
    parser.add_argument("--outcomes", required=True, help="JSON array of route/task-class success counts")
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--minimum-trials", type=int, default=30)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    try:
        rows = json.loads(Path(args.outcomes).read_text(encoding="utf-8"))
        result = calibrate_groups(rows, args.confidence_level, args.minimum_trials)
        rendered = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
