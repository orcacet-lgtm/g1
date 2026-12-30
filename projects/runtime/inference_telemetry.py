#!/usr/bin/env python3
"""Summarize privacy-minimized inference telemetry without inventing monetary cost."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str, str, str, bool], list[dict[str, Any]]] = defaultdict(list)
    rejected = 0
    for row in records:
        if not isinstance(row, dict):
            rejected += 1
            continue
        duration = row.get("generation_seconds")
        prompt = row.get("prompt_tokens")
        completion = row.get("completion_tokens")
        if (
            not _finite_number(duration) or duration <= 0
            or not isinstance(prompt, int) or isinstance(prompt, bool) or prompt < 0
            or not isinstance(completion, int) or isinstance(completion, bool) or completion < 0
        ):
            rejected += 1
            continue
        backend = str(row.get("backend") or "unknown")
        model = str(row.get("base_model") or "unknown")
        revision = str(row.get("base_revision") or "unknown")
        device = str(row.get("device") or "unknown")
        adapter = bool(row.get("adapter_enabled", False))
        groups[(backend, model, revision, device, adapter)].append(row)

    summaries = []
    for (backend, model, revision, device, adapter), rows in sorted(groups.items()):
        durations = [float(row["generation_seconds"]) for row in rows]
        total_tokens = [int(row["prompt_tokens"]) + int(row["completion_tokens"]) for row in rows]
        completion_tokens = [int(row["completion_tokens"]) for row in rows]
        token_rates = [
            int(row["completion_tokens"]) / float(row["generation_seconds"])
            for row in rows
        ]
        peak_allocated = [
            row["cuda_peak_allocated_bytes"] for row in rows
            if _finite_number(row.get("cuda_peak_allocated_bytes"))
        ]
        peak_reserved = [
            row["cuda_peak_reserved_bytes"] for row in rows
            if _finite_number(row.get("cuda_peak_reserved_bytes"))
        ]
        session_loads: dict[str, float] = {}
        for row in rows:
            session_id = row.get("session_id")
            load_time = row.get("model_load_seconds")
            if isinstance(session_id, str) and session_id and _finite_number(load_time) and load_time >= 0:
                session_loads.setdefault(session_id, float(load_time))
        summaries.append({
            "backend": backend,
            "base_model": model,
            "base_revision": revision,
            "device": device,
            "adapter_enabled": adapter,
            "sample_count": len(rows),
            "generation_seconds": {
                "mean": statistics.fmean(durations),
                "median": statistics.median(durations),
                "p95": _percentile(durations, 0.95),
            },
            "prompt_tokens_total": sum(int(row["prompt_tokens"]) for row in rows),
            "completion_tokens_total": sum(completion_tokens),
            "total_tokens_total": sum(total_tokens),
            "completion_tokens_per_second": {
                "mean": statistics.fmean(token_rates),
                "median": statistics.median(token_rates),
            },
            "cuda_peak_allocated_bytes_max": max(peak_allocated) if peak_allocated else None,
            "cuda_peak_reserved_bytes_max": max(peak_reserved) if peak_reserved else None,
            "distinct_sessions_with_load_measurement": len(session_loads),
            "model_load_seconds_per_session": list(session_loads.values()),
        })

    valid_count = sum(group_count for group_count in (len(rows) for rows in groups.values()))
    return {
        "report_schema": "inference-telemetry-summary-v1",
        "evidence_status": "OBSERVED_RUNTIME_METRICS_ONLY" if valid_count else "INSUFFICIENT_DATA",
        "valid_sample_count": valid_count,
        "rejected_record_count": rejected,
        "groups": summaries,
        "limitations": [
            "No monetary or normalized compute cost is inferred from latency or token counts.",
            "Samples from different hardware, model revisions, adapter states, or generation settings must not be directly compared.",
            "The ledger does not yet identify experience-only or reasoning-only route outcomes; it measures this Transformers generation backend only.",
            "Model-load duration is reported once per distinct session ID where available and is not added to each generation duration.",
            "Reliability must come from separate task-matched held-out outcome evaluation.",
            "A summary with no valid samples is insufficient evidence for route selection.",
        ],
    }


def read_jsonl(path: str | Path) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    rejected_lines = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                rejected_lines += 1
                continue
            if not isinstance(value, dict):
                rejected_lines += 1
                continue
            records.append(value)
    report = summarize_records(records)
    report["rejected_record_count"] += rejected_lines
    return records, rejected_lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize measured inference JSONL telemetry")
    parser.add_argument("--input", required=True, help="Path to inference.jsonl")
    parser.add_argument("--output", help="Optional JSON report path")
    args = parser.parse_args(argv)
    try:
        records, malformed_lines = read_jsonl(args.input)
        report = summarize_records(records)
        report["rejected_record_count"] += malformed_lines
        rendered = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(rendered + "\\n", encoding="utf-8")
        print(rendered)
        return 0 if report["valid_sample_count"] else 2
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
