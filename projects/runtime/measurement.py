#!/usr/bin/env python3
"""Append privacy-minimized measurements for actual runtime operations."""
from __future__ import annotations
import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

def append_route_measurement(path: str | Path, *, route: str, duration_ms: float,
                             task_class: str | None = None, task_id: str | None = None,
                             outcome: str = "unlabeled",
                             metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Append one observed operation; never infer answer correctness from execution."""
    if not isinstance(route, str) or not route.strip():
        raise ValueError("route must be non-empty")
    if isinstance(duration_ms, bool) or not isinstance(duration_ms, (int, float)):
        raise ValueError("duration_ms must be numeric")
    if not math.isfinite(float(duration_ms)) or duration_ms < 0:
        raise ValueError("duration_ms must be finite and non-negative")
    if task_class is not None and (not isinstance(task_class, str) or not task_class.strip()):
        raise ValueError("task_class must be non-empty when provided")
    if outcome not in {"unlabeled", "correct", "incorrect", "abstained", "failed"}:
        raise ValueError("invalid outcome label")
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    record = {
        "schema_version": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "task_id": task_id.strip() if isinstance(task_id, str) and task_id.strip() else str(uuid.uuid4()),
        "task_class": task_class.strip() if isinstance(task_class, str) else None,
        "route": route.strip(),
        "duration_ms": float(duration_ms),
        "outcome": outcome,
        "metadata": metadata or {},
        "privacy": "No task prompt, query, retrieved experience text, or generated response is recorded.",
        "measurement_source": "observed_runtime_operation",
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record
