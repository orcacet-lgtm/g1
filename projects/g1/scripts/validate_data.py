#!/usr/bin/env python3
"""Validate G1 conversational JSONL and keep train/eval splits distinct."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "data/train.jsonl", ROOT / "data/eval.jsonl"]

def read_jsonl(path):
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}")
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise SystemExit(f"{path}:{line_no}: expected at least two messages")
        if messages[0].get("role") != "user" or messages[-1].get("role") != "assistant":
            raise SystemExit(f"{path}:{line_no}: conversation must start user and end assistant")
        if any(m.get("role") not in {"system", "user", "assistant"} or not isinstance(m.get("content"), str) for m in messages):
            raise SystemExit(f"{path}:{line_no}: invalid message role/content")
        rows.append(row)
    return rows

train, evaluation = [read_jsonl(p) for p in FILES]
def prompt_key(row):
    return tuple((m["role"], m["content"].strip()) for m in row["messages"] if m["role"] != "assistant")

train_keys = {prompt_key(row) for row in train}
eval_keys = {prompt_key(row) for row in evaluation}
overlap = train_keys & eval_keys
if overlap:
    raise SystemExit(f"Train/eval leakage: {len(overlap)} matching prompts")

print(f"OK: {len(train)} train examples, {len(evaluation)} held-out evaluation examples.")
if len(train) < 100:
    print("WARNING: fewer than 100 reviewed examples; this is a pipeline smoke-test, not a meaningful individualization dataset.")
