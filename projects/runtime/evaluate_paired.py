#!/usr/bin/env python3
"""Run a paired base / adapter / adapter+experience evaluation.

This records outputs and runtime measurements only. It never scores correctness
or promotes an adapter; human review of the held-out results remains required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from conversation import ConversationEngine
from measurement import append_route_measurement


DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

class EvaluationConversationStore:
    """One isolated in-memory session per evaluation item; no test chat data is persisted."""

    def __init__(self, prior_turns: list[dict[str, str]]):
        self._turns = list(prior_turns)
        self._committed: list[dict[str, str]] = []

    def turns(self, session_id: str) -> list[dict[str, str]]:
        if session_id != "evaluation":
            raise KeyError(session_id)
        return self._turns + self._committed

    def append_turn(self, session_id: str, user_text: str, assistant_text: str,
                    backend_name: str) -> dict[str, str]:
        if session_id != "evaluation":
            raise KeyError(session_id)
        row = {"user": user_text, "assistant": assistant_text, "backend": backend_name}
        self._committed.append(row)
        return row


def _parse_item(row: dict[str, Any], line_number: int) -> dict[str, Any]:
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(f"Evaluation line {line_number}: messages must include a prompt and reference.")
    if any(not isinstance(message, dict) for message in messages):
        raise ValueError(f"Evaluation line {line_number}: every message must be a JSON object.")
    if messages[-1].get("role") != "assistant":
        raise ValueError(f"Evaluation line {line_number}: final message must be the reference assistant answer.")
    prompt_messages = messages[:-1]
    expected_roles = ["user" if index % 2 == 0 else "assistant"
                      for index in range(len(prompt_messages))]
    actual_roles = [message.get("role") for message in prompt_messages]
    if actual_roles != expected_roles or actual_roles[-1] != "user":
        raise ValueError(
            f"Evaluation line {line_number}: prompt messages must alternate user/assistant and end with user."
        )
    if any(not isinstance(message.get("content"), str) or not message["content"].strip()
           for message in messages):
        raise ValueError(f"Evaluation line {line_number}: all message contents must be non-empty text.")
    prior_messages = prompt_messages[:-1]
    prior_turns = [
        {"user": prior_messages[index]["content"],
         "assistant": prior_messages[index + 1]["content"]}
        for index in range(0, len(prior_messages), 2)
    ]
    prompt = prompt_messages[-1].get("content")
    reference = messages[-1].get("content")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Evaluation line {line_number}: final user prompt must be non-empty text.")
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError(f"Evaluation line {line_number}: reference answer must be non-empty text.")
    return {
        "id": str(row.get("id", f"line-{line_number}")),
        "prompt": prompt,
        "reference": reference,
        "prior_turns": prior_turns,
    }


def load_evaluation(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    rows = []
    for line_number, line in enumerate(target.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid evaluation JSON at line {line_number}: {exc}") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"Evaluation line {line_number} must be a JSON object.")
            rows.append(_parse_item(raw, line_number))
    if not rows:
        raise ValueError(f"Evaluation dataset is empty: {target}")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Evaluation item IDs must be unique.")
    return rows


def _run_condition(
    rows: list[dict[str, Any]],
    backend: Any,
    experience_provider: Callable[[str], list[dict[str, Any]]] | None = None,
    max_new_tokens: int = 180,
) -> list[dict[str, Any]]:
    results = []
    for row in rows:
        store = EvaluationConversationStore(row["prior_turns"])
        provider = experience_provider if not row["prior_turns"] else None
        engine = ConversationEngine(
            store, backend, max_history_turns=12, experience_provider=provider
        )
        started = time.perf_counter()
        output = engine.reply("evaluation", row["prompt"], max_new_tokens=max_new_tokens)
        elapsed = time.perf_counter() - started
        metrics = getattr(backend, "last_metrics", {})
        results.append({
            "id": row["id"],
            "prompt": row["prompt"],
            "reference": row["reference"],
            "output": output,
            "experience_ids": list(engine.last_experience_ids),
            "experience_status": (
                "injected" if engine.last_experience_ids else
                "no_authorized_match" if provider is not None else
                "not_eligible_with_prior_conversation"
                if experience_provider is not None else "disabled"
            ),
            "retrieval_seconds": engine.last_retrieval_seconds,
            "elapsed_seconds": elapsed,
            "inference_metrics": dict(metrics) if isinstance(metrics, dict) else {},
        })
    return results


def run_paired_evaluation(
    rows: list[dict[str, Any]],
    base_backend: Any,
    adapter_backend: Any,
    experience_provider: Callable[[str], list[dict[str, Any]]] | None = None,
    max_new_tokens: int = 180,
) -> dict[str, list[dict[str, Any]]]:
    """Run all three conditions against the same ordered prompt set."""
    return {
        "base": _run_condition(rows, base_backend, None, max_new_tokens),
        "adapter": _run_condition(rows, adapter_backend, None, max_new_tokens),
        "adapter_with_experience": _run_condition(
            rows, adapter_backend, experience_provider, max_new_tokens
        ),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_directory(directory: str | Path) -> str:
    """Fingerprint an adapter directory by its sorted relative file hashes."""
    root = Path(directory).expanduser()
    files = {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(root.rglob("*")) if path.is_file()
    }
    if not files:
        raise ValueError(f"Adapter directory contains no files: {root}")
    rendered = json.dumps(files, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def verify_evaluation_hash(
    eval_path: str | Path,
    lineage: dict[str, Any] | None,
    allow_mismatch: bool = False,
) -> tuple[str, bool]:
    """Check the training manifest's eval hash; alternate held-out sets require explicit opt-in."""
    actual = sha256_file(Path(eval_path))
    recorded = lineage.get("eval_file_sha256") if isinstance(lineage, dict) else None
    if recorded and recorded != actual and not allow_mismatch:
        raise ValueError(
            "Held-out evaluation dataset hash does not match adapter lineage; "
            "use --allow-eval-file-mismatch only when intentionally evaluating a separately reviewed set."
        )
    return actual, bool(recorded and recorded == actual)


def render_markdown_report(result: dict[str, Any]) -> str:
    """Create a human-readable side-by-side report without assigning quality scores."""
    conditions = result["conditions"]
    indexed = {
        name: {row["id"]: row for row in rows}
        for name, rows in conditions.items()
    }
    ids = [row["id"] for row in conditions["base"]]
    lines = [
        "# G1 Paired Runtime Evaluation", "",
        f"- Created: {result['created_at']}",
        f"- Base model: {result['base_model']}",
        f"- Base revision: {result['base_revision']}",
        f"- Evaluation SHA-256: {result['evaluation_dataset_sha256']}",
        f"- Task class: {result.get('task_class', 'n/a')}",
        f"- Adapter hashes verified: {result['adapter_hashes_verified']}",
        f"- Adapter fingerprint: {result.get('adapter_fingerprint', 'n/a')}",
        f"- Route measurements: {result.get('route_measurements_file', 'n/a')}", "",
        "> This report contains outputs and runtime measurements only. It does not score correctness or promote the adapter.", "",
    ]
    labels = [
        ("base", "Base"),
        ("adapter", "Adapter"),
        ("adapter_with_experience", "Adapter + Experience"),
    ]
    for item_id in ids:
        lines.extend([f"## {item_id}", ""])
        base_row = indexed["base"][item_id]
        lines.extend([
            "**Prompt**", "", base_row["prompt"], "",
            "**Reference**", "", base_row["reference"], "",
        ])
        for key, label in labels:
            row = indexed[key][item_id]
            lines.extend([
                f"### {label}", "",
                f"- Task ID: {row.get('task_id', 'n/a')}",
                row["output"] or "(empty response)", "",
                f"- Experience status: {row['experience_status']}",
                f"- Injected experience IDs: {', '.join(row['experience_ids']) if row['experience_ids'] else 'none'}",
                f"- Elapsed seconds: {row['elapsed_seconds']:.3f}",
                f"- Retrieval seconds: {row['retrieval_seconds']:.4f}",
                f"- Device / dtype: {row['inference_metrics'].get('device', 'n/a')} / {row['inference_metrics'].get('compute_dtype', 'n/a')}",
                f"- Peak CUDA allocated bytes: {row['inference_metrics'].get('cuda_peak_allocated_bytes', 'n/a')}",
                f"- Generation seconds: {row['inference_metrics'].get('generation_seconds', 'n/a')}",
                f"- Prompt / completion tokens: {row['inference_metrics'].get('prompt_tokens', 'n/a')} / {row['inference_metrics'].get('completion_tokens', 'n/a')}",
                "",
            ])
    lines.extend([
        "## Review guidance", "",
        "Compare factual correctness, instruction following, uncertainty calibration, exception handling, Chinese quality, and regressions. A faster route is not preferable if it fails the required quality floor. Check injected experience IDs against their approval history.",
        "",
    ])
    return "\n".join(lines)


def build_outcome_template(result: dict[str, Any], rubric_version: str = "g1-human-review-v1") -> list[dict[str, Any]]:
    """Create one blank independent-review label for every task/route pair."""
    route_names = {
        "base": "base_generation",
        "adapter": "adapter_generation",
        "adapter_with_experience": "experience_assisted_generation",
    }
    rows = []
    for condition, route in route_names.items():
        for item in result["conditions"][condition]:
            rows.append({
                "task_id": item["task_id"],
                "task_class": result["task_class"],
                "route": route,
                "outcome": "",
                "evaluator_id": "",
                "rubric_version": rubric_version,
                "notes": "",
            })
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Paired G1 base/adapter/experience evaluation")
    parser.add_argument("--store", required=True, help="Initialized G1 store containing reviewed experiences")
    parser.add_argument("--adapter", required=True, help="Candidate PEFT adapter directory")
    parser.add_argument("--lineage", default=None, help="Optional lineage.json; auto-detected when adjacent")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--base-revision", default=None,
                        help="Optional pinned revision; otherwise read the exact revision from adapter lineage")
    parser.add_argument("--eval-file", default="projects/g1/data/eval.jsonl")
    parser.add_argument("--allow-eval-file-mismatch", action="store_true",
                        help="Allow a separately reviewed held-out set whose hash differs from adapter lineage")
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--task-class", default="heldout-reasoning",
                        help="Caller-declared class label for paired route measurements")
    parser.add_argument("--route-measurements", default=None,
                        help="Append privacy-minimized route measurements to this JSONL file")
    parser.add_argument("--outcomes-template", default=None,
                        help="Write a blank independent-review JSONL template for every task/route pair")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be at least 1")
    if not args.task_class.strip():
        raise ValueError("--task-class must be non-empty")

    from individual import IndividualStore
    from inference import TransformersBackend, inspect_adapter
    from judgment import JudgmentStore

    store_root = Path(args.store)
    individual = IndividualStore(store_root)
    individual.identity()
    if individual.state()["lifecycle"] != "running":
        raise RuntimeError("G1 is paused; resume it before evaluation.")

    eval_path = Path(args.eval_file)
    rows = load_evaluation(eval_path)
    adapter_metadata = inspect_adapter(
        args.base_model, args.adapter, args.base_revision, args.lineage
    )
    resolved_base_revision = adapter_metadata["resolved_base_revision"]
    eval_hash, eval_hash_pinned = verify_evaluation_hash(
        eval_path, adapter_metadata.get("lineage"), args.allow_eval_file_mismatch
    )
    if not eval_hash_pinned:
        print("WARNING: adapter lineage does not pin eval_file_sha256; dataset identity is not provenance-verified.")
    judgments = JudgmentStore(store_root)

    print(f"Loaded {len(rows)} held-out prompts.")
    print("Loading base model...")
    base_backend = TransformersBackend(
        args.base_model, base_revision=resolved_base_revision
    )
    base_results = _run_condition(rows, base_backend, None, args.max_new_tokens)
    base_runtime = {
        "model_load_seconds": base_backend.model_load_seconds,
        "tokenizer_source": base_backend.tokenizer_source,
        "compute_dtype": str(base_backend.compute_dtype),
    }
    del base_backend

    import gc
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    print("Loading candidate adapter...")
    adapter_backend = TransformersBackend(
        args.base_model, args.adapter,
        base_revision=resolved_base_revision, lineage_path=args.lineage
    )
    adapter_results = _run_condition(rows, adapter_backend, None, args.max_new_tokens)
    adapter_runtime = {
        "model_load_seconds": adapter_backend.model_load_seconds,
        "tokenizer_source": adapter_backend.tokenizer_source,
        "compute_dtype": str(adapter_backend.compute_dtype),
        "resolved_base_revision": adapter_backend.resolved_base_revision,
    }
    experience_results = _run_condition(
        rows, adapter_backend,
        lambda task: judgments.authorized_candidates(task, task, 3),
        args.max_new_tokens,
    )

    output_path = Path(args.output) if args.output else Path(args.adapter).expanduser().resolve().parent / "g1_paired_runtime_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_id = str(uuid.uuid4())
    adapter_fingerprint = fingerprint_directory(args.adapter)
    route_measurements_path = (
        Path(args.route_measurements) if args.route_measurements
        else output_path.with_name(f"g1_paired_route_measurements_{run_id[:8]}.jsonl")
    )
    outcomes_template_path = (
        Path(args.outcomes_template) if args.outcomes_template
        else output_path.with_name(f"g1_paired_outcomes_template_{run_id[:8]}.jsonl")
    )
    result = {
        "schema_version": 1,
        "evaluation_run_id": run_id,
        "task_class": args.task_class,
        "route_measurements_file": str(route_measurements_path.resolve()),
        "outcomes_template_file": str(outcomes_template_path.resolve()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_dataset": str(eval_path.resolve()),
        "evaluation_dataset_sha256": eval_hash,
        "evaluation_dataset_hash_pinned_in_lineage": eval_hash_pinned,
        "base_model": args.base_model,
        "base_revision": resolved_base_revision,
        "adapter_path": str(Path(args.adapter).expanduser().resolve()),
        "adapter_lineage_path": adapter_metadata.get("lineage_path"),
        "adapter_hashes_verified": adapter_metadata["adapter_hashes_verified"],
        "adapter_fingerprint": adapter_fingerprint,
        "runtime": {"base": base_runtime, "adapter": adapter_runtime},
        "max_new_tokens": args.max_new_tokens,
        "conditions": {
            "base": base_results,
            "adapter": adapter_results,
            "adapter_with_experience": experience_results,
        },
        "interpretation": (
            "Outputs and runtime measurements only. No automatic correctness score or adapter promotion. "
            "Human review against the held-out references is required."
        ),
    }
    for condition_rows in result["conditions"].values():
        for row in condition_rows:
            row["task_id"] = f"{run_id}-{row['id']}"
    serialized = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temp_path.write_text(serialized, encoding="utf-8")
    temp_path.replace(output_path)
    report_path = output_path.with_suffix(".md")
    report_temp = report_path.with_suffix(report_path.suffix + ".tmp")
    report_temp.write_text(render_markdown_report(result), encoding="utf-8")
    report_temp.replace(report_path)

    measurement_routes = [
        ("base", "base_generation", False),
        ("adapter", "adapter_generation", True),
        ("adapter_with_experience", "experience_assisted_generation", True),
    ]
    for condition_key, route_name, adapter_enabled in measurement_routes:
        for row in result["conditions"][condition_key]:
            metrics = row["inference_metrics"]
            append_route_measurement(
                route_measurements_path,
                route=route_name,
                duration_ms=row["elapsed_seconds"] * 1000.0,
                task_class=args.task_class,
                task_id=row["task_id"],
                metadata={
                    "backend": "transformers-peft",
                    "base_model": args.base_model,
                    "base_revision": resolved_base_revision,
                    "adapter_enabled": adapter_enabled,
                    "adapter_fingerprint": adapter_fingerprint if adapter_enabled else None,
                    "compute_dtype": metrics.get("compute_dtype"),
                    "generation_seconds": metrics.get("generation_seconds"),
                    "prompt_tokens": metrics.get("prompt_tokens"),
                    "completion_tokens": metrics.get("completion_tokens"),
                    "device": metrics.get("device"),
                    "experience_records_used": len(row["experience_ids"]),
                    "retrieval_seconds": row["retrieval_seconds"],
                },
            )
    print(f"Wrote paired results: {output_path}")
    print(f"Result SHA-256: {sha256_file(output_path)}")
    print(f"Wrote human-readable review report: {report_path}")
    print(f"Appended cost telemetry: {route_measurements_path}")
    template_rows = build_outcome_template(result)
    outcomes_template_path.parent.mkdir(parents=True, exist_ok=True)
    outcomes_template_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in template_rows),
        encoding="utf-8",
    )
    print(f"Wrote blank independent-review labels: {outcomes_template_path}")
    print("Human review is required; this script does not declare G1 successful.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
