#!/usr/bin/env python3
"""Interactive chat entry point for a G1 individual runtime."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from conversation import ConversationEngine, ConversationStore
from individual import IndividualStore
from inference import TransformersBackend
from judgment import JudgmentStore
from measurement import append_route_measurement


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chat with a model attached to an individual store")
    parser.add_argument("--store", required=True, help="Initialized individual store")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--base-revision", default=None, help="Pin an exact Hugging Face model revision")
    parser.add_argument("--adapter", default=None, help="Local PEFT adapter directory; omit for base model")
    parser.add_argument("--lineage", default=None, help="Optional lineage.json path; adjacent manifests are auto-detected")
    parser.add_argument("--session", default=None, help="Existing session UUID to resume")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--history-turns", type=int, default=12)
    parser.add_argument("--metrics-file", default=None, help="Append privacy-minimized inference metrics JSONL")
    parser.add_argument("--task-class", default=None, help="Optional caller-declared task class for route measurements")
    parser.add_argument("--route-name", default=None, help="Explicit route label used by paired evaluation")
    parser.add_argument("--experience-assist", action="store_true", help="Opt in to exact-task reviewed/applicable experience evidence")
    parser.add_argument("--experience-limit", type=int, default=3, help="Maximum approved experience records per turn")
    parser.add_argument("--task-id-prefix", default=None, help="Stable prefix for reproducible task IDs across paired runs")
    parser.add_argument("--route-measurements-file", default=None, help="Route measurement JSONL path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        individual = IndividualStore(args.store)
        identity = individual.identity()

        def lifecycle_token() -> int | None:
            state = individual.state()
            return state["state_version"] if state["lifecycle"] == "running" else None

        if lifecycle_token() is None:
            raise RuntimeError("Individual is paused. Resume it before starting chat.")

        backend = TransformersBackend(
            args.base_model,
            args.adapter,
            base_revision=args.base_revision,
            lineage_path=args.lineage,
        )
        metrics_path = Path(args.metrics_file) if args.metrics_file else Path(args.store) / "metrics" / "inference.jsonl"
        route_metrics_path = Path(args.route_measurements_file) if args.route_measurements_file else Path(args.store) / "metrics" / "route_measurements.jsonl"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        conversations = ConversationStore(args.store)
        session_id = args.session or conversations.new_session()
        # Validate a resumed session before entering the input loop.
        conversations.turns(session_id)
        if args.experience_limit < 1:
            raise ValueError("--experience-limit must be at least 1")
        if args.task_class is not None and not args.task_class.strip():
            raise ValueError("--task-class must be non-empty when provided")
        judgment_store = JudgmentStore(args.store) if args.experience_assist else None
        experience_provider = (
            lambda task: judgment_store.authorized_candidates(task, task, args.experience_limit)
            if judgment_store is not None else None
        )
        route_name = args.route_name or (
            "experience_assisted_generation" if args.experience_assist else "reasoning_only_generation"
        )
        engine = ConversationEngine(
            conversations,
            backend,
            args.history_turns,
            lifecycle_token=lifecycle_token,
            commit_guard=individual.commit_guard,
            experience_provider=experience_provider,
        )

        print(f"{identity['name']} [{identity['individual_id']}]")
        print(f"Session: {session_id}")
        if backend.resolved_base_revision:
            print(f"Base model revision: {backend.resolved_base_revision}")
        if backend.adapter_metadata is not None:
            if backend.adapter_metadata["adapter_hashes_verified"]:
                print("Adapter integrity: SHA-256 manifest verified")
            else:
                print("Adapter integrity: unverified (no complete SHA-256 manifest)")
        print("输入 /exit 结束本次运行；对话会保存为会话记录，不会自动写入长期经验。")
        turn_index = 0
        while True:
            if lifecycle_token() is None:
                print("检测到暂停状态，聊天进程已停止。")
                break
            try:
                user_text = input("\n你> ").strip()
            except EOFError:
                break
            if user_text.lower() in {"/exit", "/quit"}:
                break
            if not user_text:
                continue
            turn_index += 1
            route_task_id = f"{args.task_id_prefix}-{turn_index:06d}" if args.task_id_prefix else None
            route_started = time.perf_counter()
            answer = engine.reply(session_id, user_text, args.max_new_tokens)
            route_elapsed_ms = (time.perf_counter() - route_started) * 1000.0
            if args.task_class is not None:
                append_route_measurement(
                    route_metrics_path, route=route_name, duration_ms=route_elapsed_ms,
                    task_class=args.task_class, task_id=route_task_id,
                    metadata={"backend": backend.backend_name, "base_model": args.base_model,
                              "base_revision": backend.resolved_base_revision,
                              "adapter_enabled": bool(args.adapter),
                              "adapter_fingerprint": backend.adapter_fingerprint,
                              "compute_dtype": backend.last_metrics.get("compute_dtype"),
                              "generation_seconds": backend.last_metrics.get("generation_seconds"),
                              "prompt_tokens": backend.last_metrics.get("prompt_tokens"),
                              "completion_tokens": backend.last_metrics.get("completion_tokens"),
                              "device": backend.last_metrics.get("device"),
                              "experience_records_used": len(engine.last_experience_ids),
                              "retrieval_seconds": engine.last_retrieval_seconds},
                )
            metrics = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "session_id": session_id,
                "backend": backend.backend_name,
                "base_model": args.base_model,
                "base_revision": backend.resolved_base_revision,
                "adapter_enabled": bool(args.adapter),
                "model_load_seconds": backend.model_load_seconds,
                **backend.last_metrics,
                "privacy": "No prompt or completion text is recorded.",
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            print("\n" + identity["name"] + "> " + answer)
        print(f"Session saved: {session_id}")
        print(f"Inference metrics: {metrics_path}")
        if args.task_class is not None:
            print(f"Route measurements: {route_metrics_path}")
        else:
            print("Route measurements skipped; supply --task-class to enable cost telemetry.")
        return 0
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
