#!/usr/bin/env python3
"""Minimal persistent runtime scaffold for a G1 individual.

Standard-library only. This stores identity, lifecycle state, experiences,
and an append-only event log. It does not load a language model.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from measurement import append_route_measurement


_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
EXPERIENCE_KINDS = {"success", "failure", "counterexample", "neutral", "unclassified"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def lexical_terms(text: str) -> set[str]:
    """Return lightweight lexical terms, including overlapping Han bigrams.

    This is a retrieval aid, not semantic understanding. Han bigrams improve
    Chinese phrase matching without adding a tokenizer dependency.
    """
    terms: set[str] = set()
    pattern = r"[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+"
    for match in re.finditer(pattern, text.lower()):
        token = match.group(0)
        if _CJK_RE.fullmatch(token):
            if len(token) == 1:
                terms.add(token)
            else:
                terms.update(token[index:index + 2] for index in range(len(token) - 1))
        elif len(token) > 1:
            terms.add(token)
    return terms


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


class IndividualStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.identity_path = self.root / "identity.json"
        self.state_path = self.root / "state.json"
        self.experiences_path = self.root / "experiences.jsonl"
        self.experience_status_path = self.root / "experience_status.jsonl"
        self.events_path = self.root / "events.jsonl"
        self.lock_path = self.root / ".runtime.lock"

    @contextmanager
    def _exclusive_lock(self):
        """Cross-process exclusive lock for lifecycle transitions and commits."""
        self.root.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as handle:
            if os.name == "nt":
                import msvcrt
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(bytes([0]))
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def commit_guard(self):
        """Hold the lifecycle lock while a completed turn is durably committed."""
        with self._exclusive_lock():
            self._require_initialized()
            state = self.state()
            if state["lifecycle"] != "running":
                raise RuntimeError("Individual is paused; refusing to commit a conversation turn.")
            yield state["state_version"]

    def _event(self, event_type: str, details: dict[str, Any] | None = None) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        event = {"timestamp": utc_now(), "type": event_type, "details": details or {}}
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def initialize(
        self,
        name: str,
        parent_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
        adapter_ref: str = "unregistered-candidate",
    ) -> dict[str, Any]:
        with self._exclusive_lock():
            if self.identity_path.exists():
                raise FileExistsError(f"Store already initialized: {self.root}")
            identity = {
                "individual_id": str(uuid.uuid4()),
                "name": name,
                "created_at": utc_now(),
                "lineage": {
                    "parent_model": parent_model,
                    "adapter_ref": adapter_ref,
                    "adapter_status": "candidate-unverified",
                },
                "schema_version": 1,
            }
            state = {"lifecycle": "running", "updated_at": utc_now(), "state_version": 1}
            write_json(self.identity_path, identity)
            write_json(self.state_path, state)
            self.experiences_path.touch(exist_ok=True)
            self._event("initialized", {"individual_id": identity["individual_id"]})
            return identity

    def _require_initialized(self) -> None:
        if not self.identity_path.exists() or not self.state_path.exists():
            raise RuntimeError("Store is not initialized. Run the init command first.")

    def identity(self) -> dict[str, Any]:
        self._require_initialized()
        return read_json(self.identity_path)

    def state(self) -> dict[str, Any]:
        self._require_initialized()
        return read_json(self.state_path)

    def _require_running(self) -> None:
        if self.state()["lifecycle"] != "running":
            raise RuntimeError("Individual is paused; resume it before writing experiences.")

    def remember(
        self,
        context: str,
        claim: str,
        evidence: str,
        outcome: str,
        scope: str,
        failure_condition: str,
        confidence: float,
        source: str,
        tags: list[str] | None = None,
        experience_kind: str = "unclassified",
    ) -> dict[str, Any]:
        with self._exclusive_lock():
            self._require_initialized()
            self._require_running()
            if not 0.0 <= confidence <= 1.0:
                raise ValueError("confidence must be between 0.0 and 1.0")
            if experience_kind not in EXPERIENCE_KINDS:
                raise ValueError(f"experience_kind must be one of: {', '.join(sorted(EXPERIENCE_KINDS))}")
            record = {
                "experience_id": str(uuid.uuid4()),
                "created_at": utc_now(),
                "kind": experience_kind,
                "context": context,
                "candidate_claim": claim,
                "evidence": evidence,
                "observed_outcome": outcome,
                "applicability_scope": scope,
                "failure_conditions": failure_condition,
                "confidence": confidence,
                "source": source,
                "tags": tags or [],
                "status": "unreviewed-experience",
            }
            with self.experiences_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._event("experience_recorded", {
                "experience_id": record["experience_id"],
                "kind": experience_kind,
            })
            return record

    def experiences(self, include_inactive: bool = False) -> list[dict[str, Any]]:
        """Return experience records; inactive records are hidden by default."""
        self._require_initialized()
        if not self.experiences_path.exists():
            return []
        records = []
        for line in self.experiences_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
        if include_inactive or not self.experience_status_path.exists():
            return records
        inactive = set()
        for line in self.experience_status_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                status = json.loads(line)
                if status.get("status") == "inactive":
                    inactive.add(status.get("experience_id"))
                elif status.get("status") == "active":
                    inactive.discard(status.get("experience_id"))
        return [record for record in records if record.get("experience_id") not in inactive]

    def set_experience_active(self, experience_id: str, active: bool = False) -> dict[str, Any]:
        """Append an auditable activation/deactivation event; never erase source records."""
        if not isinstance(active, bool):
            raise ValueError("active must be a boolean")
        with self._exclusive_lock():
            self._require_initialized()
            known = {row.get("experience_id") for row in self.experiences(include_inactive=True)}
            if experience_id not in known:
                raise KeyError(f"Unknown experience_id: {experience_id}")
            current_active = any(row.get("experience_id") == experience_id
                                 for row in self.experiences(include_inactive=False))
            if current_active == active:
                return {"experience_id": experience_id,
                        "status": "active" if active else "inactive",
                        "changed": False}
            event = {"experience_id": experience_id,
                     "status": "active" if active else "inactive",
                     "created_at": utc_now()}
            with self.experience_status_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False))
                handle.write(chr(10))
            self._event("experience_status_changed", {
                "experience_id": experience_id, "status": event["status"]})
            return {**event, "changed": True}

    def recall(
        self,
        query: str,
        limit: int = 5,
        experience_kind: str | None = None,
        min_overlap: int = 2,
    ) -> list[dict[str, Any]]:
        """Conservative lexical baseline; scores do not measure truth or applicability."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if isinstance(min_overlap, bool) or not isinstance(min_overlap, int) or min_overlap < 1:
            raise ValueError("min_overlap must be a positive integer")
        if experience_kind is not None and experience_kind not in EXPERIENCE_KINDS:
            raise ValueError(f"experience_kind must be one of: {', '.join(sorted(EXPERIENCE_KINDS))}")
        terms = lexical_terms(query)
        if not terms:
            return []
        required_overlap = min(min_overlap, len(terms))
        scored = []
        for record in self.experiences():
            if experience_kind is not None and record.get("kind", "unclassified") != experience_kind:
                continue
            searchable = " ".join(
                str(record.get(key, ""))
                for key in (
                    "context", "candidate_claim", "evidence", "observed_outcome",
                    "applicability_scope", "failure_conditions", "source", "tags",
                )
            )
            score = len(terms & lexical_terms(searchable))
            if score >= required_overlap:
                scored.append((score, record))
        scored.sort(key=lambda item: (item[0], item[1]["created_at"]), reverse=True)
        return [{"lexical_score": score, **record} for score, record in scored[:limit]]

    def set_lifecycle(self, target: str) -> dict[str, Any]:
        if target not in {"running", "paused"}:
            raise ValueError("target lifecycle must be running or paused")
        with self._exclusive_lock():
            self._require_initialized()
            current = self.state()
            if current["lifecycle"] == target:
                return current
            updated = {
                "lifecycle": target,
                "updated_at": utc_now(),
                "state_version": current.get("state_version", 0) + 1,
            }
            write_json(self.state_path, updated)
            self._event("lifecycle_changed", {"from": current["lifecycle"], "to": target})
            return updated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="G1 individual runtime scaffold")
    parser.add_argument("--store", required=True, help="Local directory for this individual's records")
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init")
    init.add_argument("--name", required=True)
    init.add_argument("--parent-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    init.add_argument("--adapter-ref", default="unregistered-candidate")

    sub.add_parser("status")
    sub.add_parser("pause")
    sub.add_parser("resume")

    remember = sub.add_parser("remember")
    for flag in ("context", "claim", "evidence", "outcome", "scope", "failure-condition", "source"):
        remember.add_argument("--" + flag, required=True)
    remember.add_argument("--confidence", type=float, required=True)
    remember.add_argument("--tag", action="append", default=[])
    remember.add_argument("--kind", choices=sorted(EXPERIENCE_KINDS), default="unclassified")

    recall = sub.add_parser("recall")
    deactivate = sub.add_parser("deactivate", help="Disable an experience without deleting its audit record")
    deactivate.add_argument("--experience-id", required=True)
    activate = sub.add_parser("activate", help="Re-enable a previously disabled experience")
    activate.add_argument("--experience-id", required=True)

    recall.add_argument("--query", required=True)
    recall.add_argument("--limit", type=int, default=5)
    recall.add_argument("--kind", choices=sorted(EXPERIENCE_KINDS), default=None)
    recall.add_argument("--min-overlap", type=int, default=2,
                        help="Minimum number of distinct query terms that must match (default: 2)")
    recall.add_argument("--task-class", default=None, help="Optional caller-declared task class for measurement")
    recall.add_argument("--task-id", default=None, help="Optional shared ID for paired route measurements")
    recall.add_argument("--measurements-file", default=None, help="Route measurement JSONL path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = IndividualStore(args.store)
    try:
        if args.command == "init":
            result = store.initialize(args.name, args.parent_model, args.adapter_ref)
        elif args.command == "status":
            result = {"identity": store.identity(), "state": store.state(),
                      "experience_count": len(store.experiences())}
        elif args.command == "pause":
            result = store.set_lifecycle("paused")
        elif args.command == "resume":
            result = store.set_lifecycle("running")
        elif args.command == "remember":
            result = store.remember(
                context=args.context, claim=args.claim, evidence=args.evidence,
                outcome=args.outcome, scope=args.scope,
                failure_condition=args.failure_condition, confidence=args.confidence,
                source=args.source, tags=args.tag, experience_kind=args.kind,
            )
        elif args.command == "deactivate":
            result = store.set_experience_active(args.experience_id, False)
        elif args.command == "activate":
            result = store.set_experience_active(args.experience_id, True)
        elif args.command == "recall":
            started = time.perf_counter()
            result = store.recall(args.query, args.limit, args.kind, args.min_overlap)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            measurement_path = args.measurements_file or str(Path(args.store) / "metrics" / "route_measurements.jsonl")
            append_route_measurement(
                measurement_path, route="experience_retrieval", duration_ms=elapsed_ms,
                task_class=args.task_class, task_id=args.task_id,
                metadata={"candidate_count": len(result), "limit": args.limit,
                          "min_overlap": args.min_overlap, "experience_kind_filter": args.kind,
                          "retrieval_method": "lexical_overlap"},
            )
        else:
            raise AssertionError("unhandled command")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
