#!/usr/bin/env python3
"""Append-only human review and task-specific applicability judgments.

This module records judgments; it does not infer semantic applicability or
make retrieved experiences authoritative instructions.
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from individual import IndividualStore


REVIEW_DECISIONS = {"accepted", "limited", "rejected", "needs-more-evidence"}
SCOPE_CHECKS = {"satisfied", "violated", "unknown"}
FAILURE_CHECKS = {"not-triggered", "triggered", "unknown"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JudgmentStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.individual = IndividualStore(self.root)
        self.reviews_path = self.root / "reviews.jsonl"
        self.assessments_path = self.root / "applicability.jsonl"

    def _require_experience(self, experience_id: str) -> dict[str, Any]:
        self.individual._require_initialized()
        for record in self.individual.experiences():
            if record.get("experience_id") == experience_id:
                return record
        raise KeyError(f"Unknown experience_id: {experience_id}")

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
        return rows

    @staticmethod
    def _append(path: Path, record: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def reviews(self, experience_id: str | None = None) -> list[dict[str, Any]]:
        rows = self._read_jsonl(self.reviews_path)
        if experience_id is not None:
            rows = [row for row in rows if row.get("experience_id") == experience_id]
        return rows

    def assessments(self, experience_id: str | None = None) -> list[dict[str, Any]]:
        rows = self._read_jsonl(self.assessments_path)
        if experience_id is not None:
            rows = [row for row in rows if row.get("experience_id") == experience_id]
        return rows

    def latest_review(self, experience_id: str) -> dict[str, Any] | None:
        rows = self.reviews(experience_id)
        return rows[-1] if rows else None

    def review(
        self,
        experience_id: str,
        reviewer: str,
        decision: str,
        rationale: str,
        notes: list[str] | None = None,
    ) -> dict[str, Any]:
        with self.individual._exclusive_lock():
            self._require_experience(experience_id)
            if decision not in REVIEW_DECISIONS:
                raise ValueError(f"decision must be one of: {', '.join(sorted(REVIEW_DECISIONS))}")
            if not reviewer.strip() or not rationale.strip():
                raise ValueError("reviewer and rationale must be non-empty")
            row = {
                "review_id": str(uuid.uuid4()),
                "experience_id": experience_id,
                "created_at": utc_now(),
                "reviewer": reviewer.strip(),
                "decision": decision,
                "rationale": rationale.strip(),
                "notes": [item.strip() for item in (notes or []) if item.strip()],
            }
            self._append(self.reviews_path, row)
            self.individual._event("experience_review_recorded", {
                "experience_id": experience_id,
                "review_id": row["review_id"],
                "decision": decision,
            })
            return row

    def assess_applicability(
        self,
        experience_id: str,
        assessor: str,
        task_context: str,
        scope_check: str,
        failure_check: str,
        rationale: str,
    ) -> dict[str, Any]:
        with self.individual._exclusive_lock():
            self._require_experience(experience_id)
            if scope_check not in SCOPE_CHECKS:
                raise ValueError(f"scope_check must be one of: {', '.join(sorted(SCOPE_CHECKS))}")
            if failure_check not in FAILURE_CHECKS:
                raise ValueError(f"failure_check must be one of: {', '.join(sorted(FAILURE_CHECKS))}")
            if not assessor.strip() or not task_context.strip() or not rationale.strip():
                raise ValueError("assessor, task_context, and rationale must be non-empty")

            if scope_check == "violated" or failure_check == "triggered":
                decision = "not-applicable"
            elif scope_check == "satisfied" and failure_check == "not-triggered":
                decision = "applicable"
            else:
                decision = "uncertain"

            latest = self.latest_review(experience_id)
            review_decision = latest["decision"] if latest else "unreviewed"
            if decision == "applicable" and review_decision not in {"accepted", "limited"}:
                raise RuntimeError(
                    "Cannot mark an experience applicable until its latest review is accepted or limited."
                )

            row = {
                "assessment_id": str(uuid.uuid4()),
                "experience_id": experience_id,
                "created_at": utc_now(),
                "assessor": assessor.strip(),
                "task_context": task_context.strip(),
                "scope_check": scope_check,
                "failure_check": failure_check,
                "decision": decision,
                "review_decision_at_assessment": review_decision,
                "rationale": rationale.strip(),
            }
            self._append(self.assessments_path, row)
            self.individual._event("experience_applicability_assessed", {
                "experience_id": experience_id,
                "assessment_id": row["assessment_id"],
                "decision": decision,
            })
            return row

    def history(self, experience_id: str) -> dict[str, Any]:
        with self.individual._exclusive_lock():
            experience = self._require_experience(experience_id)
            reviews = self.reviews(experience_id)
            assessments = self.assessments(experience_id)
            return {
                "experience": experience,
                "latest_review": reviews[-1] if reviews else None,
                "review_history": reviews,
                "applicability_history": assessments,
            }


    def authorized_candidates(self, query: str, task_context: str, limit: int = 5) -> list[dict[str, Any]]:
        """Return only reviewed records approved for this exact task context."""
        if not task_context.strip():
            raise ValueError("task_context must be non-empty")
        with self.individual._exclusive_lock():
            candidates = self.individual.recall(query, limit)
            latest_reviews: dict[str, dict[str, Any]] = {}
            latest_assessments: dict[str, dict[str, Any]] = {}
            for row in self.reviews():
                latest_reviews[row["experience_id"]] = row
            for row in self.assessments():
                latest_assessments[row["experience_id"]] = row
            authorized = []
            for candidate in candidates:
                experience_id = candidate["experience_id"]
                review = latest_reviews.get(experience_id)
                assessment = latest_assessments.get(experience_id)
                if not review or review.get("decision") not in {"accepted", "limited"}:
                    continue
                if not assessment or assessment.get("decision") != "applicable":
                    continue
                if assessment.get("task_context") != task_context.strip():
                    continue
                if assessment.get("review_decision_at_assessment") not in {"accepted", "limited"}:
                    continue
                authorized.append({
                    **candidate,
                    "review_decision": review["decision"],
                    "applicability_assessment_id": assessment["assessment_id"],
                    "applicability_assessor": assessment["assessor"],
                })
            return authorized

    def recall_candidates(
        self,
        query: str,
        limit: int = 5,
        experience_kind: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return lexical candidates with governance labels, not applicability claims."""
        with self.individual._exclusive_lock():
            candidates = self.individual.recall(query, limit, experience_kind)
            latest_reviews: dict[str, dict[str, Any]] = {}
            latest_assessments: dict[str, dict[str, Any]] = {}
            for row in self.reviews():
                latest_reviews[row["experience_id"]] = row
            for row in self.assessments():
                latest_assessments[row["experience_id"]] = row

            enriched = []
            for candidate in candidates:
                experience_id = candidate["experience_id"]
                review = latest_reviews.get(experience_id)
                prior_assessment = latest_assessments.get(experience_id)
                enriched.append({
                    **candidate,
                    "review_decision": review["decision"] if review else "unreviewed",
                    "latest_review": review,
                    "prior_applicability_assessment": prior_assessment,
                    "prior_assessment_is_current_authorization": False,
                })
            return enriched

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Record auditable G1 experience judgments")
    parser.add_argument("--store", required=True, help="Initialized individual store")
    sub = parser.add_subparsers(dest="command", required=True)

    review = sub.add_parser("review", help="Review the quality of a stored experience")
    review.add_argument("--experience-id", required=True)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--decision", choices=sorted(REVIEW_DECISIONS), required=True)
    review.add_argument("--rationale", required=True)
    review.add_argument("--note", action="append", default=[])

    assess = sub.add_parser("assess", help="Assess applicability to one concrete task context")
    assess.add_argument("--experience-id", required=True)
    assess.add_argument("--assessor", required=True)
    assess.add_argument("--task-context", required=True)
    assess.add_argument("--scope-check", choices=sorted(SCOPE_CHECKS), required=True)
    assess.add_argument("--failure-check", choices=sorted(FAILURE_CHECKS), required=True)
    assess.add_argument("--rationale", required=True)

    history = sub.add_parser("history", help="Show review and applicability history")
    history.add_argument("--experience-id", required=True)

    candidates = sub.add_parser("candidates", help="Recall experiences with review labels")
    candidates.add_argument("--query", required=True)
    candidates.add_argument("--limit", type=int, default=5)
    candidates.add_argument("--kind", choices=sorted({"success", "failure", "counterexample", "neutral", "unclassified"}))

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = JudgmentStore(args.store)
    try:
        if args.command == "review":
            result = store.review(
                args.experience_id, args.reviewer, args.decision, args.rationale, args.note
            )
        elif args.command == "assess":
            result = store.assess_applicability(
                args.experience_id, args.assessor, args.task_context,
                args.scope_check, args.failure_check, args.rationale,
            )
        elif args.command == "history":
            result = store.history(args.experience_id)
        elif args.command == "candidates":
            result = store.recall_candidates(args.query, args.limit, args.kind)
        else:
            raise AssertionError("unhandled command")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
