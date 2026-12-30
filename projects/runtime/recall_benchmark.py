#!/usr/bin/env python3
"""Measure lexical experience retrieval against manually labeled query cases.

This is an offline evaluation tool. It does not write to memory, judge truth,
or authorize retrieved experiences for model prompting.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from individual import IndividualStore


LANGUAGES = {"en", "zh", "mixed", "other"}


def validate_cases(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("benchmark file must contain a JSON array")
    normalized = []
    seen_ids = set()
    for index, row in enumerate(value):
        if not isinstance(row, dict):
            raise ValueError(f"case {index} must be a JSON object")
        case_id = row.get("case_id")
        query = row.get("query")
        language = row.get("language", "other")
        expected = row.get("expected_experience_ids")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"case {index}: case_id must be non-empty")
        if case_id in seen_ids:
            raise ValueError(f"duplicate case_id: {case_id}")
        seen_ids.add(case_id)
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"case {case_id}: query must be non-empty")
        if language not in LANGUAGES:
            raise ValueError(f"case {case_id}: language must be one of {sorted(LANGUAGES)}")
        if not isinstance(expected, list) or any(not isinstance(item, str) or not item for item in expected):
            raise ValueError(f"case {case_id}: expected_experience_ids must be a list of non-empty strings")
        if len(expected) != len(set(expected)):
            raise ValueError(f"case {case_id}: expected experience IDs must be unique")
        normalized.append({
            "case_id": case_id,
            "query": query.strip(),
            "language": language,
            "expected_experience_ids": expected,
        })
    return normalized


def evaluate_cases(
    cases: list[dict[str, Any]],
    recall: Callable[[str, int], list[dict[str, Any]]],
    k: int = 5,
) -> dict[str, Any]:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    cases = validate_cases(cases)
    per_case = []
    by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for case in cases:
        expected = set(case["expected_experience_ids"])
        retrieved_rows = recall(case["query"], k)
        retrieved = [row.get("experience_id") for row in retrieved_rows[:k]]
        retrieved = [item for item in retrieved if isinstance(item, str)]
        hits = [item for item in retrieved if item in expected]
        is_negative = not expected
        false_positives = [item for item in retrieved if item not in expected]
        precision = len(set(hits)) / k if not is_negative else None
        precision_at_returned = len(set(hits)) / len(retrieved) if retrieved and not is_negative else (0.0 if not is_negative else None)
        recall_score = len(set(hits)) / len(expected) if expected else None
        reciprocal_rank = (
            next((1.0 / rank for rank, item in enumerate(retrieved, 1) if item in expected), 0.0)
            if expected else None
        )
        metrics = {
            "precision_at_k": precision,
            "precision_at_returned": precision_at_returned,
            "recall_at_k": recall_score,
            "reciprocal_rank": reciprocal_rank,
            "negative_query_false_positive": bool(false_positives) if is_negative else None,
        }
        by_language[case["language"]].append(metrics)
        per_case.append({
            "case_id": case["case_id"],
            "language": case["language"],
            "query": case["query"],
            "expected_count": len(expected),
            "is_negative_query": is_negative,
            "retrieved_ids": retrieved,
            "relevant_hits": sorted(set(hits)),
            "false_positive_ids": false_positives,
            "missed_relevant_ids": sorted(expected - set(retrieved)),
            **metrics,
        })

    def average(rows: list[dict[str, Any]], key: str) -> float | None:
        values = [row[key] for row in rows if row.get(key) is not None]
        return sum(values) / len(values) if values else None

    def summary_for(rows: list[dict[str, Any]]) -> dict[str, Any]:
        negatives = [row for row in rows if row["negative_query_false_positive"] is not None]
        return {
            "query_count": len(rows),
            "positive_query_count": sum(row["recall_at_k"] is not None for row in rows),
            "negative_query_count": len(negatives),
            "macro_precision_at_k_positive_queries": average(rows, "precision_at_k"),
            "macro_precision_at_returned_positive_queries": average(rows, "precision_at_returned"),
            "macro_recall_at_k_positive_queries": average(rows, "recall_at_k"),
            "mrr_positive_queries": average(rows, "reciprocal_rank"),
            "negative_query_false_positive_rate": average(negatives, "negative_query_false_positive"),
        }

    summary = {
        language: summary_for(rows)
        for language, rows in sorted(by_language.items())
    }
    all_metrics = [metric for rows in by_language.values() for metric in rows]
    overall = summary_for(all_metrics)
    return {
        "benchmark": "lexical-experience-retrieval-v1.1",
        "k": k,
        "query_count": len(cases),
        "overall": overall,
        "by_language": summary,
        "cases": per_case,
        "limitations": [
            "Metrics are only as reliable as the manually labeled relevant-ID sets.",
            "Lexical retrieval scores do not establish truth, freshness, or task applicability.",
            "Negative queries are excluded from precision, recall, and MRR; they are measured separately by query-level false-positive rate.",
            "This benchmark does not authorize memory injection into model prompts.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark G1 lexical experience retrieval")
    parser.add_argument("--store", required=True, help="Initialized individual memory store")
    parser.add_argument("--cases", required=True, help="JSON array of manually labeled retrieval cases")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)
    try:
        cases = validate_cases(json.loads(Path(args.cases).read_text(encoding="utf-8")))
        store = IndividualStore(args.store)
        result = evaluate_cases(cases, lambda query, limit: store.recall(query, limit), args.k)
        rendered = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0
    except (OSError, json.JSONDecodeError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
