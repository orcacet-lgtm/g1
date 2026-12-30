#!/usr/bin/env python3
"""Run the small, synthetic bilingual lexical-retrieval benchmark fixture."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from individual import IndividualStore
from recall_benchmark import evaluate_cases, validate_cases


ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_benchmark(k: int = 3) -> dict:
    corpus_path = FIXTURES / "synthetic_experiences.jsonl"
    cases_path = FIXTURES / "synthetic_recall_cases.json"
    corpus = [
        json.loads(line)
        for line in corpus_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cases = validate_cases(json.loads(cases_path.read_text(encoding="utf-8")))

    with tempfile.TemporaryDirectory(prefix="g1-recall-fixture-") as temp:
        store = IndividualStore(temp)
        store.initialize("synthetic-retrieval-fixture")
        store.experiences_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in corpus),
            encoding="utf-8",
        )
        report = evaluate_cases(cases, lambda query, limit: store.recall(query, limit), k)
    report["fixture_metadata"] = {
        "corpus_type": "synthetic",
        "corpus_records": len(corpus),
        "corpus_sha256": sha256(corpus_path),
        "cases_sha256": sha256(cases_path),
        "k": k,
        "warning": "Pipeline smoke test only; not a measure of production or personal-memory retrieval quality.",
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run synthetic bilingual G1 retrieval benchmark")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be at least 1")
    report = run_benchmark(args.k)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
