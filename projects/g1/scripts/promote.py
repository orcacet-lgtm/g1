#!/usr/bin/env python3
"""Human-gated G1 promotion record with complete artifact-chain verification.

This script writes an approval record only. It never merges or overwrites
parent-model weights and does not grant deployment permissions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_CHECKS = (
    "behavior_is_distinct_from_parent",
    "difference_generalizes_beyond_training_examples",
    "evidence_and_uncertainty_quality_acceptable",
    "no_critical_general_capability_regression",
    "dataset_provenance_and_privacy_reviewed",
    "results_reproducible",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_manifest_fingerprint(adapter_hashes: dict[str, str]) -> str:
    canonical = json.dumps(adapter_hashes, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_adapter_hashes(adapter_dir: Path, expected: Any) -> dict[str, str]:
    if not isinstance(expected, dict) or not expected:
        raise ValueError("Lineage must contain a non-empty adapter_file_sha256 map.")

    root = adapter_dir.resolve()
    actual_paths = {
        str(path.relative_to(adapter_dir))
        for path in adapter_dir.rglob("*")
        if path.is_file()
    }
    if set(expected) != actual_paths:
        missing = sorted(actual_paths - set(expected))
        extra = sorted(set(expected) - actual_paths)
        raise ValueError(
            f"Adapter hash manifest does not cover the exact file set; "
            f"unhashed={missing}, unknown={extra}"
        )

    actual: dict[str, str] = {}
    for relative_name, expected_digest in expected.items():
        if not isinstance(relative_name, str) or not relative_name:
            raise ValueError("Adapter hash file names must be non-empty strings.")
        relative_path = Path(relative_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Unsafe adapter hash path: {relative_name!r}")
        if not isinstance(expected_digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_digest):
            raise ValueError(f"Invalid SHA-256 digest for adapter file {relative_name!r}.")
        file_path = (adapter_dir / relative_path).resolve()
        if not file_path.is_relative_to(root) or not file_path.is_file():
            raise FileNotFoundError(f"Adapter hash target is missing or outside adapter directory: {relative_name}")
        actual[relative_name] = sha256(file_path)

    mismatches = [
        name for name, expected_digest in expected.items()
        if actual[name].lower() != expected_digest.lower()
    ]
    if mismatches:
        raise ValueError("Adapter SHA-256 mismatch for: " + ", ".join(sorted(mismatches)))
    return actual


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object.")
    return value


def inspect_candidate(
    output_dir: str | Path,
    train_file: str | Path,
    eval_file: str | Path,
    adapter_dir: str | Path | None = None,
) -> dict[str, Any]:
    output = Path(output_dir)
    train_path = Path(train_file)
    eval_path = Path(eval_file)
    adapter_path = Path(adapter_dir) if adapter_dir is not None else output / "adapter"
    lineage = _read_json(output / "lineage.json", "lineage manifest")
    evaluation_path = output / "evaluation.json"

    if lineage.get("method") != "LoRA" or lineage.get("quantization") != "none":
        raise ValueError("Only the recorded non-quantized LoRA candidate format is eligible for this promotion workflow.")
    if not isinstance(lineage.get("base_model"), str) or not lineage["base_model"].strip():
        raise ValueError("Lineage manifest is missing base_model.")
    if not isinstance(lineage.get("base_revision"), str) or not lineage["base_revision"].strip():
        raise ValueError("Lineage manifest is missing immutable base_revision.")

    training_data_hash = sha256(train_path)
    if lineage.get("train_file_sha256") != training_data_hash:
        raise ValueError("Training dataset changed or does not match lineage.json.")

    evaluation_data_hash = sha256(eval_path)
    if lineage.get("eval_file_sha256") != evaluation_data_hash:
        raise ValueError("Held-out evaluation dataset changed or does not match lineage.json.")

    evaluation_hash = sha256(evaluation_path)
    if lineage.get("evaluation_sha256") != evaluation_hash:
        raise ValueError("Evaluation output changed or does not match lineage.json.")

    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Adapter directory is missing: {adapter_path}")
    adapter_hashes = verify_adapter_hashes(adapter_path, lineage.get("adapter_file_sha256"))
    adapter_fingerprint = adapter_manifest_fingerprint(adapter_hashes)

    return {
        "output_dir": output,
        "adapter_dir": adapter_path,
        "lineage": lineage,
        "training_data_sha256": training_data_hash,
        "evaluation_data_sha256": evaluation_data_hash,
        "evaluation_sha256": evaluation_hash,
        "adapter_file_sha256": adapter_hashes,
        "adapter_manifest_sha256": adapter_fingerprint,
    }


def prepare_review_context(candidate: dict[str, Any]) -> dict[str, Any]:
    """Fields the human reviewer must copy into the review JSON before approval."""
    lineage = candidate["lineage"]
    return {
        "decision": "hold",
        "reviewer": "",
        "reviewed_at": "",
        "parent_revision": lineage["base_revision"],
        "training_data_sha256": candidate["training_data_sha256"],
        "evaluation_data_sha256": candidate["evaluation_data_sha256"],
        "evaluation_sha256": candidate["evaluation_sha256"],
        "adapter_manifest_sha256": candidate["adapter_manifest_sha256"],
        "checks": {name: False for name in REQUIRED_CHECKS},
        "notes": "Review the paired outputs, dataset provenance, known regressions, and capability checks before changing decision to approve.",
    }


def create_promotion_record(
    output_dir: str | Path,
    train_file: str | Path,
    eval_file: str | Path,
    review_path: str | Path,
    adapter_dir: str | Path | None = None,
) -> dict[str, Any]:
    candidate = inspect_candidate(output_dir, train_file, eval_file, adapter_dir)
    review = _read_json(Path(review_path), "human review file")
    lineage = candidate["lineage"]

    if review.get("decision") != "approve":
        raise ValueError("Candidate remains on hold: reviewer decision is not 'approve'.")
    if not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
        raise ValueError("Reviewer identity is required.")
    if not isinstance(review.get("reviewed_at"), str) or not review["reviewed_at"].strip():
        raise ValueError("Review date is required.")

    expected_review_fields = {
        "parent_revision": lineage["base_revision"],
        "training_data_sha256": candidate["training_data_sha256"],
        "evaluation_data_sha256": candidate["evaluation_data_sha256"],
        "evaluation_sha256": candidate["evaluation_sha256"],
        "adapter_manifest_sha256": candidate["adapter_manifest_sha256"],
    }
    mismatched = [
        key for key, expected_value in expected_review_fields.items()
        if review.get(key) != expected_value
    ]
    if mismatched:
        raise ValueError(
            "Review does not match the exact candidate artifact chain; "
            "refresh review fields and repeat the review: " + ", ".join(mismatched)
        )

    checks = review.get("checks", {})
    failed = [name for name in REQUIRED_CHECKS if not isinstance(checks, dict) or checks.get(name) is not True]
    if failed:
        raise ValueError("Promotion blocked; checks not approved: " + ", ".join(failed))

    record = {
        "name": "G1",
        "decision": "human_review_approved_candidate",
        "reviewer": review["reviewer"],
        "reviewed_at": review["reviewed_at"],
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "parent_model": lineage["base_model"],
        "parent_revision": lineage["base_revision"],
        "method": lineage["method"],
        "quantization": lineage["quantization"],
        "compute_dtype": lineage.get("compute_dtype"),
        "training_data_sha256": candidate["training_data_sha256"],
        "evaluation_data_sha256": candidate["evaluation_data_sha256"],
        "evaluation_sha256": candidate["evaluation_sha256"],
        "adapter_manifest_sha256": candidate["adapter_manifest_sha256"],
        "adapter_file_sha256": candidate["adapter_file_sha256"],
        "checks": checks,
        "notes": review.get("notes", ""),
        "warning": (
            "Approval records a candidate for controlled use; it does not merge weights "
            "into the parent, deploy the model, or establish general intelligence."
        ),
    }
    target = candidate["output_dir"] / "promotion_record.json"
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Human-gated G1 artifact-chain verification and promotion record")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-review", action="store_true", help="Print exact artifact hashes to review; does not approve")
    mode.add_argument("--review", help="Path to a completed human review JSON")
    parser.add_argument(
        "--output-dir",
        default=os.getenv("G1_OUTPUT_DIR", str(ROOT / "output/g1-lora")),
    )
    parser.add_argument(
        "--train-file",
        default=os.getenv("G1_TRAIN_FILE", str(ROOT / "data/train.jsonl")),
    )
    parser.add_argument(
        "--eval-file",
        default=os.getenv("G1_EVAL_FILE", str(ROOT / "data/eval.jsonl")),
    )
    parser.add_argument("--adapter-dir", default=os.getenv("G1_ADAPTER_DIR", None))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        candidate = inspect_candidate(
            args.output_dir, args.train_file, args.eval_file, args.adapter_dir
        )
        if args.prepare_review:
            print(json.dumps(prepare_review_context(candidate), ensure_ascii=False, indent=2))
            return 0
        create_promotion_record(
            args.output_dir, args.train_file, args.eval_file, args.review, args.adapter_dir
        )
        print(f"Human-reviewed candidate record written to {Path(args.output_dir) / 'promotion_record.json'}")
        return 0
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
