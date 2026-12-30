#!/usr/bin/env python3
"""Validate a G1 adapter ZIP without extracting or loading model weights.

This checks archive safety, the recorded non-quantized LoRA lineage, PEFT
configuration consistency, complete adapter SHA-256 coverage, and the shape
of the paired evaluation record. It does not prove provenance or model quality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import stat
import sys
import zipfile
from pathlib import PurePosixPath
from typing import Any


REQUIRED_ENTRIES = {
    "lineage.json",
    "evaluation.json",
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_member(archive: zipfile.ZipFile, name: str) -> Any:
    try:
        return json.loads(archive.read(name).decode("utf-8"))
    except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not parse {name}: {exc}") from exc


def validate_bundle(
    path: str, train_file: str | None = None, eval_file: str | None = None
) -> dict[str, Any]:
    try:
        archive = zipfile.ZipFile(path, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Not a readable ZIP archive: {exc}") from exc

    with archive:
        infos = archive.infolist()
        names = [item.filename for item in infos]
        if len(names) != len(set(names)):
            raise ValueError("ZIP contains duplicate member names")

        for item in infos:
            member = PurePosixPath(item.filename)
            if member.is_absolute() or ".." in member.parts or "\\" in item.filename:
                raise ValueError(f"Unsafe ZIP member path: {item.filename!r}")
            mode = item.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"ZIP symlinks are not allowed: {item.filename!r}")

        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"ZIP CRC check failed for {bad_member!r}")

        missing = sorted(REQUIRED_ENTRIES - set(names))
        if missing:
            raise ValueError("Missing required ZIP entries: " + ", ".join(missing))

        lineage = _json_member(archive, "lineage.json")
        adapter_config = _json_member(archive, "adapter/adapter_config.json")
        evaluation = _json_member(archive, "evaluation.json")

        if not isinstance(lineage, dict):
            raise ValueError("lineage.json must contain a JSON object")
        if not isinstance(adapter_config, dict):
            raise ValueError("adapter_config.json must contain a JSON object")
        if lineage.get("method") != "LoRA" or lineage.get("quantization") != "none":
            raise ValueError("Candidate must match the recorded non-quantized LoRA training method")
        base_model = lineage.get("base_model")
        revision = lineage.get("base_revision")
        if not isinstance(base_model, str) or not base_model.strip():
            raise ValueError("Lineage is missing base_model")
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Lineage must contain a 40-character immutable base_revision")
        if adapter_config.get("peft_type") != "LORA":
            raise ValueError("PEFT adapter_config.json must declare peft_type LORA")
        if adapter_config.get("base_model_name_or_path") != base_model:
            raise ValueError("PEFT base_model_name_or_path does not match lineage")
        rank = adapter_config.get("r")
        alpha = adapter_config.get("lora_alpha")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError("PEFT LoRA rank must be a positive integer")
        if isinstance(alpha, bool) or not isinstance(alpha, int) or alpha < 1:
            raise ValueError("PEFT LoRA alpha must be a positive integer")

        compute_dtype = lineage.get("compute_dtype")
        if compute_dtype not in {"torch.float16", "torch.bfloat16"}:
            raise ValueError("Lineage compute_dtype must be torch.float16 or torch.bfloat16")
        for field in ("train_file_sha256", "eval_file_sha256", "evaluation_sha256"):
            if not isinstance(lineage.get(field), str) or not re.fullmatch(r"[0-9a-fA-F]{64}", lineage[field]):
                raise ValueError(f"Lineage is missing a valid {field}")
        evaluation_digest = _sha256(archive.read("evaluation.json"))
        if evaluation_digest.lower() != lineage["evaluation_sha256"].lower():
            raise ValueError("Embedded evaluation.json does not match evaluation_sha256")
        if bool(train_file) != bool(eval_file):
            raise ValueError("Pass both --train-file and --eval-file, or neither")
        train_data_verified = False
        eval_data_verified = False
        if train_file:
            with open(train_file, "rb") as stream:
                actual_train_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual_train_hash.lower() != lineage["train_file_sha256"].lower():
                raise ValueError("Training data file does not match train_file_sha256")
            train_data_verified = True
        if eval_file:
            with open(eval_file, "rb") as stream:
                actual_eval_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual_eval_hash.lower() != lineage["eval_file_sha256"].lower():
                raise ValueError("Held-out evaluation data file does not match eval_file_sha256")
            eval_data_verified = True

        expected = lineage.get("adapter_file_sha256")
        if not isinstance(expected, dict) or not expected:
            raise ValueError("Lineage must contain a non-empty adapter_file_sha256 map")

        adapter_members = {
            name[len("adapter/"):]
            for name in names
            if name.startswith("adapter/") and not name.endswith("/")
        }
        if set(expected) != adapter_members:
            missing_hashes = sorted(adapter_members - set(expected))
            stale_hashes = sorted(set(expected) - adapter_members)
            raise ValueError(
                f"Adapter hash manifest does not cover the exact file set; "
                f"unhashed={missing_hashes}, unknown={stale_hashes}"
            )

        for relative_name, digest in expected.items():
            if not isinstance(relative_name, str) or not relative_name:
                raise ValueError("Adapter hash manifest contains an invalid file name")
            relative = PurePosixPath(relative_name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in relative_name:
                raise ValueError(f"Unsafe adapter hash path: {relative_name!r}")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                raise ValueError(f"Invalid SHA-256 digest for {relative_name!r}")
            actual = _sha256(archive.read("adapter/" + relative_name))
            if actual.lower() != digest.lower():
                raise ValueError(f"Adapter SHA-256 mismatch for {relative_name!r}")

        if not isinstance(evaluation, list) or not evaluation:
            raise ValueError("evaluation.json must contain a non-empty array")
        case_ids = set()
        for index, row in enumerate(evaluation):
            if not isinstance(row, dict):
                raise ValueError(f"Evaluation row {index} must be a JSON object")
            case_id = row.get("id")
            if not isinstance(case_id, str) or not case_id.strip():
                raise ValueError(f"Evaluation row {index} has no non-empty id")
            if case_id in case_ids:
                raise ValueError(f"Duplicate evaluation id: {case_id}")
            case_ids.add(case_id)
            for field in ("reference", "base_output", "g1_output"):
                if not isinstance(row.get(field), str):
                    raise ValueError(f"Evaluation case {case_id} is missing string field {field}")

        archive_digest = hashlib.sha256()
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                archive_digest.update(chunk)

        return {
            "status": "valid",
            "archive_sha256": archive_digest.hexdigest(),
            "base_model": base_model,
            "base_revision": revision,
            "training_method": lineage["method"],
            "training_quantization": lineage["quantization"],
            "compute_dtype": compute_dtype,
            "training_data_verified": train_data_verified,
            "evaluation_data_verified": eval_data_verified,
            "evaluation_output_hash_verified": True,
            "adapter_peft_type": adapter_config["peft_type"],
            "adapter_rank": rank,
            "adapter_alpha": alpha,
            "adapter_file_count": len(adapter_members),
            "evaluation_case_count": len(evaluation),
            "evaluation_ids": sorted(case_ids),
            "limitations": [
                "SHA-256 verifies file consistency against the supplied manifest, not the authenticity of the manifest.",
                "Archive validation does not load the base model or adapter weights.",
                "Paired evaluation outputs still require human review and do not establish general capability.",
            ],
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a G1 candidate adapter ZIP")
    parser.add_argument("archive", help="Path to the candidate ZIP")
    parser.add_argument("--train-file", default=None, help="Exact training JSONL used for this candidate")
    parser.add_argument("--eval-file", default=None, help="Exact held-out evaluation JSONL used for this candidate")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(
            validate_bundle(args.archive, args.train_file, args.eval_file),
            ensure_ascii=False,
            indent=2,
        ))
        return 0
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
