#!/usr/bin/env python3
"""Optional inference adapter for a G1 individual runtime.

Model loading is explicit and lazy. Adapter metadata is checked before any
model weights are loaded so the base revision and artifact integrity can be
verified against the training lineage manifest.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


class ChatBackend(Protocol):
    backend_name: str

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int = 256) -> str:
        ...


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_inference_dtype(torch_module: Any):
    """Choose a dtype supported by the active device (not just checkpoint metadata)."""
    cuda = getattr(torch_module, "cuda", None)
    if cuda is None or not cuda.is_available():
        return torch_module.float32
    supports_bf16 = getattr(cuda, "is_bf16_supported", None)
    if callable(supports_bf16) and supports_bf16():
        return torch_module.bfloat16
    return torch_module.float16


def _verify_adapter_hashes(directory: Path, manifest: dict[str, Any]) -> bool:
    """Verify a complete per-file SHA-256 map when the manifest provides one."""
    expected = manifest.get("adapter_file_sha256")
    if expected is None:
        return False
    if not isinstance(expected, dict) or not expected:
        raise ValueError("adapter_file_sha256 must be a non-empty JSON object")

    root = directory.resolve()
    actual_files = {
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if path.is_file()
    }
    if set(expected) != actual_files:
        missing = sorted(actual_files - set(expected))
        extra = sorted(set(expected) - actual_files)
        raise ValueError(
            f"Adapter hash manifest does not cover the exact file set; "
            f"unhashed={missing}, unknown={extra}"
        )

    actual: dict[str, str] = {}
    for relative_name, expected_digest in expected.items():
        if not isinstance(relative_name, str) or not relative_name:
            raise ValueError("Adapter hash file names must be non-empty strings")
        relative_path = Path(relative_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Unsafe adapter hash path: {relative_name!r}")
        if not isinstance(expected_digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_digest):
            raise ValueError(f"Invalid SHA-256 digest for adapter file {relative_name!r}")
        file_path = (directory / relative_path).resolve()
        if not file_path.is_relative_to(root) or not file_path.is_file():
            raise FileNotFoundError(f"Adapter hash target is missing or outside adapter directory: {relative_name}")
        actual[relative_name] = _sha256(file_path)

    mismatches = [
        name for name, expected_digest in expected.items()
        if actual[name].lower() != expected_digest.lower()
    ]
    if mismatches:
        raise ValueError("Adapter SHA-256 mismatch for: " + ", ".join(sorted(mismatches)))
    return True


def resolve_tokenizer_source(
    base_model: str,
    adapter_path: str | Path | None,
    base_revision: str | None = None,
) -> tuple[str, dict[str, str]]:
    """Prefer the exact tokenizer saved with an adapter; otherwise use its pinned base."""
    if adapter_path is not None:
        directory = Path(adapter_path).expanduser()
        if (directory / "tokenizer.json").is_file() and (directory / "tokenizer_config.json").is_file():
            return str(directory.resolve()), {}
    revision_kwargs = {"revision": base_revision} if base_revision else {}
    return base_model, revision_kwargs


def inspect_adapter(
    base_model: str,
    adapter_path: str | Path,
    base_revision: str | None = None,
    lineage_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate a PEFT adapter and resolve its exact parent model revision."""
    directory = Path(adapter_path).expanduser()
    if not directory.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {directory}")

    config_path = directory / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {directory}")
    try:
        adapter_config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read adapter configuration: {exc}") from exc
    if not isinstance(adapter_config, dict):
        raise ValueError("adapter_config.json must contain a JSON object")

    weight_files = [
        directory / "adapter_model.safetensors",
        directory / "adapter_model.bin",
    ]
    if not any(path.is_file() for path in weight_files):
        raise FileNotFoundError(
            f"No adapter_model.safetensors or adapter_model.bin found in {directory}"
        )

    configured_base = adapter_config.get("base_model_name_or_path")
    if configured_base and configured_base != base_model:
        raise ValueError(
            f"Adapter expects base model {configured_base!r}, but runtime was given {base_model!r}"
        )

    resolved_lineage_path: Path | None = None
    if lineage_path is not None:
        candidate = Path(lineage_path).expanduser()
        if not candidate.is_file():
            raise FileNotFoundError(f"Lineage manifest does not exist: {candidate}")
        resolved_lineage_path = candidate
    else:
        for candidate in (directory / "lineage.json", directory.parent / "lineage.json"):
            if candidate.is_file():
                resolved_lineage_path = candidate
                break

    lineage: dict[str, Any] | None = None
    recorded_revision: str | None = None
    hashes_verified = False
    if resolved_lineage_path is not None:
        try:
            lineage_value = json.loads(resolved_lineage_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read lineage manifest: {exc}") from exc
        if not isinstance(lineage_value, dict):
            raise ValueError("lineage.json must contain a JSON object")
        lineage = lineage_value
        lineage_base = lineage.get("base_model")
        if lineage_base and lineage_base != base_model:
            raise ValueError(
                f"Lineage manifest expects {lineage_base!r}, but runtime was given {base_model!r}"
            )
        value = lineage.get("base_revision")
        if isinstance(value, str) and value.strip():
            recorded_revision = value.strip()
        hashes_verified = _verify_adapter_hashes(directory, lineage)

    if base_revision and recorded_revision and base_revision != recorded_revision:
        raise ValueError(
            "Requested base revision does not match the revision recorded in lineage.json"
        )
    resolved_revision = base_revision or recorded_revision
    if not resolved_revision:
        raise ValueError(
            "Cannot load an adapter against an unpinned base model. Supply a lineage.json "
            "with base_revision or pass --base-revision explicitly."
        )

    return {
        "adapter_path": str(directory.resolve()),
        "adapter_config": adapter_config,
        "lineage": lineage,
        "lineage_path": str(resolved_lineage_path.resolve()) if resolved_lineage_path else None,
        "resolved_base_revision": resolved_revision,
        "adapter_hashes_verified": hashes_verified,
    }


@dataclass
class TransformersBackend:
    """Run a base causal LM, optionally with a lineage-checked PEFT adapter."""

    base_model: str
    adapter_path: str | None = None
    device_map: str = "auto"
    base_revision: str | None = None
    lineage_path: str | None = None
    backend_name: str = "transformers-peft"

    def __post_init__(self) -> None:
        load_started = time.perf_counter()
        self.adapter_metadata: dict[str, Any] | None = None
        self.adapter_fingerprint: str | None = None
        self.last_metrics: dict[str, Any] = {}
        self.resolved_base_revision = self.base_revision
        if self.adapter_path:
            self.adapter_metadata = inspect_adapter(
                self.base_model,
                self.adapter_path,
                base_revision=self.base_revision,
                lineage_path=self.lineage_path,
            )
            self.resolved_base_revision = self.adapter_metadata["resolved_base_revision"]
            adapter_root = Path(self.adapter_path).expanduser()
            adapter_files = {
                str(path.relative_to(adapter_root)): _sha256(path)
                for path in sorted(adapter_root.rglob("*")) if path.is_file()
            }
            self.adapter_fingerprint = hashlib.sha256(
                json.dumps(adapter_files, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if not self.adapter_metadata["lineage"]:
                warnings.warn(
                    "Adapter is loaded with an explicit base revision but no lineage manifest; "
                    "training provenance and artifact hashes are unavailable.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            elif not self.adapter_metadata["adapter_hashes_verified"]:
                warnings.warn(
                    "Lineage pins the base revision but contains no complete adapter_file_sha256 map; "
                    "adapter file integrity has not been verified.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        elif self.lineage_path:
            raise ValueError("--lineage requires --adapter")

        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Model inference dependencies are missing. Install a compatible "
                "PyTorch, transformers, and peft environment; see projects/runtime/README.md."
            ) from exc

        revision_kwargs = (
            {"revision": self.resolved_base_revision}
            if self.resolved_base_revision
            else {}
        )
        self._torch = torch
        self.compute_dtype = select_inference_dtype(torch)
        tokenizer_source, tokenizer_kwargs = resolve_tokenizer_source(
            self.base_model, self.adapter_path, self.resolved_base_revision
        )
        self.tokenizer_source = tokenizer_source
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, **tokenizer_kwargs)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            torch_dtype=self.compute_dtype,
            device_map=self.device_map,
            **revision_kwargs,
        )
        if self.adapter_path:
            self._model = PeftModel.from_pretrained(self._model, self.adapter_path)
        self._model.eval()
        self.model_load_seconds = time.perf_counter() - load_started

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int = 256) -> str:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if not hasattr(self._tokenizer, "apply_chat_template"):
            raise RuntimeError("The selected tokenizer does not provide a chat template.")

        encoded = self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        device = self._model.get_input_embeddings().weight.device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        prompt_length = int(encoded["input_ids"].shape[-1])
        cuda_device = device if getattr(device, "type", None) == "cuda" else None
        cuda_available = cuda_device is not None and bool(self._torch.cuda.is_available())
        if cuda_available:
            self._torch.cuda.reset_peak_memory_stats(cuda_device)
            self._torch.cuda.synchronize(cuda_device)
        started = time.perf_counter()
        try:
            with self._torch.inference_mode():
                output = self._model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            if cuda_available:
                self._torch.cuda.synchronize(cuda_device)
            generated = output[0][prompt_length:]
            answer = self._tokenizer.decode(generated, skip_special_tokens=True).strip()
            completion_tokens = int(generated.shape[-1])
            self.last_metrics = {
                "generation_seconds": time.perf_counter() - started,
                "prompt_tokens": prompt_length,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_length + completion_tokens,
                "max_new_tokens": max_new_tokens,
                "device": str(device),
                "compute_dtype": str(self.compute_dtype),
                "cuda_peak_allocated_bytes": int(self._torch.cuda.max_memory_allocated(cuda_device)) if cuda_available else None,
                "cuda_peak_reserved_bytes": int(self._torch.cuda.max_memory_reserved(cuda_device)) if cuda_available else None,
                "measurement_source": "transformers_generate_runtime",
            }
            return answer
        except Exception:
            self.last_metrics = {
                "generation_seconds": time.perf_counter() - started,
                "prompt_tokens": prompt_length,
                "completion_tokens": None,
                "measurement_failed": True,
                "device": str(device),
                "compute_dtype": str(self.compute_dtype),
                "measurement_source": "transformers_generate_runtime",
            }
            raise
