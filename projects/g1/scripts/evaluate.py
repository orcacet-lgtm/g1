#!/usr/bin/env python3
"""Compare base and G1 adapter on held-out prompts; records outputs for review."""
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = os.getenv("G1_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
OUTPUT_DIR = Path(os.getenv("G1_OUTPUT_DIR", str(ROOT / "output/g1-lora")))
ADAPTER = Path(os.getenv("G1_ADAPTER_DIR", str(OUTPUT_DIR / "adapter")))
LINEAGE_FILE = OUTPUT_DIR / "lineage.json"
EVAL_FILE = Path(os.getenv("G1_EVAL_FILE", str(ROOT / "data/eval.jsonl")))
RESULT_FILE = OUTPUT_DIR / "evaluation.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU detected. Run evaluation in a GPU notebook.")
if not LINEAGE_FILE.is_file():
    raise SystemExit("Missing lineage.json. Train the adapter first.")
if not ADAPTER.is_dir():
    raise SystemExit(f"Missing adapter directory: {ADAPTER}")
if not EVAL_FILE.is_file():
    raise SystemExit(f"Missing held-out evaluation file: {EVAL_FILE}")

lineage = json.loads(LINEAGE_FILE.read_text(encoding="utf-8"))
if lineage.get("base_model") != BASE_MODEL:
    raise SystemExit("Base model mismatch: evaluation must use the exact model recorded during training.")
revision = lineage.get("base_revision")
if not isinstance(revision, str) or not revision.strip():
    raise SystemExit("Lineage manifest is missing the immutable base_revision.")

evaluation_data_hash = sha256(EVAL_FILE)
recorded_eval_hash = lineage.get("eval_file_sha256")
if recorded_eval_hash and recorded_eval_hash != evaluation_data_hash:
    raise SystemExit(
        "Held-out evaluation dataset changed after training; refusing to compare against a different set."
    )
if not recorded_eval_hash:
    print(
        "WARNING: lineage.json does not pin eval_file_sha256; current held-out data will be recorded.",
        file=sys.stderr,
    )

expected_hashes = lineage.get("adapter_file_sha256")
if expected_hashes:
    if not isinstance(expected_hashes, dict):
        raise SystemExit("adapter_file_sha256 must be a JSON object.")
    actual_hashes = {
        str(path.relative_to(ADAPTER)): sha256(path)
        for path in sorted(ADAPTER.rglob("*")) if path.is_file()
    }
    if actual_hashes != expected_hashes:
        raise SystemExit("Adapter file hashes do not match lineage.json; refusing evaluation.")
else:
    print(
        "WARNING: lineage.json has no adapter_file_sha256 map; adapter integrity is not verified.",
        file=sys.stderr,
    )

recorded_dtype = lineage.get("compute_dtype")
if recorded_dtype:
    dtype_name = str(recorded_dtype).split(".")[-1]
    if dtype_name not in {"float16", "bfloat16"}:
        raise SystemExit(f"Unsupported recorded compute dtype: {recorded_dtype}")
    dtype = getattr(torch, dtype_name)
else:
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(
        "WARNING: compute_dtype was not recorded; using the current GPU's supported dtype.",
        file=sys.stderr,
    )

# Prefer the exact tokenizer saved with the adapter; fall back to the pinned base tokenizer.
if (ADAPTER / "tokenizer.json").is_file() and (ADAPTER / "tokenizer_config.json").is_file():
    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER))
    tokenizer_source = str(ADAPTER)
else:
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=revision)
    tokenizer_source = f"{BASE_MODEL}@{revision}"
print(f"Tokenizer source: {tokenizer_source}")

# Load two independent model instances. Attaching PEFT to the baseline instance
# would otherwise contaminate the supposed base-model comparison.
base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, revision=revision, torch_dtype=dtype, device_map="auto"
)
adapted_base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, revision=revision, torch_dtype=dtype, device_map="auto"
)
adapted = PeftModel.from_pretrained(adapted_base, str(ADAPTER))


def generate(model, messages):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


rows = [json.loads(line) for line in EVAL_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
results = []
for row in rows:
    prompt = row["messages"][:-1]
    results.append({
        "id": row["id"],
        "reference": row["messages"][-1]["content"],
        "base_output": generate(base, prompt),
        "g1_output": generate(adapted, prompt),
    })

RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)
RESULT_FILE.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
lineage["eval_file_sha256"] = evaluation_data_hash
lineage["evaluation_sha256"] = sha256(RESULT_FILE)
LINEAGE_FILE.write_text(
    json.dumps(lineage, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
print(f"Wrote {len(results)} paired comparisons to {RESULT_FILE}")
print(f"Updated lineage with evaluation data and output hashes: {LINEAGE_FILE}")
print("Human review is required; this script does not automatically declare G1 successful.")
