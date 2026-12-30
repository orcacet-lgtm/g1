#!/usr/bin/env python3
"""Train a separate non-quantized LoRA adapter for G1.

This matches the recorded first-run method: BF16/FP16 model loading without
bitsandbytes quantization. It never modifies the base model weights.
"""
import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = os.getenv("G1_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
OUTPUT_DIR = Path(os.getenv("G1_OUTPUT_DIR", str(ROOT / "output/g1-lora")))
TRAIN_FILE = ROOT / "data/train.jsonl"
EVAL_FILE = ROOT / "data/eval.jsonl"
SEED = int(os.getenv("G1_SEED", "42"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if not torch.cuda.is_available():
    raise SystemExit(
        "No CUDA GPU detected. Run this script in a GPU notebook (Colab/Kaggle); "
        "CPU training is not the intended path."
    )

if not TRAIN_FILE.is_file():
    raise SystemExit(f"Training data file is missing: {TRAIN_FILE}")
if not EVAL_FILE.is_file():
    raise SystemExit(f"Held-out evaluation file is missing: {EVAL_FILE}")

# Resolve and pin the exact Hub revision so the lineage record is reproducible.
base_info = HfApi().model_info(BASE_MODEL)
base_revision = base_info.sha
if not base_revision:
    raise SystemExit(f"Could not resolve an immutable revision for {BASE_MODEL}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=base_revision)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    revision=base_revision,
    torch_dtype=compute_dtype,
    device_map="auto",
)
model.config.use_cache = False

dataset = load_dataset("json", data_files=str(TRAIN_FILE), split="train")
lora = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
args = SFTConfig(
    output_dir=str(OUTPUT_DIR / "checkpoints"),
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=1e-4,
    logging_steps=1,
    save_strategy="epoch",
    save_total_limit=2,
    max_length=1024,
    packing=False,
    gradient_checkpointing=True,
    fp16=(compute_dtype == torch.float16),
    bf16=(compute_dtype == torch.bfloat16),
    report_to="none",
    seed=SEED,
)
trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=lora,
)
trainer.train()

adapter_dir = OUTPUT_DIR / "adapter"
adapter_dir.mkdir(parents=True, exist_ok=True)
trainer.save_model(str(adapter_dir))
tokenizer.save_pretrained(str(adapter_dir))

adapter_hashes = {
    str(path.relative_to(adapter_dir)): sha256(path)
    for path in sorted(adapter_dir.rglob("*"))
    if path.is_file()
}
manifest = {
    "name": "G1",
    "status": "trained_adapter_candidate",
    "base_model": BASE_MODEL,
    "base_revision": base_revision,
    "method": "LoRA",
    "quantization": "none",
    "compute_dtype": str(compute_dtype),
    "seed": SEED,
    "train_file_sha256": sha256(TRAIN_FILE),
    "eval_file_sha256": sha256(EVAL_FILE),
    "train_examples": len(dataset),
    "adapter_file_sha256": adapter_hashes,
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "note": "Candidate only. Do not promote until held-out evaluation and human review pass.",
}
(OUTPUT_DIR / "lineage.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
print(json.dumps(manifest, ensure_ascii=False, indent=2))
