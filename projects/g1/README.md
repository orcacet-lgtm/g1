# G1 — First Controlled Divergence Experiment

Status: first training run completed; candidate adapter produced; **not promoted**.
Branch: `g1/first-generation-scaffold` (scaffold) and `g1-colab` (Colab workflow).

## Objective

Test whether a small, independently versioned adapter can produce measurable and reproducible behavioral differences from its base model on a narrow set of cognitive tasks, without merely memorizing private conversation transcripts.

G1 is an experiment. Output differences do not establish consciousness, personhood, subjective experience, or autonomous agency.

## First run: recorded facts

- Base model: `Qwen/Qwen2.5-0.5B-Instruct`.
- Adaptation: PEFT LoRA, **non-quantized BF16/FP16 loading**.
- Trainer: Hugging Face TRL SFTTrainer.
- Environment: Google Colab with T4 GPU.
- Training: 3 epochs; reported final loss 2.2817.
- Quantization note: bitsandbytes CUDA 13.0 binary compatibility prevented the intended quantized loading path. The actual run was non-quantized LoRA, **not QLoRA**.
- Evaluation snapshot: 16 synthetic training examples and 12 held-out prompts.
- Observed: adapted outputs differed from the base model, but quality was inconsistent. Issues included overly short answers, evasiveness, overgeneralization, weak uncertainty calibration, and occasional useful handling of evidence/inheritance questions.
- The dataset is too small to support claims of stable individualization or robust cognitive change.

The user reported creating `/content/G1_adapter_candidate.zip` in the Colab environment (about 34.85 MB). It included adapter-related files and metadata, not the base model. A GitHub web single-file upload limit prevented uploading the ZIP. **This README does not claim the ZIP or adapter weights are present in this repository.** Verify the artifact before recording it as archived.

## Reproducible training path

The current Colab notebook and CLI training script are aligned with the recorded method: standard PEFT LoRA with non-quantized BF16/FP16 model loading. They do not install or use bitsandbytes. The lineage manifest records the immutable base revision, training-data hash, held-out evaluation-data hash, compute dtype, and per-file adapter SHA-256 values.

The evaluation script uses the same recorded base revision and dtype, checks that the held-out dataset and adapter still match lineage, and writes the hash of the paired evaluation output back into the lineage manifest. Older lineage manifests without all hashes are not eligible for the new strict promotion workflow. Do not label a candidate QLoRA unless quantized loading was actually used.

## Promotion is bound to the exact artifact

The promotion workflow now has two explicit steps:

1. Run `python projects/g1/scripts/promote.py --prepare-review`. It verifies the candidate files and prints the exact parent revision, training-data hash, evaluation-data hash, evaluation-output hash, and adapter-manifest fingerprint.
2. Copy those values into `review_template.json`, complete the human review and all required checks, then run `python projects/g1/scripts/promote.py --review /path/to/completed-review.json`.

The script rejects a review if any dataset, evaluation output, parent revision, adapter file, or adapter manifest differs from the reviewed candidate. It writes a promotion record only; it does not merge weights, deploy a model, or confer new runtime permissions.

## Next evaluation requirements

1. Expand the reviewed dataset; keep training and evaluation data isolated.
2. Add source provenance, counter-evidence, scope, exceptions, confidence calibration, inheritance, and uncertainty tasks.
3. Add general instruction-following and capability regression tests.
4. Repeat runs where practical to test reproducibility.
5. Record exact base revision, both dataset hashes, evaluation output hash, configuration, environment, adapter hash, metrics, and human review.
6. Keep candidate, promoted, and historical snapshots separate; preserve rollback.

Suggested initial planning target: at least 100 reviewed training examples and 30–50 independent evaluation examples. These are starting targets, not guarantees of validity.

## Repository layout

- `data/train.jsonl`: reviewed training examples.
- `data/eval.jsonl`: held-out prompts; never used for training.
- `scripts/validate_data.py`: schema and leakage checks.
- `scripts/train.py`: non-quantized BF16/FP16 LoRA training workflow.
- `scripts/evaluate.py`: base-versus-adapter comparison with lineage and adapter hash checks.
- `scripts/promote.py`: artifact-bound human review and promotion record.
- `scripts/test_promote.py`: tests for stale reviews, changed datasets, and modified adapter files.
- `notebooks/G1_Colab.ipynb`: hosted-GPU entry point using the same method.
- `lineage/README.md`: lineage and controlled-divergence policy.

## Run

In a compatible GPU notebook, inspect the notebook and pinned requirements before execution. The free GPU runtime is best-effort; availability and session duration are controlled by Google. The small seed set is for smoke-testing the pipeline only.

## Promotion policy

Do not merge a child adapter into the base model automatically. Every candidate remains separately versioned and must pass held-out evaluation, general-capability regression checks, lineage review, exact-artifact verification, and human review before promotion.


## 2026-12-13 candidate review and archive checks

The uploaded candidate is recorded as standard non-quantized PEFT LoRA, consistent with the training script and the integrity-verified lineage manifest. The older original ZIP contains a stale `QLoRA` label; do not use that stale field to describe the actual run.

A preliminary qualitative review of the 12 archived paired outputs is recorded in [G1 smoke review](reviews/G1_SMOKE_REVIEW_2026-12-13.md). It found 2 pass, 2 partial, and 8 fail cases (English: 2/1/3; Chinese: 0/1/5). This is a single model-assisted review, not an independent human evaluation or a general accuracy estimate. Key failures include overconfidence under an explicit uncertainty prompt, agreement with user pressure in Chinese, confused exception reasoning, and a self-contradictory Chinese answer.

The integrity-verified candidate ZIP has a complete SHA-256 map for 11 adapter files. To validate a ZIP without extracting or loading weights:

```bash
python projects/g1/scripts/validate_bundle.py /path/to/G1_candidate_review_bundle_v3.zip \
  --train-file projects/g1/data/train.jsonl \
  --eval-file projects/g1/data/eval.jsonl
```

The validator checks ZIP paths and CRC, the exact adapter file set, every SHA-256 digest, the pinned base revision, non-quantized LoRA lineage, PEFT config consistency, the embedded evaluation-output hash, and paired-evaluation record structure. When the exact repository training and held-out data files are supplied, it also verifies their hashes. It does not load model weights or authenticate the lineage manifest.

The candidate still lacks a fresh paired inference run in the current environment. A GPU runtime with the pinned base revision is required. The archive also remains a candidate: the 16 synthetic training examples and 12 synthetic evaluation prompts are insufficient for promotion. The strict promotion workflow requires the exact training-data, held-out-data, evaluation-output, and adapter hashes plus completed human review.

- The standard-library G1 artifact test suite now has 22 passing tests in GitHub Actions, including ZIP path safety, complete adapter hashes, lineage/data/output hash checks, and malformed-candidate rejection. The data/notebook validation workflow also passes.
- The local candidate review bundle was checked against the repository's exact train/eval hashes, the embedded evaluation-output hash, the pinned base revision, and all 11 adapter file hashes. This is artifact integrity validation only; no real model loading occurred in this CPU-only environment.

The paired evaluation script now prefers the tokenizer saved with the adapter and falls back to the pinned base tokenizer only when the adapter bundle does not include tokenizer files. The Colab smoke-test notebook follows the same rule.
