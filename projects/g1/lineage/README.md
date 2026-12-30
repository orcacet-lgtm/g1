# G1 lineage and divergence policy

Every adapter is a child branch of an explicitly named base model revision.

## Required lineage record

- parent model and immutable revision/hash
- training method and quantization mode (must reflect the actual runtime used)
- compute dtype and training configuration/random seed
- training dataset hash and provenance
- held-out evaluation dataset hash
- paired evaluation output hash and held-out metrics
- adapter per-file SHA-256 hashes
- known regressions and unresolved uncertainty
- promotion decision and reviewer

The lineage manifest uses `train_file_sha256` and `eval_file_sha256` for the exact training and held-out dataset digests, and `evaluation_sha256` for the paired output file. The training notebook and CLI script emit the dataset hashes; the evaluation workflow adds or refreshes the evaluation-output hash after producing results.

## Artifact-bound review

The promotion workflow requires a complete `adapter_file_sha256` map covering every file in the adapter directory. Before review, run:

```bash
python projects/g1/scripts/promote.py --prepare-review
```

This verifies the candidate chain and prints the exact values to copy into `review_template.json`: parent revision, both dataset hashes, evaluation output hash, and a canonical fingerprint of the adapter hash map.

The reviewer must approve those exact values and complete every required check. The final command:

```bash
python projects/g1/scripts/promote.py --review /path/to/completed-review.json
```

re-verifies the files and all hashes before writing a promotion record. A changed dataset, result file, adapter file, or artifact fingerprint invalidates the review. This workflow writes a record only; it does not deploy, merge weights, or grant runtime privileges.

SHA-256 detects accidental or unreviewed changes only when the lineage manifest itself is trusted. The manifest is not digitally signed. Keep a separately protected copy of the lineage manifest or candidate bundle for higher-assurance provenance.

## Controlled divergence rules

1. Never train directly on raw conversation dumps.
2. Training examples must be reviewed, de-identified where appropriate, and separated from held-out evaluation.
3. Preserve the base model unchanged.
4. Train each candidate into a separate adapter directory and branch.
5. Do not merge, overwrite, or automatically promote an adapter.
6. Reject candidates that only imitate style or memorize examples without measurable held-out behavior change.
7. Preserve failed candidates and their evaluation reports for auditability.
8. Do not use model outputs as ground truth without independent review.
9. Verify adapter file hashes before evaluation, loading, or promotion. A hash map is not a digital signature.

The first seed examples are illustrative and synthetic. They demonstrate the data format only; they do not represent a learned personal identity.
