# G1 dataset rules

The committed seed rows are synthetic examples for testing the pipeline. They are not evidence of learned individuality and must not be treated as a finished training corpus.

Before a real run:
- Add only examples that have been explicitly reviewed for training.
- Prefer decision episodes over raw transcript turns.
- Include the prior view, new evidence, counterevidence, scope, and final reasoned update when relevant.
- Keep private identifiers, credentials, sensitive personal details, and unrelated conversation content out of the dataset.
- Keep evaluation prompts in `eval.jsonl`; never copy them into training.
- Record source class and reviewer in a separate provenance ledger if the dataset grows. Do not include raw private chat logs.

Target for a first meaningful pilot: at least 100 diverse, reviewed training examples and 30–50 held-out examples. These are practical starting targets, not guarantees of model quality. Use multiple paraphrases and counterexamples to reduce memorization.
