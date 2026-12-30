# Synthetic bilingual retrieval benchmark — 2026-12-13

Status: **PASS — pipeline smoke test only**

## Fixture

- Corpus: 8 synthetic experience records (4 English, 4 Chinese).
- Queries: 10 total (8 positive, 2 negative).
- Positive queries: 4 English, 4 Chinese.
- Includes both success-like records and counterexamples.
- Retrieval: lexical Han-bigram/Latin-token baseline with a conservative minimum overlap of 2 distinct query terms.

## CI result

The GitHub Actions run for commit `1510ce69c65ec769dfe6722c8eb7edcd78b01c86` completed successfully. The runtime suite passed 68 tests, and the fixture runner reported:

| Metric | Result |
|---|---:|
| Positive-query recall@3 | 1.00 |
| MRR on positive queries | 1.00 |
| Precision among returned candidates | 1.00 |
| Fixed precision@3 | 0.333 |
| Negative-query false-positive rate | 0.00 |

All 8 positive queries retrieved their manually labeled record at rank 1. The conservative overlap gate removed the one-term false positives previously seen on English and Chinese uncertainty queries. Both negative queries returned no candidates.

Fixed precision@3 is 0.333 because the retriever often returns one candidate rather than filling all three slots; unfilled slots count as misses under this fixed-k definition. Precision among candidates actually returned is 1.00, and no returned candidate was labeled irrelevant in this small fixture.

## Interpretation boundary

This is a controlled synthetic test of the retrieval code, not a benchmark of the user's real memory, the G1 adapter, or production performance. The corpus is tiny and deliberately separable. It does not test paraphrase recall, semantic similarity, stale-memory handling, contradictory memories, or real-world distribution shift.

The result supports keeping the conservative two-term gate as the default baseline. It does not justify automatic prompt injection. Experience quality review and task-specific applicability remain separate governance gates.
