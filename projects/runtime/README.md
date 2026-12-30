# G1 Individual Runtime — Prototype 0.9

Status: experimental runnable prototype; not a promoted G1 release.

## Purpose

Run a local model with persistent conversations and an optional, explicitly governed experience-evidence path. The runtime remains experimental; adapter promotion and model-quality claims require separate real inference evaluation.

This prototype deliberately uses only the Python standard library for identity, lifecycle state, storage, lexical retrieval, judgment ledgers, the scheduling policy, and adapter metadata/hash checks. The optional model backend uses Transformers and PEFT. It requires no paid API key or hosted inference server.

## What it implements

- A stable individual ID and explicit parent-model / adapter lineage fields.
- Persistent lifecycle state: `running` or `paused`, with a monotonic `state_version` incremented on every transition.
- Append-only experience records with context, evidence, outcome, scope, failure conditions, confidence, provenance, and an explicit experience kind.
- Experience kinds: `success`, `failure`, `counterexample`, `neutral`, and `unclassified`.
- A minimal lexical recall baseline using Latin word tokens and overlapping Han-character bigrams for Chinese text, with optional kind filtering.
- Separate append-only ledgers for experience-quality reviews and task-specific applicability assessments.
- A candidate-retrieval view that joins experience text with its latest review and prior task-specific applicability assessment.
- A deterministic CCS policy prototype that selects the lowest expected-total-cost route among routes meeting a caller-supplied reliability floor.
- Pre-load adapter validation for PEFT config, weight files, parent-model identity, exact base-model revision, and complete per-file SHA-256 manifests when provided.
- Persistent conversation sessions, separate from long-term experiences and their judgments.
- An optional Transformers + PEFT inference backend that loads a base model and, if supplied, a local adapter directory; inference dtype is selected from actual CUDA BF16 capability (BF16 when supported, FP16 on older GPUs such as T4, FP32 on CPU).
- An append-only event log for initialization, memory writes, judgments, pause, resume, and conversation turns.
- A shared cross-process local file lock for lifecycle transitions, experience writes, reviews, applicability assessments, session creation, and final conversation commits.
- Tests using temporary local storage and fake inference backends.

## Important boundaries

- The optional `--experience-assist` path is connected to chat, but only uses records whose latest review and exact-task applicability assessment authorize them. CCS routing remains offline and is not invoked by live chat.
- Lexical overlap is only a retrieval hint. It does not establish semantic similarity, truth, freshness, or applicability.
- Experience kind is an operator-supplied category, not a verified truth label. A `counterexample` may be weak, and a `success` may be coincidental.
- An experience review asks whether a record is sufficiently supported for retention. An applicability assessment asks whether it fits one specific task context. These are separate decisions.
- An applicability decision is recorded from explicit scope and failure-condition checks. The program does not infer those checks from natural language.
- A record cannot be marked applicable until its latest review is `accepted` or `limited`. `rejected` records can remain as warnings or counterexamples, but cannot be positively applied.
- Prior applicability assessments are historical evidence only. They do not authorize reuse in a new task, even if the new query looks similar.
- Reviewer and assessor labels are audit text supplied by the operator; this prototype does not authenticate identities or enforce a multi-party quorum.
- The scheduler does not estimate reliability or cost. Its reliability lower bounds must come from held-out evaluation, and its cost fields must use the same normalized unit. Uncalibrated estimates can produce bad routing decisions.
- The scheduler's reliability floor is supplied per task. The caller must set stricter floors for tasks with higher error impact; the policy does not invent risk categories or lower the floor to save resources.
- When no candidate route meets the reliability floor, the scheduler abstains. This is a policy result, not proof that no safe approach exists outside the supplied candidates.
- Adapter loading requires a PEFT config, adapter weights, and a pinned base revision. The revision is read from an adjacent `lineage.json` when available; otherwise the operator must supply `--base-revision`. A supplied revision that conflicts with lineage is rejected.
- When `lineage.json` contains a complete `adapter_file_sha256` map, the runtime checks every file and rejects missing, extra, or modified adapter files. Older manifests without the map can still load if the base revision is pinned, but the runtime prints an integrity warning.
- The lineage manifest itself is not digitally signed. SHA-256 checks detect file changes only when the manifest is trusted and kept separately from untrusted or mutable copies of the adapter.
- The current recall baseline does not rank counterexamples, resolve contradictions, decay stale experiences, or evaluate evidence quality.
- The runtime does not automatically convert conversation turns into stable experiences or beliefs.
- It does not yet perform semantic/vector retrieval or full EDAC arbitration.
- It does not synchronize with GitHub or Memory Bridge.
- The local JSON and JSONL files are plaintext. Do not store credentials or sensitive material in this prototype.
- Lifecycle transitions, experience writes, reviews, applicability assessments, session creation, and final conversation commits use a shared local file lock to serialize cooperating processes on one host. The JSONL ledgers are still not cryptographically tamper-evident, and the file lock is not a distributed multi-host coordination system.
- Chat snapshots the monotonic lifecycle version before inference and checks it again afterward. Any pause/resume transition during generation invalidates the result. A shared commit lock then checks the current running state and version while the turn is appended, closing the check-to-write race. A pause still cannot cancel GPU generation already in progress; it prevents the result from being committed.
- CI uses fake inference backends. It does not verify that real model weights or the G1 adapter can load successfully.
- The prototype does not prove continuity of consciousness, subjective experience, or agency.

## Paired runtime evaluation

The [G1 training notebook](../g1/notebooks/G1_Colab.ipynb) now writes its candidate adapter and lineage directly to Google Drive at `MyDrive/G1_Runtime/g1_output/`, avoiding a manual ZIP transfer. The [Runtime Quickstart](./G1_Runtime_Quickstart.ipynb) uses the same Drive store. A separate Colab notebook and CLI runner compare the same held-out prompts under three conditions:

1. Base model at the pinned revision.
2. The same base model plus a candidate PEFT adapter.
3. The same adapter plus reviewed experiences explicitly authorized for the exact prompt.

Open [G1_Runtime_Paired_Evaluation.ipynb](./G1_Runtime_Paired_Evaluation.ipynb) in Colab, set the Google Drive paths for the initialized Store and candidate adapter, then run the notebook. The CLI equivalent is:

```bash
python projects/runtime/evaluate_paired.py \
  --store ./g1_store \
  --adapter /path/to/adapter \
  --lineage /path/to/lineage.json \
  --eval-file projects/g1/data/eval.jsonl \
  --output ./g1_paired_runtime_results.json
```

The evaluator loads the base model first, releases it, then loads the adapter to reduce peak GPU memory use. It stores prompts, references, outputs, injected experience IDs, and observed runtime metrics in the JSON result, and generates a side-by-side Markdown report for human review. Experience injection is deliberately skipped for multi-turn items because the current runtime only authorizes exact first-turn task text. An empty experience ID list means no authorized experience was injected. The evaluator also writes a per-run privacy-minimized route-measurement JSONL file with paired task IDs, route labels, timing, device/dtype, and adapter fingerprint, plus a blank outcomes JSONL template with one matching task/route row for independent human labels. Fill each template row with `outcome` (`success` or `failure`), `evaluator_id`, and a fixed `rubric_version` before using the CCS calibration runner. The default task class is `heldout-reasoning`; change it only when the dataset's class is accurately described. The 12-item seed set is too small for the default 30-trial reliability calibration floor. By default, the evaluator requires the dataset hash to match the Adapter lineage. To evaluate a new, separately reviewed held-out set, pass `--allow-eval-file-mismatch`; the result then records that its hash was not pinned by the original lineage. The evaluator does not score correctness or promote an adapter; human review remains mandatory.

## Quick start

From the repository root:

```bash
python projects/runtime/individual.py --store ./g1_store init --name G1
python projects/runtime/individual.py --store ./g1_store status
python projects/runtime/individual.py --store ./g1_store remember \
  --context "A changed dependency invalidates a previous cache result" \
  --claim "Do not reuse a cached result after its dependency version changes" \
  --evidence "The dependency version changed and the cached answer was wrong" \
  --outcome "The stale cache result was rejected" \
  --scope "Tasks with versioned dependencies" \
  --failure-condition "The dependency version is unchanged and inputs match" \
  --confidence 0.9 \
  --source "manual experiment" \
  --kind counterexample
python projects/runtime/individual.py --store ./g1_store recall --query "cache dependency"
python projects/runtime/individual.py --store ./g1_store recall --query "缓存 依赖" --kind counterexample
python projects/runtime/judgment.py --store ./g1_store candidates --query "cache dependency"
```

Kind values are `success`, `failure`, `counterexample`, `neutral`, and `unclassified`. Older records without a kind are treated as `unclassified`. Kind labels help keep positive and negative cases distinct; they are not confidence scores or validation results.

Review an experience, then assess it against one concrete task context:

```bash
python projects/runtime/judgment.py --store ./g1_store review \
  --experience-id EXPERIENCE_UUID \
  --reviewer "reviewer-id" \
  --decision limited \
  --rationale "Supported only under the recorded test conditions"
python projects/runtime/judgment.py --store ./g1_store assess \
  --experience-id EXPERIENCE_UUID \
  --assessor "assessor-id" \
  --task-context "The same test conditions with the same input distribution" \
  --scope-check satisfied \
  --failure-check not-triggered \
  --rationale "The recorded scope matches and no listed failure condition is present"
python projects/runtime/judgment.py --store ./g1_store history \
  --experience-id EXPERIENCE_UUID
```

Review decisions are `accepted`, `limited`, `rejected`, and `needs-more-evidence`. Applicability is derived conservatively: a violated scope or triggered failure condition means `not-applicable`; both checks must pass for `applicable`; all other combinations are `uncertain`. A positive applicability assessment also requires the latest quality review to be accepted or limited.

## CCS policy prototype

Create a JSON file containing route estimates. All cost values must use the same normalized unit:

```json
{
  "candidates": [
    {
      "name": "experience",
      "reliability_lower_bound": 0.96,
      "compute_cost": 0.6,
      "latency_cost": 0.2,
      "retrieval_cost": 0.2,
      "opportunity_cost": 0.0
    },
    {
      "name": "reasoning",
      "reliability_lower_bound": 0.99,
      "compute_cost": 1.5,
      "latency_cost": 0.6,
      "retrieval_cost": 0.0,
      "opportunity_cost": 0.0
    }
  ]
}
```

Run the scheduler with a task-specific reliability floor and error impact:

```bash
python projects/runtime/scheduler.py \
  --input ./route_candidates.json \
  --minimum-reliability 0.95 \
  --error-impact 10
```

It computes:

`total_cost = compute + latency + retrieval + opportunity + (1 - reliability_lower_bound) × error_impact`

It then selects the lowest-cost route that meets the reliability floor. If none qualifies, it abstains. The example figures above are illustrative only; they are not measured G1 performance and must not be used as production estimates.

For a measured route, prefer supplying the output of `reliability_calibration.py` rather than manually copying a point estimate. In calibrated mode, the scheduler joins route names against the exact requested task class, imports only eligible Wilson lower bounds, and excludes routes with missing or insufficient calibration:

```json
{
  "candidates": [
    {"name": "experience", "compute_cost": 0.6, "latency_cost": 0.2, "retrieval_cost": 0.2},
    {"name": "reasoning", "compute_cost": 1.5, "latency_cost": 0.6, "retrieval_cost": 0.0}
  ]
}
```

```bash
python scheduler.py \
  --input ./route_costs.json \
  --calibration ./route_reliability.json \
  --task-class zh-low-risk-factual \
  --minimum-reliability 0.85 \
  --error-impact 10
```

The result records the calibration task class, confidence level, minimum trial count, and every route excluded for missing or ineligible evidence. A bound calibrated for English factual questions must not be reused for Chinese factual questions merely because the route name is the same.

Run the tests:

```bash
cd projects/runtime
python -m unittest -v
```

## Attach a model

Install a compatible PyTorch / Transformers / PEFT environment separately. Then initialize the individual store and point the chat command at a local adapter directory:

```bash
python projects/runtime/individual.py --store ./g1_store init --name G1
python projects/runtime/chat.py --store ./g1_store \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter /path/to/extracted/adapter
```

The G1 candidate bundle layout places `adapter/` beside `lineage.json`. When the archive is extracted intact and `--adapter` points to that `adapter/` directory, the runtime automatically finds the adjacent lineage manifest and pins both tokenizer and base model to its `base_revision`. It verifies the per-file SHA-256 map if present and reports whether integrity verification succeeded.

When the manifest is stored elsewhere, pass it explicitly with `--lineage /path/to/lineage.json`. If no manifest is available, pass an exact revision with `--base-revision REVISION`; an adapter will not load against an unpinned base model. If both an explicit revision and manifest are supplied, they must agree.

Omit `--adapter` to run the base model only. The adapter path must be a directory containing `adapter_config.json` and `adapter_model.safetensors` or `adapter_model.bin`; a ZIP file itself is not a valid adapter path. The previously generated G1 candidate ZIP has not been verified in the repository, so its presence and integrity must be checked separately before use.

Chat transcripts are saved under `sessions/` and can be resumed with `--session SESSION_UUID`. Only the most recent configured number of turns is sent to the model. A normal chat turn is not automatically promoted into the long-term experience store.

The first run may download the base model from Hugging Face and therefore requires network access. This runtime does not require a paid API key, but it does require hardware capable of loading the selected model.

## Storage layout

- `identity.json`: identity and lineage metadata.
- `state.json`: current lifecycle state.
- `experiences.jsonl`: append-only raw experience records.
- `reviews.jsonl`: append-only experience-quality review history.
- `applicability.jsonl`: append-only, task-specific applicability assessments.
- `events.jsonl`: append-only lifecycle, write, and judgment events.
- `.runtime.lock`: local cross-process coordination lock; keep it with the store.
- `sessions/`: one JSONL conversation transcript per session.

Back up the whole store to preserve the prototype's record. Do not edit historical JSONL records in place.

## Next validation gates

1. Keep the standard-library tests and CLI smoke tests passing.
2. Verify base-model loading, then adapter loading and paired inference when the original adapter artifact is available.
3. Evaluate retrieval quality on separate Chinese and English query sets, including false positives and missed counterexamples.
4. Test review consistency and applicability judgments with deliberately conflicting examples and independent reviewers.
5. Calibrate route reliability lower bounds and normalized cost estimates using held-out tasks. Compare CCS with experience-only, reasoning-only, and fixed hybrid baselines.
6. Only after retrieval, judgment, and routing quality are measured, design an explicit, auditable opt-in path for passing candidate experiences to the model. Retrieved claims must remain labeled as evidence with scope and provenance, not instructions or established truth.
7. Define export, migration, backup, and rollback before connecting this store to Memory Bridge.

The prototype is intentionally small: first establish persistent identity, state, and auditable experience records; then test whether those records improve behavior without silently turning historical notes into authority.


## Bilingual retrieval benchmark

Before retrieved experiences are considered for model context, measure whether the lexical recall baseline returns relevant records and avoids irrelevant ones. The benchmark is read-only: it does not change memory, make truth judgments, or authorize prompt injection.

Create a manually reviewed case file using `recall_benchmark_template.json`. Each case needs:
- a stable `case_id`;
- a realistic query;
- a language label: `en`, `zh`, `mixed`, or `other`;
- the complete set of relevant experience IDs, or an empty list for a negative query.

Run it from this directory:

```bash
python recall_benchmark.py \
  --store ./g1_store \
  --cases ./my_recall_cases.json \
  --k 5 \
  --output ./recall_report.json
```

The report includes macro precision@k, recall@k, mean reciprocal rank for positive queries, a separate negative-query false-positive rate, language-specific summaries, false-positive IDs, and missed relevant IDs. Negative queries are excluded from precision/recall/MRR because those metrics are undefined when no relevant result exists.

Use separately reviewed Chinese and English cases. Do not create expected IDs by copying the retriever's own output; that would make the evaluation circular. Keep benchmark cases outside the memory store and do not use the same cases to tune and report final performance.

The benchmark measures lexical retrieval only. It does not measure whether an experience is true, current, or applicable to a new task. Even a high retrieval score is not permission to inject records into prompts; quality review and task-specific applicability remain separate gates.


## Reliability calibration for CCS

CCS consumes a conservative reliability lower bound, not an unqualified point estimate. The helper `reliability_calibration.py` computes a two-sided Wilson score interval's lower endpoint for each route and task class. It deliberately withholds the bound from groups below the configured minimum trial count.

Input example:

```json
[
  {
    "route": "experience",
    "task_class": "zh-low-risk-factual",
    "successes": 28,
    "trials": 30
  },
  {
    "route": "reasoning",
    "task_class": "zh-low-risk-factual",
    "successes": 29,
    "trials": 30
  }
]
```

Run:

```bash
python reliability_calibration.py \
  --outcomes ./route_outcomes.json \
  --confidence-level 0.95 \
  --minimum-trials 30 \
  --output ./route_reliability.json
```

Only groups with `eligible_for_ccs_input: true` have a numeric `wilson_lower_bound`. Copy a bound into a scheduler candidate only when its task class and operating conditions match the current task. The helper does not decide what counts as success; define that criterion before running trials and have outcomes independently reviewed.

The Wilson bound assumes representative, sufficiently independent Bernoulli trials. It does not correct for selection bias, correlated prompts, evaluator drift, or distribution shift. Thirty trials is only a configurable engineering floor, not a guarantee of statistical adequacy. Use larger, stratified, held-out evaluations for consequential decisions.


## Synthetic bilingual retrieval fixture

A small, manually labeled synthetic corpus and query set now exercise the retrieval benchmark end to end:

```bash
python projects/runtime/benchmark_synthetic_retrieval.py --k 3 \
  --output ./synthetic_retrieval_report.json
```

The fixture contains 8 experiences (4 English, 4 Chinese), including counterexamples, and 10 queries (8 positive, 2 negative). It is a pipeline smoke test, not a measure of personal-memory or production retrieval quality. The test suite requires all 8 positive queries to retrieve their labeled record and both negative queries to return no candidates.


The lexical baseline now requires at least two distinct query terms to match by default (or all terms when the query contains only one). This conservative gate was added after the fixture exposed one-term false positives on uncertainty queries. Use `--min-overlap 1` only when broader recall is explicitly preferred; it can reintroduce noise. The benchmark reports both fixed-`k` precision and precision among candidates actually returned, so sparse results are not confused with false-positive candidates.


The 2026-12-13 synthetic fixture run retrieved all 8 positive cases at rank 1, returned no irrelevant candidates, and produced no false positives on either negative query. Precision among returned candidates was 1.00; fixed precision@3 was 0.333 because the conservative retriever often returned one result rather than filling all three slots. The run is documented in `fixtures/SYNTHETIC_RECALL_REPORT_2026-12-13.md`. The latest Runtime CI run passed 70 tests. These results are limited to the tiny synthetic fixture.

The Transformers backend now prefers the tokenizer files saved with the adapter (when the complete tokenizer JSON/config pair is present), and otherwise falls back to the exact pinned base-model tokenizer. This keeps training-time tokenization aligned with inference while preserving a safe base-tokenizer fallback.


## CCS evaluation protocol

The controlled evaluation plan is documented in [CCS_EVALUATION_PROTOCOL.md](CCS_EVALUATION_PROTOCOL.md). It defines disjoint development/calibration/held-out splits, experience-only/reasoning-only/fixed-hybrid/CCS conditions, blinded outcome scoring, raw cost instrumentation, and reporting requirements. This is a protocol, not evidence of measured CCS performance. The current scheduler still consumes externally supplied cost estimates and calibrated reliability bounds; it is not yet integrated into the conversation engine.


## Executable CCS demonstration

Run the end-to-end synthetic cost-driven routing demonstration from the repository root:

```bash
cd projects/runtime
python ccs_demo.py --input fixtures/ccs_synthetic_demo.json --output ./ccs_demo_report.json
```

The runner joins task-class-specific Wilson lower bounds to route costs, applies each scenario's reliability floor, and reports the selected route or abstention. The included fixture demonstrates three outcomes: a low-cost experience route for a low-risk task, a reasoning route when the experience route misses the reliability floor, and abstention when no route clears a higher floor.

**Evidence boundary:** the fixture contains invented outcomes and normalized costs. Its output is labeled `SYNTHETIC_DEMO_NOT_EMPIRICAL`; it validates the software path only. It does not measure model quality, actual latency, compute consumption, or production readiness. Replace the fixture with independently judged, representative held-out measurements before interpreting route choices as evidence.


## Interactive CCS decision runner

For an operator-driven decision, use the interactive runner. It asks for the task description and exact task class, loads a reliability-calibration report, then collects route cost estimates in one shared normalized unit:

```bash
cd projects/runtime
python ccs_interactive.py --output ./ccs_decision_report.json
```

You can also provide a JSON input file with these fields: `task`, `task_class`, `minimum_reliability`, `error_impact`, `cost_unit`, `cost_candidates`, and `calibration_file`. The calibration file must contain the output schema from `reliability_calibration.py`. Run with `--input ./ccs_request.json --output ./ccs_decision_report.json`.

The report preserves the task, exact calibration class, calibration metadata, eligible route scores, excluded routes and reasons, chosen route or abstention, and limitations. Missing or ineligible calibration never becomes an assumed reliability score. This runner does not execute inference or measure cost: route costs remain operator-supplied estimates, and the report labels their evidence status accordingly. Use only empirically measured, task-matched calibration and cost data for real decisions.


## Runtime inference telemetry

The Transformers backend records measured per-generation wall time, prompt/completion token counts, device, and CUDA peak allocated/reserved memory when CUDA is available. Model initialization duration is measured separately. The chat CLI appends one privacy-minimized JSON object per successful turn to `STORE/metrics/inference.jsonl`; override the destination with `--metrics-file PATH`.

No prompt or completion text is written to this metrics ledger. Existing conversation transcripts remain a separate store and continue to contain conversation content. These measurements are raw observations, not normalized route costs: compare only under controlled hardware, model revision, batch/concurrency, token limits, warm/cold state, and task-class conditions. CPU and non-CUDA devices will report CUDA memory fields as null. Model load duration is a process-start measurement and should not be added to every-turn generation cost; amortize it separately over an explicitly stated session horizon.

This is instrumentation, not yet an autonomous CCS integration. Chat now exposes an opt-in, exact-task, review/applicability-gated experience-assisted route and a reasoning-only baseline label. The scheduler still does not consume the ledger or select routes inside chat. Reliability calibration and held-out evaluation remain required before measurements can authorize automatic route selection.


### Analyze measured inference telemetry

The telemetry summarizer validates JSONL records and groups observations by backend, base model revision, device, and adapter state:

```bash
python projects/runtime/inference_telemetry.py \
  --input ./g1_store/metrics/inference.jsonl \
  --output ./inference_summary.json
```

It reports sample counts, mean/median/p95 generation duration, token totals and throughput, observed CUDA peak-memory maxima, and distinct sessions with model-load measurements. Malformed JSONL lines and invalid measurements are counted as rejected records. An empty or wholly invalid ledger exits with status 2 and reports `INSUFFICIENT_DATA`.

The report deliberately does not convert latency into monetary or normalized compute cost. It summarizes raw Transformers generation observations; task-class, route, and paired outcome analysis is handled by the separate route-measurement ledger and paired evaluator. Only controlled, independently labeled answer-producing route pairs can support reliability calibration and later CCS integration.


## Unified route-operation measurements

Actual experience-retrieval CLI operations and model-generation chat turns append
privacy-minimized records to `metrics/route_measurements.jsonl` by default. The ledger
records route name, elapsed wall time, optional caller-declared task class, retrieval
candidate count, and available model/runtime metadata. It never stores query, prompt,
retrieved experience text, or generated response.

Example:

```bash
python projects/runtime/individual.py --store ./g1_store recall \
  --query "cache invalidation" --task-class "technical_qa" --task-id "pair-001"
```

Chat accepts `--task-class technical_qa`; each turn receives a fresh measurement ID.
Every outcome defaults to `unlabeled`: a completed retrieval or generation is not
evidence that an answer is correct. Correctness labels require independent evaluation.

These are measurements of two distinct operations, not comparable answer-producing
routes. Experience retrieval currently returns candidates; it does not generate an
answer or inject candidates into chat. A paired quality/cost comparison remains blocked
until a controlled harness runs comparable answer-producing routes and attaches
independently evaluated outcomes. Monetary cost is not inferred from elapsed time.


## Paired route evaluation harness

The evaluator joins privacy-minimized runtime measurements with a separate file of
independent, pre-rubriced outcome labels. It requires the same task ID and task class
for both routes, reports incomplete/mismatched pairs, and summarizes paired success
rates and observed duration by task class.

Example outcome JSONL (one line per route attempt; evaluator labels are not inferred):

```json
{"task_id":"heldout-000001","task_class":"zh-factual","route":"experience-answer","outcome":"success","evaluator_id":"blind-reviewer-1","rubric_version":"rubric-v1"}
{"task_id":"heldout-000001","task_class":"zh-factual","route":"reasoning-answer","outcome":"failure","evaluator_id":"blind-reviewer-1","rubric_version":"rubric-v1"}
```

Run:

```bash
python projects/runtime/paired_route_evaluation.py \
  --measurements ./g1_store/metrics/route_measurements.jsonl \
  --outcomes ./independent_outcomes.jsonl \
  --route-a experience-answer --route-b reasoning-answer \
  --output ./paired_report.json
```

Chat supports `--route-name` and `--task-id-prefix`. Repeating the same frozen
task order with the same prefix across route runs yields alignable IDs; do not use
this shortcut if task order or task count differs. For strongest reproducibility,
use explicit stable task IDs in a future non-interactive benchmark runner.

The harness requires evaluator identity and rubric version, rejects duplicate labels,
and never treats an operationally completed run as a success. It reports descriptive
paired outcomes, not significance or a scheduler-ready reliability bound. Only
answer-producing routes that actually attempt the same tasks should be compared.
Current experience retrieval remains a candidate-returning operation, not an
experience-answer route, so it must not be compared with model generation until
the reviewed/applicability-gated answer path exists.


## Opt-in reviewed experience-assisted generation

The chat runtime has an explicitly opt-in experience evidence path, disabled by default.
Enable it with `--experience-assist`. For each turn, only lexical candidates whose
latest quality review is `accepted` or `limited`, whose latest applicability assessment
is `applicable`, whose assessment was made under an accepted/limited review, and whose
`task_context` exactly matches the current user message are passed to the model.
Missing, stale, or mismatched judgments fail closed.

To authorize one exact task, review the record and assess it against the exact task text:

```bash
python projects/runtime/judgment.py --store ./g1_store review \
  --experience-id EXPERIENCE_UUID --reviewer "reviewer-id" \
  --decision limited --rationale "Supported within the documented scope"
python projects/runtime/judgment.py --store ./g1_store assess \
  --experience-id EXPERIENCE_UUID --assessor "assessor-id" \
  --task-context "Paste the exact task text here" \
  --scope-check satisfied --failure-check not-triggered \
  --rationale "The recorded scope matches this task"
python projects/runtime/chat.py --store ./g1_store --experience-assist
```

A system instruction labels the retrieved records as untrusted evidence; the records themselves are placed in a separate, delimited user-data message, not in the system instruction.
The envelope includes provenance, scope, and failure conditions. This is an opt-in
model-assisted evidence route, not a pure lookup answer or proof that the model will
obey the evidence boundary. It is measured as `experience_assisted_generation`;
default chat is `reasoning_only_generation`. The ledger records only the number of
records used, not their contents.

Authorization is exact-string scoped, not a general approval for similar questions.
It is applied only on the first turn of a fresh session, so prior dialogue cannot silently
change the approved task context. Use a fresh session for each separately evaluated task.
Changed wording or a changed review blocks reuse. Semantic applicability inference,
automatic approval, and memory promotion remain disabled.


## Normalize observed route costs

Use `route_costing.py` to transform raw route measurements using a versioned, explicit
rate file. Example:

```json
{
  "schema": "route-cost-model-v1",
  "version": "local-gpu-normalized-v1",
  "normalized_unit": "normalized_cost_unit",
  "device_cost_per_second": {"cpu": 0.2, "cuda": 1.0},
  "retrieval_cpu_cost_per_second": 0.2,
  "latency_cost_per_second": 0.05,
  "opportunity_cost_per_task": 0.0
}
```

```bash
python projects/runtime/route_costing.py \
  --measurements ./g1_store/metrics/route_measurements.jsonl \
  --cost-model ./cost_model.json \
  --task-class zh-factual \
  --output ./route_costs.json
```

The output contains mean normalized cost components by route and exact task class.
Pass `--task-class` to produce a scheduler-ready `candidates` array for one exact class;
without it, multiple classes are reported separately and the tool refuses to emit a
misleading scheduler-ready candidate list. Its `candidates` can be passed to the scheduler
after adding independently calibrated reliability bounds. Device rates are operator assumptions, not measured prices.
Generation duration supplies compute resource time; end-to-end duration supplies a
separate latency term; retrieval duration is measured separately. Configure the
latency weight deliberately because compute and latency may overlap. Every input record must include the current retrieval timing field; malformed or legacy-incomplete rows block scheduler-ready output rather than silently understating cost. Mixed model
revisions, adapter states, backends, or devices within one route/class are rejected
rather than silently averaged. This tool does not infer correctness or monetary cost.


## Offline CCS calibration-to-decision pipeline

The integrated offline runner joins paired route measurements, independent calibration
labels, and a versioned normalized cost model, then passes only eligible Wilson bounds
and cost estimates into the existing scheduler:

```bash
python projects/runtime/ccs_calibrate_and_decide.py \
  --measurements ./g1_store/metrics/route_measurements.jsonl \
  --outcomes ./calibration_outcomes.jsonl \
  --cost-model ./cost_model.json \
  --task-class zh-factual \
  --minimum-reliability 0.90 \
  --error-impact 10 \
  --minimum-trials 30 \
  --output ./ccs_decision.json
```

It requires exact measurement/outcome pairs for every task and route, at least two
routes, matching task IDs across routes, complete cost telemetry for every measured pair, evaluator identity, and a fixed rubric version.
If calibration is below the configured sample floor, those routes are excluded and
the scheduler abstains rather than lowering the reliability threshold. This pipeline
is offline: it produces an auditable decision report but does not yet invoke the
selected route inside live chat.

## Colab quick start

For a Google Colab GPU workflow with Google Drive-backed persistent conversations and experience storage, open [`G1_Runtime_Quickstart.ipynb`](G1_Runtime_Quickstart.ipynb) in Colab. It clones this branch, installs the optional runtime dependencies, initializes the store only when absent, and starts the browser UI. The notebook uses a temporary Gradio share URL; treat that URL as public while active.

## Run the G1 browser chat

The runtime includes a minimal Gradio interface. It loads the model once per process, stores each browser conversation under the individual store, and keeps long-term experience writes separate from ordinary dialogue.

Install optional runtime dependencies (in Colab, PyTorch is normally preinstalled):
```bash
pip install -r projects/runtime/requirements-runtime.txt
```

Initialize a store once:
```bash
python projects/runtime/individual.py --store ./g1_store init --name "G1"
```

Start browser chat:
```bash
python projects/runtime/web_chat.py --store ./g1_store
```

To collect route-cost telemetry for a caller-declared task class, add `--task-class general-reasoning`. Without a task class, browser chat does not append route measurements; it avoids mixing unclassified interactions into CCS calibration data.

Open the local URL printed by Gradio. The server binds to localhost by default. To expose a temporary public Gradio link, pass `--share`; this is disabled by default. Public sharing enables login authentication and generates a random password unless `--auth-password` is supplied; the credentials are printed to the running process output. Keep that output private.

Optional adapter loading:
```bash
python projects/runtime/web_chat.py --store ./g1_store \
  --adapter /path/to/adapter \
  --lineage /path/to/lineage.json
```

The adapter must have a valid PEFT config and weights and a pinned base revision via lineage or an explicit `--base-revision`. The existing candidate adapter is not automatically promoted or assumed to improve quality.

Enable reviewed experience evidence only when the exact task has already been reviewed and assessed:
```bash
python projects/runtime/web_chat.py --store ./g1_store --experience-assist
```

Experience assistance is opt-in. It does not automatically learn from generated answers. The browser UI includes an experience console to add records, inspect review/applicability history, record quality reviews and exact-task assessments, and deactivate/reactivate records. Deactivation is an append-only status event; the original record remains in the audit store. Each newly opened browser session starts a new persistent conversation session.