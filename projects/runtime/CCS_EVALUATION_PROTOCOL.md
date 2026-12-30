# CCS Evaluation Protocol

Status: design protocol; no route-performance result is claimed by this document.

## Objective

Evaluate whether the Cost-Constrained Scheduler (CCS) chooses a route that minimizes measured total cost while respecting a task-specific reliability requirement.

The governing principle is:

> Choose the least costly route that is sufficiently reliable for this task. Do not spend reasoning compute by default, and do not choose a cheaper experience route when its measured risk is unacceptable.

CCS is not allowed to manufacture its own reliability estimates. Reliability and cost inputs must come from separate, auditable measurements.

## Route conditions

Evaluate at least these conditions on the same held-out task set:

1. **Experience-only** — answer using only retrieved, reviewed, task-applicable experience material and the model's normal generation. If the retrieval/applicability path is not yet integrated, mark this condition unavailable; do not simulate it by silently pasting unreviewed notes.
2. **Reasoning-only** — answer without retrieved experience material, using the designated reasoning-capable route.
3. **Fixed hybrid** — use a predeclared experience-then-reasoning policy, with the same escalation rule for every task.
4. **CCS** — choose among routes using only calibration and cost data from the calibration split, plus the task's predeclared reliability floor and error impact.

A route condition must specify its model, immutable model revision, adapter hash (if any), prompt template, decoding parameters, retrieval configuration, and hardware/software environment. Changing any of these creates a new route version and requires fresh measurement.

## Dataset separation

Maintain three disjoint sets:

- **Development:** used to debug prompts, retrieval, scoring rubrics, and instrumentation.
- **Calibration:** used to estimate route reliability and cost distributions. It may be used by CCS to produce calibration inputs.
- **Held-out evaluation:** used once to compare policies after all thresholds, scoring rules, task classes, and route definitions are frozen.

Keep near-duplicate prompts and paraphrases in the same split. Do not tune the policy on held-out outcomes and then report those same outcomes as an unbiased estimate.

Stratify tasks before running trials. At minimum, keep separate task classes for language (Chinese and English) and task family (for example: direct factual, multi-step procedure, uncertainty/abstention, and conflict/counterexample handling). Add risk class when error impact differs materially. Never pool unlike classes merely to obtain a larger sample.

## Per-task record

Store one record per task and route attempt. Use stable IDs and retain:

- task ID, task class, language, risk class, and a hash of the exact prompt;
- route name and immutable route version;
- model/base revision, adapter hash, prompt-template hash, and decoding settings;
- retrieved experience IDs, review states, applicability decisions, and retrieval duration, if the route uses experience;
- raw model output and a separately stored evaluator decision;
- predeclared success/failure rubric and evaluator rationale;
- compute duration, end-to-end latency, input/output token counts, peak memory if available, and monetary cost if it can be measured reliably;
- whether the route abstained, escalated, timed out, or failed operationally.

Do not put API keys, access tokens, or other credentials in benchmark records.

## Outcome scoring

Define the success rubric before generating outputs. A successful answer must satisfy the task's correctness requirements and any required uncertainty behavior. Fluency, confidence, and answer length are not substitutes for correctness.

Use blinded evaluation where practical: evaluators should not know which route produced an answer. For subjective or multi-criterion tasks, use two independent evaluators and adjudicate disagreements. Preserve raw labels and disagreement; do not silently convert uncertain judgments into successes.

Treat a justified abstention as success only when the task rubric explicitly says abstention is the correct behavior. A wrong confident answer is a failure even if it is well written.

## Cost measurement

All scheduler cost fields must use one documented normalized unit. Record raw measurements first; normalize only in a versioned transformation.

Recommended raw measurements:

- **Compute:** accelerator/CPU time attributable to the route. Record hardware type and whether measurement includes model loading.
- **Latency:** end-to-end elapsed time visible to the user. If compute time is already fully represented as a priced resource cost, avoid double-counting the same resource consumption without an explicit reason.
- **Retrieval:** query processing, index access, and applicability-check time attributable to the experience route.
- **Opportunity cost:** include only when there is a concrete, documented definition; otherwise set it to zero and explain why.

For local execution, report both resource time and wall-clock latency. If assigning monetary values to GPU/CPU time, publish the price assumptions and keep them separate from raw timings. Do not compare normalized totals produced with different hardware prices or normalization versions.

## Reliability calibration and policy inputs

For each exact route version and task class, compute a conservative reliability lower bound from calibration outcomes. The current implementation uses a two-sided Wilson score interval and withholds a numeric bound below its configured minimum trial count.

The existing default of 30 trials is an engineering eligibility gate, not a statistical guarantee. Increase sample sizes when uncertainty, task heterogeneity, or decision impact requires it. Wilson bounds do not repair correlated samples, selection bias, evaluator drift, or distribution shift.

Before evaluation, freeze:

- task-specific minimum reliability;
- task-specific error impact;
- confidence level and minimum calibration sample count;
- cost-normalization version;
- route eligibility rules and fallback behavior.

The error-impact value expresses the normalized consequence of an incorrect answer. It must be assigned from the task/risk rubric before seeing route outputs, not tuned to force a preferred route.

## Comparisons and required reporting

On the held-out set, report results by task class and in aggregate:

- success rate and confidence interval;
- abstention, escalation, timeout, and operational failure rates;
- mean, median, and tail latency;
- compute and retrieval resource use;
- realized normalized total cost, including the predeclared error penalty;
- route selection frequency under CCS;
- coverage: fraction of tasks for which CCS found an eligible route;
- excess cost/regret relative to the best feasible route on each task, where that comparison is observable;
- performance difference versus experience-only, reasoning-only, and fixed-hybrid baselines.

Do not report only the aggregate average. A policy that saves cost overall while materially degrading one language or task class must expose that degradation.

## Safety and governance gates

- Retrieval is advisory. Only reviewed records with a task-specific applicable assessment may be considered for an experience route.
- Retrieved text remains evidence with provenance and scope; it is never promoted to system instructions.
- A missing calibration group, stale route version, unmeasured cost, or reliability bound below the task floor makes that route ineligible.
- If no route meets the reliability floor, CCS must abstain or request a separately governed escalation. It must not silently lower the floor.
- No benchmark result authorizes automatic adapter promotion, weight updates, or memory promotion.
- Preserve the full input, output, evaluation, calibration, and cost artifacts so decisions can be reproduced.

## Current implementation boundary

The current prototype has a deterministic cost-selection function, a Wilson-bound calibration helper, raw runtime telemetry, a paired outcome evaluator, and an opt-in experience-assisted chat route. That route only passes records with an accepted/limited latest review and an exact-task applicability assessment; the records are framed as untrusted evidence. The scheduler still consumes externally supplied route costs and calibrated reliability bounds. It does not yet select routes inside the conversation engine or run the four policy conditions end to end.

The synthetic retrieval fixture is only a retrieval-pipeline smoke test. The archived G1 evaluation is not a paired route benchmark. Neither may be presented as evidence that CCS improves answer quality or reduces real-world cost.

The next implementation step is to run a controlled paired benchmark on frozen tasks using the two available answer-producing conditions, collect blinded independent outcomes and raw cost observations, and only then consider automatic scheduler integration. The fixed-hybrid and full CCS policy conditions remain unimplemented.
