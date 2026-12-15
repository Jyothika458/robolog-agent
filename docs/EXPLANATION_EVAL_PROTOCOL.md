# Fault-explanation evaluation protocol

Fixed on 2026-12-15, **before** any explanation outputs were generated or inspected.
Implementation: `src/robolog/eval/explain_metrics.py` (scoring), `run_explanations_resumable` in
`src/robolog/eval/resumable.py` (generation).

## Setup

- Items: the 20 injected faults of the simulated robot corpus (seed 7, 40 episodes; 4 per type).
- Localisation: **oracle**. Each explanation is generated for the ground-truth fault window
  (episode, joint, start/end step). This isolates interpretation quality from detection errors and
  must be reported as such; it is *not* an end-to-end diagnosis result.
- Evidence: `event_evidence(...)` JSON (per-signal means, maxima, baseline shifts, trends,
  exact-zero fractions). The fault label is never in the prompt.
- Conditions: `explain_no_rag` (evidence only) vs `explain_rag` (evidence + the failure-mode
  knowledge base, ranked by retrieval). Same model, temperature 0, `max_tokens` 2048 (raised from the
  app default of 700 because thinking models can spend hidden tokens and truncate the JSON; the
  `finish_reason` is recorded so truncation is visible).
- Label set given to the model: the 5 fault types + `normal_operation`.

## Metrics (all rule-based, deterministic)

| Metric | Definition |
|---|---|
| Fault identification accuracy | `likely_cause` equals the injected type |
| Relevant-signal recall | share of the fault type's primary signals mentioned in explanation + key evidence. Primary signals come from the simulator's injection code: collision = torque, pos_err; bearing_wear = torque, current; overheating = temp; sensor_dropout = current; encoder_noise = pos_err |
| Numeric grounding rate | cited numbers that match an evidence value (allowing rounding to the cited precision or 1 % relative error, absolute values, event-minus-baseline differences, event/baseline ratios, percent changes and exact-zero percentages) / all cited numbers |
| Unsupported numeric claims | cited numbers that match none of the above |
| Completeness | share of 5 elements present: valid label from a parsed reply, confidence in {low, medium, high}, at least one grounded number, non-empty key evidence, non-empty recommended action |
| Parse failures / truncations | replies that were not valid JSON (`parse_status != json`) / `finish_reason == length` |
| Latency, tokens | wall time per explanation; provider-reported tokens incl. reasoning tokens where reported |

Limitations of the rules: keyword matching can miss paraphrases or count a signal that is mentioned
only to say it was normal; numeric grounding checks values, not whether the claim about the value is
correct. These metrics therefore measure *traceability to evidence*, not causal correctness.

## Human assessment (optional, not yet performed)

If a human rating is added, use `docs/explanation_human_rubric.csv`: raters see the evidence and the
explanation with the condition hidden and the order shuffled, and score 1-5 on (a) reasoning is
consistent with the evidence, (b) no unsupported claims, (c) actionable recommendation, (d) clarity.
Human scores must be reported separately from the rule-based metrics, with the number of raters.
No human ratings exist at the time of writing and none may be reported unless actually collected.
