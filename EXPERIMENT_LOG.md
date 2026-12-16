# Experiment log

Chronological, append-only. Every entry states model, configuration, data and where the results are.
Never edit past entries except to add a dated correction.

## E1: Anomaly detection sweep (pre-existing, Colab)
- Data: simulated robot corpus, `simulate_robot_logs(n_episodes=40, seed=7)`, 20 injected faults.
- Detectors: residual-z, IsolationForest (seed 0, 200 trees), Chronos-Bolt small (context 64, horizon 8, + zero-current rule).
- Thresholds: global score quantiles 0.98 / 0.99 / 0.995 / 0.998 (in-sample sweep, not held-out).
- Matching: same episode + joint, overlap with ±5 step tolerance; not one-to-one.
- Results: `results/detection.csv`. Best F1 0.9474 (residual-z, q = 0.99, 18 predicted events).
- 2026-12-15 verification: CSV equals the handover table; residual-z and IsolationForest re-run locally on
  Windows give identical P/R/F1/n_pred. Chronos-Bolt not re-run.

## E2: RoboLog-QA benchmark generation (pre-existing, Colab)
- `build_benchmark(n_per_template=3, seed=42)` on official C-MAPSS FD001 + simulated robot logs → 74 questions,
  0 non-finite numeric gold answers. File `results/benchmark.jsonl`, content fingerprint `95ba40d68d9987d2`.
- 2026-12-15 verification: rebuilt locally from the official files → 74/74 identical questions and gold answers.

## E3: Lost run (pre-existing, Colab, NOT REPORTABLE)
- Notebook cell 40 ran all conditions in one loop; progress print reached 30/74 for pandas_zero_shot
  (acc 0.933) before quota errors and a runtime reset. No rows were saved. Do not cite.

## E4: Gemini pandas_zero_shot, questions cma-001..cma-010 (pre-existing, Colab, 2026-12-15 ≈12:00–12:43 UTC)
- Model `gemini-flash-latest` via OpenAI-compatible endpoint, temperature 0, max_tokens 2048, no RAG, no repair.
- Per-question loop with `time.sleep(16)` between questions; latency = wall time of `agent.ask`, which includes the
  6.5 s throttle and any SDK-internal retries (not logged); one 5 s InternalServerError retry visible in output.
- Results: 10/10 correct, 10/10 executed, 1 attempt each, mean latency 220.99 s (median 179.2 s, range 62.5–559.7 s),
  mean prompt+completion tokens 885.8.
- Raw file kept as `results/evaluation/legacy/gemini_pandas_zero_shot_cma001-010.csv` (identical to the copy in
  `RoboLog_Latest_Results.zip`, md5 f12785f0…).
- 2026-12-15: imported into `results/evaluation/gemini__gemini-flash-latest/records.jsonl` (source =
  `legacy_colab_import`); generated code re-executed locally: 10/10 reproduce prediction and gold.
- Scope: preliminary; 10 C-MAPSS questions, 1 of 4 conditions. Never report as full-benchmark accuracy.

## E5: Qwen2.5-Coder-7B-Instruct, full RoboLog-QA, 4 conditions (Colab T4, 2026-12-15, finished ≈23:49 UTC)
- `notebooks/RoboLog_Evaluation_Colab.ipynb`, provider `hf`, 4-bit bitsandbytes (float16 compute), temperature 0,
  max_tokens 2048, retriever `dense:all-MiniLM-L6-v2`, benchmark `95ba40d68d9987d2`, `order="question"`.
- 296/296 cases evaluated, 0 infra errors, 0 duplicates; config ids zero-shot `ee819d01cd71`, rag `e8f4cb5eebb1`,
  rag_repair `933073d98090`, sql_rag_repair `f57252dd7fd8`.
- Answer accuracy 42/74, 54/74, 54/74, 46/74 (56.8 / 73.0 / 73.0 / 62.2 %); exec success 91.9 / 93.2 / 95.9 / 90.5 %.
- Exact McNemar: zero-shot vs RAG 5 vs 17 discordant, p = 0.017; Pandas+RAG+repair vs SQL 13 vs 5, p = 0.096;
  RAG vs RAG+repair identical (0/0).
- Repair: pandas 2 executions rescued, 0 became correct (cma-041, rob-071); SQL 2 rescued, 1 correct (cma-013).
- Cache: all 74 first attempts of pandas_rag_repair were cache hits (prompt identical to pandas_rag); its latency is
  not comparable and is marked † in tables and figures. sql_rag_repair had 3 cache hits (repeated repair prompts).
- 2026-12-16 verification: all 296 programs re-executed locally on official data → execution outcome and correctness
  agree 296/296. Summaries regenerated locally (`run_eval.py report`) equal the Colab files.
- Files: `results/evaluation/hf__Qwen-Qwen2.5-Coder-7B-Instruct/` (records.jsonl, summaries, `paired_tests.csv`).

## E6: Qwen2.5-Coder-7B-Instruct fault explanations (same Colab session)
- 20 faults × {no RAG, RAG} on oracle ground-truth windows, max_tokens 2048, protocol as fixed in
  `docs/EXPLANATION_EVAL_PROTOCOL.md`. 40/40 evaluated, all parse_status json, none truncated.
- Fault accuracy 8/20 → 14/20 (McNemar 1 vs 7, p = 0.070); signal recall 0.675 → 0.95; grounding 1.0 both
  (0/47 and 0/22 unsupported); completeness 0.93 → 0.88; confidence "high" in 39/40.
- Observed limit of the grounding metric: no-RAG F19 cites 38.349 (event-mean temp) as a "temperature increase";
  traceable, but the claim is wrong. Reported in the paper.
- 2026-12-16 verification: local re-scoring reproduces `explain_scored.csv` exactly. No human ratings collected.

## Infrastructure change log
- 2026-12-15: resumable runner introduced (`scripts/run_eval.py`). Infra-level changes only (error typing, request
  accounting, SDK retries off); prompts, decoding settings and cache keys unchanged, so new Gemini
  `pandas_zero_shot` records share the configuration id of E4.
- 2026-12-15: explainer JSON parsing fixed (truncated replies); explanation evaluation uses max_tokens 2048
  (app default stays 700). Protocol fixed in `docs/EXPLANATION_EVAL_PROTOCOL.md` before any run.
