# RoboLog-Agent: project status

Last updated: 2026-12-15 (Claude Code session). Read this file and `EXPERIMENT_LOG.md` first when resuming.

Project: *LLM Agents for Natural-Language Analytics over Multivariate Robot Sensor Logs* (M.Tech AI &
Robotics, Generative AI course-end project, CBIT). Author on the existing paper draft: Odela Jyothika.
Repository: https://github.com/Jyothika458/robolog-agent

## 1. Verified state (all checked offline in this session)

| Item | Status | Evidence |
|---|---|---|
| Git | `main` fast-forwarded to `origin/main` (8de4996). No force operations. | `git log` |
| C-MAPSS FD001 (official) | `data/cmapss/{train,test,RUL}_FD001.txt` from `Downloads/CMAPSSData.zip`; train 20,631 rows; loader reports `synthetic=False`; `/data/` is gitignored | `run_eval.py verify` |
| Robot simulator | 12,000 x 41, 20 faults (4 per type), seed 7, 40 episodes: unchanged | `setup()` |
| RAG corpus | 42 documents (14 examples, 13 schema, 7 idiom, 6 failure, 2 profiles); dense `all-MiniLM-L6-v2` loads locally | `setup()` |
| Benchmark | `results/benchmark.jsonl`, 74 questions (45 C-MAPSS, 29 robot), fingerprint `95ba40d68d9987d2`; rebuilt from data with seed 42: **0 gold mismatches** | `run_eval.py verify` |
| Detection results | `results/detection.csv` matches the handover table in all 12 rows; residual-z and IsolationForest **reproduce exactly** locally (P/R/F1/n_pred); Chronos-Bolt not re-run | session check |
| Gemini QA (pandas_zero_shot) | 10 cases (cma-001..010) imported into the resumable checkpoint; each recorded program was **re-executed** locally and reproduces its prediction and the gold answer (10/10) | `results/evaluation/gemini__gemini-flash-latest/` |
| Results archive | `RoboLog_Latest_Results.zip` contains nothing beyond the repo + the 10-row CSV (benchmark/detection differ only by CRLF) | md5 / diff |
| Offline tests | 20/20 pass (7 original + 13 new), no API use | `pytest -q` |

## 2. Completed work

- Agents (Pandas, DuckDB SQL), RAG, guarded execution, self-repair, detectors, explainer, Gradio app, notebook (pre-existing).
- Detection experiment (simulated robot corpus): best F1 0.9474 (residual-z, q = 0.99). In-sample threshold sweep, not held-out validation.
- Gemini `gemini-flash-latest`, `pandas_zero_shot`, 10 C-MAPSS questions: 10/10 correct. **Preliminary; 10 of 74 questions, one condition, one dataset.**

## 3. Work done in this session

- `src/robolog/llm.py`: typed provider errors (`QuotaExhaustedError` for daily quotas: never retried; per-minute
  limits retried with capped backoff; auth/bad-request fatal); SDK silent retries disabled so every request is
  counted; hard request budget (`max_requests`); per-call API time vs wait time, retries, total and reasoning
  tokens, `finish_reason`; atomic cache writes. Prompts and cache keys unchanged.
- `src/robolog/agent.py`: trace records api/wait/exec time, requests, retries, cache hits, tokens (behaviour unchanged).
- `src/robolog/anomaly.py`: **bug fix**: truncated/invalid JSON replies were silently mis-parsed (Colab cell 35
  shows empty confidence/action and a raw ```json explanation); now recovered field-wise, `parse_status`
  recorded, label fallback uses first mention instead of list order; `max_tokens` configurable.
- `src/robolog/eval/resumable.py` + `scripts/run_eval.py`: resumable runner (per-case fsync'd JSONL checkpoint,
  `(config_id, item_id)` identity, duplicate prevention, torn-line recovery, infra errors stored separately and
  retried, graceful stop on quota/budget/Ctrl-C, atomic CSV/JSON summaries, matched-ID comparison, legacy import).
- `src/robolog/eval/explain_metrics.py` + `docs/EXPLANATION_EVAL_PROTOCOL.md`: rule-based explanation metrics,
  fixed before any explanation results exist; blank human rubric template (no ratings collected).
- `tests/test_resumable.py`: checkpoint/resume, duplicates, torn lines, quota stop, transient errors,
  interrupt, config separation, request budget, no retry on daily quota, legacy import, explanation scoring.

## 4. Findings and technical issues

1. **Latency (~221 s/question) is provider response time, not our retries.** The 10 cases had 1 call each; the
   notebook shows only one 5 s retry across them; the agent's code execution takes milliseconds. Per-case
   latencies range 62–560 s. The legacy numbers also include the 6.5 s throttle and possibly hidden OpenAI-SDK
   retries (default 2), which were not logged. Likely causes are free-tier queueing and hidden "thinking" in the
   `gemini-flash-latest` alias (completion tokens recorded were only 17–91). The new runner logs `api_time`,
   `wait_time`, `exec_time` and reasoning tokens separately, so this can now be measured rather than guessed.
2. Free quota: published page gives no Flash numbers; limits are per project in AI Studio and RPD resets at
   midnight Pacific. Observed earlier: ~5 RPM / 20 RPD. Full 296-case run = 286–582 more requests (15–30 days at 20 RPD).
3. Lost earlier run: notebook cell 40 shows a full-loop run reaching 30/74 (acc 0.933) before the runtime reset;
   those rows were never saved and **cannot be reported**.
4. Hardware: 7.8 GB RAM (≈1 GB free), 8 logical CPUs, no NVIDIA GPU → a 7B local coder model is not feasible on
   this laptop. Free Colab T4 with Qwen2.5-Coder-7B-Instruct in 4-bit (already supported by `HFLocalLLM`) is feasible.
5. Sandbox: on Windows (no `fork`) code runs in a thread with copied DataFrames; a runaway loop is abandoned,
   not killed. AST guard is a policy filter, not a security boundary. App should run on localhost only.
6. Methodology caveats to keep in the paper: in-sample threshold sweep; non-one-to-one event matching; centred
   (non-causal) temperature filter; Chronos detector includes a zero-current rule; oracle windows for explanation.
7. The untracked notebook `RoboLog_Agent_Colab (2).ipynb` contains outputs with a personal e-mail address; strip
   outputs before committing any notebook.
8. Deadline: the handover states 14 Dec 2026; today is 15 Dec 2026. **Needs confirmation from the user.**

## 5. Pending work (priority order)

1. User decision on LLM evaluation strategy (see §6) → run it with `scripts/run_eval.py`.
2. Fault-explanation evaluation (40 calls: 20 faults x RAG/no-RAG) under the protocol.
3. Gradio app end-to-end check on localhost + genuine screenshots.
4. Figures: done for architecture, RAG and repair workflows, dataset overview, detection
   (`scripts/make_figures.py`). QA and explanation figures are generated automatically once matched results
   exist for at least 2 conditions; none are drawn from the 10-question Gemini sample.
5. README, notebook update (resumable cells, outputs stripped), commits; push only with user approval.
6. Springer paper, draft complete (`paper/`): svproc LaTeX, 25 references each checked against arXiv/Crossref,
   tables generated from results by `scripts/build_tables.py`, Word version by `scripts/build_paper_docx.py`,
   LaTeX ZIP by `scripts/build_latex_zip.py`. QA section currently reports only the preliminary Gemini sample;
   Qwen results slot in via `tables/qa_hf__*.tex` + `sections/qa_qwen.tex` once the Colab run returns.
   LaTeX PDF not compiled locally (no TeX engine installed); compile on Overleaf or after installing MiKTeX.
7. Project report, demo procedure, viva Q&A, faculty summary, submission checklist.

## 6. Proposed evaluation strategy (awaiting approval)

- **Primary (recommended): Qwen2.5-Coder-7B-Instruct, 4-bit, free Colab T4**: full 74 x 4 = 296 QA cases + 40
  explanations; no API cost; estimated a few hours of GPU time; checkpoints downloaded after each batch.
  Reported as a separate model.
- **Secondary: Gemini `gemini-flash-latest`**: matched pilot on the 33-question "first question per template"
  subset (rule depends only on benchmark order; includes the 10 done IDs), interleaved per question so every
  partial run yields matched comparisons. Needs 122–254 more requests → 7–13 days at 20 RPD, run with
  `--max-requests` set below the day's remaining quota. Results so far stay labelled preliminary.
- Not recommended: paid credits (needs explicit approval), mixing models in one comparison.

## 7. How to resume

```bash
.venv/Scripts/python -m pytest -q                       # offline tests
.venv/Scripts/python scripts/run_eval.py status --provider gemini
.venv/Scripts/python scripts/run_eval.py plan --provider gemini --subset pilot --rpd 20
# with GEMINI_API_KEY set in the environment:
.venv/Scripts/python scripts/run_eval.py qa --provider gemini --subset pilot --order question --max-requests 15
.venv/Scripts/python scripts/run_eval.py report --provider gemini
```
