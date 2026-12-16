# RoboLog-Agent: LLM Agents for Natural-Language Analytics over Multivariate Robot Sensor Logs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jyothika458/robolog-agent/blob/main/notebooks/RoboLog_Agent_Colab.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

RoboLog-Agent lets engineers ask questions about multivariate time-series sensor logs in plain English,
for example *"Which joint has the highest mean motor temperature?"* or *"What is the average HPC outlet static pressure at each engine's final cycle?"*.
The agent retrieves domain knowledge (RAG), writes **pandas** or **DuckDB SQL** code, runs it in a guarded sandbox,
repairs its own errors and returns a grounded answer. As an extension, it **detects anomalies and explains them in natural language**,
and it can call a **time-series foundation model (Amazon Chronos-Bolt)** as a tool.

## Features

- **Two analytics agents**: a Pandas agent (Python code) and a SQL agent (DuckDB), sharing one RAG + repair loop
- **Retrieval-augmented generation** over sensor dictionaries (NASA C-MAPSS, robot joints), pandas/SQL idioms, failure-mode signatures, worked examples and auto-generated table profiles (MiniLM embeddings, TF-IDF fallback)
- **Guarded execution**: AST policy (no OS/network/file I/O), forked process with timeout, copy-on-write data isolation; SQL restricted to `SELECT`/`WITH`
- **Self-repair**: the traceback is fed back to the LLM for up to *k* rounds
- **Anomaly detection**: physics-informed residual z-score, IsolationForest and zero-shot **Chronos-Bolt** forecast residuals
- **Natural-language anomaly explanation**: structured root cause, evidence and recommended action, using RAG over failure-mode signatures
- **Evaluation harness**: RoboLog-QA benchmark (answer accuracy, code execution success rate, ablations), event-level detection P/R/F1, root-cause accuracy, **DS-1000** (Pandas) pass@1
- **LLM-agnostic**: Gemini, Groq, OpenRouter, OpenAI, Ollama (OpenAI-compatible) or a local Hugging Face model; responses are cached on disk
- **Gradio web app** for interactive demos

## Architecture

```mermaid
flowchart LR
    Q[Analyst question] --> R[Retriever<br/>MiniLM / TF-IDF]
    KB[(Knowledge base<br/>sensor dictionaries<br/>idioms, failure modes<br/>examples, table profiles)] --> R
    R --> P[Prompt builder<br/>schema + context + few-shot]
    P --> L[LLM<br/>Gemini / Groq / Qwen]
    L --> C[Code: pandas or DuckDB SQL]
    C --> G{AST policy guard}
    G -- violation --> F[Error feedback]
    G -- ok --> S[Sandbox<br/>fork + timeout]
    S -- exception --> F
    F -->|repair round, at most k| L
    S -- result --> A[Answer + code + figure]
    subgraph Anomaly extension
      D[Detectors<br/>residual-z, IForest, Chronos-Bolt] --> E[Event evidence]
      E --> X[LLM explainer + RAG] --> Y[Root cause, evidence, action]
    end
    T[(Sensor logs<br/>C-MAPSS, robot arm)] --> S
    T --> D
```

## Quick start (Google Colab, recommended)

1. Click the **Open in Colab** badge (or upload `notebooks/RoboLog_Agent_Colab.ipynb`), then choose `Runtime → Change runtime type → T4 GPU`.
2. Get a free API key from [Groq](https://console.groq.com/keys) or [Google AI Studio](https://aistudio.google.com/apikey) and add it in Colab **Secrets** as `GROQ_API_KEY` or `GEMINI_API_KEY`.
3. The repository URL is preconfigured. Gemini is the notebook default. Run setup and detection cells first; run LLM-dependent sections separately to manage API quotas. If the NASA download fails, upload the original C-MAPSS archive and extract FD001 files into `data/cmapss/` before retrying setup.

The notebook downloads NASA C-MAPSS, runs the demos, all experiments, DS-1000, writes tables and figures to `results/`, and launches the web app.

## Local installation

```bash
git clone https://github.com/Jyothika458/robolog-agent.git
cd robolog-agent
pip install -r requirements.txt && pip install -e .
pip install -r requirements-optional.txt     # Chronos + local LLM (optional)
pytest -q                                    # offline tests, no API key needed
export GROQ_API_KEY=...                      # or GEMINI_API_KEY
python app.py --provider groq                # web demo
python scripts/run_experiments.py --provider groq --only qa detection explain ds1000 --chronos
```

## Usage

```python
from robolog.pipeline import setup
from robolog.llm import make_llm
from robolog.agent import PandasAgent

ws = setup()                                  # C-MAPSS FD001 + robot logs + RAG index
llm = make_llm("groq")                        # or "gemini", "openrouter", "hf", ...
agent = PandasAgent(llm, ws.tables, retriever=ws.retriever, max_repairs=2)
trace = agent.ask("Which engine has the longest run-to-failure life?", explain=True)
print(trace.summary())                        # code, result, answer, attempts, latency
```

Anomaly explanation:

```python
from robolog.anomaly import residual_zscore, detect_events, event_evidence, AnomalyExplainer
robot = ws.tables["robot"]
events = detect_events(robot, residual_zscore(robot), quantile=0.99)
e = events.iloc[0]
exp = AnomalyExplainer(llm, ws.retriever).explain(
    event_evidence(robot, e.episode, e.joint, e.start_step, e.end_step))
print(exp.likely_cause, exp.explanation, exp.recommended_action)
```

**Using your own lab robot logs:** build a DataFrame with columns `timestamp, episode, step, task, payload_kg` and
`j{k}_{pos,vel,torque,current,temp,pos_err}`, then call `setup(robot_logs=df)`.

## Datasets

| Dataset | Use | Notes |
|---|---|---|
| NASA C-MAPSS FD001 | analytics QA (`engines` table) | 100 run-to-failure turbofan trajectories, 21 sensors; downloaded automatically from data.nasa.gov |
| Robot-arm logs (simulated) | analytics QA + anomaly detection/explanation (`robot` table) | 6-axis arm, 40 pick-and-place episodes, 36 signals, 20 injected faults with ground truth (collision, bearing wear, overheating, sensor dropout, encoder noise) |
| DS-1000 (Pandas subset) | backbone code-generation competence | `xlangai/DS-1000` on Hugging Face |

## Evaluation protocol

**RoboLog-QA**: about 74 questions (with `n_per_template=3`) from 33 templates in 8 categories (lookup, aggregation, ranking, filtering,
temporal, semantic, statistics, multi-step). Each question has a reference program, and gold answers are computed by executing it on the loaded data.

| Metric | Definition |
|---|---|
| Answer accuracy (AA) | executed result equals gold (numbers: 0.5 % relative / 1e-3 absolute tolerance; ids and names: exact after normalisation) |
| Code execution success rate (ESR) | the final code runs without error and produces a result |
| First-attempt AA / ESR | the same metrics before any self-repair |
| Detection P / R / F1 | event-level, same episode and joint with time overlap, at a fixed alarm budget (score quantile) |
| Root-cause accuracy | the explainer's `likely_cause` equals the injected fault type (oracle localisation) |
| DS-1000 pass@1 | official `test_execution` / `test_string` checks, greedy decoding |

Ablations: `pandas_zero_shot` (schema only), `pandas_rag`, `pandas_rag_repair` (full system), `sql_rag_repair`.

## Results

The completed detection experiment on simulated robot logs is recorded in [detection.csv](results/detection.csv). At score quantile 0.99:

| Detector | Precision | Recall | F1 |
|---|---:|---:|---:|
| Residual-z | 1.0000 | 0.9000 | 0.9474 |
| IsolationForest | 0.1739 | 0.6500 | 0.2744 |
| Chronos-Bolt | 0.1234 | 0.8500 | 0.2155 |

![Detection results](results/figures/fig_detection_prf.png)

Thresholds were selected on the same simulated corpus (in-sample); these are not field-performance estimates.

### RoboLog-QA: Qwen2.5-Coder-7B-Instruct (4-bit, Colab T4), all 74 questions x 4 conditions

| Condition | Answer accuracy | Exec. success | 1st-attempt acc. | Avg attempts | Median latency (s) | Tokens / question |
|---|---:|---:|---:|---:|---:|---:|
| pandas_zero_shot | 56.8 % (42/74) | 91.9 % | 56.8 % | 1.00 | 4.0 | 849 |
| pandas_rag | 73.0 % (54/74) | 93.2 % | 73.0 % | 1.00 | 5.3 | 1938 |
| pandas_rag_repair | 73.0 % (54/74) | 95.9 % | 73.0 % | 1.11 | n/a † | 2189 |
| sql_rag_repair | 62.2 % (46/74) | 90.5 % | 60.8 % | 1.22 | 5.2 | 2352 |

† first attempt reused from the response cache (identical prompt to `pandas_rag`), so its latency is not comparable.

- Retrieval: +16.2 points, 17 vs 5 discordant questions, exact McNemar p = 0.017. Gains are concentrated on
  semantic (0/9 → 9/9) and filtering (1/12 → 6/12) questions; temporal questions dropped (12/15 → 9/15).
- Self-repair made 2 more programs run but no additional answer correct.
- SQL vs Pandas (both with RAG + repair): 62.2 % vs 73.0 %, p = 0.096 (not significant).
- All 296 generated programs were re-executed locally on the official data; every verdict reproduced.
- Records and breakdowns: [results/evaluation/hf__Qwen-Qwen2.5-Coder-7B-Instruct/](results/evaluation/hf__Qwen-Qwen2.5-Coder-7B-Instruct/).

![QA accuracy](results/figures/fig_qa_accuracy_hf__Qwen-Qwen2_5-Coder-7B-Instruct.png)

### Fault explanations (Qwen2.5-Coder-7B, 20 faults on ground-truth windows)

| Condition | Fault-label accuracy | Relevant-signal recall | Numeric grounding | Completeness |
|---|---:|---:|---:|---:|
| without RAG | 8/20 | 0.68 | 1.00 (0/47 unsupported) | 0.93 |
| with RAG | 14/20 | 0.95 | 1.00 (0/22 unsupported) | 0.88 |

McNemar p = 0.070 for fault accuracy (20 faults). Grounding checks that cited numbers come from the evidence, not
that the claims about them are correct. No human ratings were collected.

### Gemini (`gemini-flash-latest`), preliminary

10 C-MAPSS questions, `pandas_zero_shot` only (free-tier quota): 10/10 correct, median latency 179 s. Not
comparable with the Qwen results and not a full-benchmark estimate. DS-1000 was not run.

Experiment history and verification: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

### Reproducing results

```bash
python scripts/run_eval.py verify                                   # rebuild benchmark, expect 0 mismatches
python scripts/run_eval.py report --provider hf --model Qwen/Qwen2.5-Coder-7B-Instruct
python scripts/paired_stats.py                                      # McNemar tests
python scripts/make_figures.py && python scripts/build_tables.py    # figures and paper tables
```
The Qwen run itself: `notebooks/RoboLog_Evaluation_Colab.ipynb` on a free Colab T4 (resumable).

## Repository structure

```
robolog-agent/
├── app.py                         # Gradio web app
├── notebooks/RoboLog_Agent_Colab.ipynb
├── scripts/run_experiments.py     # CLI for all experiments
├── src/robolog/
│   ├── agent.py                   # PandasAgent, SQLAgent (RAG + repair loop)
│   ├── llm.py                     # LLM backends + response cache
│   ├── rag.py                     # knowledge base + retriever
│   ├── sandbox.py                 # AST guard + isolated execution
│   ├── anomaly.py                 # detectors, evidence, NL explainer
│   ├── tools.py                   # TSFM tools callable by the agent
│   ├── pipeline.py                # one-call setup
│   ├── data/                      # C-MAPSS loader, robot simulator
│   ├── knowledge/                 # RAG documents + few-shot examples
│   └── eval/                      # benchmark, metrics, runners, DS-1000, plots
├── tests/                         # offline tests (pytest)
└── results/                       # generated tables and figures
```

## Limitations

The robot-arm logs are simulated with labelled faults so that detection and explanation can be scored. Results on real lab logs may differ.
Free-tier API rate limits can interrupt runs. Preserve the response cache and intermediate outputs; a fresh runtime may require repeating requests. The execution guard is not a hardened security boundary; do not expose it to untrusted users. Detection thresholds are compared on simulated data and require independent validation.

## Citation

```bibtex
@misc{robolog_agent_2026,
  title  = {LLM Agents for Natural-Language Analytics over Multivariate Robot Sensor Logs},
  author = {{RoboLog-Agent contributors}},
  year   = {2026},
  howpublished = {\url{https://github.com/Jyothika458/robolog-agent}}
}
```

References: Saxena et al., *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*, PHM 2008.
Lai et al., *DS-1000: A Natural and Reliable Benchmark for Data Science Code Generation*, ICML 2023.
Ansari et al., *Chronos: Learning the Language of Time Series*, TMLR 2024.

## License

MIT
