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

![Detection results](results/figures/detection_f1.png)

The [74-question benchmark](results/benchmark.jsonl) contains reference questions and answers, not completed LLM evaluation results. Full QA, explanation and DS-1000 metrics remain pending verification; API quota interrupted QA. These detection results are preliminary and do not establish real-world generalization.

| Condition | Answer accuracy | Exec. success | 1st-attempt acc. | Avg attempts | Latency (s) |
|---|---|---|---|---|---|
| pandas_zero_shot | – | – | – | – | – |
| pandas_rag | – | – | – | – | – |
| pandas_rag_repair | – | – | – | – | – |
| sql_rag_repair | – | – | – | – | – |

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
