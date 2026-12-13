"""Offline tests (no API key needed). Run: pytest -q"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robolog.agent import PandasAgent, SQLAgent  # noqa: E402
from robolog.anomaly import (AnomalyExplainer, detect_events, event_evidence,  # noqa: E402
                             match_events, residual_zscore)
from robolog.data import load_cmapss, simulate_robot_logs  # noqa: E402
from robolog.eval import build_benchmark, run_qa, summarize_qa  # noqa: E402
from robolog.eval.metrics import answers_match  # noqa: E402
from robolog.llm import CallableLLM, extract_code  # noqa: E402
from robolog.rag import build_retriever  # noqa: E402
from robolog.sandbox import Sandbox, check_code  # noqa: E402


@pytest.fixture(scope="module")
def ws():
    robot, faults = simulate_robot_logs(n_episodes=20, seed=3)
    engines, _, _ = load_cmapss(data_dir="data/cmapss", allow_synthetic=True, quiet=True)
    tables = {"engines": engines, "robot": robot}
    return tables, faults, build_retriever(tables, use_dense=False)


def test_guard_blocks_os():
    assert check_code("import os\nresult = os.getcwd()")
    assert check_code("result = open('x').read()")
    assert not check_code("result = engines['s_2'].mean()")


def test_sandbox_isolation(ws):
    tables, _, _ = ws
    sb = Sandbox(tables, timeout=5)
    r = sb.run("engines.drop(columns=['s_1'], inplace=True)\nresult = 1")
    assert r.ok and "s_1" in tables["engines"].columns
    assert not sb.run("while True:\n    pass").ok


def test_extract_code():
    assert extract_code("text\n```python\nresult = 1\n```\n") == "result = 1"
    assert extract_code("```sql\nSELECT 1\n```", "sql") == "SELECT 1"


def test_oracle_gets_full_marks(ws):
    tables, _, ret = ws
    qs = build_benchmark(tables, n_per_template=1, seed=1)
    ref = {q.question: q.reference_code for q in qs}

    def oracle(messages):
        q = messages[1]["content"].split("Question: ")[-1].strip()
        return f"```python\n{ref[q]}\n```"

    llm = CallableLLM(fn=oracle, cache_dir=None)
    df = run_qa(llm, tables, ret, qs, ["pandas_rag"], out_dir="/tmp/robolog_test", verbose=False)
    s = summarize_qa(df)
    assert s.loc["pandas_rag", "answer_accuracy"] == 1.0


def test_repair_loop(ws):
    tables, _, ret = ws
    replies = iter(["```python\nresult = engines['missing'].mean()\n```",
                    "```python\nresult = engines['s_2'].mean()\n```"])
    agent = PandasAgent(CallableLLM(fn=lambda m: next(replies), cache_dir=None), tables, ret, max_repairs=1)
    tr = agent.ask("mean of s_2?")
    assert tr.ok and tr.n_attempts == 2
    assert answers_match(tr.result, tables["engines"]["s_2"].mean())


def test_sql_agent(ws):
    tables, _, ret = ws
    agent = SQLAgent(CallableLLM(fn=lambda m: "```sql\nSELECT COUNT(DISTINCT unit) AS result FROM engines\n```",
                                 cache_dir=None), tables, ret)
    tr = agent.ask("how many engines?")
    assert tr.ok and tr.result == tables["engines"]["unit"].nunique()
    bad = SQLAgent(CallableLLM(fn=lambda m: "```sql\nDROP TABLE engines\n```", cache_dir=None), tables, ret,
                   max_repairs=0).ask("x")
    assert not bad.ok


def test_detection_and_explainer(ws):
    tables, faults, ret = ws
    robot = tables["robot"]
    ev = detect_events(robot, residual_zscore(robot), quantile=0.99)
    m = match_events(ev, faults)
    assert m["recall"] >= 0.6
    f = faults.iloc[0]
    evd = event_evidence(robot, f.episode, f.joint, f.start_step, f.end_step)
    llm = CallableLLM(fn=lambda m: '{"likely_cause": "%s", "confidence": "high", "explanation": "x", '
                                   '"key_evidence": [], "recommended_action": "y"}' % f.type, cache_dir=None)
    e = AnomalyExplainer(llm, ret).explain(evd)
    assert e.likely_cause == f.type
