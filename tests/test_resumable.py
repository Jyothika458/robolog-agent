"""Offline tests for the resumable evaluation runner (no API key, no network)."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robolog.anomaly import _parse_json, _recover_fields  # noqa: E402
from robolog.data import load_cmapss, simulate_robot_logs  # noqa: E402
from robolog.eval.benchmark import build_benchmark, save_benchmark  # noqa: E402
from robolog.eval.explain_metrics import score_explanation  # noqa: E402
from robolog.eval.resumable import (CheckpointStore, RunLimits, benchmark_fingerprint,  # noqa: E402
                                    import_legacy_qa_csv, qa_config, run_explanations_resumable,
                                    run_qa_resumable, summarize_records, write_qa_reports)
from robolog.llm import (AuthError, CallableLLM, OpenAICompatLLM,  # noqa: E402
                         ProviderUnavailableError, QuotaExhaustedError, RateLimitedError,
                         classify_provider_error)
from robolog.rag import build_retriever  # noqa: E402

DAILY_429 = ("Error code: 429 - [{'error': {'code': 429, 'message': 'You exceeded your current quota, "
             "please check your plan and billing details.', 'status': 'RESOURCE_EXHAUSTED', 'details': "
             "[{'violations': [{'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}]}]}}]")
MINUTE_429 = ("Error code: 429 - {'error': {'status': 'RESOURCE_EXHAUSTED', 'details': [{'violations': "
              "[{'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier'}]}, "
              "{'retryDelay': '7s'}]}} Please retry in 0.01s.")


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    robot, faults = simulate_robot_logs(n_episodes=12, seed=3)
    engines, _, _ = load_cmapss(data_dir=str(tmp_path_factory.mktemp("nodata")), allow_synthetic=True,
                                quiet=True)
    engines = engines[engines.unit <= 20].reset_index(drop=True)
    tables = {"engines": engines, "robot": robot}
    qs = build_benchmark(tables, n_per_template=1, seed=5)[:6]
    bench = tmp_path_factory.mktemp("bench") / "benchmark.jsonl"
    save_benchmark(qs, str(bench))
    return tables, faults, build_retriever(tables, use_dense=False), qs, benchmark_fingerprint(bench)


def oracle_fn(qs, fail_on=None, counter=None):
    ref = {q.question: q.reference_code for q in qs}
    counter = counter if counter is not None else {"n": 0}

    def fn(messages):
        counter["n"] += 1
        if fail_on and counter["n"] in fail_on:
            raise fail_on[counter["n"]]
        q = messages[1]["content"].split("Question: ")[-1].strip()
        return f"```python\n{ref[q]}\n```"
    return fn, counter


def run(ws, store, llm, conditions=("pandas_zero_shot", "pandas_rag"), **lim):
    tables, _, ret, qs, sha = ws
    return run_qa_resumable(llm, tables, ret, qs, list(conditions), store, "fake", "oracle", sha,
                            RunLimits(**lim), log=lambda s: None)


def test_checkpoint_and_resume(ws, tmp_path):
    qs = ws[3]
    store = CheckpointStore(tmp_path / "records.jsonl")
    fn, cnt = oracle_fn(qs)
    llm = CallableLLM(fn=fn, cache_dir=None)
    rep = run(ws, store, llm, max_cases=4)
    assert rep.stop_reason == "batch_limit" and rep.evaluated == 4
    assert len((tmp_path / "records.jsonl").read_text().strip().splitlines()) == 4

    # a fresh process: reload from disk and finish
    store2 = CheckpointStore(tmp_path / "records.jsonl")
    calls_before = cnt["n"]
    rep2 = run(ws, store2, llm)
    assert rep2.stop_reason == "completed"
    assert rep2.skipped_done == 4 and rep2.evaluated == 2 * len(qs) - 4
    assert cnt["n"] - calls_before == 2 * len(qs) - 4       # no question asked twice
    ev = store2.evaluated()
    assert len(ev) == 2 * len(qs) and ev.correct.all()
    assert not ev.duplicated(["config_id", "item_id"]).any()

    # third run: nothing left to do, no LLM calls
    rep3 = run(ws, CheckpointStore(tmp_path / "records.jsonl"), llm)
    assert rep3.evaluated == 0 and rep3.skipped_done == 2 * len(qs)


def test_duplicate_prevention_and_torn_line(tmp_path):
    p = tmp_path / "r.jsonl"
    s = CheckpointStore(p)
    rec = {"config_id": "c1", "item_id": "q1", "status": "evaluated", "correct": True}
    assert s.append(dict(rec)) is True
    assert s.append(dict(rec)) is False                      # duplicate refused
    assert len(p.read_text().strip().splitlines()) == 1
    # simulate a duplicate written by another tool and a torn final line
    with open(p, "a") as f:
        f.write(json.dumps(rec) + "\n" + '{"config_id": "c1", "item_id": "q2", "sta')
    s2 = CheckpointStore(p)
    assert s2.duplicates == 1 and s2.corrupt_lines == 1
    assert len(s2.evaluated()) == 1
    s2.append({"config_id": "c1", "item_id": "q2", "status": "evaluated"})
    s3 = CheckpointStore(p)
    assert len(s3.evaluated()) == 2 and s3.is_done("c1", "q2")


def test_quota_stops_run_and_is_not_scored(ws, tmp_path):
    qs = ws[3]
    store = CheckpointStore(tmp_path / "records.jsonl")
    fn, cnt = oracle_fn(qs, fail_on={3: QuotaExhaustedError("daily quota")})
    rep = run(ws, store, CallableLLM(fn=fn, cache_dir=None), conditions=("pandas_zero_shot",))
    assert rep.stop_reason == "quota_exhausted"
    assert rep.evaluated == 2 and rep.infra_errors == 1
    assert cnt["n"] == 3                                      # stopped immediately, no retry storm
    ev = store.evaluated()
    assert len(ev) == 2 and ev.correct.all()                  # the failed case is not a wrong answer
    assert len(store.pending_infra()) == 1
    # next day: the infra-failed case is retried and completed
    fn2, _ = oracle_fn(qs)
    store2 = CheckpointStore(tmp_path / "records.jsonl")
    rep2 = run(ws, store2, CallableLLM(fn=fn2, cache_dir=None), conditions=("pandas_zero_shot",))
    assert rep2.stop_reason == "completed" and len(store2.evaluated()) == len(qs)
    assert len(store2.pending_infra()) == 0
    s = summarize_records(store2.evaluated())
    assert s.n.iloc[0] == len(qs) and s.answer_accuracy.iloc[0] == 1.0


def test_repeated_transient_errors_stop(ws, tmp_path):
    qs = ws[3]
    err = ProviderUnavailableError("503")
    fn, _ = oracle_fn(qs, fail_on={1: err, 2: err, 3: err})
    rep = run(ws, CheckpointStore(tmp_path / "r.jsonl"), CallableLLM(fn=fn, cache_dir=None),
              conditions=("pandas_zero_shot",), max_consecutive_infra=3)
    assert rep.stop_reason == "repeated_provider_errors" and rep.infra_errors == 3 and rep.evaluated == 0


def test_interrupt_keeps_finished_cases(ws, tmp_path):
    qs = ws[3]
    fn, _ = oracle_fn(qs, fail_on={2: KeyboardInterrupt()})
    store = CheckpointStore(tmp_path / "r.jsonl")
    rep = run(ws, store, CallableLLM(fn=fn, cache_dir=None), conditions=("pandas_zero_shot",))
    assert rep.stop_reason == "interrupted" and rep.evaluated == 1
    assert len(CheckpointStore(tmp_path / "r.jsonl").evaluated()) == 1


def test_config_change_is_a_separate_experiment(ws, tmp_path):
    tables, _, ret, qs, sha = ws
    store = CheckpointStore(tmp_path / "r.jsonl")
    fn, _ = oracle_fn(qs)
    llm = CallableLLM(fn=fn, cache_dir=None)
    run_qa_resumable(llm, tables, ret, qs[:2], ["pandas_zero_shot"], store, "fake", "model-A", sha,
                     log=lambda s: None)
    rep = run_qa_resumable(llm, tables, ret, qs[:2], ["pandas_zero_shot"], store, "fake", "model-B", sha,
                           log=lambda s: None)
    assert rep.evaluated == 2                                 # model-B results are not reused from A
    ev = store.evaluated()
    assert ev.groupby("model").size().to_dict() == {"model-A": 2, "model-B": 2}
    assert ev.config_id.nunique() == 2


def test_request_budget(ws, tmp_path):
    qs = ws[3]

    class Fake:   # minimal OpenAI-style client
        def __init__(self):
            self.n = 0
            self.chat = self
            self.completions = self

        def create(self, **kw):
            self.n += 1
            from types import SimpleNamespace as NS
            q = kw["messages"][1]["content"].split("Question: ")[-1].strip()
            code = {x.question: x.reference_code for x in qs}[q]
            return NS(choices=[NS(message=NS(content=f"```python\n{code}\n```"), finish_reason="stop")],
                      usage=NS(prompt_tokens=10, completion_tokens=5, total_tokens=40,
                               completion_tokens_details=NS(reasoning_tokens=25)))

    llm = OpenAICompatLLM(model="m", base_url="http://localhost:9", api_key="x", cache_dir=None)
    llm.client = Fake()
    store = CheckpointStore(tmp_path / "r.jsonl")
    rep = run(ws, store, llm, conditions=("pandas_zero_shot",), max_requests=2)
    assert rep.stop_reason == "budget_exhausted"
    assert llm.client.n == 2 and rep.requests_sent == 2 and rep.evaluated == 2
    ev = store.evaluated()
    assert (ev.total_tokens == 40).all() and (ev.reasoning_tokens == 25).all() and (ev.requests == 1).all()


def test_daily_quota_is_not_retried(monkeypatch):
    llm = OpenAICompatLLM(model="m", base_url="http://localhost:9", api_key="x", cache_dir=None)
    calls = {"n": 0}

    def boom(**kw):
        calls["n"] += 1
        raise RuntimeError(DAILY_429)
    llm.client.chat.completions.create = boom
    slept = []
    monkeypatch.setattr("robolog.llm.time.sleep", lambda s: slept.append(s))
    with pytest.raises(QuotaExhaustedError):
        llm.chat([{"role": "user", "content": "hi"}])
    assert calls["n"] == 1 and not slept and llm.requests_sent == 1


def test_error_classification():
    assert classify_provider_error(RuntimeError(DAILY_429)) is QuotaExhaustedError
    assert classify_provider_error(RuntimeError(MINUTE_429)) is RateLimitedError
    assert classify_provider_error(RuntimeError("Error code: 401 - API key not valid")) is AuthError
    assert classify_provider_error(RuntimeError("Error code: 503 UNAVAILABLE overloaded")) \
        is ProviderUnavailableError


def test_minute_rate_limit_is_retried(monkeypatch):
    llm = OpenAICompatLLM(model="m", base_url="http://localhost:9", api_key="x", cache_dir=None)
    from types import SimpleNamespace as NS
    seq = [RuntimeError(MINUTE_429), NS(choices=[NS(message=NS(content="ok"), finish_reason="stop")],
                                        usage=NS(prompt_tokens=1, completion_tokens=1, total_tokens=2,
                                                 completion_tokens_details=None))]

    def create(**kw):
        x = seq.pop(0)
        if isinstance(x, Exception):
            raise x
        return x
    llm.client.chat.completions.create = create
    monkeypatch.setattr("robolog.llm.time.sleep", lambda s: None)
    r = llm.chat([{"role": "user", "content": "hi"}])
    assert r.text == "ok" and r.requests == 2 and r.retries == 1


def test_legacy_import(ws, tmp_path):
    tables, _, ret, qs, sha = ws
    q = qs[0]
    legacy = pd.DataFrame([dict(condition="pandas_zero_shot", qid=q.qid, dataset=q.dataset, category=q.category,
                                template=q.template, question=q.question, gold=q.gold, pred=q.gold,
                                correct=True, executed=True, first_attempt_executed=True,
                                first_attempt_correct=True, attempts=1, latency=100.0, llm_calls=1,
                                prompt_tokens=800, completion_tokens=20, error=None, code="result = 1",
                                tag="_temporary")])
    p = tmp_path / "legacy.csv"
    legacy.to_csv(p, index=False)

    class Shim:
        temperature, max_tokens = 0.0, 2048
    cfg = qa_config("fake", "oracle", "pandas_zero_shot", Shim, None, sha)
    store = CheckpointStore(tmp_path / "r.jsonl")
    res = import_legacy_qa_csv(p, store, cfg, {x.qid: x for x in qs}, note="test")
    assert res["imported"] == 1 and not res["correct_mismatch"]
    res2 = import_legacy_qa_csv(p, store, cfg, {x.qid: x for x in qs}, note="test")
    assert res2["skipped_duplicate"] == 1
    # the resumable runner treats the imported case as done (same configuration)
    fn, cnt = oracle_fn(qs)
    rep = run_qa_resumable(CallableLLM(fn=fn, cache_dir=None), tables, ret, qs[:1], ["pandas_zero_shot"],
                           store, "fake", "oracle", sha, log=lambda s: None)
    assert rep.skipped_done == 1 and cnt["n"] == 0
    info = write_qa_reports(store, tmp_path)
    assert (tmp_path / "summary.csv").exists() and info["evaluated_cases"] == 1


def test_explanations_resumable_and_scoring(ws, tmp_path):
    tables, faults, ret, _, _ = ws

    def fn(messages):
        return ('{"likely_cause": "collision", "confidence": "high", "explanation": "Torque rose. '
                'Position error peaked.", "key_evidence": ["torque"], "recommended_action": "Inspect."}')
    store = CheckpointStore(tmp_path / "e.jsonl")
    rep = run_explanations_resumable(CallableLLM(fn=fn, cache_dir=None), ret, tables["robot"], faults.head(2),
                                     store, "fake", "m", limits=RunLimits(max_cases=3), log=lambda s: None)
    assert rep.evaluated == 3
    rep2 = run_explanations_resumable(CallableLLM(fn=fn, cache_dir=None), ret, tables["robot"],
                                      faults.head(2), CheckpointStore(tmp_path / "e.jsonl"), "fake", "m",
                                      log=lambda s: None)
    assert rep2.evaluated == 1 and rep2.skipped_done == 3
    ev = CheckpointStore(tmp_path / "e.jsonl").evaluated()
    assert set(ev.condition) == {"explain_rag", "explain_no_rag"} and (ev.window == "oracle_ground_truth").all()


def test_truncated_json_recovery_and_metrics():
    raw = '```json\n{\n "likely_cause": "bearing_wear",\n "confidence": "high",\n "explanation": "Torque rose fr'
    assert _parse_json(raw) == {}
    d = _recover_fields(raw)
    assert d["likely_cause"] == "bearing_wear" and d["confidence"] == "high" and "explanation" not in d
    evd = {"duration_s": 75, "signals": {"torque": {"event_mean": 14.64, "baseline_mean": 3.26,
                                                    "delta_mean": 11.38, "frac_exact_zero": 0.0},
                                         "current": {"event_mean": 20.1, "baseline_mean": 5.0}}}
    rec = {"true_type": "bearing_wear", "pred_type": "bearing_wear", "confidence": "high",
           "parse_status": "json", "action": "Inspect the bearing.", "evidence": evd,
           "explanation": "Over 75 s on j4 the torque rose from 3.26 Nm to 14.6 Nm, about 4.5 times "
                          "baseline; current reached 99.9 A.",
           "key_evidence": ["torque +11.38 Nm"]}
    s = score_explanation(rec)
    assert s["fault_correct"] and s["signal_recall"] == 1.0
    # 75, 3.26, 14.6, 4.5 (ratio 4.49), 11.38 grounded; 99.9 is unsupported; "j4" is not a number
    assert s["n_numbers"] == 6 and s["n_grounded"] == 5 and s["unsupported_numbers"] == 1
    assert s["completeness"] == 1.0
