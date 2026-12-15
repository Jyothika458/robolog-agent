"""Resumable, checkpointed evaluation of the analytics agents and the anomaly explainer.

Why this exists
---------------
Free-tier LLM APIs stop working for hours once a daily quota is reached, and hosted
notebooks lose their disk when the runtime resets. The original ``run_qa`` kept every result
in memory until a whole condition had finished, so an interruption lost everything.

Design
------
* Every finished case is appended to a JSON-Lines checkpoint (``records.jsonl``) and flushed
  to disk (``fsync``) before the next case starts. A torn last line (power loss, kill -9)
  is detected and ignored on load.
* A case is identified by ``(config_id, item_id)``. ``config_id`` is a hash of everything
  that can change the outcome: provider, model, decoding settings, condition (RAG / repair /
  backend), retriever backend, prompt templates and the benchmark file. Changing any of them
  starts a *separate* experiment instead of silently mixing results.
* Cases already ``evaluated`` are skipped, so re-running the same command resumes and never
  duplicates work. Duplicate records found on load are reported, and only the first is used.
* Provider failures (daily quota, rate limit, authentication, outages, local request budget)
  are stored with ``status = "infra_error"``. They are NOT scored as wrong answers and are
  retried by the next run. A daily-quota or authentication error stops the run at once
  instead of retrying for hours.
* Summaries (CSV + JSON) are rewritten atomically (temp file + ``os.replace``).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from ..llm import ProviderError
from .benchmark import Question
from .metrics import answers_match, unwrap

# --------------------------------------------------------------------------- configuration
QA_CONDITIONS = {
    "pandas_zero_shot":  dict(kind="pandas", use_rag=False, max_repairs=0),
    "pandas_rag":        dict(kind="pandas", use_rag=True,  max_repairs=0),
    "pandas_rag_repair": dict(kind="pandas", use_rag=True,  max_repairs=2),
    "sql_rag_repair":    dict(kind="sql",    use_rag=True,  max_repairs=2),
}


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def benchmark_fingerprint(path: str | Path) -> str:
    """Hash of the benchmark *content* (line endings normalised, so a Windows checkout with
    CRLF and a Linux/Colab copy with LF give the same fingerprint)."""
    lines = [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return sha256_text("\n".join(lines))[:16]


def prompt_fingerprint() -> str:
    """Hash of every prompt template that reaches the LLM."""
    from .. import agent, anomaly
    parts = [agent.PANDAS_SYSTEM, agent.SQL_SYSTEM, agent.ANSWER_SYSTEM, anomaly.EXPLAIN_SYSTEM,
             # the repair instruction is built inline; hash the source of the method
             _source(agent._BaseAgent._repair_messages), _source(agent._BaseAgent._messages),
             _source(agent._BaseAgent._context)]
    return sha256_text("\n".join(parts))[:16]


def _source(fn) -> str:
    import inspect
    return inspect.getsource(fn)


@dataclass(frozen=True)
class RunConfig:
    task: str                 # "qa" | "explain"
    provider: str
    model: str
    condition: str
    temperature: float
    max_tokens: int
    use_rag: bool
    max_repairs: int
    kind: str                 # pandas | sql | explainer
    retriever_backend: str
    benchmark_sha: str
    prompt_sha: str
    k_docs: int = 4
    k_examples: int = 3

    @property
    def config_id(self) -> str:
        return sha256_text(json.dumps(asdict(self), sort_keys=True))[:12]


def model_slug(provider: str, model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", f"{provider}__{model}").strip("-")


# --------------------------------------------------------------------------- checkpoint store
class CheckpointStore:
    """Append-only JSONL checkpoint with crash-safe appends and duplicate detection."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[dict] = []
        self.corrupt_lines = 0
        self.duplicates = 0
        self._done: set[tuple[str, str]] = set()
        self._load()

    def _load(self):
        if not self.path.exists():
            return
        raw = self.path.read_bytes().decode("utf-8", errors="replace").split("\n")
        for line in raw:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                self.corrupt_lines += 1      # torn final line after a crash: ignore it
                continue
            key = (rec.get("config_id"), rec.get("item_id"))
            if rec.get("status") == "evaluated":
                if key in self._done:
                    self.duplicates += 1
                    continue
                self._done.add(key)
            self.records.append(rec)
        if raw and raw[-1].strip():
            # file does not end in a newline: make sure the next append starts a fresh line
            with open(self.path, "a", encoding="utf-8") as f:
                f.write("\n")

    def is_done(self, config_id: str, item_id: str) -> bool:
        return (config_id, item_id) in self._done

    def append(self, rec: dict) -> bool:
        """Persist one record. Returns False (and writes nothing) for a duplicate evaluation."""
        key = (rec["config_id"], rec["item_id"])
        if rec.get("status") == "evaluated":
            if key in self._done:
                self.duplicates += 1
                return False
            self._done.add(key)
        line = json.dumps(rec, default=_json_default, ensure_ascii=False)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.records.append(rec)
        return True

    def evaluated(self) -> pd.DataFrame:
        return pd.DataFrame([r for r in self.records if r.get("status") == "evaluated"])

    def pending_infra(self) -> pd.DataFrame:
        """Infrastructure failures whose case has not been evaluated successfully since."""
        rows = [r for r in self.records if r.get("status") == "infra_error"
                and not self.is_done(r["config_id"], r["item_id"])]
        return pd.DataFrame(rows)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    return str(o)


def atomic_write_text(path: str | Path, text: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_csv(df: pd.DataFrame, path: str | Path, **kw):
    atomic_write_text(path, df.to_csv(**kw))


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- run control
@dataclass
class RunLimits:
    max_cases: int | None = None          # cases (questions/events) to attempt in this run
    max_requests: int | None = None       # HTTP requests the LLM may send in this run
    max_consecutive_infra: int = 3        # stop after this many provider failures in a row
    pause_between_cases: float = 0.0      # extra seconds between cases (beyond llm.min_interval)


@dataclass
class RunReport:
    attempted: int = 0
    evaluated: int = 0
    infra_errors: int = 0
    skipped_done: int = 0
    stop_reason: str = "completed"
    requests_sent: int = 0
    cache_hits: int = 0
    seconds: float = 0.0

    def line(self) -> str:
        return (f"stop={self.stop_reason} attempted={self.attempted} evaluated={self.evaluated} "
                f"infra_errors={self.infra_errors} skipped(already done)={self.skipped_done} "
                f"requests_sent={self.requests_sent} cache_hits={self.cache_hits} "
                f"elapsed={self.seconds:.0f}s")


def _run_cases(cases: Iterable[tuple[RunConfig, str, Callable[[], dict], dict]], store: CheckpointStore,
               llm, limits: RunLimits, log: Callable[[str], None]) -> RunReport:
    """Generic loop: ``cases`` yields (config, item_id, fn, base_record); fn() returns result fields."""
    rep, t0 = RunReport(), time.time()
    req0, hit0 = getattr(llm, "requests_sent", 0), getattr(llm, "cache_hits", 0)
    if limits.max_requests is not None:
        llm.max_requests = req0 + limits.max_requests
    consecutive = 0
    todo = [c for c in cases]
    total_pending = sum(not store.is_done(c[0].config_id, c[1]) for c in todo)
    log(f"[eval] {len(todo)} cases selected, {len(todo) - total_pending} already evaluated, "
        f"{total_pending} pending")
    try:
        for cfg, item_id, fn, base in todo:
            if store.is_done(cfg.config_id, item_id):
                rep.skipped_done += 1
                continue
            if limits.max_cases is not None and rep.attempted >= limits.max_cases:
                rep.stop_reason = "batch_limit"
                break
            rep.attempted += 1
            rec = {"config_id": cfg.config_id, "item_id": item_id, **asdict(cfg), **base,
                   "started_at": now_iso(), "source": "resumable_runner"}
            t_case = time.time()
            try:
                rec.update(fn())
                rec["status"] = "evaluated"
                consecutive = 0
            except ProviderError as e:
                rec.update(status="infra_error", error_kind=e.kind, error=str(e)[:500],
                           wall_time=time.time() - t_case)
                consecutive += 1
                store.append(rec)
                rep.infra_errors += 1
                log(f"[eval] {cfg.condition} {item_id}: provider error ({e.kind}), not scored; "
                    f"will be retried next run")
                if e.fatal:
                    rep.stop_reason = e.kind
                    break
                if consecutive >= limits.max_consecutive_infra:
                    rep.stop_reason = "repeated_provider_errors"
                    break
                continue
            rec["finished_at"] = now_iso()
            store.append(rec)
            rep.evaluated += 1
            done = sum(store.is_done(c[0].config_id, c[1]) for c in todo)
            log(f"[eval] {done}/{len(todo)} {cfg.condition} {item_id}: "
                + _case_line(rec))
            if limits.pause_between_cases:
                time.sleep(limits.pause_between_cases)
    except KeyboardInterrupt:
        rep.stop_reason = "interrupted"
        log("[eval] interrupted by user; all finished cases are saved")
    finally:
        rep.requests_sent = getattr(llm, "requests_sent", 0) - req0
        rep.cache_hits = getattr(llm, "cache_hits", 0) - hit0
        rep.seconds = time.time() - t0
        if limits.max_requests is not None:
            llm.max_requests = None
    return rep


def _case_line(rec: dict) -> str:
    if rec.get("task") == "explain":
        return f"pred={rec.get('pred_type')} true={rec.get('true_type')} correct={rec.get('correct')}"
    return (f"correct={rec.get('correct')} executed={rec.get('executed')} attempts={rec.get('attempts')} "
            f"api={rec.get('api_time', 0):.1f}s wait={rec.get('wait_time', 0):.1f}s "
            f"cache_hits={rec.get('cache_hits', 0)}")


# --------------------------------------------------------------------------- QA evaluation
def qa_config(provider: str, model: str, condition: str, llm, retriever, benchmark_sha: str,
              k_docs: int = 4, k_examples: int = 3) -> RunConfig:
    c = QA_CONDITIONS[condition]
    return RunConfig(task="qa", provider=provider, model=model, condition=condition,
                     temperature=float(llm.temperature), max_tokens=int(llm.max_tokens),
                     use_rag=c["use_rag"], max_repairs=c["max_repairs"], kind=c["kind"],
                     retriever_backend=(retriever.backend if (retriever and c["use_rag"]) else "none"),
                     benchmark_sha=benchmark_sha, prompt_sha=prompt_fingerprint(),
                     k_docs=k_docs, k_examples=k_examples)


def make_qa_agent(condition: str, llm, tables, retriever):
    from ..agent import PandasAgent, SQLAgent
    c = QA_CONDITIONS[condition]
    cls = PandasAgent if c["kind"] == "pandas" else SQLAgent
    return cls(llm, tables, retriever=retriever, use_rag=c["use_rag"], max_repairs=c["max_repairs"])


def error_category(err: str) -> str:
    """Model-side failure category from the sandbox/DuckDB error text."""
    if not err:
        return ""
    head = err.split(":", 1)[0].strip()
    if head.startswith("PolicyViolation"):
        return "policy_violation"
    if "did not assign a value to `result`" in err:
        return "no_result"
    if head in {"TimeoutError"}:
        return "timeout"
    return re.sub(r"[^A-Za-z0-9_]", "", head)[:40] or "error"


def _qa_case(agent, q: Question) -> Callable[[], dict]:
    def fn():
        tr = agent.ask(q.question)
        correct = bool(tr.ok and answers_match(tr.result, q.gold, q.answer_type))
        first_ok = bool(tr.attempts[0].ok) if tr.attempts else False
        err = "" if tr.ok else (tr.attempts[-1].error.splitlines()[0][:300] if tr.attempts else "")
        if tr.ok and not correct:
            failure = "wrong_answer"
        elif not tr.ok:
            failure = "exec_error:" + error_category(err)
        else:
            failure = ""
        return dict(pred=str(unwrap(tr.result) if tr.ok else None)[:300], correct=correct,
                    executed=bool(tr.ok), first_attempt_executed=first_ok,
                    first_attempt_correct=bool(correct and tr.n_attempts == 1),
                    repaired=bool(tr.ok and tr.n_attempts > 1),
                    attempts=tr.n_attempts, latency=tr.latency, api_time=tr.api_time,
                    wait_time=tr.wait_time, exec_time=tr.exec_time, llm_calls=tr.llm_calls,
                    requests=tr.requests, retries=tr.retries, cache_hits=tr.cache_hits,
                    prompt_tokens=tr.prompt_tokens, completion_tokens=tr.completion_tokens,
                    total_tokens=tr.total_tokens, reasoning_tokens=tr.reasoning_tokens,
                    error=err, failure=failure, code=tr.code,
                    attempt_errors=[a.error.splitlines()[0][:200] if a.error else "" for a in tr.attempts],
                    retrieved=tr.retrieved)
    return fn


def run_qa_resumable(llm, tables, retriever, questions: list[Question], conditions: list[str],
                     store: CheckpointStore, provider: str, model: str, benchmark_sha: str,
                     limits: RunLimits | None = None, log: Callable[[str], None] = print,
                     order: str = "condition") -> RunReport:
    """Evaluate ``questions`` x ``conditions``; resumes from ``store``.

    ``order='condition'`` finishes one condition before the next; ``order='question'``
    interleaves conditions per question, so a partial run still yields matched comparisons.
    """
    limits = limits or RunLimits()
    agents = {c: make_qa_agent(c, llm, tables, retriever) for c in conditions}
    cfgs = {c: qa_config(provider, model, c, llm, retriever, benchmark_sha) for c in conditions}
    pairs = ([(c, q) for c in conditions for q in questions] if order == "condition"
             else [(c, q) for q in questions for c in conditions])
    cases = [(cfgs[c], q.qid, _qa_case(agents[c], q),
              dict(qid=q.qid, dataset=q.dataset, category=q.category, template=q.template,
                   question=q.question, gold=str(q.gold), answer_type=q.answer_type))
             for c, q in pairs]
    return _run_cases(cases, store, llm, limits, log)


# --------------------------------------------------------------------------- legacy import
def import_legacy_qa_csv(csv_path: str | Path, store: CheckpointStore, cfg: RunConfig,
                         questions: dict[str, Question], note: str) -> dict:
    """Import rows produced by the old per-question Colab loop as ``evaluated`` records.

    Correctness is re-checked against the benchmark gold with the same matcher; rows whose
    stored ``correct`` flag disagrees are reported (and imported with the recomputed value
    plus the original one kept in ``correct_recorded``).
    """
    df = pd.read_csv(csv_path)
    out = {"rows": len(df), "imported": 0, "skipped_duplicate": 0, "correct_mismatch": []}
    for r in df.itertuples(index=False):
        q = questions.get(r.qid)
        if q is None:
            raise ValueError(f"legacy qid {r.qid} is not in the benchmark")
        if r.question != q.question:
            raise ValueError(f"legacy question text for {r.qid} differs from the benchmark")
        pred = None if pd.isna(r.pred) else r.pred
        correct = bool(r.executed) and pred is not None and answers_match(pred, q.gold, q.answer_type)
        if correct != bool(r.correct):
            out["correct_mismatch"].append(r.qid)
        rec = {"config_id": cfg.config_id, "item_id": r.qid, **asdict(cfg),
               "qid": r.qid, "dataset": r.dataset, "category": r.category, "template": r.template,
               "question": r.question, "gold": str(q.gold), "answer_type": q.answer_type,
               "pred": "" if pred is None else str(pred), "correct": correct,
               "correct_recorded": bool(r.correct), "executed": bool(r.executed),
               "first_attempt_executed": bool(r.first_attempt_executed),
               "first_attempt_correct": bool(correct and int(r.attempts) == 1),
               "repaired": bool(r.executed and int(r.attempts) > 1),
               "attempts": int(r.attempts), "latency": float(r.latency),
               "api_time": None, "wait_time": None, "exec_time": None,
               "llm_calls": int(r.llm_calls), "requests": None, "retries": None, "cache_hits": None,
               "prompt_tokens": int(r.prompt_tokens), "completion_tokens": int(r.completion_tokens),
               "total_tokens": int(r.prompt_tokens) + int(r.completion_tokens), "reasoning_tokens": None,
               "error": "" if pd.isna(r.error) else str(r.error),
               "failure": "" if correct else ("wrong_answer" if r.executed else "exec_error:"
                                              + error_category("" if pd.isna(r.error) else str(r.error))),
               "code": "" if pd.isna(r.code) else str(r.code),
               "status": "evaluated", "source": "legacy_colab_import", "note": note}
        if store.append(rec):
            out["imported"] += 1
        else:
            out["skipped_duplicate"] += 1
    return out


# --------------------------------------------------------------------------- summaries
SUMMARY_KEYS = ["provider", "model", "condition", "config_id"]


def summarize_records(df: pd.DataFrame) -> pd.DataFrame:
    """All required metrics per (provider, model, condition, config)."""
    if df.empty:
        return pd.DataFrame()
    rows = []
    for key, g in df.groupby(SUMMARY_KEYS, sort=False):
        tok = pd.to_numeric(g["total_tokens"], errors="coerce")
        lat = pd.to_numeric(g["latency"], errors="coerce")
        api = pd.to_numeric(g.get("api_time"), errors="coerce")
        rows.append({**dict(zip(SUMMARY_KEYS, key)),
                     "n": len(g),
                     "n_cmapss": int((g.dataset == "cmapss").sum()),
                     "n_robot": int((g.dataset == "robot").sum()),
                     "answer_accuracy": g.correct.astype(bool).mean(),
                     "exec_success_rate": g.executed.astype(bool).mean(),
                     "first_attempt_accuracy": g.first_attempt_correct.astype(bool).mean(),
                     "first_attempt_exec_rate": g.first_attempt_executed.astype(bool).mean(),
                     "repair_rescued": int(g.get("repaired", pd.Series(False, index=g.index))
                                           .fillna(False).astype(bool).sum()),
                     "avg_attempts": pd.to_numeric(g.attempts).mean(),
                     "mean_latency_s": lat.mean(), "median_latency_s": lat.median(),
                     "mean_api_time_s": api.mean() if api.notna().any() else np.nan,
                     "median_api_time_s": api.median() if api.notna().any() else np.nan,
                     "avg_llm_calls": pd.to_numeric(g.llm_calls).mean(),
                     "mean_total_tokens": tok.mean(), "sum_total_tokens": tok.sum(),
                     "n_legacy_rows": int((g.get("source") == "legacy_colab_import").sum())})
    return pd.DataFrame(rows)


def breakdown_records(df: pd.DataFrame, by: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    g = df.groupby(["provider", "model", "condition", by])
    return pd.DataFrame({"n": g.size(), "answer_accuracy": g.correct.mean(),
                         "exec_success_rate": g.executed.mean()}).reset_index()


def failure_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    f = df[df.failure.fillna("") != ""]
    if f.empty:
        return pd.DataFrame(columns=["provider", "model", "condition", "failure", "count"])
    return f.groupby(["provider", "model", "condition", "failure"]).size().rename("count").reset_index()


def matched_summary(df: pd.DataFrame, conditions: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Metrics restricted to question ids evaluated under *every* listed condition, per model."""
    out, ids_all = [], []
    for (prov, model), g in df.groupby(["provider", "model"]):
        conds = conditions or sorted(g.condition.unique())
        sets = [set(g[g.condition == c].qid) for c in conds]
        if not sets or any(not s for s in sets):
            continue
        common = sorted(set.intersection(*sets))
        ids_all = common
        if not common:
            continue
        s = summarize_records(g[g.qid.isin(common) & g.condition.isin(conds)])
        s.insert(4, "matched_n", len(common))
        out.append(s)
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame()), ids_all


def write_qa_reports(store: CheckpointStore, out_dir: str | Path, run_report: RunReport | None = None,
                     conditions: list[str] | None = None) -> dict:
    out = Path(out_dir)
    df = store.evaluated()
    if df.empty:
        return {}
    df = df[df.task == "qa"] if "task" in df else df
    summ = summarize_records(df)
    atomic_write_csv(summ, out / "summary.csv", index=False)
    atomic_write_csv(breakdown_records(df, "dataset"), out / "by_dataset.csv", index=False)
    atomic_write_csv(breakdown_records(df, "category"), out / "by_category.csv", index=False)
    atomic_write_csv(failure_table(df), out / "failures.csv", index=False)
    matched, ids = matched_summary(df, conditions)
    if not matched.empty:
        atomic_write_csv(matched, out / "matched_summary.csv", index=False)
    pend = store.pending_infra()
    info = {"generated_at": now_iso(), "records_file": store.path.name,
            "evaluated_cases": int(len(df)), "pending_infra_errors": int(len(pend)),
            "corrupt_lines_ignored": store.corrupt_lines, "duplicates_ignored": store.duplicates,
            "matched_question_ids": ids,
            "summary": json.loads(summ.to_json(orient="records")),
            "last_run": asdict(run_report) if run_report else None}
    atomic_write_text(out / "summary.json", json.dumps(info, indent=2, default=_json_default))
    return info


# --------------------------------------------------------------------------- explanation evaluation
def explain_config(provider: str, model: str, use_rag: bool, llm, retriever, faults_sha: str,
                   max_tokens: int) -> RunConfig:
    return RunConfig(task="explain", provider=provider, model=model,
                     condition="explain_rag" if use_rag else "explain_no_rag",
                     temperature=float(llm.temperature), max_tokens=int(max_tokens), use_rag=use_rag,
                     max_repairs=0, kind="explainer",
                     retriever_backend=(retriever.backend if (retriever and use_rag) else "none"),
                     benchmark_sha=faults_sha, prompt_sha=prompt_fingerprint())


def faults_fingerprint(faults: pd.DataFrame) -> str:
    cols = ["event_id", "episode", "joint", "type", "start_step", "end_step"]
    return sha256_text(faults[cols].to_csv(index=False))[:16]


def run_explanations_resumable(llm, retriever, logs: pd.DataFrame, faults: pd.DataFrame,
                               store: CheckpointStore, provider: str, model: str,
                               use_rag_options=(False, True), max_tokens: int = 2048,
                               limits: RunLimits | None = None, log: Callable[[str], None] = print,
                               order: str = "event") -> RunReport:
    """Explain each injected fault on its ORACLE (ground-truth) window, with and without RAG.

    Scoring of the stored outputs is done offline by ``robolog.eval.explain_metrics``.
    """
    from ..anomaly import AnomalyExplainer, event_evidence
    limits = limits or RunLimits()
    fsha = faults_fingerprint(faults)
    cases = []
    pairs = ([(u, f) for f in faults.itertuples() for u in use_rag_options] if order == "event"
             else [(u, f) for u in use_rag_options for f in faults.itertuples()])
    for use_rag, f in pairs:
        cfg = explain_config(provider, model, use_rag, llm, retriever, fsha, max_tokens)
        ex = AnomalyExplainer(llm, retriever, use_rag=use_rag, max_tokens=max_tokens)
        evd = event_evidence(logs, f.episode, f.joint, f.start_step, f.end_step)

        def fn(ex=ex, evd=evd, f=f):
            t0 = time.time()
            e = ex.explain(evd)
            u = e.usage
            return dict(pred_type=e.likely_cause, correct=e.likely_cause == f.type,
                        confidence=e.confidence, explanation=e.explanation,
                        key_evidence=e.key_evidence, action=e.recommended_action, raw=e.raw,
                        parse_status=e.parse_status, retrieved=e.retrieved or [],
                        latency=time.time() - t0, api_time=u.api_time, wait_time=u.wait_time,
                        requests=u.requests, retries=u.retries, cache_hits=int(u.cached),
                        prompt_tokens=u.prompt_tokens, completion_tokens=u.completion_tokens,
                        total_tokens=u.total_tokens or (u.prompt_tokens + u.completion_tokens),
                        reasoning_tokens=u.reasoning_tokens, finish_reason=u.finish_reason,
                        evidence=evd)
        cases.append((cfg, f.event_id, fn,
                      dict(event_id=f.event_id, episode=int(f.episode), joint=f.joint, true_type=f.type,
                           start_step=int(f.start_step), end_step=int(f.end_step),
                           window="oracle_ground_truth")))
    return _run_cases(cases, store, llm, limits, log)
