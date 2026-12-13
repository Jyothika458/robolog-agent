"""Experiment runners: agent ablations on RoboLog-QA, anomaly detection, anomaly explanation."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from ..agent import PandasAgent, SQLAgent
from ..anomaly import AnomalyExplainer, detect_events, event_evidence, match_events
from .benchmark import Question
from .metrics import answers_match, unwrap

# ablation conditions used in the paper
CONDITIONS = {
    "pandas_zero_shot":   dict(kind="pandas", use_rag=False, max_repairs=0),
    "pandas_rag":         dict(kind="pandas", use_rag=True,  max_repairs=0),
    "pandas_rag_repair":  dict(kind="pandas", use_rag=True,  max_repairs=2),
    "sql_rag_repair":     dict(kind="sql",    use_rag=True,  max_repairs=2),
}


def make_agent(cond: dict, llm, tables, retriever):
    cls = PandasAgent if cond["kind"] == "pandas" else SQLAgent
    return cls(llm, tables, retriever=retriever, use_rag=cond["use_rag"], max_repairs=cond["max_repairs"])


def run_qa(llm, tables, retriever, questions: list[Question], conditions: list[str] | None = None,
           out_dir: str = "results", tag: str = "", verbose: bool = True) -> pd.DataFrame:
    """Run every condition on every question; returns one row per (condition, question)."""
    conditions = conditions or list(CONDITIONS)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cname in conditions:
        agent = make_agent(CONDITIONS[cname], llm, tables, retriever)
        t_cond = time.time()
        for i, q in enumerate(questions):
            try:
                tr = agent.ask(q.question)
                pred = unwrap(tr.result) if tr.ok else None
                first_ok = tr.attempts[0].ok if tr.attempts else False
                correct = tr.ok and answers_match(tr.result, q.gold, q.answer_type)
                # accuracy that would have been obtained without repair
                first_correct = correct and tr.n_attempts == 1
                err = "" if tr.ok else tr.attempts[-1].error.splitlines()[0][:200]
                rows.append(dict(condition=cname, qid=q.qid, dataset=q.dataset, category=q.category,
                                 template=q.template, question=q.question, gold=str(q.gold),
                                 pred=str(pred)[:200], correct=bool(correct), executed=tr.ok,
                                 first_attempt_executed=first_ok, first_attempt_correct=first_correct,
                                 attempts=tr.n_attempts, latency=tr.latency, llm_calls=tr.llm_calls,
                                 prompt_tokens=tr.prompt_tokens, completion_tokens=tr.completion_tokens,
                                 error=err, code=tr.code, tag=tag))
            except Exception as e:  # API failure etc. - record and continue
                rows.append(dict(condition=cname, qid=q.qid, dataset=q.dataset, category=q.category,
                                 template=q.template, question=q.question, gold=str(q.gold), pred="",
                                 correct=False, executed=False, first_attempt_executed=False,
                                 first_attempt_correct=False, attempts=0, latency=0.0, llm_calls=0,
                                 prompt_tokens=0, completion_tokens=0, error=f"AgentError: {e}"[:200],
                                 code="", tag=tag))
            if verbose and ((i + 1) % 10 == 0 or i + 1 == len(questions)):
                d = pd.DataFrame([r for r in rows if r["condition"] == cname])
                print(f"[{cname}] {i + 1}/{len(questions)} acc={d.correct.mean():.3f} "
                      f"exec={d.executed.mean():.3f} ({time.time() - t_cond:.0f}s)")
        pd.DataFrame(rows).to_csv(out / f"qa_raw{tag}.csv", index=False)
    return pd.DataFrame(rows)


def summarize_qa(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("condition", sort=False)
    s = pd.DataFrame({
        "n": g.size(),
        "answer_accuracy": g.correct.mean(),
        "exec_success_rate": g.executed.mean(),
        "first_attempt_exec_rate": g.first_attempt_executed.mean(),
        "first_attempt_accuracy": g.first_attempt_correct.mean(),
        "avg_attempts": g.attempts.mean(),
        "avg_latency_s": g.latency.mean(),
        "avg_llm_calls": g.llm_calls.mean(),
        "avg_tokens": (g.prompt_tokens.sum() + g.completion_tokens.sum()) / g.size(),
    })
    return s.round(4)


def breakdown(df: pd.DataFrame, by: str = "category") -> pd.DataFrame:
    return df.pivot_table(index=by, columns="condition", values="correct", aggfunc="mean").round(3)


# ---------------------------------------------------------------------------- anomaly
def run_detection(logs, faults, score_fns: dict, quantiles=(0.98, 0.99, 0.995, 0.998)) -> pd.DataFrame:
    """Event-level P/R/F1 of each detector at several alarm budgets."""
    rows, events = [], {}
    for name, fn in score_fns.items():
        t0 = time.time()
        scores = fn(logs)
        dt = time.time() - t0
        for q in quantiles:
            ev = detect_events(logs, scores, quantile=q)
            m = match_events(ev, faults)
            rows.append({"detector": name, "quantile": q, "precision": m["precision"],
                         "recall": m["recall"], "f1": m["f1"], "n_pred": m["n_pred"],
                         "runtime_s": dt, **{f"recall_{k}": v for k, v in m["recall_by_type"].items()}})
        events[name] = scores
    return pd.DataFrame(rows).round(4), events


def run_explanations(llm, retriever, logs, faults, use_rag_options=(False, True),
                     out_dir: str = "results", verbose: bool = True) -> pd.DataFrame:
    """Root-cause accuracy of LLM explanations on ground-truth fault windows (oracle localisation)."""
    rows = []
    for use_rag in use_rag_options:
        ex = AnomalyExplainer(llm, retriever, use_rag=use_rag)
        for f in faults.itertuples():
            evd = event_evidence(logs, f.episode, f.joint, f.start_step, f.end_step)
            try:
                e = ex.explain(evd)
                rows.append({"use_rag": use_rag, "event_id": f.event_id, "true_type": f.type,
                             "pred_type": e.likely_cause, "correct": e.likely_cause == f.type,
                             "confidence": e.confidence, "explanation": e.explanation,
                             "action": e.recommended_action})
            except Exception as err:
                rows.append({"use_rag": use_rag, "event_id": f.event_id, "true_type": f.type,
                             "pred_type": "error", "correct": False, "confidence": "",
                             "explanation": str(err)[:200], "action": ""})
        if verbose:
            d = pd.DataFrame([r for r in rows if r["use_rag"] == use_rag])
            print(f"[explain rag={use_rag}] root-cause accuracy = {d.correct.mean():.3f}")
    df = pd.DataFrame(rows)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(out_dir) / "explanations.csv", index=False)
    return df


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
