#!/usr/bin/env python
"""Write LaTeX tables (paper/tables/*.tex) and a JSON of headline numbers from recorded results.

No number in the paper's tables is typed by hand: re-run this after new results arrive.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from robolog.eval.resumable import CheckpointStore, summarize_records  # noqa: E402

T = ROOT / "paper" / "tables"
EVAL = ROOT / "results" / "evaluation"
COND = {"pandas_zero_shot": "Pandas zero-shot", "pandas_rag": "Pandas + RAG",
        "pandas_rag_repair": "Pandas + RAG + repair", "sql_rag_repair": "SQL + RAG + repair"}
DET = {"residual-z": "Residual-z", "IsolationForest": "Isolation Forest", "Chronos-Bolt": "Chronos-Bolt"}
MODELS = {"gemini__gemini-flash-latest": "Gemini Flash", "hf__Qwen-Qwen2.5-Coder-7B-Instruct": "Qwen2.5-Coder-7B"}
headline: dict = {}


def write(name: str, body: str):
    T.mkdir(parents=True, exist_ok=True)
    (T / f"{name}.tex").write_text(body, encoding="utf-8")
    print("wrote", name)


def pct(x):
    return "--" if pd.isna(x) else f"{100 * x:.1f}"


def detection_tables():
    d = pd.read_csv(ROOT / "results" / "detection.csv")
    rows = []
    for r in d.itertuples():
        best = r.detector == "residual-z" and r.quantile == 0.99
        f1 = f"\\textbf{{{r.f1:.4f}}}" if best else f"{r.f1:.4f}"
        rows.append(f"{DET[r.detector]} & {r.quantile:.3f} & {r.precision:.4f} & {r.recall:.4f} & {f1} & {r.n_pred} \\\\")
    write("detection", "\\begin{tabular}{lrrrrr}\n\\hline\\noalign{\\smallskip}\n"
          "Detector & Quantile & Precision & Recall & F1 & Events \\\\\n\\noalign{\\smallskip}\\hline\\noalign{\\smallskip}\n"
          + "\n".join(rows) + "\n\\noalign{\\smallskip}\\hline\n\\end{tabular}\n")
    q = d[d["quantile"] == 0.99].set_index("detector")
    types = [c for c in d.columns if c.startswith("recall_")]
    rows = [f"{t.replace('recall_', '').replace('_', ' ').capitalize()} & "
            + " & ".join(f"{q.loc[k, t]:.2f}" for k in DET) + " \\\\" for t in types]
    write("detection_by_fault", "\\begin{tabular}{lrrr}\n\\hline\\noalign{\\smallskip}\n"
          "Fault type & Residual-z & Isolation Forest & Chronos-Bolt \\\\\n\\noalign{\\smallskip}\\hline\\noalign{\\smallskip}\n"
          + "\n".join(rows) + "\n\\noalign{\\smallskip}\\hline\n\\end{tabular}\n")
    headline["detection"] = {k: q.loc[k, ["precision", "recall", "f1", "n_pred", "runtime_s"]].to_dict() for k in DET}


def qa_tables():
    for d in sorted(EVAL.glob("*__*")):
        p = d / "records.jsonl"
        if not p.exists():
            continue
        ev = CheckpointStore(p).evaluated()
        if ev.empty:
            continue
        conds = [c for c in COND if c in set(ev.condition)]
        common = set.intersection(*[set(ev[ev.condition == c].qid) for c in conds])
        m = ev[ev.qid.isin(common) & ev.condition.isin(conds)]
        s = summarize_records(m).set_index("condition").reindex(conds)
        hits = pd.to_numeric(m.get("cache_hits", pd.Series(0, index=m.index)), errors="coerce").fillna(0)
        rows = []
        for c, r in s.iterrows():
            cached = (hits[m.condition == c] > 0).mean() > 0.5
            lat = "--$^\\dagger$" if cached else f"{r.median_latency_s:.1f}"
            rows.append(f"{COND[c]} & {int(r.n)} & {pct(r.answer_accuracy)} & {pct(r.exec_success_rate)} & "
                        f"{pct(r.first_attempt_accuracy)} & {r.avg_attempts:.2f} & {r.avg_llm_calls:.2f} & "
                        f"{lat} & {r.mean_total_tokens:.0f} \\\\")
        slug = d.name.replace(".", "_").replace("-", "_")
        write(f"qa_{slug}", "\\begin{tabular}{lrrrrrrrr}\n\\hline\\noalign{\\smallskip}\n"
              "Condition & $n$ & AA (\\%) & ESR (\\%) & AA$_1$ (\\%) & Att. & Calls & Lat. (s) & Tok. \\\\\n"
              "\\noalign{\\smallskip}\\hline\\noalign{\\smallskip}\n" + "\n".join(rows)
              + "\n\\noalign{\\smallskip}\\hline\n\\end{tabular}\n")
        by = {}
        for col in ["dataset", "category"]:
            t = m.pivot_table(index=col, columns="condition", values="correct", aggfunc="mean").reindex(columns=conds)
            n = m[m.condition == conds[0]].groupby(col).size()
            by[col] = {"acc": t.round(4).to_dict(), "n": n.to_dict()}
            if len(conds) > 1:
                rows = [f"{i.replace('_', ' ')} & {n.get(i, 0)} & " + " & ".join(pct(t.loc[i, c]) for c in conds) + " \\\\"
                        for i in t.index]
                write(f"qa_by_{col}_{slug}", f"\\begin{{tabular}}{{lr{'r' * len(conds)}}}\n\\hline\\noalign{{\\smallskip}}\n"
                      f"{col.capitalize()} & $n$ & " + " & ".join(COND[c].replace(' + ', '+') for c in conds)
                      + " \\\\\n\\noalign{\\smallskip}\\hline\\noalign{\\smallskip}\n" + "\n".join(rows)
                      + "\n\\noalign{\\smallskip}\\hline\n\\end{tabular}\n")
        fails = m[m.failure.fillna("") != ""].groupby(["condition", "failure"]).size()
        headline[d.name] = {"matched_n": len(common), "conditions": conds,
                            "summary": json.loads(s.reset_index().to_json(orient="records")),
                            "by": by, "failures": {f"{a}|{b}": int(v) for (a, b), v in fails.items()},
                            "mean_api_time_s": pd.to_numeric(m.api_time, errors="coerce")
                            .groupby(m.condition).mean().round(2).to_dict() if "api_time" in m else {}}


def explanation_tables():
    for d in sorted(EVAL.glob("*__*")):
        p = d / "explain_summary.csv"
        if not p.exists():
            continue
        s = pd.read_csv(p).set_index("condition").reindex(["explain_no_rag", "explain_rag"]).dropna(how="all")
        lab = {"explain_no_rag": "Without RAG", "explain_rag": "With RAG"}
        rows = [f"{lab[c]} & {int(r.n)} & {pct(r.fault_accuracy)} & {pct(r.mean_signal_recall)} & "
                f"{pct(r.mean_grounding_rate)} & {int(r.total_unsupported_numbers)}/{int(r.total_numbers_cited)} & "
                f"{pct(r.mean_completeness)} & {int(r.parse_failures)} & {r.median_latency_s:.1f} & {r.mean_total_tokens:.0f} \\\\"
                for c, r in s.iterrows()]
        slug = d.name.replace(".", "_").replace("-", "_")
        write(f"explain_{slug}", "\\begin{tabular}{lrrrrrrrrr}\n\\hline\\noalign{\\smallskip}\n"
              "Condition & $n$ & Fault acc. & Sig. rec. & Ground. & Unsup. & Compl. & Parse fail & Lat. (s) & Tok. \\\\\n"
              "\\noalign{\\smallskip}\\hline\\noalign{\\smallskip}\n" + "\n".join(rows)
              + "\n\\noalign{\\smallskip}\\hline\n\\end{tabular}\n")
        headline[f"explain::{d.name}"] = json.loads(s.reset_index().to_json(orient="records"))


if __name__ == "__main__":
    detection_tables()
    qa_tables()
    explanation_tables()
    (ROOT / "paper" / "headline_numbers.json").write_text(json.dumps(headline, indent=1, default=str), encoding="utf-8")
    print("wrote headline_numbers.json")
