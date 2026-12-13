#!/usr/bin/env python
"""Run all experiments from the command line and write results/ (tables + figures).

Examples
--------
  export GROQ_API_KEY=...        # or GEMINI_API_KEY
  python scripts/run_experiments.py --provider groq --n-per-template 3
  python scripts/run_experiments.py --provider gemini --only qa --conditions pandas_rag_repair
  python scripts/run_experiments.py --provider groq --only ds1000 --ds1000-n 100
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from robolog.anomaly import isolation_forest, residual_zscore  # noqa: E402
from robolog.eval import (CONDITIONS, breakdown, build_benchmark, run_detection,  # noqa: E402
                          run_explanations, run_qa, save_benchmark, summarize_qa)
from robolog.eval import plots  # noqa: E402
from robolog.eval.runner import save_json  # noqa: E402
from robolog.llm import make_llm  # noqa: E402
from robolog.pipeline import setup  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="groq")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", nargs="*", default=["qa", "detection", "explain"],
                    choices=["qa", "detection", "explain", "ds1000"])
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--n-per-template", type=int, default=3)
    ap.add_argument("--max-questions", type=int, default=None)
    ap.add_argument("--ds1000-n", type=int, default=100)
    ap.add_argument("--chronos", action="store_true", help="include Chronos-Bolt detector")
    ap.add_argument("--allow-synthetic", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    ws = setup(allow_synthetic=a.allow_synthetic)
    needs_llm = set(a.only) & {"qa", "explain", "ds1000"}
    llm = make_llm(a.provider, a.model) if needs_llm else None
    tag = f"_{a.provider}"

    if "qa" in a.only:
        qs = build_benchmark(ws.tables, n_per_template=a.n_per_template)[: a.max_questions]
        save_benchmark(qs, out / "benchmark.jsonl")
        df = run_qa(llm, ws.tables, ws.retriever, qs, a.conditions, out_dir=str(out), tag=tag)
        summ = summarize_qa(df)
        summ.to_csv(out / f"qa_summary{tag}.csv")
        breakdown(df, "category").to_csv(out / f"qa_by_category{tag}.csv")
        breakdown(df, "dataset").to_csv(out / f"qa_by_dataset{tag}.csv")
        print(summ.to_string())
        plots.plot_qa_summary(summ, out / "figures")
        plots.plot_breakdown(breakdown(df, "category"), out / "figures")
        plots.plot_latency(df, out / "figures")

    if "detection" in a.only:
        fns = {"residual-z": residual_zscore, "IsolationForest": isolation_forest}
        if a.chronos:
            from robolog.anomaly import ChronosDetector
            ch = ChronosDetector()
            fns["Chronos-Bolt"] = ch.detect
        det, _ = run_detection(ws.tables["robot"], ws.faults, fns)
        det.to_csv(out / "detection.csv", index=False)
        print(det.to_string())
        plots.plot_detection(det, out / "figures")

    if "explain" in a.only:
        ex = run_explanations(llm, ws.retriever, ws.tables["robot"], ws.faults, out_dir=str(out))
        acc = ex.groupby("use_rag").correct.mean().to_dict()
        save_json({"root_cause_accuracy": acc}, out / f"explanations_summary{tag}.json")
        plots.plot_confusion(ex, out / "figures")

    if "ds1000" in a.only:
        from robolog.eval.ds1000 import evaluate_ds1000, load_ds1000, summarize_ds1000
        probs = load_ds1000("Pandas", n=a.ds1000_n)
        d = evaluate_ds1000(llm, probs)
        d.to_csv(out / f"ds1000{tag}.csv", index=False)
        s = summarize_ds1000(d)
        save_json(s, out / f"ds1000_summary{tag}.json")
        print(s)


if __name__ == "__main__":
    main()
