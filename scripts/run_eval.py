#!/usr/bin/env python
"""Resumable evaluation CLI (checkpoint after every case; safe to stop and re-run).

Commands
--------
  status         show what is done / pending for a model (no API calls)
  plan           estimate the API requests a run would need (no API calls)
  verify         re-derive the benchmark gold answers from the data and compare (no API calls)
  import-legacy  import the 10 Gemini rows produced by the old Colab loop
  qa             run RoboLog-QA cases (resumes automatically)
  explain        run oracle-window fault explanations with / without RAG (resumes)
  report         rewrite summary CSV/JSON files from the checkpoints (no API calls)

Examples
--------
  python scripts/run_eval.py status --provider gemini
  python scripts/run_eval.py qa --provider gemini --subset pilot --order question --max-requests 18
  python scripts/run_eval.py qa --provider hf --model Qwen/Qwen2.5-Coder-7B-Instruct --subset all
  python scripts/run_eval.py explain --provider gemini --max-requests 10

Exit codes: 0 finished, 2 stopped by batch/request limit, 3 stopped by quota/auth/provider
errors, 4 interrupted.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robolog.eval.benchmark import load_benchmark  # noqa: E402
from robolog.eval.resumable import (QA_CONDITIONS, CheckpointStore, RunLimits,  # noqa: E402
                                    benchmark_fingerprint, model_slug, qa_config, write_qa_reports)

DEFAULT_MODELS = {"gemini": "gemini-flash-latest", "groq": "llama-3.3-70b-versatile",
                  "hf": "Qwen/Qwen2.5-Coder-7B-Instruct", "ollama": "qwen2.5-coder:7b",
                  "openrouter": "qwen/qwen-2.5-coder-32b-instruct", "openai": "gpt-4o-mini"}
BENCHMARK = ROOT / "results" / "benchmark.jsonl"


def select_questions(qs, subset: str, qids: list[str] | None = None):
    """'all' = 74 questions; 'pilot' = the first question of every template in benchmark order
    (one per template, both datasets, all 8 categories). The rule depends only on benchmark
    order, never on earlier model results."""
    if qids:
        want = set(qids)
        return [q for q in qs if q.qid in want]
    if subset == "all":
        return list(qs)
    if subset == "pilot":
        seen, out = set(), []
        for q in qs:
            key = (q.dataset, q.template)
            if key not in seen:
                seen.add(key)
                out.append(q)
        return out
    raise ValueError(subset)


def out_dir(args) -> Path:
    return Path(args.out) / model_slug(args.provider, args.model)


def load_ws(args):
    from robolog.pipeline import setup
    ws = setup(data_dir=str(ROOT / "data" / "cmapss"), allow_synthetic=False)
    if ws.cmapss_synthetic:
        raise SystemExit("Refusing to evaluate on synthetic C-MAPSS data.")
    return ws


def make_llm_from_args(args):
    from robolog.llm import make_llm
    kw = {"max_tokens": args.max_tokens}
    if args.min_interval is not None and args.provider != "hf":
        kw["min_interval"] = args.min_interval
    return make_llm(args.provider, args.model, **kw)


def cmd_status(args):
    qs = select_questions(load_benchmark(BENCHMARK), args.subset, args.qids)
    store = CheckpointStore(out_dir(args) / "records.jsonl")
    ev = store.evaluated()
    print(f"checkpoint: {store.path}  (evaluated records: {len(ev)}, "
          f"pending provider errors: {len(store.pending_infra())}, corrupt lines: {store.corrupt_lines})")
    want = {q.qid for q in qs}
    for c in args.conditions:
        done = set(ev[(ev.condition == c)].qid) & want if not ev.empty else set()
        print(f"  {c:18s} {len(done):3d}/{len(want)} done")
    ex = CheckpointStore(out_dir(args) / "explain_records.jsonl").evaluated()
    if not ex.empty:
        print("  explanations:", ex.groupby("condition").size().to_dict())


def cmd_plan(args):
    qs = select_questions(load_benchmark(BENCHMARK), args.subset, args.qids)
    store = CheckpointStore(out_dir(args) / "records.jsonl")
    ev = store.evaluated()
    total_min = total_max = 0
    for c in args.conditions:
        done = set(ev[ev.condition == c].qid) if not ev.empty else set()
        n = sum(q.qid not in done for q in qs)
        k = QA_CONDITIONS[c]["max_repairs"]
        total_min += n
        total_max += n * (k + 1)
        print(f"  {c:18s} pending {n:3d} cases -> {n} to {n * (k + 1)} LLM requests (+ retries)")
    print(f"total: {total_min} (no repairs needed) to {total_max} (every repair used) requests")
    if args.rpd:
        print(f"at {args.rpd} requests/day: {math.ceil(total_min / args.rpd)} to "
              f"{math.ceil(total_max / args.rpd)} days")


def cmd_verify(args):
    import pandas as pd
    from robolog.eval.benchmark import build_benchmark
    from robolog.eval.metrics import answers_match
    stored = load_benchmark(BENCHMARK)
    ws = load_ws(args)
    rebuilt = build_benchmark(ws.tables, n_per_template=3, seed=42)
    print(f"stored={len(stored)} rebuilt={len(rebuilt)} fingerprint={benchmark_fingerprint(BENCHMARK)}")
    bad = 0
    rb = {q.qid: q for q in rebuilt}
    for q in stored:
        r = rb.get(q.qid)
        same = r is not None and r.question == q.question and answers_match(r.gold, q.gold, q.answer_type)
        if not same:
            bad += 1
            print("  MISMATCH", q.qid, q.question[:60], q.gold, None if r is None else r.gold)
    print(f"mismatches: {bad}")
    cats = pd.Series([(q.dataset, q.category) for q in stored]).value_counts().sort_index()
    print(cats.to_string())
    return 0 if bad == 0 else 1


def cmd_import_legacy(args):
    from robolog.eval.resumable import import_legacy_qa_csv
    from robolog.llm import LLM
    qs = {q.qid: q for q in load_benchmark(BENCHMARK)}

    class _Shim:   # the legacy run used make_llm("gemini") defaults
        temperature, max_tokens, backend = 0.0, LLM.max_tokens, "none"
    cfg = qa_config(args.provider, args.model, "pandas_zero_shot", _Shim, None,
                    benchmark_fingerprint(BENCHMARK))
    store = CheckpointStore(out_dir(args) / "records.jsonl")
    res = import_legacy_qa_csv(args.csv, store, cfg, qs, note=args.note)
    print(json.dumps(res, indent=1))
    write_qa_reports(store, out_dir(args))


def _exit_code(rep) -> int:
    return {"completed": 0, "batch_limit": 2, "budget_exhausted": 2, "interrupted": 4}.get(rep.stop_reason, 3)


def cmd_qa(args):
    from robolog.eval.resumable import run_qa_resumable
    qs = select_questions(load_benchmark(BENCHMARK), args.subset, args.qids)
    ws = load_ws(args)
    llm = make_llm_from_args(args)
    store = CheckpointStore(out_dir(args) / "records.jsonl")
    rep = run_qa_resumable(llm, ws.tables, ws.retriever, qs, args.conditions, store, args.provider,
                           args.model, benchmark_fingerprint(BENCHMARK),
                           RunLimits(args.max_cases, args.max_requests, args.max_consecutive_infra,
                                     args.pause), order=args.order)
    print("[eval]", rep.line())
    info = write_qa_reports(store, out_dir(args), rep, args.conditions)
    if info:
        print(f"[eval] summaries written to {out_dir(args)}")
    return _exit_code(rep)


def cmd_explain(args):
    from robolog.eval.resumable import run_explanations_resumable
    ws = load_ws(args)
    llm = make_llm_from_args(args)
    store = CheckpointStore(out_dir(args) / "explain_records.jsonl")
    rep = run_explanations_resumable(llm, ws.retriever, ws.tables["robot"], ws.faults, store,
                                     args.provider, args.model, max_tokens=args.explain_max_tokens,
                                     limits=RunLimits(args.max_cases, args.max_requests,
                                                      args.max_consecutive_infra, args.pause))
    print("[eval]", rep.line())
    _explain_report(store, out_dir(args))
    return _exit_code(rep)


def _explain_report(store, d: Path):
    from robolog.eval.explain_metrics import score_all, summarize_explanations
    from robolog.eval.resumable import atomic_write_csv
    ev = store.evaluated()
    if ev.empty:
        return
    scored = score_all(ev)
    atomic_write_csv(scored, d / "explain_scored.csv", index=False)
    atomic_write_csv(summarize_explanations(scored), d / "explain_summary.csv", index=False)
    print(summarize_explanations(scored).to_string())


def cmd_report(args):
    d = out_dir(args)
    store = CheckpointStore(d / "records.jsonl")
    info = write_qa_reports(store, d, None, args.conditions)
    if info:
        import pandas as pd
        print(pd.read_csv(d / "summary.csv").to_string())
    ex = CheckpointStore(d / "explain_records.jsonl")
    _explain_report(ex, d)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["status", "plan", "verify", "import-legacy", "qa", "explain", "report"])
    ap.add_argument("--provider", default="gemini")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "evaluation"))
    ap.add_argument("--subset", default="all", choices=["all", "pilot"])
    ap.add_argument("--qids", nargs="*", default=None)
    ap.add_argument("--conditions", nargs="*", default=list(QA_CONDITIONS))
    ap.add_argument("--order", default="question", choices=["question", "condition"],
                    help="question: interleave the conditions per question (matched partial results)")
    ap.add_argument("--max-cases", type=int, default=None, help="batch size for this run")
    ap.add_argument("--max-requests", type=int, default=None, help="hard cap on API requests for this run")
    ap.add_argument("--max-consecutive-infra", type=int, default=3)
    ap.add_argument("--min-interval", type=float, default=None, help="seconds between requests")
    ap.add_argument("--pause", type=float, default=0.0, help="extra seconds between cases")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--explain-max-tokens", type=int, default=2048)
    ap.add_argument("--rpd", type=int, default=None, help="requests/day, for 'plan'")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--note", default="")
    args = ap.parse_args(argv)
    args.model = args.model or DEFAULT_MODELS.get(args.provider, "")
    fn = {"status": cmd_status, "plan": cmd_plan, "verify": cmd_verify, "import-legacy": cmd_import_legacy,
          "qa": cmd_qa, "explain": cmd_explain, "report": cmd_report}[args.command]
    return fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
