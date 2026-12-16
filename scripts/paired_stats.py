#!/usr/bin/env python
"""Paired comparisons between conditions on matched items (exact two-sided McNemar test).

Writes results/evaluation/<model>/paired_tests.csv and explain_confusion.csv.
"""
from __future__ import annotations

import sys
from itertools import combinations
from math import comb
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robolog.eval.resumable import CheckpointStore  # noqa: E402


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b (A right, B wrong) and c (A wrong, B right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def paired(df: pd.DataFrame, item: str, cond: str, outcome: str, pairs) -> pd.DataFrame:
    w = df.pivot_table(index=item, columns=cond, values=outcome, aggfunc="first").astype(bool)
    rows = []
    for a, b in pairs:
        if a not in w or b not in w:
            continue
        x = w[[a, b]].dropna()
        only_a = int((x[a] & ~x[b]).sum())
        only_b = int((~x[a] & x[b]).sum())
        rows.append({"A": a, "B": b, "n": len(x), "acc_A": x[a].mean(), "acc_B": x[b].mean(),
                     "A_only_correct": only_a, "B_only_correct": only_b, "both": int((x[a] & x[b]).sum()),
                     "neither": int((~x[a] & ~x[b]).sum()), "mcnemar_exact_p": mcnemar_exact(only_a, only_b)})
    return pd.DataFrame(rows)


def main(model_dir: Path):
    ev = CheckpointStore(model_dir / "records.jsonl").evaluated()
    conds = ["pandas_zero_shot", "pandas_rag", "pandas_rag_repair", "sql_rag_repair"]
    t = paired(ev, "qid", "condition", "correct", list(combinations([c for c in conds if c in set(ev.condition)], 2)))
    t.to_csv(model_dir / "paired_tests.csv", index=False)
    print(t.round(4).to_string(index=False))
    ex = model_dir / "explain_scored.csv"
    if ex.exists():
        s = pd.read_csv(ex)
        e = paired(s, "event_id", "condition", "fault_correct", [("explain_no_rag", "explain_rag")])
        e.to_csv(model_dir / "explain_paired_test.csv", index=False)
        print(e.round(4).to_string(index=False))
        conf = pd.crosstab([s.condition, s.true_type], s.pred_type)
        conf.to_csv(model_dir / "explain_confusion.csv")
        print(conf)


if __name__ == "__main__":
    main(ROOT / "results" / "evaluation" / (sys.argv[1] if len(sys.argv) > 1 else "hf__Qwen-Qwen2.5-Coder-7B-Instruct"))
