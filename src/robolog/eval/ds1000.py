"""DS-1000 (Pandas subset) evaluation of the backbone LLM's code generation.

DS-1000 (Lai et al., ICML 2023) problems ship a ``code_context`` that defines
``test_execution(solution)`` (and sometimes ``test_string(solution)``). A solution passes when
both succeed. We additionally separate *execution failures* (exception before the check)
from *wrong answers* (AssertionError), which gives an execution-success rate comparable to the
one we report on RoboLog-QA.
"""
from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile
import time

import pandas as pd

from ..llm import LLM, extract_code

SYSTEM = ("You are an expert Python data scientist. Complete the code for the problem. "
          "Return only the missing solution code in one ```python block. Do not repeat the "
          "problem setup unless needed, and store the answer in the variable named in the problem.")


def load_ds1000(library: str = "Pandas", n: int | None = 100, seed: int = 0):
    from datasets import load_dataset
    ds = list(load_dataset("xlangai/DS-1000")["test"])
    probs = [p for p in ds if str((p.get("metadata") or {}).get("library", "")).lower() == library.lower()]
    if n and n < len(probs):
        probs = random.Random(seed).sample(probs, n)
    return probs


def postprocess(text: str) -> str:
    code = extract_code(text, "python")
    code = code.split("</code>")[0].replace("<code>", "")
    code = code.split("\nEND SOLUTION")[0]
    return code.strip("\n")


def run_tests(problem: dict, code: str, timeout: int = 60) -> tuple[str, str]:
    """Returns (status, detail): status in {'pass', 'wrong', 'exec_error', 'timeout'}."""
    ctx = problem["code_context"]
    program = (ctx + "\n" + f"code = {code!r}\n" + "test_execution(code)\n"
               + ("test_string(code)\n" if "test_string(" in ctx else ""))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        open(path, "w").write(program)
        try:
            p = subprocess.run([sys.executable, path], cwd=d, capture_output=True, text=True,
                               timeout=timeout, env={**os.environ, "MPLBACKEND": "Agg"})
        except subprocess.TimeoutExpired:
            return "timeout", ""
    if p.returncode == 0:
        return "pass", ""
    err = p.stderr.strip().splitlines()[-1] if p.stderr.strip() else ""
    return ("wrong" if "AssertionError" in p.stderr else "exec_error"), err[:300]


def evaluate_ds1000(llm: LLM, problems: list[dict], check_reference: bool = True,
                    verbose: bool = True) -> pd.DataFrame:
    rows = []
    for i, p in enumerate(problems):
        pid = (p.get("metadata") or {}).get("problem_id", i)
        ref_status = run_tests(p, p["reference_code"])[0] if check_reference and "reference_code" in p else "n/a"
        t0 = time.time()
        r = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p["prompt"]}])
        code = postprocess(r.text)
        status, detail = run_tests(p, code)
        rows.append({"problem_id": pid, "perturbation": (p.get("metadata") or {}).get("perturbation_type", ""),
                     "status": status, "passed": status == "pass",
                     "executed": status in ("pass", "wrong"), "reference_ok": ref_status in ("pass", "n/a"),
                     "latency": time.time() - t0, "detail": detail})
        if verbose and (i + 1) % 10 == 0:
            df = pd.DataFrame(rows)
            print(f"[ds1000] {i + 1}/{len(problems)} pass@1={df.passed.mean():.3f}")
    return pd.DataFrame(rows)


def summarize_ds1000(df: pd.DataFrame) -> dict:
    solvable = df[df.reference_ok]
    return {"n": len(df), "pass@1": df.passed.mean(), "exec_success_rate": df.executed.mean(),
            "n_solvable_in_env": len(solvable),
            "pass@1_solvable": solvable.passed.mean() if len(solvable) else float("nan")}
