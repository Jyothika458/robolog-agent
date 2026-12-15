"""Natural-language analytics agents: question -> (RAG context) -> code -> guarded execution
-> self-repair on error -> answer.

``PandasAgent`` writes pandas code; ``SQLAgent`` writes DuckDB SQL. Both expose
``ask(question) -> AgentTrace`` and share the same configuration knobs, which are the
ablation axes used in the paper:

* ``use_rag``      - retrieve sensor semantics, idioms and few-shot exemplars
* ``max_repairs``  - number of error-feedback repair rounds (0 = single shot)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .llm import LLM, extract_code
from .rag import Retriever, compact_schema
from .sandbox import ExecResult, Sandbox

PANDAS_SYSTEM = """You are an expert data analyst agent for industrial sensor logs (robot arms and turbofan engines).
You answer the user's question by writing Python code with pandas/numpy.

Rules:
- These pandas DataFrames are already loaded in memory: {tables}. Never read or write files.
- Do not import os, sys, subprocess or any network library. pandas is `pd`, numpy is `np`; matplotlib is allowed for plots.
- Assign the final answer to a variable named `result`.
  * numeric questions -> a plain Python int/float (do not round unless asked)
  * "which engine/unit/episode" -> the integer id; "which joint" -> the joint name string like 'j3'; "which sensor" -> the column name like 's_11'
  * list questions -> a Python list; tabular questions -> a small DataFrame
- Respond with exactly one ```python code block and nothing else."""

SQL_SYSTEM = """You are an expert data analyst agent for industrial sensor logs (robot arms and turbofan engines).
You answer the user's question by writing one DuckDB SQL query.

Rules:
- Tables available: {tables}. Only SELECT / WITH queries are allowed.
- For a single answer, return exactly one row and one column aliased `result`.
  * "which engine/unit/episode" -> the integer id; "which joint" -> the joint name string like 'j3'; "which sensor" -> the column name like 's_11'
- Respond with exactly one ```sql code block and nothing else."""

ANSWER_SYSTEM = ("You turn a computed analysis result into a short, precise answer (1-3 sentences) for "
                 "an engineer. Quote the numbers from the result; do not invent values.")


@dataclass
class Attempt:
    code: str
    ok: bool
    error: str = ""


@dataclass
class AgentTrace:
    question: str
    ok: bool = False
    result: Any = None
    code: str = ""
    answer: str = ""
    attempts: list[Attempt] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    figures: list[str] = field(default_factory=list)
    stdout: str = ""
    latency: float = 0.0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # accounting added for the resumable evaluation (does not change agent behaviour)
    total_tokens: int = 0
    reasoning_tokens: int = 0
    api_time: float = 0.0
    wait_time: float = 0.0
    exec_time: float = 0.0
    requests: int = 0
    retries: int = 0
    cache_hits: int = 0

    def add_usage(self, r) -> None:
        self.llm_calls += 1
        self.prompt_tokens += r.prompt_tokens
        self.completion_tokens += r.completion_tokens
        self.total_tokens += r.total_tokens or (r.prompt_tokens + r.completion_tokens)
        self.reasoning_tokens += r.reasoning_tokens
        self.api_time += r.api_time
        self.wait_time += r.wait_time
        self.requests += r.requests
        self.retries += r.retries
        self.cache_hits += int(r.cached)

    @property
    def n_attempts(self) -> int:
        return len(self.attempts)

    def summary(self) -> str:
        res = self.result
        if isinstance(res, (pd.DataFrame, pd.Series)):
            res = res.head(20).to_string()
        lines = [f"Q: {self.question}", f"status: {'OK' if self.ok else 'FAILED'} "
                 f"after {self.n_attempts} attempt(s), {self.latency:.1f}s",
                 "--- code ---", self.code, "--- result ---", str(res)]
        if self.answer:
            lines += ["--- answer ---", self.answer]
        if not self.ok and self.attempts:
            lines += ["--- last error ---", self.attempts[-1].error]
        return "\n".join(lines)


class _BaseAgent:
    lang = "python"
    system_template = PANDAS_SYSTEM

    def __init__(self, llm: LLM, tables: dict[str, pd.DataFrame], retriever: Retriever | None = None,
                 use_rag: bool = True, max_repairs: int = 2, k_docs: int = 4, k_examples: int = 3,
                 helpers: dict | None = None, timeout: float = 30.0):
        self.llm = llm
        self.tables = tables
        self.retriever = retriever
        self.use_rag = use_rag and retriever is not None
        self.max_repairs = max_repairs
        self.k_docs = k_docs
        self.k_examples = k_examples
        self.helpers = helpers or {}
        self.timeout = timeout
        self.schema = compact_schema(tables)

    # ---- prompt construction ------------------------------------------------
    def _context(self, question: str) -> tuple[str, list[str]]:
        if not self.use_rag:
            return "", []
        docs = self.retriever.search(question, k=self.k_docs, kinds={"schema", "idiom", "profile", "failure"})
        exs = self.retriever.search(question, k=self.k_examples, kinds={"example"})
        parts, ids = ["Relevant domain knowledge:"], []
        for d, _ in docs:
            parts.append(d.text)
            ids.append(d.id)
        if exs:
            key = "pandas" if self.lang == "python" else "sql"
            parts.append("Worked examples:")
            for d, _ in exs:
                parts.append(f"Question: {d.meta['question']}\n```{self.lang}\n{d.meta[key]}\n```")
                ids.append(d.id)
        return "\n\n".join(parts), ids

    def _messages(self, question: str, context: str) -> list[dict]:
        sys_msg = self.system_template.format(tables=", ".join(f"`{t}`" for t in self.tables))
        if self.helpers and self.lang == "python":
            sys_msg += "\nHelper functions available: " + "; ".join(
                f"{k}{getattr(v, '__doc__', '') and ' - ' + v.__doc__.strip().splitlines()[0]}"
                for k, v in self.helpers.items())
        user = f"Schema:\n{self.schema}\n\n"
        if context:
            user += context + "\n\n"
        user += f"Question: {question}"
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]

    def _repair_messages(self, msgs, code, error) -> list[dict]:
        return msgs + [
            {"role": "assistant", "content": f"```{self.lang}\n{code}\n```"},
            {"role": "user", "content": f"Executing this code failed:\n{error[-1500:]}\n\n"
                                        f"Fix the problem and return the complete corrected code in one "
                                        f"```{self.lang} block."}]

    # ---- execution -------------------------------------------------------------
    def _execute(self, code: str) -> ExecResult:  # pragma: no cover
        raise NotImplementedError

    def ask(self, question: str, explain: bool = False) -> AgentTrace:
        t0 = time.time()
        tr = AgentTrace(question)
        context, tr.retrieved = self._context(question)
        msgs = self._messages(question, context)
        code, res = "", None
        for attempt in range(self.max_repairs + 1):
            r = self.llm.chat(msgs if attempt == 0 else self._repair_messages(msgs, code, res.error))
            tr.add_usage(r)
            code = extract_code(r.text, self.lang)
            t_exec = time.time()
            res = self._execute(code)
            tr.exec_time += time.time() - t_exec
            tr.attempts.append(Attempt(code, res.ok, res.error))
            if res.ok:
                break
        tr.code, tr.ok = code, bool(res and res.ok)
        if tr.ok:
            tr.result, tr.figures, tr.stdout = res.result, res.figures, res.stdout
            if explain:
                tr.answer = self.explain(question, tr)
        tr.latency = time.time() - t0
        return tr

    def explain(self, question: str, tr: AgentTrace) -> str:
        res = tr.result
        if isinstance(res, (pd.DataFrame, pd.Series)):
            res = res.head(30).to_string()
        msgs = [{"role": "system", "content": ANSWER_SYSTEM},
                {"role": "user", "content": f"Question: {question}\nCode:\n{tr.code}\nResult:\n{str(res)[:3000]}"}]
        r = self.llm.chat(msgs, max_tokens=300)
        tr.add_usage(r)
        return r.text.strip()


class PandasAgent(_BaseAgent):
    lang = "python"
    system_template = PANDAS_SYSTEM

    def __init__(self, *a, sandbox_mode: str = "auto", **kw):
        super().__init__(*a, **kw)
        self.sandbox = Sandbox(self.tables, helpers=self.helpers, timeout=self.timeout, mode=sandbox_mode)

    def _execute(self, code: str) -> ExecResult:
        return self.sandbox.run(code)


class SQLAgent(_BaseAgent):
    lang = "sql"
    system_template = SQL_SYSTEM

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        import duckdb
        self.con = duckdb.connect()
        for name, df in self.tables.items():
            self.con.register(name, df)

    def _execute(self, code: str) -> ExecResult:
        sql = code.strip().rstrip(";")
        head = sql.lstrip("( \n").split(None, 1)[0].upper() if sql else ""
        if head not in {"SELECT", "WITH"} or ";" in sql:
            return ExecResult(False, error="PolicyViolation: only a single SELECT/WITH query is allowed.")
        t0 = time.time()
        try:
            df = self.con.execute(sql).df()
        except Exception as e:
            return ExecResult(False, error=f"{type(e).__name__}: {e}", runtime=time.time() - t0)
        if df.shape == (1, 1):
            val = df.iat[0, 0]
            val = val.item() if hasattr(val, "item") else val
        elif df.shape[1] == 1:
            val = df.iloc[:, 0].tolist()
        else:
            val = df
        return ExecResult(True, result=val, runtime=time.time() - t0)
