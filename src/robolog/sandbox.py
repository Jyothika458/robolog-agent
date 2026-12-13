"""Guarded execution of LLM-generated pandas code.

Two layers:
1. Static AST guard - rejects imports of OS/network modules, file I/O, eval/exec and
   dunder attribute access before anything runs.
2. Isolated execution - code runs in a forked child process (copy-on-write view of the
   DataFrames, so the agent cannot corrupt the parent's data) with a hard timeout.
   Where fork is unavailable (Windows/macOS spawn) or CUDA is already initialised,
   it falls back to a thread with a timeout on defensive copies.
"""
from __future__ import annotations

import ast
import contextlib
import io
import multiprocessing as mp
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BANNED_MODULES = {"os", "sys", "subprocess", "shutil", "socket", "requests", "urllib", "http",
                  "pathlib", "importlib", "ctypes", "pickle", "multiprocessing", "threading",
                  "ftplib", "builtins", "glob", "signal", "asyncio", "inspect", "gc", "io"}
BANNED_CALLS = {"exec", "eval", "compile", "open", "__import__", "input", "globals", "locals",
                "vars", "setattr", "delattr", "breakpoint", "exit", "quit", "memoryview"}
BANNED_ATTRS = {"to_csv", "to_pickle", "to_parquet", "to_excel", "to_sql", "to_hdf", "read_csv",
                "read_pickle", "read_sql", "system", "popen"}


@dataclass
class ExecResult:
    ok: bool
    result: Any = None
    stdout: str = ""
    error: str = ""
    figures: list[str] = field(default_factory=list)
    runtime: float = 0.0


def check_code(code: str) -> list[str]:
    """Return a list of policy violations (empty list = allowed)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"SyntaxError: {e}"]
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad += [f"import {a.name}" for a in node.names if a.name.split(".")[0] in BANNED_MODULES]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in BANNED_MODULES:
                bad.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            bad.append(f"call {node.func.id}()")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                bad.append(f"dunder attribute .{node.attr}")
            elif node.attr in BANNED_ATTRS:
                bad.append(f"attribute .{node.attr}")
    return bad


def _jsonable(x):
    """Make results picklable/printable and small enough to ship back."""
    if isinstance(x, (pd.DataFrame, pd.Series)):
        return x.head(5000)
    if isinstance(x, np.generic):
        return x.item()
    return x


def _run(code: str, namespace: dict, fig_dir: str) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.close("all")
    buf = io.StringIO()
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<agent>", "exec"), namespace)
        res = namespace.get("result", None)
        figs = []
        for i, num in enumerate(plt.get_fignums()):
            p = str(Path(fig_dir) / f"fig_{int(time.time()*1e6)}_{i}.png")
            plt.figure(num).savefig(p, dpi=110, bbox_inches="tight")
            figs.append(p)
        plt.close("all")
        if res is None and not figs:
            return {"ok": False, "error": "NameError: the code did not assign a value to `result`.",
                    "stdout": buf.getvalue()[-2000:], "runtime": time.time() - t0}
        return {"ok": True, "result": _jsonable(res), "stdout": buf.getvalue()[-2000:],
                "figures": figs, "runtime": time.time() - t0}
    except Exception as e:
        tb = traceback.format_exc().splitlines()
        tb = [l for l in tb if "sandbox.py" not in l][-8:]
        return {"ok": False, "error": f"{type(e).__name__}: {e}\n" + "\n".join(tb),
                "stdout": buf.getvalue()[-2000:], "runtime": time.time() - t0}


def _child(code, namespace, fig_dir, conn):
    try:
        out = _run(code, namespace, fig_dir)
        try:
            conn.send(out)
        except Exception as e:  # unpicklable result
            out["result"] = repr(out.get("result"))[:5000]
            conn.send(out)
    finally:
        conn.close()


def _cuda_initialised() -> bool:
    torch = sys.modules.get("torch")
    try:
        return bool(torch and torch.cuda.is_initialized())
    except Exception:
        return False


class Sandbox:
    def __init__(self, tables: dict[str, pd.DataFrame], helpers: dict | None = None,
                 timeout: float = 30.0, mode: str = "auto"):
        self.tables = tables
        self.helpers = helpers or {}
        self.timeout = timeout
        self.mode = mode
        self.fig_dir = tempfile.mkdtemp(prefix="robolog_figs_")

    def _namespace(self, copy: bool) -> dict:
        ns = {"pd": pd, "np": np}
        for k, v in self.tables.items():
            ns[k] = v.copy() if copy else v
        ns.update(self.helpers)
        return ns

    def _use_fork(self) -> bool:
        if self.mode == "inprocess":
            return False
        return "fork" in mp.get_all_start_methods() and not _cuda_initialised()

    def run(self, code: str) -> ExecResult:
        violations = check_code(code)
        if violations:
            return ExecResult(False, error="PolicyViolation: " + "; ".join(violations))
        if self._use_fork():
            ctx = mp.get_context("fork")
            recv, send = ctx.Pipe(duplex=False)
            p = ctx.Process(target=_child, args=(code, self._namespace(False), self.fig_dir, send),
                            daemon=True)
            with warnings_suppressed():
                p.start()
            send.close()
            if recv.poll(self.timeout):
                try:
                    out = recv.recv()
                except EOFError:
                    out = {"ok": False, "error": "RuntimeError: execution process crashed."}
            else:
                p.kill()
                out = {"ok": False, "error": f"TimeoutError: code ran longer than {self.timeout}s."}
            p.join(2)
        else:
            box = {}
            th = threading.Thread(target=lambda: box.update(_run(code, self._namespace(True), self.fig_dir)),
                                  daemon=True)
            th.start()
            th.join(self.timeout)
            out = box or {"ok": False, "error": f"TimeoutError: code ran longer than {self.timeout}s."}
        return ExecResult(out.get("ok", False), out.get("result"), out.get("stdout", ""),
                          out.get("error", ""), out.get("figures", []), out.get("runtime", 0.0))


@contextlib.contextmanager
def warnings_suppressed():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        yield
