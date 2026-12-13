"""Answer normalisation and matching for execution-based evaluation."""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

REL_TOL = 5e-3   # 0.5 % relative
ABS_TOL = 1e-3


def unwrap(x):
    """Reduce DataFrame/Series/array/list of one element to a Python scalar."""
    if isinstance(x, pd.DataFrame):
        if x.shape == (1, 1):
            x = x.iat[0, 0]
        elif x.shape[0] == 1 and "result" in x.columns:
            x = x["result"].iat[0]
        elif x.shape[1] == 1:
            x = x.iloc[:, 0]
    if isinstance(x, pd.Series) and len(x) == 1:
        x = x.iloc[0]
    if isinstance(x, (list, tuple, np.ndarray)) and len(x) == 1:
        x = x[0]
    if isinstance(x, dict) and len(x) == 1:
        x = next(iter(x.values()))
    if isinstance(x, np.generic):
        x = x.item()
    return x


def _to_float(x):
    if isinstance(x, bool):
        return float(x)
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        m = re.search(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", x.replace(",", ""))
        if m:
            return float(m.group(0))
    return None


def _norm_entity(x) -> str:
    s = str(x).strip().lower().strip("'\" .")
    s = re.sub(r"^(engine|unit|episode|joint|sensor)\s*#?\s*", "", s)
    m = re.fullmatch(r"j(?:oint)?\s*_?(\d)", s)
    if m:
        return f"j{m.group(1)}"
    m = re.fullmatch(r"s(?:ensor)?\s*_?(\d+)", s)
    if m:
        return f"s_{m.group(1)}"
    f = _to_float(s) if re.fullmatch(r"-?\d+(\.0+)?", s) else None
    if f is not None:
        return str(int(f))
    return s


def answers_match(pred, gold, answer_type: str = "number") -> bool:
    pred = unwrap(pred)
    if pred is None:
        return False
    if answer_type == "number":
        p, g = _to_float(pred), _to_float(gold)
        if p is None or g is None or math.isnan(p):
            return False
        return abs(p - g) <= max(ABS_TOL, REL_TOL * abs(g))
    p, g = _norm_entity(pred), _norm_entity(gold)
    if p == g:
        return True
    # "3" vs "j3" / "s_3": same id with or without the prefix
    strip = lambda z: re.sub(r"^(j|s_)", "", z)
    return strip(p) == strip(g) and (p.isdigit() or g.isdigit())
