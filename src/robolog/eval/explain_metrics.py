"""Rule-based scoring of natural-language fault explanations (no LLM judge, no human ratings).

The protocol is fixed in docs/EXPLANATION_EVAL_PROTOCOL.md *before* results are inspected.
All metrics are computed deterministically from the stored explainer output and the
numerical evidence that was given to the model.

Metrics per explanation
-----------------------
fault_correct      likely_cause == injected fault type (exact label)
signal_recall      fraction of the fault type's primary signals (defined from the simulator's
                   fault-injection code, see PRIMARY_SIGNALS) that the explanation mentions
n_numbers          numeric values cited in explanation + key_evidence
n_grounded         of those, values that match a number in the evidence JSON (allowing for
                   rounding, absolute values, and event/baseline ratios of one signal)
grounding_rate     n_grounded / n_numbers  (NaN if no numbers are cited)
unsupported_numbers  n_numbers - n_grounded (proxy for unsupported quantitative claims)
completeness       share of 5 required elements present: valid label, confidence level,
                   >= 1 grounded number, non-empty key evidence, non-empty recommended action
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

# Signals whose behaviour the simulator changes for each fault (robolog/data/robot_sim.py).
#   collision      : torque spike (current follows torque via the motor constant) + large pos_err
#   bearing_wear   : friction torque ramp -> current follows torque
#   overheating    : temperature rise with normal current
#   sensor_dropout : current sensor reads exactly 0 A
#   encoder_noise  : noisy position / velocity and position error
PRIMARY_SIGNALS = {
    "collision": ["torque", "pos_err"],
    "bearing_wear": ["torque", "current"],
    "overheating": ["temp"],
    "sensor_dropout": ["current"],
    "encoder_noise": ["pos_err"],
}

SIGNAL_PATTERNS = {
    "torque": r"torque",
    "current": r"\bcurrent\b|\bamper",
    "temp": r"temperat|thermal|\bheat|overheat|°\s?c\b|degc|\bcooling",
    "pos_err": r"pos(?:ition)?[_ ]?err|tracking error|position error|tracking",
    "vel": r"veloc|\bvel\b|speed",
}

CONFIDENCE_LEVELS = {"low", "medium", "high"}
_NUM = re.compile(r"(?<![\d.])-?\d+(?:\.\d+)?")


def mentioned_signals(text: str) -> set[str]:
    t = text.lower()
    return {s for s, p in SIGNAL_PATTERNS.items() if re.search(p, t)}


def _numbers(text: str) -> list[float]:
    out = []
    for m in _NUM.finditer(text):
        tok = m.group(0)
        # skip identifiers such as joint/episode/fault ids glued to letters (j4, s_11, E003)
        start = m.start()
        if start > 0 and text[start - 1] in "jJsSeEfF_#":
            continue
        try:
            out.append((float(tok), len(tok.split(".")[1]) if "." in tok else 0))
        except ValueError:
            pass
    return out


def _evidence_values(evd: dict) -> list[float]:
    vals = []

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        elif isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x):
            vals.append(float(x))
    walk(evd)
    # derived quantities a careful reader may legitimately quote
    for s, d in (evd.get("signals") or {}).items():
        for a, b in [("event_mean", "baseline_mean"), ("event_max", "baseline_max")]:
            if a in d and b in d:
                vals.append(d[a] - d[b])
                if d[b]:
                    vals.append(d[a] / d[b])          # "x times the baseline"
                    vals.append(100 * (d[a] - d[b]) / abs(d[b]))  # percent change
        if "frac_exact_zero" in d:
            vals.append(100 * d["frac_exact_zero"])  # "100% of samples"
    return vals + [abs(v) for v in vals]


def _grounded(x: float, decimals: int, ev: list[float]) -> bool:
    half_ulp = 0.5 * 10 ** (-decimals) + 1e-9
    for v in ev:
        if abs(x - v) <= half_ulp or abs(x - v) <= 0.01 * abs(v):
            return True
    return False


def score_explanation(rec: dict) -> dict:
    evd = rec.get("evidence") or {}
    key_ev = rec.get("key_evidence") or []
    if isinstance(key_ev, str):
        key_ev = [key_ev]
    text = f"{rec.get('explanation', '')}\n" + "\n".join(map(str, key_ev))
    primary = PRIMARY_SIGNALS.get(rec.get("true_type"), [])
    ment = mentioned_signals(text)
    nums = _numbers(text)
    ev = _evidence_values(evd)
    grounded = [x for x, d in nums if _grounded(x, d, ev)]
    labels_ok = rec.get("parse_status") in {"json", "recovered"} and rec.get("pred_type") not in {
        None, "", "unknown"}
    elements = [labels_ok,
                str(rec.get("confidence", "")).lower() in CONFIDENCE_LEVELS,
                len(grounded) > 0,
                len(key_ev) > 0,
                bool(str(rec.get("action", "")).strip())]
    return {"fault_correct": bool(rec.get("pred_type") == rec.get("true_type")),
            "signal_recall": (sum(s in ment for s in primary) / len(primary)) if primary else np.nan,
            "signals_mentioned": ",".join(sorted(ment)),
            "n_numbers": len(nums), "n_grounded": len(grounded),
            "grounding_rate": (len(grounded) / len(nums)) if nums else np.nan,
            "unsupported_numbers": len(nums) - len(grounded),
            "completeness": sum(elements) / len(elements)}


def score_all(records: pd.DataFrame) -> pd.DataFrame:
    scored = records.apply(lambda r: pd.Series(score_explanation(r.to_dict())), axis=1)
    keep = ["provider", "model", "condition", "event_id", "true_type", "pred_type", "confidence",
            "parse_status", "finish_reason", "latency", "api_time", "total_tokens", "reasoning_tokens"]
    return pd.concat([records[[c for c in keep if c in records]], scored], axis=1)


def summarize_explanations(scored: pd.DataFrame) -> pd.DataFrame:
    g = scored.groupby(["provider", "model", "condition"])
    return pd.DataFrame({
        "n": g.size(),
        "fault_accuracy": g.fault_correct.mean(),
        "mean_signal_recall": g.signal_recall.mean(),
        "mean_grounding_rate": g.grounding_rate.mean(),
        "total_numbers_cited": g.n_numbers.sum(),
        "total_unsupported_numbers": g.unsupported_numbers.sum(),
        "mean_completeness": g.completeness.mean(),
        "parse_failures": g.parse_status.apply(lambda s: int((~s.isin(["json"])).sum())),
        "truncated_outputs": g.finish_reason.apply(lambda s: int((s == "length").sum()))
        if "finish_reason" in scored else np.nan,
        "mean_latency_s": g.latency.mean(), "median_latency_s": g.latency.median(),
        "mean_total_tokens": g.total_tokens.mean(),
    }).reset_index()
