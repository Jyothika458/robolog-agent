"""Anomaly detection on multivariate robot logs + natural-language anomaly explanation.

Detectors (all return a per-row, per-joint anomaly score DataFrame):
* ``residual_zscore``   - robust z-score of physics-informed residuals (inverse dynamics,
                          motor-constant, detrended temperature)
* ``isolation_forest``  - multivariate IsolationForest per joint
* ``ChronosDetector``   - time-series foundation model (Amazon Chronos-Bolt, zero-shot):
                          score = |x - forecast median| / forecast 80% interval width

``detect_events`` turns scores into contiguous events, ``event_evidence`` summarises what
changed, and ``AnomalyExplainer`` asks the LLM (with RAG over failure-mode signatures)
for a structured diagnosis: likely cause, evidence, recommended action.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data.robot_sim import ANOMALY_TYPES, JOINTS
from .llm import LLM
from .rag import Retriever

DET_SIGNALS = ["torque", "current", "temp", "pos_err"]


# ---------------------------------------------------------------------------- detectors
def _robust_z(x: pd.Series, groups: pd.Series | None = None) -> pd.Series:
    if groups is None:
        med = x.median()
        mad = (x - med).abs().median()
    else:
        med = x.groupby(groups).transform("median")
        mad = (x - med).abs().groupby(groups).transform("median")
    return (x - med) / (1.4826 * mad + 1e-6)


def _residuals(logs: pd.DataFrame, j: str) -> dict[str, pd.Series]:
    """Physics-informed residuals for one joint.

    torque  : residual of a robust linear inverse-dynamics model
              tau ~ a*acc + b*cos(q) + c*payload*cos(q) + d*vel + e
    current : residual of current ~ k*torque (motor torque constant)
    temp    : deviation from a slow (10-minute) rolling median, removing warm-up drift
    pos_err : raw tracking error
    """
    from sklearn.linear_model import HuberRegressor
    q = np.radians(logs[f"{j}_pos"])
    vel = logs[f"{j}_vel"]
    acc = vel.groupby(logs["episode"]).transform(lambda v: pd.Series(np.gradient(v.to_numpy()), v.index))
    X = np.column_stack([acc, np.cos(q), logs["payload_kg"] * np.cos(q), vel])
    tau = logs[f"{j}_torque"].to_numpy()
    sub = np.arange(0, len(X), 3)  # subsample for speed
    m = HuberRegressor(max_iter=500).fit(X[sub], tau[sub])
    r_tau = pd.Series(tau - m.predict(X), index=logs.index)
    cur = logs[f"{j}_current"].to_numpy()
    k = HuberRegressor().fit(tau[sub, None], cur[sub])
    r_cur = pd.Series(cur - k.predict(tau[:, None]), index=logs.index)
    temp = logs[f"{j}_temp"]
    r_temp = temp - temp.rolling(601, center=True, min_periods=1).median()
    return {"torque": r_tau, "current": r_cur, "temp": r_temp, "pos_err": logs[f"{j}_pos_err"]}


def residual_zscore(logs: pd.DataFrame, joints=JOINTS, signals=DET_SIGNALS) -> pd.DataFrame:
    """Per joint: max |robust z| of its physics-informed residuals (higher = more anomalous)."""
    out = pd.DataFrame(index=logs.index)
    for j in joints:
        res = _residuals(logs, j)
        zs = [_robust_z(res[s]).abs() for s in signals]
        out[j] = pd.concat(zs, axis=1).max(axis=1)
    return out


def isolation_forest(logs: pd.DataFrame, joints=JOINTS, seed: int = 0) -> pd.DataFrame:
    """IsolationForest per joint on standardised signals + phase one-hot. Score ~ z-like scale."""
    from sklearn.ensemble import IsolationForest
    out = pd.DataFrame(index=logs.index)
    phase = pd.get_dummies(logs["task"], dtype=float)
    for j in joints:
        X = logs[[f"{j}_{s}" for s in ["vel", "torque", "current", "temp", "pos_err"]]].copy()
        X[f"{j}_torque"] = X[f"{j}_torque"].abs()
        X[f"{j}_current"] = X[f"{j}_current"].abs()
        X = (X - X.median()) / (X.std() + 1e-9)
        X = pd.concat([X, phase], axis=1).to_numpy()
        clf = IsolationForest(n_estimators=200, contamination="auto", random_state=seed).fit(X)
        out[j] = -clf.score_samples(X)          # higher = more anomalous
    return out


class ChronosDetector:
    """Zero-shot forecast-residual detector built on a time-series foundation model."""

    def __init__(self, model_id: str = "amazon/chronos-bolt-small", device: str | None = None,
                 context: int = 64, horizon: int = 8, batch_size: int = 256):
        import torch
        from chronos import BaseChronosPipeline
        self.torch = torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pipe = BaseChronosPipeline.from_pretrained(model_id, device_map=device)
        self.context, self.horizon, self.batch_size = context, horizon, batch_size

    def forecast(self, series, horizon: int | None = None, quantiles=(0.1, 0.5, 0.9)) -> pd.DataFrame:
        """Forecast the next ``horizon`` points of a 1-D series. Returns quantile columns."""
        horizon = horizon or self.horizon
        x = self.torch.tensor(np.asarray(series, dtype=np.float32))
        q, _ = self.pipe.predict_quantiles(x, prediction_length=horizon, quantile_levels=list(quantiles))
        return pd.DataFrame(q[0].numpy(), columns=[f"q{int(v * 100)}" for v in quantiles])

    def score_series(self, x: np.ndarray, episode: np.ndarray) -> np.ndarray:
        """Rolling multi-step forecasts within each episode; returns a residual score per point."""
        x = np.asarray(x, dtype=np.float32)
        score = np.zeros(len(x), dtype=np.float32)
        windows = []  # (target_start, context array)
        for ep in np.unique(episode):
            idx = np.where(episode == ep)[0]
            for t in range(self.context, len(idx), self.horizon):
                windows.append((idx[t], x[idx[t - self.context]: idx[t]]))
        for b in range(0, len(windows), self.batch_size):
            chunk = windows[b: b + self.batch_size]
            ctx = self.torch.tensor(np.stack([c for _, c in chunk]))
            q, _ = self.pipe.predict_quantiles(ctx, prediction_length=self.horizon,
                                               quantile_levels=[0.1, 0.5, 0.9])
            q = q.numpy()
            for (start, _), qq in zip(chunk, q):
                end = min(start + self.horizon, len(x))
                n = end - start
                width = np.maximum(qq[:n, 2] - qq[:n, 0], 1e-3 + 0.05 * np.abs(qq[:n, 1]))
                score[start:end] = np.abs(x[start:end] - qq[:n, 1]) / width
        return score

    def detect(self, logs: pd.DataFrame, joints=JOINTS, signals=DET_SIGNALS) -> pd.DataFrame:
        out = pd.DataFrame(index=logs.index)
        ep = logs["episode"].to_numpy()
        for j in joints:
            per = [self.score_series(logs[f"{j}_{s}"].to_numpy(), ep) for s in signals]
            dead = ((logs[f"{j}_current"] == 0) & (logs[f"{j}_torque"].abs() > 1e-3)).to_numpy()
            out[j] = np.where(dead, 50.0, np.max(per, axis=0))
        return out


# ---------------------------------------------------------------------------- events
def detect_events(logs: pd.DataFrame, scores: pd.DataFrame, threshold: float | None = None,
                  quantile: float = 0.995, min_len: int = 2, merge_gap: int = 5) -> pd.DataFrame:
    """Group above-threshold points into events per (episode, joint).

    If ``threshold`` is None it is set to the ``quantile`` of all scores, which makes
    detectors with different score scales comparable at the same alarm budget.
    """
    if threshold is None:
        threshold = float(np.nanquantile(scores.to_numpy(), quantile))
    rows = []
    for j in scores.columns:
        flag = scores[j].to_numpy() > threshold
        for ep, idx in logs.groupby("episode").indices.items():
            f = flag[idx]
            if not f.any():
                continue
            pos = np.where(f)[0]
            segs, s0, prev = [], pos[0], pos[0]
            for p in pos[1:]:
                if p - prev > merge_gap:
                    segs.append((s0, prev))
                    s0 = p
                prev = p
            segs.append((s0, prev))
            for a, b in segs:
                if b - a + 1 >= min_len:
                    rows.append({"episode": int(ep), "joint": j,
                                 "start_step": int(logs["step"].iat[idx[a]]),
                                 "end_step": int(logs["step"].iat[idx[b]]),
                                 "peak_score": float(scores[j].iloc[idx[a]: idx[b] + 1].max())})
    ev = pd.DataFrame(rows, columns=["episode", "joint", "start_step", "end_step", "peak_score"])
    ev = ev.sort_values(["episode", "start_step"]).reset_index(drop=True)
    ev.insert(0, "event_id", [f"E{i + 1:03d}" for i in range(len(ev))])
    return ev


def match_events(pred: pd.DataFrame, truth: pd.DataFrame, tol: int = 5) -> dict:
    """Event-level precision/recall/F1: a match needs same episode+joint and overlapping time."""
    def overlaps(p, t):
        return (p.episode == t.episode and p.joint == t.joint and
                p.start_step <= t.end_step + tol and p.end_step >= t.start_step - tol)
    tp_pred = sum(any(overlaps(p, t) for t in truth.itertuples()) for p in pred.itertuples())
    hit = [any(overlaps(p, t) for p in pred.itertuples()) for t in truth.itertuples()]
    prec = tp_pred / len(pred) if len(pred) else 0.0
    rec = sum(hit) / len(truth) if len(truth) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    by_type = truth.assign(hit=hit).groupby("type")["hit"].mean().to_dict()
    return {"precision": prec, "recall": rec, "f1": f1, "n_pred": len(pred), "n_true": len(truth),
            "recall_by_type": by_type}


# ---------------------------------------------------------------------------- evidence
def event_evidence(logs: pd.DataFrame, episode: int, joint: str, start_step: int, end_step: int,
                   pad: int = 30) -> dict:
    """Numerical summary of what the joint's signals did during the event vs. their baseline."""
    ep = logs[logs["episode"] == episode]
    win = ep[(ep["step"] >= start_step) & (ep["step"] <= end_step)]
    # mechanical baseline: same steps (same motion phase) in up to 3 neighbouring episodes
    near = logs[(logs["episode"] != episode) & (logs["episode"] - episode).abs().le(3)
                & logs["step"].between(start_step, end_step)]
    # thermal baseline: the joint's temperature in the 2 minutes before the event
    t0 = win.index.min()
    before = logs.loc[max(0, t0 - 120): t0 - 1] if t0 > 0 else near
    sig = {}
    for s in ["torque", "current", "temp", "pos_err", "vel"]:
        col = f"{joint}_{s}"
        base = before if s == "temp" else near
        w = win[col].abs() if s in ("torque", "current", "vel") else win[col]
        b = base[col].abs() if s in ("torque", "current", "vel") else base[col]
        floor = {"temp": 0.5, "pos_err": 0.01, "vel": 0.1}.get(s, 0.1)
        bsd = max(float(b.std() if len(b) > 1 else 0.0), floor)
        sig[s] = {
            "delta_mean": round(float(w.mean() - b.mean()), 3),
            "event_mean": round(float(w.mean()), 3), "baseline_mean": round(float(b.mean()), 3),
            "event_max": round(float(w.max()), 3), "baseline_max": round(float(b.max()), 3),
            "shift_in_baseline_sd": round(float((w.mean() - b.mean()) / bsd), 2),
            "event_sd": round(float(w.std() if len(w) > 1 else 0.0), 3), "baseline_sd": round(bsd, 3),
            "frac_exact_zero": round(float((win[col] == 0).mean()), 2),
        }
        if len(w) > 3:
            sig[s]["trend_per_s"] = round(float(np.polyfit(np.arange(len(w)), w.to_numpy(), 1)[0]), 4)
    units = {"torque": "Nm (abs)", "current": "A (abs)", "temp": "degC", "pos_err": "deg", "vel": "deg/s (abs)"}
    return {"units": units, "episode": int(episode), "joint": joint, "start_step": int(start_step),
            "end_step": int(end_step), "duration_s": int(end_step - start_step + 1),
            "task_phases": win["task"].value_counts().to_dict(),
            "payload_kg": round(float(win["payload_kg"].max()), 2), "signals": sig}


# ---------------------------------------------------------------------------- explanation
EXPLAIN_SYSTEM = """You are a robotics reliability engineer. You receive numerical evidence about an anomaly
detected on one joint of a 6-axis robot arm and explain it to a maintenance technician.
Choose the most likely cause from this list: {labels}.
Reply ONLY with a JSON object with keys:
  "likely_cause"        (one label from the list),
  "confidence"          ("low" | "medium" | "high"),
  "explanation"         (2-4 sentences in plain language that cite the numbers),
  "key_evidence"        (list of short strings),
  "recommended_action"  (1-2 sentences)."""


@dataclass
class Explanation:
    likely_cause: str
    confidence: str
    explanation: str
    key_evidence: list
    recommended_action: str
    raw: str = ""
    retrieved: list | None = None
    usage: object = None          # LLMResponse of the call (latency, tokens, cache status)
    parse_status: str = ""        # json | recovered | label_scan | failed


class AnomalyExplainer:
    def __init__(self, llm: LLM, retriever: Retriever | None = None, use_rag: bool = True, k: int = 4,
                 max_tokens: int = 700):
        self.llm, self.retriever, self.use_rag, self.k = llm, retriever, use_rag and retriever is not None, k
        self.max_tokens = max_tokens

    def explain(self, evidence: dict) -> Explanation:
        labels = ANOMALY_TYPES + ["normal_operation"]
        user = "Evidence (JSON):\n" + json.dumps(evidence, indent=1)
        ids = []
        if self.use_rag:
            sig = evidence["signals"]
            query = " ".join(f"{s} shift {v['shift_in_baseline_sd']}" for s, v in sig.items())
            query += " failure mode signature fault cause"
            hits = self.retriever.search(query, k=self.k, kinds={"failure"})
            # always give the full failure-mode catalogue (small), ranked by relevance
            fm = [d for d in self.retriever.docs if d.kind == "failure"]
            ranked = [d for d, _ in hits] + [d for d in fm if d not in [h for h, _ in hits]]
            ids = [d.id for d in ranked]
            user = "Failure-mode knowledge base:\n" + "\n\n".join(d.text for d in ranked) + "\n\n" + user
        msgs = [{"role": "system", "content": EXPLAIN_SYSTEM.format(labels=", ".join(labels))},
                {"role": "user", "content": user}]
        resp = self.llm.chat(msgs, max_tokens=self.max_tokens)
        raw = resp.text
        d, status = _parse_json(raw), "json"
        if not d:
            d, status = _recover_fields(raw), "recovered"
        cause = str(d.get("likely_cause", "")).strip().lower().replace(" ", "_")
        if cause not in labels:
            # last resort: the label mentioned FIRST in the text (not the first in list order)
            pos = {l: raw.lower().find(l) for l in labels if l in raw.lower()}
            cause = min(pos, key=pos.get) if pos else "unknown"
            status = "label_scan" if pos else "failed"
        return Explanation(cause, str(d.get("confidence", "")), str(d.get("explanation", raw[:500])),
                           list(d.get("key_evidence", [])), str(d.get("recommended_action", "")), raw, ids,
                           resp, status)


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return {}
    try:
        d = json.loads(m.group(0))
        return d if isinstance(d, dict) else {}
    except json.JSONDecodeError:
        return {}


def _recover_fields(text: str) -> dict:
    """Pull complete string fields out of a truncated/invalid JSON reply (e.g. cut by max_tokens)."""
    out = {}
    for key in ["likely_cause", "confidence", "explanation", "recommended_action"]:
        m = re.search(r'"%s"\s*:\s*"((?:[^"\\]|\\.)*)"' % key, text, flags=re.S)
        if m:
            try:
                out[key] = json.loads(f'"{m.group(1)}"')
            except json.JSONDecodeError:
                out[key] = m.group(1)
    m = re.search(r'"key_evidence"\s*:\s*\[(.*?)\]', text, flags=re.S)
    if m:
        out["key_evidence"] = re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1))
    return out


def plot_event(logs: pd.DataFrame, episode: int, joint: str, start_step: int, end_step: int,
               scores: pd.Series | None = None, path: str | None = None):
    import matplotlib.pyplot as plt
    ep = logs[logs["episode"] == episode]
    sigs = ["torque", "current", "temp", "pos_err"]
    fig, axes = plt.subplots(len(sigs) + (scores is not None), 1, figsize=(9, 7), sharex=True)
    for ax, s in zip(axes, sigs):
        ax.plot(ep["step"], ep[f"{joint}_{s}"], lw=1)
        ax.axvspan(start_step, end_step, color="tab:red", alpha=0.15)
        ax.set_ylabel(s)
    if scores is not None:
        axes[-1].plot(ep["step"], scores.loc[ep.index], color="tab:purple", lw=1)
        axes[-1].set_ylabel("score")
    axes[0].set_title(f"Episode {episode}, joint {joint}: anomaly window {start_step}-{end_step}")
    axes[-1].set_xlabel("step (s)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig
