"""Publication figures (PNG + PDF) from evaluation outputs."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974", "#64B5CD"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 120, "savefig.bbox": "tight"})


def _save(fig, out_dir, name):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    return out / f"{name}.png"


def plot_qa_summary(summary: pd.DataFrame, out_dir="results/figures"):
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    x = np.arange(len(summary))
    w = 0.38
    a = ax.bar(x - w / 2, summary["answer_accuracy"] * 100, w, label="Answer accuracy", color=PALETTE[0])
    b = ax.bar(x + w / 2, summary["exec_success_rate"] * 100, w, label="Execution success", color=PALETTE[1])
    ax.bar_label(a, fmt="%.1f", fontsize=8)
    ax.bar_label(b, fmt="%.1f", fontsize=8)
    ax.set_xticks(x, [c.replace("_", "\n") for c in summary.index], fontsize=8)
    ax.set_ylabel("%")
    ax.set_ylim(0, 108)
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=8)
    return _save(fig, out_dir, "qa_accuracy_exec")


def plot_breakdown(table: pd.DataFrame, out_dir="results/figures", name="qa_by_category"):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    n = table.shape[1]
    w = 0.8 / n
    x = np.arange(len(table))
    for i, c in enumerate(table.columns):
        ax.bar(x + (i - (n - 1) / 2) * w, table[c] * 100, w, label=c, color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(x, table.index, rotation=20, fontsize=8)
    ax.set_ylabel("Answer accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    return _save(fig, out_dir, name)


def plot_latency(df: pd.DataFrame, out_dir="results/figures"):
    conds = list(dict.fromkeys(df.condition))
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.boxplot([df[df.condition == c].latency for c in conds], showfliers=False)
    ax.set_xticks(range(1, len(conds) + 1), [c.replace("_", "\n") for c in conds], fontsize=8)
    ax.set_ylabel("Latency per question (s)")
    return _save(fig, out_dir, "qa_latency")


def plot_detection(det: pd.DataFrame, out_dir="results/figures"):
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for i, (name, g) in enumerate(det.groupby("detector", sort=False)):
        ax.plot(g["quantile"], g["f1"], "o-", label=name, color=PALETTE[i])
    ax.set_xlabel("Alarm threshold (score quantile)")
    ax.set_ylabel("Event-level F1")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, out_dir, "detection_f1")


def plot_confusion(expl: pd.DataFrame, out_dir="results/figures"):
    d = expl[expl.use_rag]
    if d.empty:
        d = expl
    labels = sorted(set(d.true_type) | set(d.pred_type))
    m = pd.crosstab(d.true_type, d.pred_type).reindex(index=sorted(set(d.true_type)), columns=labels, fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.imshow(m.values, cmap="Blues")
    ax.set_xticks(range(len(m.columns)), m.columns, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(m.index)), m.index, fontsize=8)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, m.values[i, j], ha="center", va="center", fontsize=8)
    ax.set_xlabel("Predicted cause")
    ax.set_ylabel("Injected fault")
    return _save(fig, out_dir, "explanation_confusion")
