#!/usr/bin/env python
"""Regenerate every paper/report figure (PNG 300 dpi + vector PDF) from data and recorded results.

Experimental plots are drawn ONLY from files on disk (detection.csv, evaluation checkpoints).
Missing experiments are skipped, and partial ones are titled "preliminary" with their n.

  python scripts/make_figures.py                      # all available figures
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = ROOT / "results" / "figures"
# validated categorical slots (light mode): blue, orange, aqua, yellow; text inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300})
COND_LABEL = {"pandas_zero_shot": "Pandas\nzero-shot", "pandas_rag": "Pandas\n+RAG",
              "pandas_rag_repair": "Pandas\n+RAG+repair", "sql_rag_repair": "SQL\n+RAG+repair"}
COND_ORDER = list(COND_LABEL)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)


# ----------------------------------------------------------------------------- diagrams
def _box(ax, x, y, w, h, text, fc="#ffffff", ec=INK2, bold=False, fs=6.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", wrap=True)


def _arrow(ax, a, b, text="", color=INK2, rad=0.0, fs=6.3, dashed=False, dx=0.0, dy=0.07):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, lw=1.0, color=color,
                                 connectionstyle=f"arc3,rad={rad}", linestyle="--" if dashed else "-"))
    if text:
        ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, text, ha="center", fontsize=fs, color=INK2,
                bbox=dict(fc="white", ec="none", pad=0.6))


def _canvas(w, h, xmax, ymax):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def fig_architecture():
    fig, ax = _canvas(7.2, 4.1, 12, 6.8)
    blue, aqua, org = "#e9f2fc", "#e5f7f3", "#fdeee6"
    _box(ax, 0.1, 5.6, 2.2, 0.9, "Analyst question\n(natural language)", bold=True)
    _box(ax, 0.1, 3.2, 2.2, 1.6, "Sensor logs\nengines: C-MAPSS FD001\nrobot: simulated 6-axis\n(pandas / DuckDB)", fc="#f4f4f4", fs=6.0)
    _box(ax, 2.9, 5.6, 2.4, 0.9, "Dense retriever\nall-MiniLM-L6-v2", fc=blue)
    _box(ax, 2.9, 3.9, 2.4, 1.2, "Knowledge base (42 docs)\nsensor dictionaries, idioms,\nfailure modes, examples,\ntable profiles", fc=blue, fs=6.2)
    _box(ax, 5.9, 5.6, 2.4, 0.9, "Prompt builder\nschema + context +\nfew-shot", fc=blue)
    _box(ax, 8.9, 5.6, 2.9, 0.9, "LLM\nGemini Flash or\nQwen2.5-Coder-7B", bold=True)
    _box(ax, 8.9, 3.9, 2.9, 1.1, "Code: pandas or DuckDB SQL\nAST policy / SELECT-only\nguard", fc=aqua, fs=6.2)
    _box(ax, 5.9, 3.9, 2.4, 1.1, "Execution\n(timeout, data copy)", fc=aqua)
    _box(ax, 5.9, 2.4, 2.4, 0.9, "Answer, code, table,\nfigure, trace", bold=True)
    _arrow(ax, (2.3, 6.05), (2.9, 6.05))
    _arrow(ax, (4.1, 5.1), (4.1, 5.6))
    _arrow(ax, (5.3, 6.05), (5.9, 6.05))
    _arrow(ax, (8.3, 6.05), (8.9, 6.05))
    _arrow(ax, (10.35, 5.6), (10.35, 5.0))
    _arrow(ax, (8.9, 4.45), (8.3, 4.45))
    _arrow(ax, (2.3, 3.5), (5.9, 4.0), rad=0.25)
    _arrow(ax, (7.1, 3.9), (7.1, 3.3), "ok")
    _arrow(ax, (7.6, 5.0), (9.3, 5.6), "error: repair, at most k rounds", color=C[1], rad=-0.3,
           dashed=True, dx=-0.3, dy=-0.3)
    # anomaly path
    ax.add_patch(FancyBboxPatch((0.05, 0.1), 11.85, 1.85, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="none", ec=GRID, lw=1.0, linestyle="--"))
    ax.text(0.25, 1.68, "Anomaly extension", fontsize=8, color=INK2, fontstyle="italic")
    _box(ax, 0.3, 0.35, 2.6, 1.1, "Detectors: residual-z,\nIsolation Forest,\nChronos-Bolt", fc=org)
    _box(ax, 3.5, 0.35, 2.4, 1.1, "Event extraction +\nnumerical evidence", fc=org)
    _box(ax, 6.5, 0.35, 2.4, 1.1, "LLM explainer\n(+ failure-mode RAG)", fc=org)
    _box(ax, 9.5, 0.35, 2.3, 1.1, "Likely cause,\nevidence,\nrecommended action", bold=True, fs=6.2)
    _arrow(ax, (1.2, 3.2), (1.4, 1.45))
    _arrow(ax, (2.9, 0.9), (3.5, 0.9))
    _arrow(ax, (5.9, 0.9), (6.5, 0.9))
    _arrow(ax, (8.9, 0.9), (9.5, 0.9))
    _arrow(ax, (4.6, 3.9), (7.3, 1.45), rad=0.2, dashed=True)
    save(fig, "fig_architecture")


def fig_rag_workflow():
    fig, ax = _canvas(7.2, 1.9, 12, 3.6)
    steps = [("Question", "e.g. average HPC outlet\nstatic pressure at\nfinal cycle"),
             ("Embed", "MiniLM-L6-v2,\nL2-normalised"),
             ("Retrieve", "top-4 docs (schema,\nidiom, profile, failure)\n+ top-3 examples"),
             ("Build prompt", "system rules +\ncompact schema +\ncontext + question"),
             ("Generate", "one fenced code\nblock assigning\n`result`")]
    w, gap = 2.0, 0.45
    for i, (t, d) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        _box(ax, x, 1.9, w, 0.8, t, fc="#e9f2fc", bold=True, fs=7.5)
        ax.text(x + w / 2, 1.55, d, ha="center", va="top", fontsize=7.5, color=INK2)
        if i:
            _arrow(ax, (x - gap, 2.3), (x, 2.3))
    ax.text(6, 3.35, "Retrieval-augmented prompt construction (RAG conditions only; the zero-shot "
            "condition sees the schema alone)", ha="center", fontsize=8, color=INK)
    save(fig, "fig_rag_workflow")


def fig_repair_workflow():
    fig, ax = _canvas(7.2, 3.0, 12, 4.8)
    _box(ax, 0.1, 3.5, 2.0, 0.8, "Prompt\n(attempt 1)", fc="#e9f2fc")
    _box(ax, 2.7, 3.5, 2.0, 0.8, "LLM", bold=True)
    _box(ax, 5.3, 3.5, 2.2, 0.8, "Extract code\nblock", fc="#e5f7f3")
    _box(ax, 8.1, 3.5, 2.0, 0.8, "Static guard\n(AST / SELECT)", fc="#e5f7f3")
    _box(ax, 8.1, 1.9, 2.0, 0.8, "Execute\n(timeout)", fc="#e5f7f3")
    _box(ax, 10.4, 0.4, 1.5, 0.8, "Result", bold=True)
    _box(ax, 2.7, 1.9, 4.6, 0.8, "Repair prompt: previous code + last\n1,500 characters of the error message",
         fc="#fdeee6")
    _box(ax, 0.1, 0.4, 3.2, 0.8, "Stop after k + 1 attempts\n(FAILED, error recorded)", fc="#f4f4f4")
    _arrow(ax, (2.1, 3.9), (2.7, 3.9))
    _arrow(ax, (4.7, 3.9), (5.3, 3.9))
    _arrow(ax, (7.5, 3.9), (8.1, 3.9))
    _arrow(ax, (9.1, 3.5), (9.1, 2.7), "pass")
    _arrow(ax, (10.1, 2.0), (10.9, 1.2), "success", rad=-0.2)
    _arrow(ax, (8.1, 2.3), (7.3, 2.3), "exception", dy=-0.35)
    _arrow(ax, (8.6, 3.5), (7.3, 2.6), "violation", rad=0.25, dashed=True, dx=-0.4, dy=0.15)
    _arrow(ax, (4.0, 2.7), (3.7, 3.5), "attempt <= k")
    _arrow(ax, (3.2, 1.9), (2.0, 1.2), "k exhausted", rad=0.2)
    ax.text(6, 4.6, "Agent execution with bounded self-repair (k = 2 in the repair conditions, k = 0 otherwise)",
            ha="center", fontsize=8, color=INK)
    save(fig, "fig_repair_workflow")


# ----------------------------------------------------------------------------- data
def fig_dataset_overview():
    from robolog.pipeline import setup
    ws = setup(data_dir=str(ROOT / "data" / "cmapss"), use_dense=False)
    assert not ws.cmapss_synthetic
    eng, rob, faults = ws.tables["engines"], ws.tables["robot"], ws.faults
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
    ax = axes[0]
    for i, u in enumerate([1, 2, 3, 4]):
        g = eng[eng.unit == u]
        ax.plot(g.cycle, g.s_11, lw=1.0, color=C[i], label=f"engine {u}")
    ax.set(xlabel="cycle", ylabel="Ps30, s_11 (psia)", title="C-MAPSS FD001 (simulated)")
    ax.legend(fontsize=6.5, loc="upper left")
    ax = axes[1]
    f = faults[faults.type == "bearing_wear"].iloc[0]
    ep = rob[rob.episode == f.episode]
    ax.plot(ep.step, ep[f"{f.joint}_torque"], lw=1.0, color=C[0], label="torque (Nm)")
    ax.plot(ep.step, ep[f"{f.joint}_current"], lw=1.0, color=C[1], label="current (A)")
    ax.axvspan(f.start_step, f.end_step, color="#ec4647", alpha=0.12, lw=0)
    ax.text((f.start_step + f.end_step) / 2, ax.get_ylim()[1] * 0.92, "injected\nbearing wear", ha="center",
            va="top", fontsize=6.5, color=INK2)
    ax.set(xlabel="step (s)", title=f"Robot (simulated), ep. {f.episode}, {f.joint}")
    ax.legend(fontsize=6.5, loc="upper right")
    ax = axes[2]
    cnt = faults.type.value_counts().sort_index()
    b = ax.barh([t.replace("_", " ") for t in cnt.index], cnt.values, color=C[0], height=0.6)
    ax.bar_label(b, fontsize=7, padding=2, color=INK)
    ax.set(xlabel="injected events", title="Fault labels (n = 20)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 5)
    ax.set_xticks([0, 2, 4])
    fig.tight_layout()
    save(fig, "fig_dataset_overview")


def fig_detection():
    det = pd.read_csv(ROOT / "results" / "detection.csv")
    names = {"residual-z": "Residual-z", "IsolationForest": "Isolation Forest", "Chronos-Bolt": "Chronos-Bolt*"}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, m in zip(axes, ["precision", "recall", "f1"]):
        for i, (d, g) in enumerate(det.groupby("detector", sort=False)):
            ax.plot(g["quantile"].astype(str), g[m], "o-", color=C[i], lw=1.6, ms=4.5,
                    mec="white", mew=1.2, label=names.get(d, d))
        ax.set(title={"f1": "F1"}.get(m, m.capitalize()), xlabel="score quantile threshold", ylim=(0, 1.05))
    axes[0].set_ylabel("event-level score")
    axes[1].legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.33))
    fig.text(0.01, -0.06, "*Chronos-Bolt forecast residuals plus a zero-current rule. Simulated robot corpus, "
             "20 injected faults; in-sample threshold sweep.", fontsize=6.5, color=INK2)
    fig.tight_layout()
    save(fig, "fig_detection_prf")

    q = det[det["quantile"] == 0.99]
    types = [c for c in det.columns if c.startswith("recall_")]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    x = np.arange(len(types))
    w = 0.26
    for i, r in enumerate(q.itertuples()):
        vals = [getattr(r, t) * 100 for t in types]
        b = ax.bar(x + (i - 1) * w, vals, w * 0.92, color=C[i], label=names.get(r.detector, r.detector))
        ax.bar_label(b, fmt="%.0f", fontsize=6.5, padding=1, color=INK)
    ax.set_xticks(x, [t.replace("recall_", "").replace("_", " ") for t in types])
    ax.set(ylabel="recall at q = 0.99 (%)", ylim=(0, 115))
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ax.text(1.0, -0.22, "4 events per fault type: one missed event = 25 points", transform=ax.transAxes,
            ha="right", fontsize=6.5, color=INK2)
    save(fig, "fig_detection_by_fault")


# ----------------------------------------------------------------------------- QA results
def _qa_records(d: Path) -> pd.DataFrame:
    from robolog.eval.resumable import CheckpointStore
    p = d / "records.jsonl"
    return CheckpointStore(p).evaluated() if p.exists() else pd.DataFrame()


def fig_qa(model_dir: Path, label: str, full_n: int = 74):
    df = _qa_records(model_dir)
    if df.empty:
        return
    conds = [c for c in COND_ORDER if c in set(df.condition)]
    # matched question ids across the conditions present
    common = set.intersection(*[set(df[df.condition == c].qid) for c in conds])
    m = df[df.qid.isin(common) & df.condition.isin(conds)]
    n = len(common)
    tag = f"{label}, n = {n} matched questions" + ("" if n == full_n else " (preliminary)")
    slug = model_dir.name.replace(".", "_")
    if n == 0 or len(conds) < 2:
        return     # a single condition is not a comparison: report it in a table instead
    g = m.groupby("condition")
    acc = g.correct.mean().reindex(conds) * 100
    exe = g.executed.mean().reindex(conds) * 100
    fa = g.first_attempt_correct.mean().reindex(conds) * 100
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    x = np.arange(len(conds))
    w = 0.27
    for i, (vals, lab) in enumerate([(acc, "answer accuracy"), (fa, "first-attempt accuracy"),
                                     (exe, "execution success")]):
        b = ax.bar(x + (i - 1) * w, vals, w * 0.92, color=C[i], label=lab)
        ax.bar_label(b, fmt="%.1f", fontsize=6.5, padding=1, color=INK)
    ax.set_xticks(x, [COND_LABEL[c] for c in conds])
    ax.set(ylabel="% of questions", ylim=(0, 112), title=tag)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    save(fig, f"fig_qa_accuracy_{slug}")

    # category x condition: an annotated heatmap (single sequential hue) reads better than 32 bars
    t = m.pivot_table(index="category", columns="condition", values="correct", aggfunc="mean")[conds] * 100
    cnt = m[m.condition == conds[0]].groupby("category").size()
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#257de0", "#0b3d78"])
    ax.imshow(t.values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for (r, c), v in np.ndenumerate(t.values):
        ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                color="white" if v >= 60 else INK)
    ax.set_xticks(range(len(conds)), [COND_LABEL[c].replace("\n", " ") for c in conds], fontsize=7)
    ax.set_yticks(range(len(t)), [f"{i} (n={cnt.get(i, 0)})" for i in t.index], fontsize=7)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(False)
    ax.set_title(f"answer accuracy (%) by question category; {tag}", fontsize=8.5)
    save(fig, f"fig_qa_by_category_{slug}")

    for by, name in [("dataset", "dataset")]:
        t = m.pivot_table(index=by, columns="condition", values="correct", aggfunc="mean")[conds] * 100
        cnt = m[m.condition == conds[0]].groupby(by).size()
        fig, ax = plt.subplots(figsize=(7.2, 2.2))
        x = np.arange(len(t))
        w = 0.8 / len(conds)
        for i, c in enumerate(conds):
            b = ax.bar(x + (i - (len(conds) - 1) / 2) * w, t[c], w * 0.92, color=C[i],
                       label=COND_LABEL[c].replace("\n", " "))
            ax.bar_label(b, fmt="%.0f", fontsize=5.5, padding=1, color=INK)
        ax.set_xticks(x, [f"{i}\n(n={cnt.get(i, 0)})" for i in t.index], fontsize=7)
        ax.set(ylabel="answer accuracy (%)", ylim=(0, 115), title=tag)
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=6.5, ncol=len(conds), loc="upper center", bbox_to_anchor=(0.5, -0.28))
        save(fig, f"fig_qa_by_{name}_{slug}")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    lat = [m[m.condition == c].latency.astype(float).values for c in conds]
    tok = [m[m.condition == c].total_tokens.astype(float).values for c in conds]
    hits = pd.to_numeric(m.get("cache_hits", pd.Series(0, index=m.index)), errors="coerce").fillna(0)
    cached = {c: bool((hits[m.condition == c] > 0).mean() > 0.5) for c in conds}
    for ax, data, yl in [(axes[0], lat, "latency per question (s)"), (axes[1], tok, "tokens per question")]:
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                        medianprops=dict(color=INK, lw=1.2), flierprops=dict(ms=3, mec=INK2))
        for p, col in zip(bp["boxes"], C):
            p.set(facecolor=col, alpha=0.35, edgecolor=col)
        ax.set_xticks(range(1, len(conds) + 1),
                      [COND_LABEL[c] + ("$^\\dagger$" if cached[c] and ax is axes[0] else "") for c in conds],
                      fontsize=6.5)
        ax.set_ylabel(yl)
        ax.grid(axis="x", visible=False)
    fig.suptitle(tag, fontsize=8.5, color=INK)
    fig.tight_layout(rect=(0, 0.07 if any(cached.values()) else 0, 1, 1))
    if any(cached.values()):
        fig.text(0.01, 0.01, "† first attempt served from the response cache (prompt identical to Pandas +RAG, greedy "
                 "decoding): latency not comparable; tokens are those of the original call.", fontsize=6, color=INK2)
    save(fig, f"fig_qa_cost_{slug}")


def fig_explanations(model_dir: Path, label: str):
    p = model_dir / "explain_scored.csv"
    if not p.exists():
        return
    s = pd.read_csv(p)
    order = ["explain_no_rag", "explain_rag"]
    lab = {"explain_no_rag": "without RAG", "explain_rag": "with RAG"}
    metrics = [("fault_correct", "fault\naccuracy"), ("signal_recall", "relevant-signal\nrecall"),
               ("grounding_rate", "numeric\ngrounding"), ("completeness", "completeness")]
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    x = np.arange(len(metrics))
    for i, c in enumerate(order):
        g = s[s.condition == c]
        if g.empty:
            continue
        vals = [g[k].astype(float).mean() * 100 for k, _ in metrics]
        b = ax.bar(x + (i - 0.5) * 0.36, vals, 0.33, color=C[i], label=f"{lab[c]} (n = {len(g)})")
        ax.bar_label(b, fmt="%.0f", fontsize=7, padding=1, color=INK)
    ax.set_xticks(x, [t for _, t in metrics])
    ax.set(ylabel="mean score (%)", ylim=(0, 115),
           title=f"{label}: fault explanations on oracle windows (rule-based metrics)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, f"fig_explanations_{model_dir.name.replace('.', '_')}")


MODEL_LABELS = {"gemini__gemini-flash-latest": "Gemini Flash (gemini-flash-latest)",
                "hf__Qwen-Qwen2.5-Coder-7B-Instruct": "Qwen2.5-Coder-7B-Instruct (4-bit)"}

if __name__ == "__main__":
    fig_architecture()
    fig_rag_workflow()
    fig_repair_workflow()
    fig_detection()
    fig_dataset_overview()
    for d in sorted((ROOT / "results" / "evaluation").glob("*__*")):
        fig_qa(d, MODEL_LABELS.get(d.name, d.name))
        fig_explanations(d, MODEL_LABELS.get(d.name, d.name))
