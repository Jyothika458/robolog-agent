"""Gradio demo: ask questions in natural language, inspect generated code, explain anomalies.

Colab:   from app import build_app; build_app(ws, llm).launch(share=True)
Local:   python app.py --provider groq
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from robolog.agent import PandasAgent, SQLAgent  # noqa: E402
from robolog.anomaly import (AnomalyExplainer, detect_events, event_evidence,  # noqa: E402
                             plot_event, residual_zscore)

EXAMPLES = [
    "Which engine has the longest run-to-failure life?",
    "What is the average HPC outlet static pressure (Ps30) at the final cycle of each engine?",
    "For engine 17, plot s_4 and s_11 over cycles and return the correlation between them.",
    "Which sensor has the strongest absolute correlation with RUL?",
    "Which joint has the highest mean motor temperature over the whole log?",
    "In which episodes did any joint's motor current read exactly 0 A?",
    "Plot the j2 torque during episode 5 coloured by task phase.",
]


def _as_table(x):
    if isinstance(x, pd.DataFrame):
        return x.head(200)
    if isinstance(x, pd.Series):
        return x.head(200).reset_index()
    return pd.DataFrame({"result": [x]})


def build_app(ws, llm, chronos=None):
    pandas_agent = PandasAgent(llm, ws.tables, retriever=ws.retriever, max_repairs=2)
    sql_agent = SQLAgent(llm, ws.tables, retriever=ws.retriever, max_repairs=2)
    explainer = AnomalyExplainer(llm, ws.retriever)
    robot = ws.tables["robot"]
    scores = residual_zscore(robot)
    events = detect_events(robot, scores, quantile=0.99)
    state = {"scores": scores, "events": events}

    def ask(question, engine):
        agent = pandas_agent if engine == "Pandas agent" else sql_agent
        tr = agent.ask(question, explain=True)
        status = (f"OK after {tr.n_attempts} attempt(s), {tr.latency:.1f}s, "
                  f"{tr.llm_calls} LLM calls" if tr.ok else
                  f"FAILED after {tr.n_attempts} attempt(s): {tr.attempts[-1].error[:300]}")
        ctx = "\n".join(tr.retrieved) or "(none)"
        img = tr.figures[0] if tr.figures else None
        return (tr.answer or "-", tr.code, _as_table(tr.result) if tr.ok else pd.DataFrame(),
                img, status, ctx)

    def redetect(detector, q):
        if detector == "Chronos-Bolt (TSFM)" and chronos is not None:
            state["scores"] = chronos.detect(robot)
        else:
            state["scores"] = residual_zscore(robot)
        state["events"] = detect_events(robot, state["scores"], quantile=q)
        ev = state["events"]
        return ev, gr.update(choices=list(ev.event_id), value=ev.event_id.iloc[0] if len(ev) else None)

    def explain(event_id):
        ev = state["events"]
        if event_id is None or event_id not in set(ev.event_id):
            return "Select an event.", None, ""
        r = ev[ev.event_id == event_id].iloc[0]
        evd = event_evidence(robot, r.episode, r.joint, r.start_step, r.end_step)
        e = explainer.explain(evd)
        fig = plot_event(robot, r.episode, r.joint, r.start_step, r.end_step, state["scores"][r.joint])
        md = (f"### {event_id}: episode {r.episode}, joint {r.joint}, steps {r.start_step}-{r.end_step}\n"
              f"**Likely cause:** `{e.likely_cause}` (confidence: {e.confidence})\n\n{e.explanation}\n\n"
              f"**Evidence:**\n" + "\n".join(f"- {k}" for k in e.key_evidence) +
              f"\n\n**Recommended action:** {e.recommended_action}")
        return md, fig, json.dumps(evd, indent=1)

    with gr.Blocks(title="RoboLog-Agent") as demo:
        gr.Markdown("# RoboLog-Agent\nLLM + RAG agents for natural-language analytics over multivariate "
                    "robot and turbofan sensor logs. Tables: `engines` (NASA C-MAPSS FD001), `robot` (6-axis arm).")
        with gr.Tab("Ask the logs"):
            with gr.Row():
                q = gr.Textbox(label="Question", lines=2, scale=4)
                engine = gr.Radio(["Pandas agent", "SQL agent (DuckDB)"], value="Pandas agent", label="Agent")
            gr.Examples(EXAMPLES, inputs=q)
            btn = gr.Button("Ask", variant="primary")
            answer = gr.Markdown(label="Answer")
            status = gr.Textbox(label="Execution status")
            with gr.Row():
                code = gr.Code(label="Generated code", language="python")
                img = gr.Image(label="Figure", type="filepath")
            table = gr.Dataframe(label="Result")
            ctx = gr.Textbox(label="Retrieved knowledge (RAG)", lines=4)
            btn.click(ask, [q, engine], [answer, code, table, img, status, ctx])
        with gr.Tab("Anomaly explainer"):
            with gr.Row():
                det = gr.Radio(["Residual z-score", "Chronos-Bolt (TSFM)"], value="Residual z-score",
                               label="Detector")
                qq = gr.Slider(0.95, 0.999, value=0.99, step=0.001, label="Alarm threshold (quantile)")
                run = gr.Button("Detect")
            ev_table = gr.Dataframe(value=events, label="Detected events")
            pick = gr.Dropdown(choices=list(events.event_id), label="Event to explain")
            go = gr.Button("Explain event", variant="primary")
            md = gr.Markdown()
            plot = gr.Plot()
            evjson = gr.Code(label="Evidence passed to the LLM", language="json")
            run.click(redetect, [det, qq], [ev_table, pick])
            go.click(explain, [pick], [md, plot, evjson])
    return demo


if __name__ == "__main__":
    from robolog.llm import make_llm
    from robolog.pipeline import setup
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="groq")
    ap.add_argument("--model", default=None)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    ws = setup()
    build_app(ws, make_llm(a.provider, a.model)).launch(share=a.share)
