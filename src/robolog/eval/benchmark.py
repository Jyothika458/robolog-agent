"""RoboLog-QA: a templated question-answering benchmark over C-MAPSS and robot logs.

Every template carries a reference pandas program. Gold answers are produced by executing
that program on the loaded data, so the benchmark is always consistent with the data you
actually use (real C-MAPSS in Colab). Categories let you break results down in the paper.

Categories
  lookup | aggregation | ranking | filtering | temporal | semantic | statistics | multistep
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass

import pandas as pd

from ..data.cmapss import CMAPSS_SENSORS
from ..sandbox import Sandbox

INFORMATIVE = ["s_2", "s_3", "s_4", "s_7", "s_8", "s_9", "s_11", "s_12", "s_13", "s_14", "s_15",
               "s_17", "s_20", "s_21"]
SEMANTIC = {  # phrasing that requires domain knowledge to map to a column
    "s_11": "HPC outlet static pressure (Ps30)", "s_4": "LPT outlet temperature (T50)",
    "s_9": "physical core speed (Nc)", "s_7": "HPC outlet total pressure (P30)",
    "s_3": "HPC outlet temperature (T30)", "s_12": "fuel-flow-to-Ps30 ratio (phi)",
    "s_21": "LPT coolant bleed (W32)", "s_2": "LPC outlet temperature (T24)",
    "s_8": "physical fan speed (Nf)", "s_15": "bypass ratio (BPR)",
}
TASKS = ["approach", "pick", "transfer", "place", "return"]
JOINTS = [f"j{k}" for k in range(1, 7)]


@dataclass
class Question:
    qid: str
    dataset: str
    category: str
    template: str
    question: str
    reference_code: str
    answer_type: str          # number | entity
    gold: object = None


def _cmapss_templates(rng: random.Random, eng: pd.DataFrame, n: int):
    units = sorted(eng["unit"].unique().tolist())
    life = eng.groupby("unit")["cycle"].max()
    final = eng[eng["RUL"] == 0]
    out = []

    def add(tid, cat, q, code, typ="number"):
        out.append((tid, "cmapss", cat, q, code, typ))

    for _ in range(n):
        u = rng.choice(units)
        s = rng.choice(INFORMATIVE)
        s2 = rng.choice([x for x in INFORMATIVE if x != s])
        sem = rng.choice(list(SEMANTIC))
        add("c01", "lookup", f"How many cycles did engine {u} run before it failed?",
            f"result = int(engines.loc[engines.unit == {u}, 'cycle'].max())")
        add("c02", "aggregation", f"What is the mean value of sensor {s} across the entire training set?",
            f"result = engines['{s}'].mean()")
        c = rng.choice([150, 175, 200, 225, 250])
        add("c04", "filtering", f"How many engines ran for more than {c} cycles before failure?",
            f"result = int((engines.groupby('unit')['cycle'].max() > {c}).sum())")
        k = rng.choice([10, 20, 25, 50])
        add("c05", "temporal", f"For engine {u}, what is the average of {s} over its last {k} cycles?",
            f"g = engines[engines.unit == {u}].sort_values('cycle')\nresult = g['{s}'].tail({k}).mean()")
        add("c06", "temporal",
            f"For engine {u}, by how much did the mean of {s} change from its first 30 cycles to its last 30 cycles (last minus first)?",
            f"g = engines[engines.unit == {u}].sort_values('cycle')\nresult = g['{s}'].tail(30).mean() - g['{s}'].head(30).mean()")
        agg = rng.choice(["mean", "max", "min"])
        word = {"mean": "average", "max": "maximum", "min": "minimum"}[agg]
        add("c07", "semantic", f"What is the {word} {SEMANTIC[sem]} recorded for engine {u}?",
            f"result = engines.loc[engines.unit == {u}, '{sem}'].{agg}()")
        sem2 = rng.choice(list(SEMANTIC))
        add("c08", "semantic", f"Which engine recorded the highest {SEMANTIC[sem2]} at any cycle?",
            f"result = int(engines.loc[engines['{sem2}'].idxmax(), 'unit'])", "entity")
        add("c11", "multistep", f"What is the mean RUL of the rows where {s} is above its 95th percentile?",
            f"q = engines['{s}'].quantile(0.95)\nresult = engines.loc[engines['{s}'] > q, 'RUL'].mean()")
        add("c12", "temporal", f"At which cycle did engine {u} first reach its maximum value of {s}?",
            f"g = engines[engines.unit == {u}].sort_values('cycle')\nresult = int(g.loc[g['{s}'].idxmax(), 'cycle'])")
        add("c13", "statistics", f"What is the Pearson correlation between {s} and {s2} for engine {u}?",
            f"g = engines[engines.unit == {u}]\nresult = g['{s}'].corr(g['{s2}'])")
        add("c14", "temporal", f"For engine {u}, what is the maximum value of the 10-cycle rolling mean of {s}?",
            f"g = engines[engines.unit == {u}].sort_values('cycle')\nresult = g['{s}'].rolling(10).mean().max()")
        sem3 = rng.choice(list(SEMANTIC))
        add("c15", "semantic", f"What is the average {SEMANTIC[sem3]} at the final cycle of each engine, across all engines?",
            f"result = engines.loc[engines.RUL == 0, '{sem3}'].mean()")
        r = rng.choice([20, 30, 50, 100])
        add("c16", "filtering", f"What fraction of all rows have a remaining useful life below {r} cycles?",
            f"result = (engines['RUL'] < {r}).mean()")
        thr = round(float(final[s].median()), 2)
        add("c17", "filtering", f"How many engines have a final-cycle {s} value above {thr}?",
            f"result = int((engines.loc[engines.RUL == 0, '{s}'] > {thr}).sum())")
    add("c03", "ranking", "Which engine has the longest run-to-failure life?",
        "result = int(engines.groupby('unit')['cycle'].max().idxmax())", "entity")
    add("c03", "ranking", "Which engine failed after the fewest cycles?",
        "result = int(engines.groupby('unit')['cycle'].max().idxmin())", "entity")
    add("c09", "statistics", "Which sensor among s_1 to s_21 has the strongest absolute Pearson correlation with RUL?",
        "cols = [f's_{i}' for i in range(1, 22)]\nresult = engines[cols].corrwith(engines['RUL']).abs().dropna().idxmax()", "entity")
    add("c10", "statistics", "How many of the 21 sensors are effectively constant, i.e. have a standard deviation below 0.01?",
        "cols = [f's_{i}' for i in range(1, 22)]\nresult = int((engines[cols].std() < 0.01).sum())")
    add("c18", "aggregation", "What is the average run-to-failure life of the engines, in cycles?",
        "result = engines.groupby('unit')['cycle'].max().mean()")
    return out


def _robot_templates(rng: random.Random, rob: pd.DataFrame, n: int):
    eps = sorted(rob["episode"].unique().tolist())
    out = []

    def add(tid, cat, q, code, typ="number"):
        out.append((tid, "robot", cat, q, code, typ))

    for _ in range(n):
        j = rng.choice(JOINTS)
        e = rng.choice(eps)
        t = rng.choice(TASKS)
        add("r03", "aggregation", f"What is the maximum absolute torque on joint {j} during the '{t}' phase?",
            f"result = robot.loc[robot.task == '{t}', '{j}_torque'].abs().max()")
        add("r04", "aggregation", f"What is the average absolute motor current of joint {j} in episode {e}?",
            f"result = robot.loc[robot.episode == {e}, '{j}_current'].abs().mean()")
        add("r05", "ranking", f"In which episode did joint {j} reach its highest motor temperature?",
            f"result = int(robot.loc[robot['{j}_temp'].idxmax(), 'episode'])", "entity")
        add("r06", "filtering", f"How many seconds in total did the robot spend in the '{t}' phase?",
            f"result = int((robot.task == '{t}').sum())")
        add("r07", "aggregation", f"What is the mean position tracking error of joint {j}, in degrees?",
            f"result = robot['{j}_pos_err'].mean()")
        add("r09", "statistics", f"What is the Pearson correlation between torque and motor current on joint {j}?",
            f"result = robot['{j}_torque'].corr(robot['{j}_current'])")
        thr = round(float(rob[f"{j}_temp"].quantile(rng.choice([0.8, 0.9, 0.95]))), 1)
        add("r10", "filtering", f"For how many seconds was the motor temperature of joint {j} above {thr} degrees Celsius?",
            f"result = int((robot['{j}_temp'] > {thr}).sum())")
        add("r11", "aggregation", f"What was the peak-to-peak range (max minus min) of joint {j}'s position in episode {e}?",
            f"p = robot.loc[robot.episode == {e}, '{j}_pos']\nresult = p.max() - p.min()")
        add("r12", "temporal",
            f"How much warmer, in degrees Celsius, was the motor of joint {j} at the last row of episode {e} than at its first row?",
            f"g = robot[robot.episode == {e}].sort_values('timestamp')\nresult = g['{j}_temp'].iloc[-1] - g['{j}_temp'].iloc[0]")
    add("r01", "lookup", "How many pick-and-place episodes are in the robot log?",
        "result = int(robot['episode'].nunique())")
    add("r02", "ranking", "Which joint has the highest mean motor temperature over the whole log?",
        "result = robot[[f'j{k}_temp' for k in range(1, 7)]].mean().idxmax().split('_')[0]", "entity")
    add("r02", "ranking", "Which joint has the lowest mean motor temperature over the whole log?",
        "result = robot[[f'j{k}_temp' for k in range(1, 7)]].mean().idxmin().split('_')[0]", "entity")
    add("r08", "multistep", "Which task phase has the highest average total absolute motor current summed over all six joints?",
        "tot = robot[[f'j{k}_current' for k in range(1, 7)]].abs().sum(axis=1)\nresult = tot.groupby(robot['task']).mean().idxmax()", "entity")
    add("r13", "ranking", "Which joint had the largest single position tracking error anywhere in the log?",
        "result = robot[[f'j{k}_pos_err' for k in range(1, 7)]].max().idxmax().split('_')[0]", "entity")
    add("r14", "multistep", "In how many distinct episodes did any joint's motor current read exactly 0.0 A?",
        "cur = robot[[f'j{k}_current' for k in range(1, 7)]]\nresult = int(robot.loc[(cur == 0).any(axis=1), 'episode'].nunique())")
    add("r15", "aggregation", "What is the mean payload in kg over the rows where the gripper is carrying something (payload above zero)?",
        "result = robot.loc[robot.payload_kg > 0, 'payload_kg'].mean()")
    return out


def build_benchmark(tables: dict[str, pd.DataFrame], n_per_template: int = 3, seed: int = 42,
                    timeout: float = 60.0) -> list[Question]:
    """Instantiate templates with random parameters and compute gold answers."""
    rng = random.Random(seed)
    raw = []
    if "engines" in tables:
        raw += _cmapss_templates(rng, tables["engines"], n_per_template)
    if "robot" in tables:
        raw += _robot_templates(rng, tables["robot"], n_per_template)
    seen, items = set(), []
    for tid, ds, cat, q, code, typ in raw:
        if q in seen:
            continue
        seen.add(q)
        items.append(Question(f"{ds[:3]}-{len(items) + 1:03d}", ds, cat, tid, q, code, typ))
    sb = Sandbox(tables, timeout=timeout)
    keep = []
    for it in items:
        r = sb.run(it.reference_code)
        if r.ok and r.result is not None and not (isinstance(r.result, float) and pd.isna(r.result)):
            it.gold = r.result
            keep.append(it)
    return keep


def save_benchmark(qs: list[Question], path: str):
    with open(path, "w") as f:
        for q in qs:
            d = asdict(q)
            d["gold"] = q.gold if isinstance(q.gold, (int, float, str)) else str(q.gold)
            f.write(json.dumps(d) + "\n")


def load_benchmark(path: str) -> list[Question]:
    return [Question(**json.loads(l)) for l in open(path) if l.strip()]
