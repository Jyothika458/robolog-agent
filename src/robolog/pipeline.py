"""One-call setup used by the notebook, the CLI and the Gradio app."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .data import load_cmapss, simulate_robot_logs
from .rag import Retriever, build_retriever


@dataclass
class Workspace:
    tables: dict[str, pd.DataFrame]
    faults: pd.DataFrame          # ground truth of injected robot faults (never shown to agents)
    retriever: Retriever
    cmapss_synthetic: bool


def setup(data_dir: str = "data/cmapss", subset: str = "FD001", allow_synthetic: bool = False,
          n_episodes: int = 40, robot_seed: int = 7, use_dense: bool = True,
          robot_logs: pd.DataFrame | None = None) -> Workspace:
    """Load C-MAPSS + robot logs, build the RAG index.

    Pass ``robot_logs`` to use your own lab robot logs (columns ``j{k}_{signal}``, ``task``,
    ``episode``, ``step``, ``timestamp``, ``payload_kg``) instead of the simulator.
    """
    engines, _, _ = load_cmapss(subset, data_dir, allow_synthetic=allow_synthetic)
    if robot_logs is None:
        robot_logs, faults = simulate_robot_logs(n_episodes=n_episodes, seed=robot_seed)
    else:
        faults = pd.DataFrame(columns=["event_id", "episode", "joint", "type", "start_step", "end_step"])
    tables = {"engines": engines, "robot": robot_logs}
    retriever = build_retriever(tables, use_dense=use_dense)
    print(f"[setup] engines={engines.shape} (synthetic={engines.attrs.get('synthetic', False)}), "
          f"robot={robot_logs.shape}, faults={len(faults)}, retriever={retriever.backend}")
    return Workspace(tables, faults, retriever, bool(engines.attrs.get("synthetic", False)))
