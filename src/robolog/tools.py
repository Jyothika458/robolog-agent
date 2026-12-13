"""Tools exposed to the PandasAgent's generated code (time-series foundation model + detectors).

Usage:
    chronos = ChronosDetector()
    agent = PandasAgent(llm, ws.tables, ws.retriever, helpers=make_tsfm_helpers(chronos),
                        sandbox_mode="inprocess")   # in-process because the model lives on the GPU
    agent.ask("Forecast the j2 motor temperature for the next 30 seconds after the end of the log")
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .anomaly import detect_events, residual_zscore


def make_tsfm_helpers(chronos=None) -> dict:
    helpers = {}

    def find_anomalies(robot_df: pd.DataFrame, quantile: float = 0.99) -> pd.DataFrame:
        """find_anomalies(robot, quantile=0.99) -> DataFrame of detected anomaly events (episode, joint, start_step, end_step, peak_score)"""
        return detect_events(robot_df, residual_zscore(robot_df), quantile=quantile)

    helpers["find_anomalies"] = find_anomalies

    if chronos is not None:
        def forecast(series, horizon: int = 24, context: int = 512) -> pd.DataFrame:
            """forecast(series, horizon=24) -> DataFrame with columns q10, q50, q90: zero-shot Chronos-Bolt forecast of the next `horizon` points of a 1-D series"""
            x = np.asarray(pd.Series(series).dropna(), dtype=np.float32)[-context:]
            return chronos.forecast(x, horizon=horizon)

        helpers["forecast"] = forecast
    return helpers
