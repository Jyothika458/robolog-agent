"""Physics-inspired simulator of multivariate 6-DoF robot-arm sensor logs with labelled faults.

Each episode is one pick-and-place cycle split into task phases
(approach -> pick -> transfer -> place -> return). For every joint j1..j6 the log records
position, velocity, torque, motor current, motor temperature and position-tracking error.

Faults are injected with ground-truth labels so that anomaly detection and
natural-language anomaly explanation can be evaluated quantitatively:

* collision       - short torque/current spike with a large position error
* bearing_wear    - gradual rise of friction torque -> current -> temperature
* overheating     - temperature rises while current stays normal (cooling failure)
* sensor_dropout  - current sensor reads exactly 0 while torque is normal
* encoder_noise   - noisy position/velocity and position error, torque normal

If you have real lab robot logs, load them into a DataFrame with the same column naming
(``j{k}_{signal}``) and the rest of the pipeline works unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

JOINTS = [f"j{i}" for i in range(1, 7)]
SIGNALS = ["pos", "vel", "torque", "current", "temp", "pos_err"]
PHASES = [("approach", 50), ("pick", 40), ("transfer", 90), ("place", 40), ("return", 80)]
ANOMALY_TYPES = ["collision", "bearing_wear", "overheating", "sensor_dropout", "encoder_noise"]

_GRAV = np.array([0.0, 22.0, 14.0, 5.0, 2.0, 0.5])      # gravity-load torque scale [Nm]
_INERT = np.array([4.0, 6.0, 3.0, 1.0, 0.6, 0.2])       # inertia-ish scale
_FRIC = np.array([0.08, 0.10, 0.08, 0.04, 0.03, 0.02])  # viscous friction
_KT = np.array([0.9, 0.85, 0.7, 0.5, 0.4, 0.3])         # torque constant [Nm/A]
_HEAT = np.array([0.9, 1.0, 0.9, 1.4, 1.6, 2.0])        # heating per A^2


def _smooth_traj(rng, n_steps):
    """Per-joint position trajectory (deg) with smooth cosine moves between phase targets."""
    pos = np.zeros((n_steps, 6))
    current = rng.uniform(-30, 30, 6)
    t = 0
    for _, dur in PHASES:
        target = np.clip(current + rng.uniform(-60, 60, 6), -150, 150)
        s = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, dur))
        pos[t:t + dur] = current + (target - current) * s[:, None]
        current = target
        t += dur
    return pos


def simulate_robot_logs(n_episodes: int = 40, seed: int = 7, n_faults_per_type: int = 4,
                        start: str = "2026-01-05 08:00:00"):
    """Return ``(logs, faults)``.

    ``logs``   : one row per second, columns timestamp, episode, step, task, payload_kg,
                 j{1..6}_{pos,vel,torque,current,temp,pos_err}
    ``faults`` : ground-truth fault table (event_id, episode, joint, type, start_step,
                 end_step, start_time, end_time). Keep it away from the agent.
    """
    rng = np.random.default_rng(seed)
    ep_len = sum(d for _, d in PHASES)
    task_seq = np.concatenate([[name] * d for name, d in PHASES])
    n = n_episodes * ep_len

    trajs = [_smooth_traj(rng, ep_len) for _ in range(n_episodes)]
    pos = np.concatenate(trajs)
    vel = np.concatenate([np.gradient(p, axis=0) for p in trajs])
    acc = np.concatenate([np.gradient(np.gradient(p, axis=0), axis=0) for p in trajs])
    payload_ep = rng.uniform(0.5, 5.0, n_episodes).round(2)
    carrying = np.isin(task_seq, ["pick", "transfer", "place"])
    payload = np.concatenate([np.where(carrying, p, 0.0) for p in payload_ep])
    episode = np.repeat(np.arange(1, n_episodes + 1), ep_len)
    step = np.tile(np.arange(ep_len), n_episodes)
    task = np.tile(task_seq, n_episodes)

    torque = (_INERT * acc + _GRAV * (1 + 0.35 * payload[:, None]) * np.cos(np.radians(pos))
              + _FRIC * vel + rng.normal(0, 0.3, (n, 6)))
    pos_err = np.abs(rng.normal(0, 0.02, (n, 6))) + 0.003 * np.abs(vel)
    torque_sd = torque.std(axis=0)

    # ---- choose fault slots (episode, joint) without repetition ----
    slots = [(e, j) for e in range(1, n_episodes + 1) for j in range(6)]
    pick = rng.choice(len(slots), size=n_faults_per_type * len(ANOMALY_TYPES), replace=False)
    types = np.repeat(ANOMALY_TYPES, n_faults_per_type)
    rng.shuffle(types)
    faults = []
    extra_temp = np.zeros((n, 6))
    dropout_mask = np.zeros((n, 6), dtype=bool)
    for k, (slot_idx, ftype) in enumerate(zip(pick, types)):
        e, j = slots[slot_idx]
        dur = {"collision": rng.integers(3, 7), "bearing_wear": rng.integers(90, 151),
               "overheating": rng.integers(60, 121), "sensor_dropout": rng.integers(10, 31),
               "encoder_noise": rng.integers(20, 41)}[ftype]
        s0 = int(rng.integers(10, ep_len - dur - 5))
        a = (e - 1) * ep_len + s0
        b = a + int(dur)
        if ftype == "collision":
            torque[a:b, j] += rng.choice([-1, 1]) * rng.uniform(4, 6) * torque_sd[j]
            pos_err[a:b, j] += rng.uniform(1.5, 4.0)
        elif ftype == "bearing_wear":
            ramp = np.linspace(0, 1, b - a)
            torque[a:b, j] += np.sign(torque[a:b, j]) * ramp * rng.uniform(2.5, 4.0) * torque_sd[j]
        elif ftype == "overheating":
            rise = rng.uniform(15, 25) * (1 - np.exp(-np.arange(b - a) / 15.0))
            extra_temp[a:b, j] += rise
            tail = min(60, n - b)
            extra_temp[b:b + tail, j] += rise[-1] * np.exp(-np.arange(tail) / 20.0)
        elif ftype == "sensor_dropout":
            dropout_mask[a:b, j] = True
        elif ftype == "encoder_noise":
            sd = rng.uniform(1.0, 3.0)
            noise = rng.normal(0, sd, b - a)
            pos[a:b, j] += noise
            vel[a:b, j] += np.gradient(noise)
            pos_err[a:b, j] += np.abs(rng.normal(0, sd, b - a))
        faults.append({"event_id": f"F{k + 1:02d}", "episode": e, "joint": JOINTS[j], "type": ftype,
                       "start_step": s0, "end_step": s0 + int(dur) - 1})

    current = torque / _KT + rng.normal(0, 0.05, (n, 6))
    # first-order thermal model integrated over the whole shift
    temp = np.zeros((n, 6))
    temp[0] = 30.0
    tau = 400.0
    i_rms = np.sqrt((current ** 2).mean(axis=0)) + 1e-6
    for t in range(1, n):
        target = 30.0 + 10.0 * _HEAT * (current[t] / i_rms) ** 2
        temp[t] = temp[t - 1] + (target - temp[t - 1]) / tau
    temp = temp + extra_temp + rng.normal(0, 0.05, (n, 6))
    current = np.where(dropout_mask, 0.0, current)

    ts = pd.Timestamp(start) + pd.to_timedelta(np.arange(n) + (episode - 1) * 60, unit="s")
    data = {"timestamp": ts, "episode": episode, "step": step, "task": task, "payload_kg": payload}
    for j, name in enumerate(JOINTS):
        data[f"{name}_pos"] = pos[:, j].round(3)
        data[f"{name}_vel"] = vel[:, j].round(3)
        data[f"{name}_torque"] = torque[:, j].round(3)
        data[f"{name}_current"] = current[:, j].round(3)
        data[f"{name}_temp"] = temp[:, j].round(2)
        data[f"{name}_pos_err"] = pos_err[:, j].round(4)
    logs = pd.DataFrame(data)

    fdf = pd.DataFrame(faults).sort_values(["episode", "start_step"]).reset_index(drop=True)
    fdf["event_id"] = [f"F{i + 1:02d}" for i in range(len(fdf))]
    key = logs.set_index(["episode", "step"])["timestamp"]
    fdf["start_time"] = [key[(e, s)] for e, s in zip(fdf.episode, fdf.start_step)]
    fdf["end_time"] = [key[(e, s)] for e, s in zip(fdf.episode, fdf.end_step)]
    return logs, fdf
