"""Data and actions behind the Streamlit demo (Stage 5): plain Python, no UI code.

The Streamlit app (app/streamlit_app.py) calls these. Everything here uses the same
code as the experiments (env, agents, train, results files), so the demo shows real numbers.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from src.app_logic import (
    ALGO_LABELS, DRL, TABULAR, bfs_route, build_tabular, chooser_for, default_budget, inspector_for, new_session,
    random_chooser, train_deep, train_tabular,
)
from src.bfs import optimal_return
from src.boards import get_board
from src.config import DEFAULT_HPARAMS, DRL_TIMESTEPS_BY_BOARD, EPISODES_BY_BOARD
from src.env import DiceBoardEnv
from src.evaluate import random_policy_baseline
from src.layout import board_cols
from src.metrics import moving_average
from src.results_io import load_logs, load_policy

ALGOS = ["qlearning", "sarsa", "dqn", "ppo", "a2c"]
GRID = 60  # curve points are sampled at k/GRID of the training progress


def _series(log: Any, kind: str, use_timesteps: bool) -> tuple[np.ndarray, np.ndarray]:
    """(x in 0..1, smoothed y) for one run, where x is the fraction of training done."""
    raw = {"success": np.asarray(log.success, dtype=float), "moves": np.asarray(log.moves, dtype=float),
           "reward": np.asarray(log.reward, dtype=float)}[kind]
    n = len(raw)
    if n == 0:
        return np.zeros(1), np.zeros(1)
    y = moving_average(raw, max(5, n // 30))
    if use_timesteps and log.timesteps is not None and len(log.timesteps) == n and log.timesteps[-1] > 0:
        x = np.asarray(log.timesteps, dtype=float) / float(log.timesteps[-1])
    else:
        x = np.arange(1, n + 1, dtype=float) / n
    return x, y


def resample(logs: list[Any], use_timesteps: bool, upto: float = 1.0) -> dict[str, list[float]]:
    """Mean over runs of the smoothed curves, sampled at k/GRID for k up to `upto`*GRID."""
    out: dict[str, list[float]] = {}
    last = int(np.floor(upto * GRID + 1e-9))
    grid = np.arange(0, last + 1) / GRID
    for kind in ("success", "moves", "reward"):
        rows = []
        for lg in logs:
            x, y = _series(lg, kind, use_timesteps)
            rows.append(np.interp(grid, x, y))
        out[kind] = [round(float(v), 4) for v in np.mean(rows, axis=0)] if rows else []
    return out


class TrainJob:
    """One live training run executed in a background thread."""

    def __init__(self, board_id: int, algo: str, seed: int, scale: float) -> None:
        self.board_id, self.algo, self.seed, self.scale = board_id, algo, seed, scale
        self.state = "running"
        self.error = ""
        self.progress = 0.0
        self.episode = 0
        self.timestep = 0
        self.epsilon: float | None = None
        self.log: Any = None
        self.model: Any = None
        self.seconds = 0.0
        self.total = max(20, int(default_budget(algo, board_id) * scale)) if algo in TABULAR else max(2000, int(default_budget(algo, board_id) * scale))

    def run(self) -> None:
        t0 = time.time()
        try:
            if self.algo in TABULAR:
                agent = build_tabular(self.algo, self.board_id, DEFAULT_HPARAMS["alpha"], DEFAULT_HPARAMS["gamma"],
                                      DEFAULT_HPARAMS["epsilon_start"], DEFAULT_HPARAMS["epsilon_end"], self.total, self.seed)
                self.model = agent

                def on_ep(ep: int, log: Any) -> None:
                    self.log, self.episode = log, ep + 1
                    self.progress, self.epsilon = (ep + 1) / self.total, float(agent.epsilon)

                self.log = train_tabular(agent, self.board_id, "initial", self.total, self.seed, episode_callback=on_ep)
            else:
                def on_ep_d(ep: int, log: Any) -> None:
                    self.log, self.episode = log, ep + 1
                    if log.timesteps is not None and len(log.timesteps):
                        self.timestep = int(log.timesteps[-1])
                        self.progress = min(1.0, self.timestep / self.total)

                self.model, self.log = train_deep(self.algo, self.board_id, "initial", self.total, self.seed, episode_callback=on_ep_d)
            self.progress = 1.0
            self.state = "done"
        except Exception as exc:  # shown in the UI instead of dying silently
            self.state, self.error = "error", f"{type(exc).__name__}: {exc}"
        self.seconds = time.time() - t0

    def status(self) -> dict:
        out: dict[str, Any] = {"state": self.state, "error": self.error, "board": self.board_id, "algo": self.algo,
                               "progress": round(self.progress, 4), "episode": self.episode, "timestep": self.timestep,
                               "total": self.total, "epsilon": self.epsilon, "seconds": round(self.seconds, 1)}
        lg = self.log
        if lg is not None and self.progress > 0:
            n = self.episode if self.algo in TABULAR else len(lg.reward)
            part = SimpleNamespace(reward=lg.reward[:n], moves=lg.moves[:n], success=lg.success[:n],
                                   timesteps=None if self.algo in TABULAR else lg.timesteps)
            out["curves"] = resample([part], self.algo in DRL, upto=min(1.0, self.progress))
        return out


class DemoApi:
    """All data the demo app needs."""

    def __init__(self, results_dir: str | Path = "experiments/results") -> None:
        self.dir = Path(results_dir)
        self.live: dict[tuple[int, str], dict] = {}
        self.job: TrainJob | None = None
        self._curves: dict[int, dict] = {}
        self.version = 0   # bumps whenever a live-trained model becomes available
        self._lock = threading.Lock()

    # ------------------------------------------------------------ static data
    def _baseline(self, board_id: int) -> dict:
        f = self.dir / "random_baseline.csv"
        if f.exists():
            df = pd.read_csv(f)
            row = df[df["board_id"] == board_id]
            if len(row):
                return {k: float(row.iloc[0][k]) for k in ("success_rate", "avg_moves", "avg_reward")}
        return random_policy_baseline(DiceBoardEnv(get_board(board_id), seed=0), games=1000)

    def boards(self) -> dict:
        out = {}
        for bid in (1, 2, 3):
            b = get_board(bid)
            rolls, _, dice = bfs_route(b)
            base = self._baseline(bid)
            out[str(bid)] = {
                "n": b.n, "cols": board_cols(b.n), "max": DiceBoardEnv(b).max_steps, "opt": rolls,
                "optReward": optimal_return(b), "rm": round(base["avg_moves"], 1), "rr": round(base["avg_reward"], 1),
                "r0": round(base["success_rate"], 3), "ep": EPISODES_BY_BOARD[bid], "ts": DRL_TIMESTEPS_BY_BOARD[bid],
                "snakes": {str(k): v for k, v in b.snakes.items()}, "ladders": {str(k): v for k, v in b.ladders.items()},
                "optDice": dice,
            }
        return out

    def table(self) -> dict:
        f = self.dir / "results_table.csv"
        out: dict[str, dict] = {str(b): {} for b in (1, 2, 3)}
        if not f.exists():
            return out
        df = pd.read_csv(f)
        for _, r in df.iterrows():
            if r["algo"] not in ALGOS:
                continue
            conv = r.get("optimal_conv_mean")
            out[str(int(r["board"]))][r["algo"]] = {
                "succ": round(float(r["final_success_mean"]) * 100, 1), "moves": round(float(r["final_moves_mean"]), 2),
                "conv": None if pd.isna(conv) else int(round(float(conv))),
                "time": f"{float(r['time_s_mean']):.1f} s", "seeds": int(r["n_seeds"]),
                "reached": int(r["n_converged"]) if "n_converged" in r else None,
            }
        return out

    def init(self) -> dict:
        return {"boards": self.boards(), "table": self.table(), "names": ALGO_LABELS,
                "hasResults": (self.dir / "results_table.csv").exists()}

    # ------------------------------------------------------------ curves of the saved runs
    def curves(self, board_id: int) -> dict:
        if board_id in self._curves:
            return self._curves[board_id]
        out: dict[str, dict] = {}
        for algo in ALGOS:
            logs = load_logs(self.dir, board_id, [algo])
            if algo in logs:
                out[algo] = resample(logs[algo], algo in DRL)
        self._curves[board_id] = out
        return out

    # ------------------------------------------------------------ games
    def game(self, board_id: int, algo: str, mode: str, seed: int) -> dict:
        """One full game (list of rolls) with the random policy ('before') or the learned policy ('after')."""
        if mode == "before":
            choose, inspect, source = random_chooser(seed), inspector_for(None, None), "random"
        else:
            live = self.live.get((board_id, algo))
            if live is not None:
                choose, inspect, source = chooser_for(algo, live["model"], board_id), inspector_for(algo, live["model"]), "trained now"
            else:
                npz = self.dir / "runs" / f"board{board_id}_{algo}_seed0.npz"
                policy = load_policy(npz) if npz.exists() else None
                if policy is None:
                    return {"error": "No saved run for this board and algorithm. Press Train on the Training tab first.", "steps": []}
                choose, source = (lambda s, p=policy: int(p[s])), "saved run (seed 0)"
                q = np.load(npz)["q"] if "q" in np.load(npz).files else None
                inspect = inspector_for(algo, SimpleNamespace(q=q)) if q is not None else (lambda s: (None, ""))
        sess = new_session(board_id, "initial", seed, choose, inspect)
        steps = []
        while not sess.done:
            r = sess.step()
            steps.append({"dice": r.dice, "from": r.from_square, "to": r.to_square, "event": r.event, "reward": r.reward,
                          "cum": r.total_reward, "land": r.landing,
                          "jump": r.event in ("ladder", "snake") or (r.event == "goal" and r.landing != r.to_square),
                          "values": r.values, "vkind": r.values_kind})
        return {"steps": steps, "source": source}

    # ------------------------------------------------------------ live training
    def start_training(self, board_id: int, algo: str, seed: int = 0, scale: float = 1.0) -> dict:
        with self._lock:
            if self.job is not None and self.job.state == "running":
                return {"ok": False, "error": "A training run is already in progress."}
            job = TrainJob(board_id, algo, seed, scale)
            self.job = job
        threading.Thread(target=job.run, daemon=True).start()
        return {"ok": True}

    def training_status(self) -> dict:
        job = self.job
        if job is None:
            return {"state": "idle"}
        st = job.status()
        key = (job.board_id, job.algo)
        if job.state == "done" and (key not in self.live or self.live[key]["model"] is not job.model):
            self.live[key] = {"model": job.model, "log": job.log}
            self.version += 1
        st["version"] = self.version
        return st
