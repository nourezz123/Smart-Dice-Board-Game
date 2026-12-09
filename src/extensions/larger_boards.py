"""Stage 6d (Challenge 5): tabular Q-Learning vs Stable-Baselines3 DQN/PPO on larger boards.

Boards come from `random_board` with a fixed seed and the same snake/ladder density as Board 3
(8% of N each); a board with a positive reward cycle under the default reward is skipped (it would
make the comparison about reward farming, see Stage 6a). Sample efficiency is the number of
environment steps until the greedy policy wins >= 90% of evaluation games from then on.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.agents import make_agent
from src.bfs import has_positive_reward_cycle, optimal_return, shortest_path
from src.boards import BoardConfig, random_board
from src.config import DEFAULT_HPARAMS
from src.env import DiceBoardEnv
from src.evaluate import evaluate_policy
from src.train import train

DENSITIES = (0.08, 0.05, 0.03)  # snakes and ladders, each, as a fraction of N (Board 3: 8 + 8 on 100 squares)
TABULAR_EPISODES = {200: 40_000, 500: 100_000}
DRL_TIMESTEPS = {200: 600_000, 500: 1_500_000}
LEVEL = 0.9


def make_large_board(n: int, seed: int = 0) -> tuple[BoardConfig, int]:
    """Random board of size n (fixed seed) without a positive reward cycle; returns (board, seed used).

    Dense random boards almost always contain a reward cycle (a ladder's +20 outweighs the snake and
    step costs on the way back; at N=500 every board with 8% snakes and 8% ladders had one). So the
    density is lowered step by step (DENSITIES) until a cycle-free board is found among 20 seeds.
    The number of snakes and ladders actually used is printed by the experiment script.
    """
    for density in DENSITIES:
        k = max(1, int(round(density * n)))
        for s in range(seed, seed + 20):
            board = random_board(n, k, k, np.random.default_rng(s))
            if not has_positive_reward_cycle(board):
                return board, s
    raise ValueError(f"No cycle-free random board found for N={n}")


def steps_to_level(eval_success: list[float], eval_steps: list[int], level: float = LEVEL) -> int | None:
    """Environment steps at the first evaluation from which every later evaluation has success >= level."""
    for i in range(len(eval_success)):
        if all(x >= level for x in eval_success[i:]):
            return int(eval_steps[i])
    return None


def eval_steps_tabular(log: Any) -> list[int]:
    """Cumulative environment steps (sum of moves) at each evaluation episode of a tabular run."""
    cum = np.cumsum(np.asarray(log.moves, dtype=np.int64))
    return [int(cum[min(e, len(cum)) - 1]) if len(cum) and e > 0 else 0 for e in log.eval_episode]


def run_tabular(board: BoardConfig, algo: str, seed: int, episodes: int) -> dict:
    """Train tabular Q-Learning/SARSA on a (large) board and measure it."""
    env = DiceBoardEnv(board, "initial", seed=seed)
    agent = make_agent(algo, board.n + 1, 6, DEFAULT_HPARAMS["alpha"], DEFAULT_HPARAMS["gamma"],
                       DEFAULT_HPARAMS["epsilon_start"], DEFAULT_HPARAMS["epsilon_end"],
                       int(DEFAULT_HPARAMS["decay_fraction"] * episodes), np.random.default_rng(seed))
    t0 = time.time()
    log = train(env, agent, episodes, eval_every=max(5, episodes // 100), eval_games=50, seed=seed)
    secs = time.time() - t0
    steps = eval_steps_tabular(log)
    out = _measure(board, agent, log.eval_success, steps, secs, int(np.sum(log.moves)))
    out["curve"] = {"steps": steps, "success": list(map(float, log.eval_success))}
    return out


def run_drl(board: BoardConfig, algo: str, seed: int, timesteps: int) -> dict:
    """Train SB3 DQN/PPO/A2C on a (large) board and measure it (needs torch and stable-baselines3)."""
    from src.drl import policy_dict, train_drl

    t0 = time.time()
    model, log = train_drl(algo, board, timesteps, seed, eval_every_steps=max(1000, timesteps // 60), eval_games=50)
    secs = time.time() - t0
    out = _measure(board, policy_dict(model, board), log.eval_success, list(log.eval_timestep), secs, int(timesteps))
    out["curve"] = {"steps": list(map(int, log.eval_timestep)), "success": list(map(float, log.eval_success))}
    return out


def _measure(board: BoardConfig, agent_or_policy: Any, eval_success: list[float], steps: list[int], secs: float, total_steps: int) -> dict:
    final = evaluate_policy(DiceBoardEnv(board, "initial", seed=999), agent_or_policy, games=200, greedy=True)
    bfs_moves, _ = shortest_path(board)
    return {"n": board.n, "final_success": final["success_rate"], "final_moves": final["avg_moves"],
            "final_reward": final["avg_reward"], "bfs_moves": bfs_moves, "optimal_return": optimal_return(board),
            "gap_vs_bfs": final["avg_moves"] - bfs_moves, "steps_to_90": steps_to_level(eval_success, steps),
            "total_steps": total_steps, "time_s": secs}
