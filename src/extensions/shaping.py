"""Stage 6a (Challenge 6): how the reward function changes learning and the learned policy.

Presets compared against the default ("initial"): "sparse", "shaped" (+0.1 * progress),
"high_penalty" (snake -50) and "step_cost_heavy" (step -5). Success rate and number of moves do not
depend on the reward, so every preset is judged with the same measures: success, average moves,
gap to the BFS optimum, and the episodes until the greedy policy wins every evaluation game
(from then on, for all later evaluations). The behaviour of the final greedy policy is also
described (ladders used, snakes hit), to expose unintended effects of a reward.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.agents import make_agent
from src.bfs import has_positive_reward_cycle, optimal_return, shortest_path
from src.boards import BOARDS, BoardConfig, get_board
from src.config import DEFAULT_HPARAMS, EPISODES_BY_BOARD, REWARD_PRESETS
from src.env import DiceBoardEnv
from src.evaluate import evaluate_policy
from src.metrics import optimal_convergence
from src.train import train

PRESETS = ["initial", "sparse", "shaped", "high_penalty", "step_cost_heavy"]
SUSTAINED_SUCCESS = 0.999


def sustained_success_episode(log: Any, level: float = SUSTAINED_SUCCESS) -> int | None:
    """First evaluation episode from which every later greedy evaluation has success >= level."""
    eps, succ = list(log.eval_episode), list(log.eval_success)
    if not eps:
        return None
    for i in range(len(eps)):
        if all(x >= level for x in succ[i:]):
            return int(eps[i])
    return None


def greedy_behaviour(board: BoardConfig, agent: Any) -> dict:
    """Play one game with the greedy policy and count what happened on the way."""
    env = DiceBoardEnv(board, "initial", seed=0)
    s = env.reset()
    ladders = snakes = invalid = moves = 0
    done = False
    while not done:
        _, _, done, info = env.step(int(agent.select_action(s, greedy=True)))
        moves += 1
        ladders += info["event"] == "ladder"
        snakes += info["event"] == "snake"
        invalid += bool(info["invalid"])
        s = env.state
    return {"game_moves": moves, "game_ladders": ladders, "game_snakes": snakes, "game_invalid": invalid,
            "game_won": env.state == env.n}


def run_preset(board: BoardConfig, board_id: int, algo: str, preset: str, seed: int, episodes: int | None = None) -> dict:
    """Train one tabular agent with one reward preset and measure the result."""
    episodes = episodes or EPISODES_BY_BOARD.get(board_id, 5000)
    env = DiceBoardEnv(board, preset, seed=seed)
    agent = make_agent(algo, board.n + 1, 6, DEFAULT_HPARAMS["alpha"], DEFAULT_HPARAMS["gamma"],
                       DEFAULT_HPARAMS["epsilon_start"], DEFAULT_HPARAMS["epsilon_end"],
                       int(DEFAULT_HPARAMS["decay_fraction"] * episodes), np.random.default_rng(seed))
    t0 = time.time()
    log = train(env, agent, episodes, eval_every=max(5, episodes // 200), seed=seed)  # fine evaluation grid: the learning speed is visible
    secs = time.time() - t0
    # judged with the default reward env: success and moves do not depend on the reward anyway
    final = evaluate_policy(DiceBoardEnv(board, "initial", seed=seed), agent, games=200, greedy=True)
    bfs_moves, _ = shortest_path(board)
    # first evaluation whose greedy games always win AND earn the best possible reward of THIS preset
    # (the exact DP optimum ignores the progress bonus, so "shaped" has no such value)
    opt = None if preset == "shaped" else optimal_return(board, REWARD_PRESETS[preset])
    out = {"board": board_id, "algo": algo, "preset": preset, "seed": seed, "episodes": episodes,
           "final_success": final["success_rate"], "final_moves": final["avg_moves"],
           "bfs_moves": bfs_moves, "gap_vs_bfs": final["avg_moves"] - bfs_moves,
           "sustained_episode": sustained_success_episode(log), "sustained90_episode": sustained_success_episode(log, 0.9),
           "optimal_episode": None if opt is None else optimal_convergence(log, board, opt), "preset_optimum": opt,
           "time_s": secs}
    out.update(greedy_behaviour(board, agent))
    return out


def loop_board(board_id: int = 3) -> BoardConfig:
    """Board 3 as first designed (snake 87 -> 24): it has a reward cycle under the default reward."""
    b = get_board(board_id)
    snakes = dict(b.snakes)
    snakes[87] = 24
    return BoardConfig(n=b.n, snakes=snakes, ladders=dict(b.ladders))


def reward_cycle_report() -> dict:
    """Does the default reward give a positive cycle on each board and on the original Board 3?"""
    boards = {f"board{k}": BOARDS[k] for k in BOARDS}
    boards["board3_original_87to24"] = loop_board()
    return {name: {preset: bool(has_positive_reward_cycle(b, REWARD_PRESETS[preset])) for preset in PRESETS if preset != "shaped"}
            for name, b in boards.items()}
