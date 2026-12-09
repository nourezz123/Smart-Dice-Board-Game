"""Stage 6 sweeps (tabular only, cheap): hyperparameters, exploration, training budget, snakes and ladders.

Everything uses the same agents, environment and training loop as the main experiments.
Each run is judged by: final success, final moves and gap to BFS (greedy policy, 200 games),
and the first episode from which the greedy policy always wins and earns the best possible reward
(exact dynamic-programming optimum, as in Stage 6a).
"""

from __future__ import annotations

import time

import numpy as np

from src.agents import make_agent
from src.bfs import has_positive_reward_cycle, optimal_return, shortest_path
from src.boards import BoardConfig, random_board
from src.config import DEFAULT_HPARAMS
from src.env import DiceBoardEnv
from src.evaluate import evaluate_policy
from src.metrics import optimal_convergence
from src.train import train


def run_cfg(board: BoardConfig, algo: str, seed: int, episodes: int, alpha: float | None = None, gamma: float | None = None,
            eps_start: float | None = None, eps_end: float | None = None, decay_fraction: float | None = None) -> dict:
    """Train one tabular agent with the given hyperparameters (None = project default) and measure it."""
    h = DEFAULT_HPARAMS
    alpha = h["alpha"] if alpha is None else alpha
    gamma = h["gamma"] if gamma is None else gamma
    eps_start = h["epsilon_start"] if eps_start is None else eps_start
    eps_end = h["epsilon_end"] if eps_end is None else eps_end
    decay_fraction = h["decay_fraction"] if decay_fraction is None else decay_fraction
    env = DiceBoardEnv(board, "initial", seed=seed)
    agent = make_agent(algo, board.n + 1, 6, alpha, gamma, eps_start, eps_end, max(1, int(decay_fraction * episodes)),
                       np.random.default_rng(seed))
    t0 = time.time()
    log = train(env, agent, episodes, eval_every=max(5, episodes // 200), eval_games=50, seed=seed)
    secs = time.time() - t0
    final = evaluate_policy(DiceBoardEnv(board, "initial", seed=999), agent, games=200, greedy=True)
    bfs_moves, _ = shortest_path(board)
    best = optimal_return(board)
    return {"algo": algo, "seed": seed, "episodes": episodes, "final_success": final["success_rate"],
            "final_moves": final["avg_moves"], "final_reward": final["avg_reward"], "best_reward": best,
            "reached_best_reward": bool(final["success_rate"] >= 0.999 and final["avg_reward"] >= best - 1.0),
            "gap_vs_bfs": final["avg_moves"] - bfs_moves, "ep_to_optimal": optimal_convergence(log, board, best), "time_s": secs}


def zone_board(n: int, n_snakes: int, n_ladders: int, seed: int, snake_zone: str = "any", max_tries: int = 3000) -> BoardConfig | None:
    """Random board without a positive reward cycle; snake_zone 'early' (all snake starts in the lower half),
    'late' (upper half) or 'any'. Returns None if none was found in max_tries draws."""
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        b = random_board(n, n_snakes, n_ladders, rng)
        starts = list(b.snakes)
        if snake_zone == "early" and starts and max(starts) > n // 2:
            continue
        if snake_zone == "late" and starts and min(starts) <= n // 2:
            continue
        if not has_positive_reward_cycle(b):
            return b
    return None
