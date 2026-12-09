"""Checkpoint 3 evidence script (Board 1, seeds 0 and 1).

Trains Q-Learning, SARSA, Expected SARSA (eval_every=10) and SB3 DQN, PPO, A2C
(Board-1 timestep budget, eval every 500 steps), then writes the metrics table
and every required figure.

Rerun:  python experiments/checkpoint_3.py
Outputs: experiments/results/checkpoint_3/
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents import make_agent  # noqa: E402
from src.boards import get_board
from src.config import DEFAULT_HPARAMS, DRL_TIMESTEPS_BY_BOARD
from src.drl import policy_dict, train_drl
from src.env import DiceBoardEnv
from src.metrics import results_table, summarize_run
from src.plots import (
    board_figure,
    plot_drl_comparison,
    plot_moves,
    plot_policy_heatmap,
    plot_qlearning_vs_sarsa,
    plot_reward,
    plot_success,
    save_figures,
)
from src.train import train

OUT_DIR = Path(__file__).resolve().parent / "results" / "checkpoint_3"
SEEDS = (0, 1)
TAB_ALGOS = ("qlearning", "sarsa", "expected_sarsa")
DRL_ALGOS = ("dqn", "ppo", "a2c")
TAB_EPISODES = 2000
TAB_EVAL_EVERY = 10
DRL_EVAL_STEPS = 500


def run_tabular(algo: str, seed: int):
    """Train one tabular agent on Board 1; return (log, agent)."""
    board = get_board(1)
    env = DiceBoardEnv(board, seed=seed)
    agent = make_agent(
        algo,
        n_states=board.n,
        alpha=DEFAULT_HPARAMS["alpha"],
        gamma=DEFAULT_HPARAMS["gamma"],
        epsilon_start=DEFAULT_HPARAMS["epsilon_start"],
        epsilon_end=DEFAULT_HPARAMS["epsilon_end"],
        decay_episodes=int(DEFAULT_HPARAMS["decay_fraction"] * TAB_EPISODES),
        rng=np.random.default_rng(seed),
    )
    log = train(env, agent, episodes=TAB_EPISODES, eval_every=TAB_EVAL_EVERY, eval_games=100, seed=seed)
    return log, agent


def run_drl(algo: str, seed: int):
    """Train one SB3 agent on Board 1; return (log, policy dict)."""
    board = get_board(1)
    model, log = train_drl(algo, board_id=1, total_timesteps=int(DRL_TIMESTEPS_BY_BOARD[1]), seed=seed,
                           eval_every_steps=DRL_EVAL_STEPS)
    return log, policy_dict(model, board)


def main() -> None:
    """Run all 12 Board-1 runs, then save the table and figures."""
    board = get_board(1)
    logs: dict[str, list] = {}
    summaries: list[dict] = []
    best_q = None
    for algo in (*TAB_ALGOS, *DRL_ALGOS):
        for seed in SEEDS:
            t0 = time.time()
            if algo in TAB_ALGOS:
                log, agent = run_tabular(algo, seed)
                summ = summarize_run(log, board, agent, algo=algo, board_id=1)
                if algo == "qlearning" and seed == 0:
                    best_q = agent.q
            else:
                log, policy = run_drl(algo, seed)
                summ = summarize_run(log, board, policy, algo=algo, board_id=1)
            summ["seed"] = seed
            summ["time_s"] = round(time.time() - t0, 1)
            logs.setdefault(algo, []).append(log)
            summaries.append(summ)
            print(f"{algo} seed={seed} success={summ['train_success_rate']:.3f} gap={summ['gap']} "
                  f"practical_conv={summ['practical_conv']} optimal_conv={summ['optimal_conv']} time={summ['time_s']}s", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = results_table(summaries)
    table.to_csv(OUT_DIR / "results_table_board1.csv", index=False)
    print(table[["algo", "n_seeds", "n_converged", "train_success_rate_mean", "eval_final_moves_mean", "gap_mean",
                 "practical_conv_mean", "optimal_conv_mean"]].to_string(index=False), flush=True)

    figs = {
        "reward": plot_reward(logs),
        "moves": plot_moves(logs),
        "success": plot_success(logs),
        "qlearning_vs_sarsa": plot_qlearning_vs_sarsa(logs),
        "drl_comparison_episodes": plot_drl_comparison(logs, x="episodes"),
        "drl_comparison_timesteps": plot_drl_comparison(logs, x="timesteps"),
        "policy_heatmap": plot_policy_heatmap(board, best_q),
        "board": board_figure(board, token_position=1),
    }
    paths = save_figures(figs, OUT_DIR)
    print("Files:", *[p.name for p in paths], sep="\n  ", flush=True)


if __name__ == "__main__":
    main()
