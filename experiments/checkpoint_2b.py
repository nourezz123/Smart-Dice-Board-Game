"""Checkpoint 2B evidence script (Board 1, 5 seeds).

Runs tabular Q-Learning / SARSA (eval_every=10) and SB3 DQN / PPO / A2C
(total_timesteps=Board-1 budget, eval_every_steps=500) on Board 1,
seeds 0-4, and saves per-run raw results plus an aggregated table.

Rerun:  python experiments/checkpoint_2b.py
Outputs: experiments/checkpoint_2b_raw.csv, experiments/checkpoint_2b_table.csv
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from src.agents import make_agent
from src.bfs import shortest_path
from src.boards import get_board
from src.config import DEFAULT_HPARAMS, DRL_TIMESTEPS_BY_BOARD
from src.drl import policy_dict, train_drl
from src.env import DiceBoardEnv
from src.evaluate import compare_with_bfs, evaluate_policy

OUT_RAW = Path(__file__).resolve().parent / "checkpoint_2b_raw.csv"
OUT_TABLE = Path(__file__).resolve().parent / "checkpoint_2b_table.csv"

TAB_EVAL_EVERY = 10
TAB_EPISODES = 2000
DRL_EVAL_STEPS = 500


def prac_conv(eval_points: list, eval_success: list[float]) -> int | None:
    """First point with 3 consecutive evals >= 0.95 (None if never)."""
    for i in range(len(eval_success) - 2):
        if all(s >= 0.95 for s in eval_success[i : i + 3]):
            return eval_points[i]
    return None


def run_tabular(algo: str, seed: int) -> dict:
    """Train a tabular agent and return the raw per-run record."""
    board = get_board(1)
    t0 = time.time()
    env = DiceBoardEnv(board, seed=seed)
    decay = int(DEFAULT_HPARAMS["decay_fraction"] * TAB_EPISODES)
    agent = make_agent(
        algo,
        n_states=board.n,
        alpha=DEFAULT_HPARAMS["alpha"],
        gamma=DEFAULT_HPARAMS["gamma"],
        epsilon_start=DEFAULT_HPARAMS["epsilon_start"],
        epsilon_end=DEFAULT_HPARAMS["epsilon_end"],
        decay_episodes=decay,
        rng=np.random.default_rng(seed),
    )
    log = train(env, agent, episodes=TAB_EPISODES, eval_every=TAB_EVAL_EVERY, eval_games=100, seed=seed)
    dt = time.time() - t0
    res = evaluate_policy(DiceBoardEnv(board, seed=999), agent, games=100, greedy=True)
    cmp = compare_with_bfs(board, agent)
    return {
        "algo": algo,
        "seed": seed,
        "success": float(res["success_rate"]),
        "moves": float(res["avg_moves"]),
        "learned": "" if cmp["learned_moves"] is None else int(cmp["learned_moves"]),
        "gap": "" if cmp["gap"] is None else int(cmp["gap"]),
        "conv_ep": "" if prac_conv(log.eval_episode, log.eval_success) is None else int(prac_conv(log.eval_episode, log.eval_success)),
        "conv_ts": "",
        "time_s": round(dt, 1),
    }


def run_drl(algo: str, seed: int) -> dict:
    """Train an SB3 agent and return the raw per-run record."""
    board = get_board(1)
    total = int(DRL_TIMESTEPS_BY_BOARD[1])
    t0 = time.time()
    model, log = train_drl(algo, board_id=1, total_timesteps=total, seed=seed, eval_every_steps=DRL_EVAL_STEPS)
    dt = time.time() - t0
    pol = policy_dict(model, board)
    res = evaluate_policy(DiceBoardEnv(board, seed=999), pol, games=100, greedy=True)
    cmp = compare_with_bfs(board, pol)
    conv_ep = prac_conv(log.eval_episode, log.eval_success)
    conv_ts = prac_conv(log.eval_timestep, log.eval_success)
    return {
        "algo": algo,
        "seed": seed,
        "success": float(res["success_rate"]),
        "moves": float(res["avg_moves"]),
        "learned": "" if cmp["learned_moves"] is None else int(cmp["learned_moves"]),
        "gap": "" if cmp["gap"] is None else int(cmp["gap"]),
        "conv_ep": "" if conv_ep is None else int(conv_ep),
        "conv_ts": "" if conv_ts is None else int(conv_ts),
        "time_s": round(dt, 1),
    }


def main() -> None:
    """Run all 25 Board-1 runs and save raw + aggregated tables."""
    from src.train import train  # local import: keeps module import light

    global train  # noqa: PLW0603 (used by run_tabular)
    board = get_board(1)
    opt, _ = shortest_path(board)
    print(f"BFS optimum Board1: {opt}", flush=True)
    rows: list[dict] = []
    for algo in ("qlearning", "sarsa"):
        for seed in range(5):
            rec = run_tabular(algo, seed)
            rows.append(rec)
            print(f'TAB {rec["algo"]} seed={seed} ' + " ".join(f"{k}={rec[k]}" for k in ("success", "moves", "learned", "gap", "conv_ep", "time_s")), flush=True)
    for algo in ("dqn", "ppo", "a2c"):
        for seed in range(5):
            rec = run_drl(algo, seed)
            rows.append(rec)
            print(f'DRL {rec["algo"]} seed={seed} ' + " ".join(f"{k}={rec[k]}" for k in ("success", "moves", "learned", "gap", "conv_ep", "conv_ts", "time_s")), flush=True)
    OUT_RAW.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_RAW, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["algo", "seed", "success", "moves", "learned", "gap", "conv_ep", "conv_ts", "time_s"])
        w.writeheader()
        w.writerows(rows)
    # Aggregate: one row per algo, mean +/- sample-std over seeds.
    algos = ["qlearning", "sarsa", "dqn", "ppo", "a2c"]
    with open(OUT_TABLE, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["algo", "n", "n_converged", "success_mean", "success_std", "moves_mean", "moves_std", "gap_mean", "conv_ep_mean", "conv_ep_std", "conv_ts_mean", "conv_ts_std", "time_mean", "time_std"])
        w.writeheader()
        for algo in algos:
            sub = [r for r in rows if r["algo"] == algo]
            succ = np.array([r["success"] for r in sub], dtype=float)
            mov = np.array([r["moves"] for r in sub], dtype=float)
            gaps = np.array([r["gap"] for r in sub if r["gap"] != ""], dtype=float)
            ceps = np.array([r["conv_ep"] for r in sub if r["conv_ep"] != ""], dtype=float)
            cts = np.array([r["conv_ts"] for r in sub if r["conv_ts"] != ""], dtype=float)
            times = np.array([r["time_s"] for r in sub], dtype=float)
            w.writerow({
                "algo": algo,
                "n": len(sub),
                "n_converged": int(len(ceps)),
                "success_mean": round(float(np.mean(succ)), 4),
                "success_std": round(float(np.std(succ, ddof=1)) if len(succ) > 1 else 0.0, 4),
                "moves_mean": round(float(np.mean(mov)), 4),
                "moves_std": round(float(np.std(mov, ddof=1)) if len(mov) > 1 else 0.0, 4),
                "gap_mean": round(float(np.mean(gaps)), 4) if len(gaps) else "",
                "conv_ep_mean": round(float(np.mean(ceps)), 1) if len(ceps) else "",
                "conv_ep_std": round(float(np.std(ceps, ddof=1)) if len(ceps) > 1 else 0.0, 1),
                "conv_ts_mean": round(float(np.mean(cts)), 1) if len(cts) else "",
                "conv_ts_std": round(float(np.std(cts, ddof=1)) if len(cts) > 1 else 0.0, 1),
                "time_mean": round(float(np.mean(times)), 1),
                "time_std": round(float(np.std(times, ddof=1)) if len(times) > 1 else 0.0, 1),
            })
    print(f"Saved {OUT_RAW} and {OUT_TABLE}", flush=True)


if __name__ == "__main__":
    main()
