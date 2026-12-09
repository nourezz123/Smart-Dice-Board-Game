"""Stage 4: full experiments (board x algorithm x seed), resumable.

Example:
    python experiments/run_experiments.py --boards 1 2 3 \
        --algos qlearning sarsa expected_sarsa dqn ppo a2c \
        --seeds 0-9 --drl-seeds 0-4 --out experiments/results

Quick smoke test (about 5% of the budget):
    python experiments/run_experiments.py --boards 1 --algos qlearning sarsa --seeds 0-1 --budget-scale 0.05 --out /tmp/smoke

Outputs under --out:
    runs/board{b}_{algo}_seed{s}.npz   per-run logs (+ q table / policy)
    runs/board{b}_{algo}_seed{s}.json  per-run summary (written last; marks the run complete)
    summary.csv                        one row per run
    results_table.csv                  one row per (board, algorithm): mean and std over seeds
    random_baseline.csv                random-policy numbers per board
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents import make_agent  # noqa: E402
from src.boards import get_board  # noqa: E402
from src.config import (  # noqa: E402
    DEFAULT_HPARAMS,
    DRL_SEEDS,
    DRL_TIMESTEPS_BY_BOARD,
    EPISODES_BY_BOARD,
    SEEDS,
)
from src.env import DiceBoardEnv  # noqa: E402
from src.evaluate import evaluate_policy, random_policy_baseline  # noqa: E402
from src.metrics import results_table, summarize_run  # noqa: E402
from src.results_io import load_summaries, run_done, save_run, summaries_frame  # noqa: E402
from src.train import train  # noqa: E402

TABULAR = ("qlearning", "sarsa", "expected_sarsa")
DRL = ("dqn", "ppo", "a2c")
FINAL_EVAL_GAMES = 200


def parse_seeds(tokens: list[str]) -> list[int]:
    """Accept '0-9', '3', or '0 2 5' style tokens."""
    seeds: list[int] = []
    for t in tokens:
        if "-" in t:
            lo, hi = t.split("-", 1)
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(t))
    return seeds


def train_one(board_id: int, algo: str, seed: int, scale: float):
    """Train one run; return (log, agent_or_policy, policy_dict)."""
    board = get_board(board_id)
    if algo in TABULAR:
        episodes = max(20, int(EPISODES_BY_BOARD[board_id] * scale))
        env = DiceBoardEnv(board, seed=seed)
        agent = make_agent(
            algo,
            n_states=board.n,
            alpha=DEFAULT_HPARAMS["alpha"],
            gamma=DEFAULT_HPARAMS["gamma"],
            epsilon_start=DEFAULT_HPARAMS["epsilon_start"],
            epsilon_end=DEFAULT_HPARAMS["epsilon_end"],
            decay_episodes=int(DEFAULT_HPARAMS["decay_fraction"] * episodes),
            rng=np.random.default_rng(seed),
        )
        eval_every = max(5, episodes // 200)
        log = train(env, agent, episodes=episodes, eval_every=eval_every, eval_games=100, seed=seed)
        return log, agent, agent.greedy_policy()
    from src.drl import policy_dict, train_drl  # imported lazily: torch is only needed for DRL

    total = max(2000, int(DRL_TIMESTEPS_BY_BOARD[board_id] * scale))
    model, log = train_drl(algo, board_id=board_id, total_timesteps=total, seed=seed,
                           eval_every_steps=max(500, total // 100))
    policy = policy_dict(model, board)
    return log, policy, policy


def run_one(out: Path, board_id: int, algo: str, seed: int, scale: float) -> dict:
    """Train, evaluate, summarise and save one run."""
    board = get_board(board_id)
    t0 = time.time()
    log, agent_or_policy, policy = train_one(board_id, algo, seed, scale)
    elapsed = time.time() - t0
    final = evaluate_policy(DiceBoardEnv(board, seed=999), agent_or_policy, games=FINAL_EVAL_GAMES, greedy=True)
    summary = summarize_run(log, board, agent_or_policy, algo=algo, board_id=board_id)
    summary.update({
        "seed": seed,
        "kind": "tabular" if algo in TABULAR else "drl",
        "time_s": round(elapsed, 2),
        "final_success": float(final["success_rate"]),
        "final_moves": float(final["avg_moves"]),
        "final_reward": float(final["avg_reward"]),
    })
    save_run(out, board_id, algo, seed, log, summary, policy)
    return summary


def save_random_baselines(out: Path, boards: list[int]) -> None:
    """Random-policy numbers per board -> random_baseline.csv."""
    rows = []
    for b in boards:
        board = get_board(b)
        res = random_policy_baseline(DiceBoardEnv(board, seed=0), games=1000)
        rows.append({"board_id": b, "squares": board.n, **res})
    pd.DataFrame(rows).to_csv(out / "random_baseline.csv", index=False)


def write_tables(out: Path, boards: list[int], algos: list[str]) -> pd.DataFrame:
    """Aggregate every saved run into summary.csv and results_table.csv."""
    rows = load_summaries(out, boards=boards, algos=algos)
    summaries_frame(rows).to_csv(out / "summary.csv", index=False)
    table = results_table(rows)
    table.to_csv(out / "results_table.csv", index=False)
    return table


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boards", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--algos", nargs="+", default=[*TABULAR, *DRL])
    ap.add_argument("--seeds", nargs="+", default=[f"0-{len(SEEDS) - 1}"], help="tabular seeds, e.g. 0-9")
    ap.add_argument("--drl-seeds", nargs="+", default=[f"0-{len(DRL_SEEDS) - 1}"], help="DRL seeds, e.g. 0-4")
    ap.add_argument("--out", default="experiments/results")
    ap.add_argument("--budget-scale", type=float, default=1.0, help="multiply episodes/timesteps (smoke tests only)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tab_seeds, drl_seeds = parse_seeds(args.seeds), parse_seeds(args.drl_seeds)
    jobs = [(b, a, s) for b in args.boards for a in args.algos for s in (drl_seeds if a in DRL else tab_seeds)]
    todo = [j for j in jobs if not run_done(out, *j)]
    print(f"{len(jobs)} runs planned, {len(jobs) - len(todo)} already done, {len(todo)} to run", flush=True)

    save_random_baselines(out, args.boards)
    t_start = time.time()
    for i, (b, a, s) in enumerate(todo, start=1):
        summ = run_one(out, b, a, s, args.budget_scale)
        done_t = time.time() - t_start
        eta = done_t / i * (len(todo) - i)
        print(f"[{i}/{len(todo)}] board {b} {a} seed {s}: success={summ['final_success']:.2f} "
              f"moves={summ['final_moves']:.2f} gap={summ['gap']} conv={summ['practical_conv']} "
              f"time={summ['time_s']}s eta={eta / 60:.1f}min", flush=True)

    table = write_tables(out, args.boards, args.algos)
    cols = [c for c in ("board", "algo", "n_seeds", "n_converged", "final_success_mean", "final_moves_mean",
                        "gap_mean", "practical_conv_mean", "time_s_mean") if c in table.columns]
    print(table[cols].to_string(index=False), flush=True)
    print(f"Saved results to {out}", flush=True)


if __name__ == "__main__":
    main()
