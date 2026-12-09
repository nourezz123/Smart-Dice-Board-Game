"""Stage 6a: reward-preset experiment (Challenge 6).

Usage:  python experiments/run_6a.py [--seeds 5] [--boards 1 2 3] [--algos qlearning sarsa] [--scale 1.0]
Writes experiments/results/ext6a_raw.csv, ext6a_table.csv, ext6a_loop.csv and ext6a_success.html (if plotly is installed).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.boards import get_board  # noqa: E402
from src.config import EPISODES_BY_BOARD  # noqa: E402
from src.extensions.shaping import PRESETS, loop_board, reward_cycle_report, run_preset  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--boards", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--algos", nargs="+", default=["qlearning", "sarsa"])
    ap.add_argument("--scale", type=float, default=1.0, help="fraction of the usual episodes (use 0.1 for a quick test)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for b in args.boards:
        for algo in args.algos:
            for preset in PRESETS:
                for seed in range(args.seeds):
                    eps = max(100, int(EPISODES_BY_BOARD[b] * args.scale))
                    rows.append(run_preset(get_board(b), b, algo, preset, seed, eps))
                r = [x for x in rows if x["board"] == b and x["algo"] == algo and x["preset"] == preset]
                print(f"board {b} {algo:9s} {preset:16s} success {np.mean([x['final_success'] for x in r]):.2f} "
                      f"gap {np.mean([x['gap_vs_bfs'] for x in r]):+.2f}", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "ext6a_raw.csv", index=False)

    g = raw.groupby(["board", "algo", "preset"], sort=False)
    table = g.agg(
        n_seeds=("seed", "count"),
        success=("final_success", "mean"),
        moves=("final_moves", "mean"),
        gap_vs_bfs=("gap_vs_bfs", "mean"),
        ep_to_90=("sustained90_episode", "median"),
        conv_episode=("sustained_episode", "median"),
        ep_to_optimal=("optimal_episode", "median"),
        n_optimal=("optimal_episode", lambda s: int(s.notna().sum())),
        n_converged=("sustained_episode", lambda s: int(s.notna().sum())),
        ladders_in_game=("game_ladders", "mean"),
        snakes_in_game=("game_snakes", "mean"),
        time_s=("time_s", "mean"),
    ).round(3).reset_index()
    table.to_csv(OUT / "ext6a_table.csv", index=False)
    print("\n", table.to_string(index=False))

    # the old Board 3 reward loop, as a reward-design example (default reward; board with snake 87 -> 24)
    loop = [dict(run_preset(loop_board(), 3, a, "initial", s, max(100, int(EPISODES_BY_BOARD[3] * args.scale))), board_name="board3_original_87to24")
            for a in args.algos for s in range(min(args.seeds, 3))]
    pd.DataFrame(loop).to_csv(OUT / "ext6a_loop.csv", index=False)
    print("\nOriginal Board 3 (reward cycle) under the default reward:")
    print(pd.DataFrame(loop).groupby("algo")[["final_success", "final_moves"]].mean().round(3).to_string())
    print("\nPositive reward cycle present?", reward_cycle_report())


if __name__ == "__main__":
    main()
