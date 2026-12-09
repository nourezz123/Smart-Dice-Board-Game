"""Stage 6d: tabular Q-Learning vs DQN (and PPO) on boards larger than Board 3.

Usage:  python experiments/run_6d.py [--sizes 200 500] [--algos qlearning dqn ppo] [--seeds 3] [--scale 1.0]
Quick test:  python experiments/run_6d.py --sizes 200 --algos qlearning dqn --seeds 1 --scale 0.05
Writes experiments/results/ext6d_raw.csv, ext6d_table.csv, ext6d_curves.json and ext6d_curves.html (if plotly is installed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.extensions.larger_boards import DRL_TIMESTEPS, TABULAR_EPISODES, make_large_board, run_drl, run_tabular  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
TABULAR = {"qlearning", "sarsa"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[200, 500])
    ap.add_argument("--algos", nargs="+", default=["qlearning", "dqn", "ppo"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. _N500 (so separate runs do not overwrite each other)")
    ap.add_argument("--board-seed", type=int, default=0, help="seed of the random board generator")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows, curves = [], {}
    for n in args.sizes:
        board, used = make_large_board(n, args.board_seed)
        print(f"\nN={n}: random board (seed {used}), {len(board.snakes)} snakes, {len(board.ladders)} ladders", flush=True)
        for algo in args.algos:
            for seed in range(args.seeds):
                if algo in TABULAR:
                    res = run_tabular(board, algo, seed, max(200, int(TABULAR_EPISODES.get(n, 200 * n) * args.scale)))
                else:
                    res = run_drl(board, algo, seed, max(5000, int(DRL_TIMESTEPS.get(n, 3000 * n) * args.scale)))
                curves[f"{n}|{algo}|{seed}"] = res.pop("curve")
                res.update({"board_seed": used, "algo": algo, "seed": seed})
                rows.append(res)
                # save after every run: a stopped or crashed run keeps everything finished so far
                pd.DataFrame(rows).to_csv(OUT / f"ext6d_raw{args.tag}.csv", index=False)
                (OUT / f"ext6d_curves{args.tag}.json").write_text(json.dumps(curves))
                print(f"  {algo:9s} seed {seed}: success {res['final_success']:.2f} moves {res['final_moves']:.1f} "
                      f"(BFS {res['bfs_moves']}) steps_to_90 {res['steps_to_90']} time {res['time_s']:.0f}s", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / f"ext6d_raw{args.tag}.csv", index=False)
    table = raw.groupby(["n", "algo"], sort=False).agg(
        n_seeds=("seed", "count"), success=("final_success", "mean"), moves=("final_moves", "mean"),
        bfs_moves=("bfs_moves", "first"), gap_vs_bfs=("gap_vs_bfs", "mean"),
        steps_to_90=("steps_to_90", "median"), n_reached=("steps_to_90", lambda s: int(s.notna().sum())),
        total_steps=("total_steps", "mean"), time_s=("time_s", "mean"),
    ).round(2).reset_index()
    table.to_csv(OUT / f"ext6d_table{args.tag}.csv", index=False)
    print("\n", table.to_string(index=False))

    try:
        import plotly.graph_objects as go
    except ImportError:
        return
    for n in args.sizes:
        fig = go.Figure()
        for key, c in curves.items():
            kn, algo, seed = key.split("|")
            if int(kn) == n:
                fig.add_trace(go.Scatter(x=c["steps"], y=c["success"], mode="lines", name=f"{algo} seed {seed}", legendgroup=algo))
        fig.update_layout(title=f"Success rate vs environment steps, N={n}", xaxis_title="environment steps", yaxis_title="greedy success rate", xaxis_type="log")
        fig.write_html(OUT / f"ext6d_curves_N{n}{args.tag}.html", include_plotlyjs="cdn")


if __name__ == "__main__":
    main()
