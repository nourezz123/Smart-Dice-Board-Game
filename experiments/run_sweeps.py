"""Sweeps for the report (questions 4, 7, 8, 14). Tabular methods only, a few minutes in total.

Usage:  python experiments/run_sweeps.py [--only hyper epsilon budget jumps] [--seeds 5] [--quick]
Writes experiments/results/sweep_<name>.csv and prints a summary table for each sweep.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.boards import get_board  # noqa: E402
from src.extensions.sweeps import run_cfg, zone_board  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
ALGOS = ["qlearning", "sarsa"]
BOARD_ID = 3
EPISODES = 20000


def summarize(raw: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Mean over runs of the final metrics, median episodes to the best reward, and how many runs reached it."""
    return raw.groupby(keys, sort=False).agg(
        runs=("seed", "count"), success=("final_success", "mean"), moves=("final_moves", "mean"), gap_vs_bfs=("gap_vs_bfs", "mean"),
        reached_best=("reached_best_reward", "sum"), ep_to_optimal=("ep_to_optimal", "median"), time_s=("time_s", "mean"),
    ).round(3).reset_index()


def sweep_grid(name: str, settings: list[tuple[str, dict]], seeds: int, scale: float) -> None:
    """Run every setting for both algorithms and seeds on the default board; save and print."""
    board = get_board(BOARD_ID)
    rows = []
    for label, kw in settings:
        for algo in ALGOS:
            for seed in range(seeds):
                eps = max(100, int(kw.get("episodes", EPISODES) * scale))
                rest = {k: v for k, v in kw.items() if k != "episodes"}
                r = run_cfg(board, algo, seed, eps, **rest)
                r.update({"setting": label})
                rows.append(r)
        print(f"  {name}: {label} done", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / f"sweep_{name}_raw.csv", index=False)
    table = summarize(raw, ["setting", "algo"])
    table.to_csv(OUT / f"sweep_{name}.csv", index=False)
    print(f"\n== {name} (Board {BOARD_ID}) ==\n{table.to_string(index=False)}\n", flush=True)


def sweep_jumps(seeds: int, scale: float) -> None:
    """Random 100-square boards with different numbers / positions of snakes and ladders (Q-Learning)."""
    settings = [("snakes=0,ladders=8", 0, 8, "any"), ("snakes=4,ladders=8", 4, 8, "any"), ("snakes=8,ladders=8", 8, 8, "any"),
                ("snakes=16,ladders=8", 16, 8, "any"), ("snakes=8,ladders=0", 8, 0, "any"), ("snakes=8,ladders=4", 8, 4, "any"),
                ("snakes=8,ladders=16", 8, 16, "any"), ("snakes=8,ladders=8 (snakes early)", 8, 8, "early"),
                ("snakes=8,ladders=8 (snakes late)", 8, 8, "late")]
    rows = []
    for label, ns, nl, zone in settings:
        made = 0
        for b in range(seeds * 2):  # 10 boards by default
            board = zone_board(100, ns, nl, seed=1000 + b, snake_zone=zone)
            if board is None:
                continue
            r = run_cfg(board, "qlearning", seed=b, episodes=max(100, int(EPISODES * scale)))
            r.update({"setting": label, "board_seed": 1000 + b, "bfs_moves": r["final_moves"] - r["gap_vs_bfs"]})
            rows.append(r)
            made += 1
        print(f"  jumps: {label}: {made} boards", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "sweep_jumps_raw.csv", index=False)
    table = summarize(raw, ["setting"])
    table["bfs_moves"] = raw.groupby("setting", sort=False)["bfs_moves"].mean().round(2).values
    table.to_csv(OUT / "sweep_jumps.csv", index=False)
    print(f"\n== jumps (random 100-square boards, Q-Learning) ==\n{table.to_string(index=False)}\n", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=["hyper", "epsilon", "budget", "jumps"], choices=["hyper", "epsilon", "budget", "jumps"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="10% of the episodes, for a test run")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    scale = 0.1 if args.quick else 1.0
    if "hyper" in args.only:
        s = [(f"alpha={a}", {"alpha": a}) for a in (0.01, 0.05, 0.1, 0.3, 0.5)]
        s += [(f"gamma={g}", {"gamma": g}) for g in (0.8, 0.9, 0.95, 0.99, 0.999)]
        sweep_grid("hyper", s, args.seeds, scale)
    if "epsilon" in args.only:
        s = [(f"eps_end={e}", {"eps_end": e}) for e in (0.0, 0.05, 0.2, 0.5)]
        s += [(f"decay_fraction={d}", {"decay_fraction": d}) for d in (0.1, 0.4, 0.7, 1.0)]
        s += [("no exploration (eps=0 always)", {"eps_start": 0.0, "eps_end": 0.0}),
              ("constant eps=0.3", {"eps_start": 0.3, "eps_end": 0.3})]
        sweep_grid("epsilon", s, args.seeds, scale)
    if "budget" in args.only:
        s = [(f"episodes={e}", {"episodes": e}) for e in (100, 300, 1000, 3000, 10000, 20000)]
        sweep_grid("budget", s, args.seeds, 1.0 if not args.quick else 1.0)
    if "jumps" in args.only:
        sweep_jumps(args.seeds, scale)


if __name__ == "__main__":
    main()
