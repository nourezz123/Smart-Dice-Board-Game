"""Stage 6b: random dice (Markov reward process). Exact values vs Monte Carlo vs TD(0).

Usage:  python experiments/run_6b.py [--games 20000] [--td-episodes 20000 50000 50000] [--seeds 3]
Writes experiments/results/ext6b_table.csv, ext6b_values_board1.csv (and ext6b_values_board1.html if plotly is installed).
Checkpoint 6b (Board 1): TD(0) value error <= 2.5 reward points (max over squares), rolls-to-go error <= 0.5 rolls,
Monte Carlo win rate within 3 standard errors of the exact value.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bfs import optimal_return, shortest_path  # noqa: E402
from src.boards import get_board  # noqa: E402
from src.extensions.stochastic import BIG, exact_stats, monte_carlo, occupiable_squares, td0  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
TOL_VALUE, TOL_ROLLS, SE_MULT = 2.5, 0.5, 3.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20000)
    ap.add_argument("--td-episodes", type=int, nargs=3, default=[20000, 50000, 50000])
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows, ok_all = [], True
    for bid, td_eps in zip((1, 2, 3), args.td_episodes):
        board = get_board(bid)
        ex = exact_stats(board)
        occ = occupiable_squares(board)
        mc = monte_carlo(board, args.games, seed=0)
        se = float(np.sqrt(ex["win_prob"] * (1 - ex["win_prob"]) / args.games))
        mcv = monte_carlo(board, args.games, seed=1, max_steps=BIG, collect_values=True)
        td_v = [td0(board, td_eps, s) for s in range(args.seeds)]
        td_r = [td0(board, td_eps, s, cost="rolls") for s in range(args.seeds)]
        e_v = [np.abs(v[occ] - ex["value"][occ]) for v in td_v]
        e_r = [np.abs(v[occ] - ex["rolls_to_go"][occ]) for v in td_r]
        mc_ok = bool(np.isfinite(mcv["value"][occ]).all())
        e_mc = np.abs(mcv["value"][occ] - ex["value"][occ]) if mc_ok else np.array([np.nan])
        bfs_moves, _ = shortest_path(board)
        row = {
            "board": bid, "limit": ex["limit"],
            "win_prob_exact": round(ex["win_prob"], 4), "win_prob_mc": round(mc["win_rate"], 4), "mc_se": round(se, 4),
            "reward_exact_limit": round(ex["expected_reward"], 2), "reward_mc_limit": round(mc["mean_reward"], 2),
            "rolls_exact_no_limit": round(ex["expected_rolls"], 2), "rolls_mc_no_limit": round(mcv["mean_rolls"], 2),
            "td_episodes": td_eps, "td_value_err_max": round(float(np.mean([e.max() for e in e_v])), 2),
            "td_value_err_mean": round(float(np.mean([e.mean() for e in e_v])), 2),
            "td_rolls_err_max": round(float(np.mean([e.max() for e in e_r])), 2),
            "mc_value_err_mean": round(float(np.nanmean(e_mc)), 2),
            "best_reward_with_choice": optimal_return(board), "bfs_rolls_with_choice": bfs_moves,
        }
        rows.append(row)
        if bid == 1:
            ok = (row["td_value_err_max"] <= TOL_VALUE and row["td_rolls_err_max"] <= TOL_ROLLS
                  and abs(mc["win_rate"] - ex["win_prob"]) <= SE_MULT * se)
            ok_all = ok
            pd.DataFrame({"square": occ, "value_exact": ex["value"][occ], "value_mc": mcv["value"][occ],
                          "value_td": np.mean(td_v, axis=0)[occ], "rolls_exact": ex["rolls_to_go"][occ],
                          "rolls_td": np.mean(td_r, axis=0)[occ]}).round(2).to_csv(OUT / "ext6b_values_board1.csv", index=False)
            try:
                import plotly.graph_objects as go
                fig = go.Figure()
                for name, col in (("exact", "value_exact"), ("Monte Carlo", "value_mc"), ("TD(0)", "value_td")):
                    d = pd.read_csv(OUT / "ext6b_values_board1.csv")
                    fig.add_trace(go.Scatter(x=d["square"], y=d[col], mode="lines+markers", name=name))
                fig.update_layout(title="Board 1, random dice: value of each square", xaxis_title="square", yaxis_title="expected total reward to the goal")
                fig.write_html(OUT / "ext6b_values_board1.html", include_plotlyjs="cdn")
            except ImportError:
                pass
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "ext6b_table.csv", index=False)
    print(table.T.to_string(header=False))
    print(f"\nCheckpoint 6b (Board 1): {'PASS' if ok_all else 'FAIL'}  "
          f"(TD value err <= {TOL_VALUE}, TD rolls err <= {TOL_ROLLS}, MC win rate within {SE_MULT} SE of exact)")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
