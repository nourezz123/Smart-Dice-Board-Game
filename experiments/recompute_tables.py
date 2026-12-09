"""Recompute the convergence metrics from saved runs (no retraining) and rewrite the tables.

Use after changing a metric definition:  python experiments/recompute_tables.py [--out experiments/results]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.boards import get_board  # noqa: E402
from src.metrics import optimal_convergence, optimal_convergence_timestep, practical_convergence, practical_convergence_timestep  # noqa: E402
from src.bfs import optimal_return  # noqa: E402
from src.results_io import load_log, load_summaries, summaries_frame  # noqa: E402
from src.metrics import results_table  # noqa: E402


def main() -> None:
    """Refresh convergence fields in every run summary, then rewrite summary.csv and results_table.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/results")
    out = Path(ap.parse_args().out)
    best = {b: optimal_return(get_board(b)) for b in (1, 2, 3)}
    for js in sorted((out / "runs").glob("*.json")):
        s = json.loads(js.read_text(encoding="utf-8"))
        log = load_log(js.with_suffix(".npz"))
        board = get_board(s["board_id"])
        s["optimal_return"] = best[s["board_id"]]
        s["optimal_conv"] = optimal_convergence(log, board, best[s["board_id"]])
        s["optimal_conv_ts"] = optimal_convergence_timestep(log, board, best[s["board_id"]])
        s["practical_conv"] = practical_convergence(log)
        s["practical_conv_ts"] = practical_convergence_timestep(log)
        js.write_text(json.dumps(s, allow_nan=True), encoding="utf-8")
    rows = load_summaries(out)
    summaries_frame(rows).to_csv(out / "summary.csv", index=False)
    table = results_table(rows)
    table.to_csv(out / "results_table.csv", index=False)
    cols = ["board", "algo", "n_seeds", "optimal_return", "final_reward_mean", "optimal_conv_mean", "practical_conv_mean"]
    print(table[[c for c in cols if c in table.columns]].round(1).to_string(index=False))
    n_opt = {(r["board_id"], r["algo"]): 0 for r in rows}
    for r in rows:
        n_opt[(r["board_id"], r["algo"])] += int(r.get("optimal_conv") is not None)
    print("\nseeds that reached the best reward:")
    for k, v in sorted(n_opt.items()):
        print(f"  board {k[0]} {k[1]}: {v}")


if __name__ == "__main__":
    main()
