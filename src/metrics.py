"""Training metrics (Stage 3). Works for tabular logs and DRL logs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.bfs import shortest_path
from src.evaluate import compare_with_bfs


def moving_average(x: np.ndarray | list, window: int = 100) -> np.ndarray:
    """Trailing moving average (window clamped at the start); same length as x."""
    arr = np.asarray(x, dtype=float)
    if arr.size == 0 or window <= 1:
        return arr.copy()
    out = np.empty_like(arr, dtype=float)
    cumsum = np.cumsum(arr)
    for i in range(len(arr)):
        lo = max(0, i - window + 1)
        out[i] = (cumsum[i] - (cumsum[lo - 1] if lo > 0 else 0.0)) / (i - lo + 1)
    return out


def practical_convergence(log: Any) -> int | None:
    """First eval episode with >=95% success on 3 consecutive evals (None if never)."""
    succ = list(getattr(log, "eval_success", []) or [])
    eps = list(getattr(log, "eval_episode", []) or [])
    for i in range(len(succ) - 2):
        if all(s >= 0.95 for s in succ[i : i + 3]):
            return int(eps[i])
    return None


def practical_convergence_timestep(log: Any) -> int | None:
    """Same as practical_convergence but in timesteps (None if unavailable/never)."""
    succ = list(getattr(log, "eval_success", []) or [])
    ts = list(getattr(log, "eval_timestep", []) or [])
    if not ts or len(ts) != len(succ):
        return None
    for i in range(len(succ) - 2):
        if all(s >= 0.95 for s in succ[i : i + 3]):
            return int(ts[i])
    return None


OPTIMAL_RETURN_TOL = 1.0  # one step cost: zero-sum ladder/snake loops can add exactly one point


def optimal_convergence(log: Any, board: Any, optimal_return: float | None = None) -> int | None:
    """First eval episode whose greedy games always win and earn (nearly) the best reward.

    The best achievable reward comes from `bfs.optimal_return` (exact DP). It can differ from
    the shortest-path (BFS) route, because ladders pay +20 (Board 3: 7 rolls earn more than 4).
    "Nearly" means within OPTIMAL_RETURN_TOL (one -1 step cost). Returns None if never reached.
    """
    if optimal_return is None:
        optimal_return = _best_return(board)
    succ = list(getattr(log, "eval_success", []) or [])
    rew = list(getattr(log, "eval_reward", []) or [])
    eps = list(getattr(log, "eval_episode", []) or [])
    for e, s, r in zip(eps, succ, rew):
        if s >= 0.999 and float(r) >= float(optimal_return) - OPTIMAL_RETURN_TOL - 1e-9:
            return int(e)
    return None


def optimal_convergence_timestep(log: Any, board: Any, optimal_return: float | None = None) -> int | None:
    """Same as optimal_convergence but in timesteps (None if unavailable or never)."""
    if optimal_return is None:
        optimal_return = _best_return(board)
    ts = list(getattr(log, "eval_timestep", []) or [])
    succ = list(getattr(log, "eval_success", []) or [])
    rew = list(getattr(log, "eval_reward", []) or [])
    if not ts or len(ts) != len(succ):
        return None
    for t, s, r in zip(ts, succ, rew):
        if s >= 0.999 and float(r) >= float(optimal_return) - OPTIMAL_RETURN_TOL - 1e-9:
            return int(t)
    return None


def _best_return(board: Any) -> float:
    """Best achievable total reward for a board (cached per board object)."""
    from src.bfs import optimal_return as _opt

    return _opt(board)


def _algo_name(agent_or_policy: Any, fallback: str = "") -> str:
    """Best-effort algorithm label from an agent/model/policy."""
    if fallback:
        return str(fallback)
    name = type(agent_or_policy).__name__ if agent_or_policy is not None else ""
    mapping = {
        "QLearningAgent": "qlearning",
        "SarsaAgent": "sarsa",
        "ExpectedSarsaAgent": "expected_sarsa",
    }
    return mapping.get(name, name.lower() if name else "")


def summarize_run(log: Any, board: Any, agent_or_policy: Any = None, algo: str = "", board_id: Any = None) -> dict:
    """Summarize one training run (every metric in SPEC 0.7 + DRL timesteps)."""
    from src.boards import BOARDS

    bid: Any = board_id
    if bid is None:
        for k, cfg in BOARDS.items():
            if cfg is board or cfg == board:
                bid = k
                break
    opt_moves, _ = shortest_path(board)
    best_ret = _best_return(board)
    reward = np.asarray(getattr(log, "reward", []), dtype=float)
    moves = np.asarray(getattr(log, "moves", []), dtype=int)
    success = np.asarray(getattr(log, "success", []), dtype=bool)
    n = len(reward)
    train_success = float(np.mean(success)) if n else 0.0
    train_avg_reward = float(np.mean(reward)) if n else 0.0
    train_avg_moves = float(np.mean(moves)) if n else 0.0
    sm = moves[success] if n and np.any(success) else np.array([], dtype=float)
    train_avg_moves_success = float(np.mean(sm)) if sm.size else float("nan")
    eval_success = list(getattr(log, "eval_success", []) or [])
    eval_moves = list(getattr(log, "eval_moves", []) or [])
    eval_reward = list(getattr(log, "eval_reward", []) or [])
    out: dict = {
        "board_id": bid,
        "algo": _algo_name(agent_or_policy, algo),
        "episodes": int(n),
        "train_success_rate": train_success,
        "train_avg_reward": train_avg_reward,
        "train_avg_moves": train_avg_moves,
        "train_avg_moves_success": train_avg_moves_success,
        "eval_final_success": float(eval_success[-1]) if eval_success else float("nan"),
        "eval_final_moves": float(eval_moves[-1]) if eval_moves else float("nan"),
        "eval_final_reward": float(eval_reward[-1]) if eval_reward else float("nan"),
        "practical_conv": practical_convergence(log),
        "practical_conv_ts": practical_convergence_timestep(log),
        "optimal_conv": optimal_convergence(log, board, best_ret),
        "optimal_conv_ts": optimal_convergence_timestep(log, board, best_ret),
        "optimal_return": float(best_ret),
        "optimal_moves": int(opt_moves),
    }
    if agent_or_policy is not None:
        try:
            cmp = compare_with_bfs(board, agent_or_policy)
            out.update({
                "learned_moves": cmp["learned_moves"],
                "gap": cmp["gap"],
                "match_fraction": float(cmp["match_fraction"]),
            })
        except (ValueError, KeyError):
            out.update({"learned_moves": None, "gap": None, "match_fraction": float("nan")})
    else:
        out.update({"learned_moves": None, "gap": None, "match_fraction": float("nan")})
    out["total_timesteps"] = int(np.sum(moves)) if n else 0
    return out


def aggregate(runs: list[dict]) -> dict:
    """Mean and sample-std across seeds for numeric fields (None/nan skipped)."""
    if not runs:
        return {"n": 0}
    keys: set[str] = set()
    for r in runs:
        keys.update(r.keys())
    out: dict = {"n": len(runs)}
    for k in sorted(keys):
        vals = []
        for r in runs:
            v = r.get(k, None)
            if v is None:
                continue
            try:
                f = float(v)
            except (TypeError, ValueError):
                break
            if isinstance(f, float) and np.isnan(f):
                continue
            vals.append(f)
        else:
            if vals:
                arr = np.array(vals, dtype=float)
                out[k] = {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, "n": len(arr)}
            continue
    return out


def results_table(all_summaries: list[dict]) -> pd.DataFrame:
    """One row per (board, algorithm) with mean +/- std over seeds."""
    if not all_summaries:
        return pd.DataFrame()
    groups: dict[tuple, list[dict]] = {}
    for s in all_summaries:
        key = (s.get("board_id"), s.get("algo"))
        groups.setdefault(key, []).append(s)
    rows = []
    numeric = ["train_success_rate", "train_avg_reward", "train_avg_moves", "train_avg_moves_success",
               "eval_final_success", "eval_final_moves", "eval_final_reward",
               "final_success", "final_moves", "final_reward", "practical_conv", "optimal_conv", "gap", "match_fraction", "time_s"]
    for (bid, algo), runs in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        row: dict = {"board": bid, "algo": algo, "n_seeds": len(runs)}
        row["optimal_moves"] = runs[0].get("optimal_moves")
        row["optimal_return"] = runs[0].get("optimal_return")
        for k in numeric:
            vals = [float(r[k]) for r in runs if r.get(k) is not None and not (isinstance(r[k], float) and np.isnan(r[k]))]
            if vals:
                arr = np.array(vals, dtype=float)
                row[k + "_mean"] = float(np.mean(arr))
                row[k + "_std"] = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            else:
                row[k + "_mean"] = float("nan")
                row[k + "_std"] = float("nan")
        n_conv = sum(1 for r in runs if r.get("practical_conv") is not None)
        row["n_converged"] = int(n_conv)
        rows.append(row)
    return pd.DataFrame(rows)
