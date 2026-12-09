"""Metrics tests (Stage 3)."""

import numpy as np

from src.boards import get_board
from src.metrics import aggregate, moving_average, optimal_convergence, practical_convergence, results_table
from src.train import TrainLog


def _log(eval_ep: list[int], eval_succ: list[float], eval_moves: list[float] | None = None) -> TrainLog:
    """Build a minimal TrainLog with eval records."""
    n = 10
    log = TrainLog(
        reward=np.zeros(n), moves=np.ones(n, dtype=int), success=np.ones(n, dtype=bool),
        epsilon=np.zeros(n), eval_episode=list(eval_ep), eval_success=list(eval_succ),
        eval_moves=list(eval_moves or [0.0] * len(eval_ep)), eval_reward=[0.0] * len(eval_ep),
    )
    return log


def test_practical_convergence_never() -> None:
    """All evals below 95% -> None."""
    log = _log([50, 100, 150, 200], [0.5, 0.6, 0.7, 0.8])
    assert practical_convergence(log) is None


def test_practical_convergence_known_episode() -> None:
    """First 3-consecutive >=0.95 starts at episode 100."""
    log = _log([50, 100, 150, 200, 250], [0.5, 0.96, 0.97, 0.98, 0.99])
    assert practical_convergence(log) == 100


def _log_r(eval_ep: list[int], eval_succ: list[float], eval_reward: list[float]) -> TrainLog:
    """Minimal log with eval rewards."""
    log = _log(eval_ep, eval_succ)
    log.eval_reward = list(eval_reward)
    return log


def test_optimal_return_values() -> None:
    """Best achievable reward from the exact DP: 140 / 140 / 178 on the three boards."""
    from src.bfs import optimal_return

    assert [optimal_return(get_board(b)) for b in (1, 2, 3)] == [140.0, 140.0, 178.0]


def test_optimal_convergence_known_and_never() -> None:
    """Board-1 best return is 140; converged at the first eval with 100% wins and reward >= 139."""
    board = get_board(1)
    log = _log_r([50, 100, 150], [1.0, 1.0, 1.0], [60.0, 139.0, 140.0])
    assert optimal_convergence(log, board) == 100
    assert optimal_convergence(_log_r([50, 100], [1.0, 1.0], [60.0, 120.0]), board) is None
    assert optimal_convergence(_log_r([50], [0.9], [140.0]), board) is None  # not always winning


def test_optimal_convergence_board3_needs_longer_route() -> None:
    """On Board 3 the 4-roll BFS route (139) is NOT optimal; the 7-roll route (178) is."""
    board = get_board(3)
    assert optimal_convergence(_log_r([50, 100], [1.0, 1.0], [139.0, 178.0]), board) == 100


def test_moving_average_length_and_values() -> None:
    """Same length; trailing window clamped at the start."""
    out = moving_average(np.array([1.0, 2.0, 3.0, 4.0]), window=2)
    assert len(out) == 4
    assert list(out) == [1.0, 1.5, 2.5, 3.5]


def test_aggregate_mean_std() -> None:
    """Mean and sample-std over known inputs."""
    runs = [{"a": 1.0, "b": 2.0}, {"a": 3.0, "b": 4.0}]
    agg = aggregate(runs)
    assert agg["n"] == 2
    assert abs(agg["a"]["mean"] - 2.0) < 1e-9
    assert abs(agg["a"]["std"] - np.std([1.0, 3.0], ddof=1)) < 1e-9
    assert abs(agg["b"]["mean"] - 3.0) < 1e-9


def test_results_table_rows() -> None:
    """One row per (board, algo)."""
    summaries = [
        {"board_id": 1, "algo": "qlearning", "optimal_moves": 3, "train_success_rate": 1.0},
        {"board_id": 1, "algo": "qlearning", "optimal_moves": 3, "train_success_rate": 0.9},
        {"board_id": 1, "algo": "sarsa", "optimal_moves": 3, "train_success_rate": 1.0},
    ]
    df = results_table(summaries)
    assert len(df) == 2
    assert set(df["algo"]) == {"qlearning", "sarsa"}
