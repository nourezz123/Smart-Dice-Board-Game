"""Tests for the Stage 6d larger-board code."""

from src.bfs import has_positive_reward_cycle
from src.extensions.larger_boards import make_large_board, run_tabular, steps_to_level


def test_large_board_is_valid_and_reproducible():
    b1, s1 = make_large_board(200, 0)
    b2, s2 = make_large_board(200, 0)
    assert b1 == b2 and s1 == s2
    assert b1.n == 200 and len(b1.snakes) == len(b1.ladders) >= 6
    assert not has_positive_reward_cycle(b1)


def test_steps_to_level():
    assert steps_to_level([0.2, 1.0, 0.5, 1.0, 1.0], [10, 20, 30, 40, 50]) == 40
    assert steps_to_level([0.2, 0.3], [10, 20]) is None


def test_run_tabular_small():
    b, _ = make_large_board(200, 0)
    r = run_tabular(b, "qlearning", 0, 3000)
    assert r["n"] == 200 and 0.0 <= r["final_success"] <= 1.0 and r["total_steps"] > 0
    assert len(r["curve"]["steps"]) == len(r["curve"]["success"]) > 0


def test_large_board_500_does_not_hang():
    b, _ = make_large_board(500, 0)
    assert b.n == 500 and not has_positive_reward_cycle(b)
