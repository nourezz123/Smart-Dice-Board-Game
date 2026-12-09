"""Tests for the sweep helpers."""

from src.boards import get_board
from src.extensions.sweeps import run_cfg, zone_board


def test_run_cfg_defaults_and_overrides():
    r = run_cfg(get_board(1), "qlearning", 0, 300)
    assert r["final_success"] >= 0.9 and r["best_reward"] == 140.0
    r2 = run_cfg(get_board(1), "sarsa", 0, 300, alpha=0.5, eps_end=0.2)
    assert 0.0 <= r2["final_success"] <= 1.0


def test_zone_board_places_snakes():
    b = zone_board(100, 8, 8, seed=1, snake_zone="early")
    assert b is not None and max(b.snakes) <= 50
    b = zone_board(100, 8, 8, seed=1, snake_zone="late")
    assert b is not None and min(b.snakes) > 50
    b = zone_board(100, 0, 8, seed=1)
    assert b is not None and len(b.snakes) == 0
