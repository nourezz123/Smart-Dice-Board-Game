"""Tests for the demo-app logic (Stage 5), tabular only so no torch is needed."""

import numpy as np

from src.app_logic import (
    bfs_route,
    build_tabular,
    chooser_for,
    headless_eval,
    inspector_for,
    new_session,
    random_chooser,
    train_tabular,
)
from src.boards import get_board


def test_random_game_runs_to_the_end() -> None:
    """A random game finishes within the step limit and the records add up."""
    s = new_session(1, "initial", 0, random_chooser(0), inspector_for(None, None))
    while not s.done:
        rec = s.step()
    assert s.done and len(s.history) <= s.env.max_steps
    assert abs(sum(r.reward for r in s.history) - s.total_reward) < 1e-9
    assert all(r.values == [0.0] * 6 for r in s.history)       # untrained: all-zero Q-values
    assert s.history[0].from_square == 1


def test_step_records_snake_and_ladder() -> None:
    """Landing square and final square differ exactly on snakes and ladders (Board 1: 3 -> 12)."""
    s = new_session(1, "initial", 0, lambda sq: 2, inspector_for(None, None))
    rec = s.step()                                               # 1 + 2 = 3 is a ladder to 12
    assert (rec.landing, rec.to_square, rec.event) == (3, 12, "ladder")
    assert rec.reward == 20.0 and s.square == 12


def test_trained_agent_matches_headless_eval_and_bfs_route() -> None:
    """The greedy game in the app equals evaluate_policy with the same seed; BFS route has 3 rolls on Board 1."""
    agent = build_tabular("qlearning", 1, 0.1, 0.99, 1.0, 0.05, 400, 0)
    train_tabular(agent, 1, "initial", 400, 0)
    res = headless_eval("qlearning", agent, 1, "initial", seed=5, games=50)
    assert res["success_rate"] == 1.0 and res["avg_moves"] == 3.0
    s = new_session(1, "initial", 5, chooser_for("qlearning", agent, 1), inspector_for("qlearning", agent))
    while not s.done:
        s.step()
    assert len(s.history) == 3 and s.history[0].values_kind == "Q-values"
    assert s.history[0].policy_dice == s.history[0].dice
    rolls, squares, dice = bfs_route(get_board(1))
    assert rolls == 3 and squares[0] == 1 and squares[-1] == 30 and len(dice) == 3


def test_training_callback_gets_growing_log() -> None:
    """The live-plot callback is called once per episode."""
    agent = build_tabular("sarsa", 1, 0.1, 0.99, 1.0, 0.05, 30, 1)
    seen: list[int] = []
    train_tabular(agent, 1, "initial", 30, 1, episode_callback=lambda ep, log: seen.append(ep))
    assert seen == list(range(30))
