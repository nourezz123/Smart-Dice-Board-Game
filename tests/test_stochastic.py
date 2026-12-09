"""Tests for the Stage 6b random-dice code."""

import numpy as np

from src.boards import get_board
from src.extensions.stochastic import (BIG, StochasticDiceEnv, exact_stats, monte_carlo, occupiable_squares,
                                       td0, transition_model)


def test_transition_rows_sum_to_one():
    P, rbar = transition_model(get_board(1))
    assert np.allclose(P[1:].sum(axis=1), 1.0)
    assert P[30, 30] == 1.0


def test_exact_satisfies_bellman_equation():
    b = get_board(1)
    ex = exact_stats(b)
    P, rbar = transition_model(b)
    idx = np.arange(1, b.n)
    assert np.allclose(ex["rolls_to_go"][idx], 1 + P[np.ix_(idx, np.arange(0, b.n + 1))] @ ex["rolls_to_go"], atol=1e-8)
    assert np.allclose(ex["value"][idx], rbar[idx] + P[idx] @ ex["value"], atol=1e-8)


def test_win_probability_matches_monte_carlo():
    b = get_board(1)
    ex = exact_stats(b)
    mc = monte_carlo(b, 8000, seed=3)
    se = np.sqrt(ex["win_prob"] * (1 - ex["win_prob"]) / 8000)
    assert abs(mc["win_rate"] - ex["win_prob"]) < 4 * se


def test_random_dice_equals_random_policy_baseline():
    # random dice = the "before training" random policy: about 63% wins on Board 1 in 1000 games
    ex = exact_stats(get_board(1))
    assert abs(ex["win_prob"] - 0.629) < 0.05


def test_td0_close_to_exact():
    b = get_board(1)
    ex = exact_stats(b)
    occ = occupiable_squares(b)
    v = td0(b, 6000, seed=0, cost="rolls")
    assert np.abs(v[occ] - ex["rolls_to_go"][occ]).max() < 1.0


def test_env_rolls_by_itself():
    env = StochasticDiceEnv(get_board(1), max_steps=BIG, seed=1)
    env.reset()
    _, _, _, info = env.play()
    assert 1 <= info["dice"] <= 6
