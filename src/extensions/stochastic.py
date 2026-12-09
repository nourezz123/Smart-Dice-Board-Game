"""Stage 6b (Challenge 1): random dice.

Formulation (stated in the report): the environment rolls the dice uniformly in 1..6 and the agent has
NO action choice. The game is therefore a Markov reward process (an MDP with a single, fixed policy),
and the learning task is *prediction*: estimate the value of every square, the winning probability and
the expected game length. Reference values are exact (linear solve / dynamic programming); Monte Carlo
and TD(0) estimates are compared with them. Comparing with the optimal dice choice (BFS) shows what the
choice of dice is worth.
"""

from __future__ import annotations

import numpy as np

from src.boards import BoardConfig
from src.env import DiceBoardEnv

BIG = 10**9  # "no step limit"


class StochasticDiceEnv(DiceBoardEnv):
    """Same rules and rewards as DiceBoardEnv, but the dice value is drawn by the environment."""

    def roll(self) -> int:
        """Draw a uniform dice value 1..6 with the environment's own generator."""
        return int(self.rng.integers(1, 7))

    def play(self) -> tuple[int, float, bool, dict]:
        """Roll the dice and apply it: returns (next_state, reward, done, info) like step()."""
        return self.step(self.roll())


def transition_model(board: BoardConfig, rewards: dict | str = "initial") -> tuple[np.ndarray, np.ndarray]:
    """Exact one-roll model under uniform dice: P[s, s'] and expected reward rbar[s] (index = square, 1..N; 0 unused).

    Built by calling the real environment for every (square, dice) pair, so the rules exist in one place.
    """
    n = board.n
    env = DiceBoardEnv(board, rewards, max_steps=BIG)
    P = np.zeros((n + 1, n + 1))
    rbar = np.zeros(n + 1)
    for s in range(1, n):
        for d in range(1, 7):
            env.state, env.steps = s, 0
            ns, r, _, _ = env.step(d)
            P[s, ns] += 1 / 6
            rbar[s] += r / 6
    P[n, n] = 1.0
    return P, rbar


def exact_stats(board: BoardConfig, rewards: dict | str = "initial", max_steps: int | None = None) -> dict:
    """Exact results for uniform random dice.

    - `rolls_to_go[s]`, `value[s]`: expected number of rolls / total reward until the goal, no step limit (linear solve).
    - `win_prob`, `expected_reward` : within the usual step limit (int(0.5 N) by default), from square 1.
    """
    n = board.n
    limit = max_steps if max_steps is not None else int(0.5 * n)
    P, rbar = transition_model(board, rewards)
    idx = np.arange(1, n)  # non-terminal squares
    Q = P[np.ix_(idx, idx)]
    A = np.eye(n - 1) - Q
    rolls = np.zeros(n + 1)
    value = np.zeros(n + 1)
    rolls[idx] = np.linalg.solve(A, np.ones(n - 1))
    value[idx] = np.linalg.solve(A, rbar[idx])
    dist = np.zeros(n + 1)
    dist[1] = 1.0
    total_reward = 0.0
    for _ in range(limit):
        total_reward += float(dist[1:n] @ rbar[1:n])
        dist = dist @ P
    return {"rolls_to_go": rolls, "value": value, "expected_rolls": float(rolls[1]), "expected_value": float(value[1]),
            "win_prob": float(dist[n]), "expected_reward": total_reward, "limit": limit}


def monte_carlo(board: BoardConfig, games: int, seed: int, rewards: dict | str = "initial", max_steps: int | None = None,
                collect_values: bool = False) -> dict:
    """Play games with random dice. With a step limit: win rate and mean reward. Without (max_steps=BIG): also
    every-visit Monte Carlo estimates of the rolls-to-go and value of every square (if collect_values)."""
    env = StochasticDiceEnv(board, rewards, max_steps=max_steps, seed=seed)
    n = board.n
    wins, lengths, rewards_total = 0, [], []
    sum_v, sum_t, cnt = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)
    for _ in range(games):
        env.reset()
        path, rs = [], []
        done = False
        while not done:
            s = env.state
            _, r, done, info = env.play()
            path.append(s)
            rs.append(r)
        wins += int(env.state == n)
        lengths.append(len(rs))
        rewards_total.append(sum(rs))
        if collect_values:
            g, t = 0.0, 0
            for s, r in zip(reversed(path), reversed(rs)):
                g += r
                t += 1
                sum_v[s] += g
                sum_t[s] += t
                cnt[s] += 1
    out = {"win_rate": wins / games, "mean_rolls": float(np.mean(lengths)), "mean_reward": float(np.mean(rewards_total))}
    if collect_values:
        with np.errstate(invalid="ignore", divide="ignore"):
            out["value"] = sum_v / cnt
            out["rolls_to_go"] = sum_t / cnt
        out["visits"] = cnt
    return out


def td0(board: BoardConfig, episodes: int, seed: int, rewards: dict | str = "initial", cost: str = "reward") -> np.ndarray:
    """TD(0) prediction under random dice (undiscounted, no step limit).

    cost='reward': learns the value (expected total reward to the goal); cost='rolls': learns the expected number of rolls to go.
    Step size for square s after n visits: max(0.002, 1 / (1 + 0.1 n)).
    """
    env = StochasticDiceEnv(board, rewards, max_steps=BIG, seed=seed)
    n = board.n
    v = np.zeros(n + 1)
    visits = np.zeros(n + 1)
    for _ in range(episodes):
        env.reset()
        done = False
        while not done:
            s = env.state
            ns, r, done, _ = env.play()
            c = r if cost == "reward" else 1.0
            target = c + (0.0 if ns == n else v[ns])
            visits[s] += 1
            alpha = max(0.002, 1.0 / (1.0 + 0.1 * visits[s]))
            v[s] += alpha * (target - v[s])
    return v


def occupiable_squares(board: BoardConfig) -> np.ndarray:
    """Squares a token can actually stand on (not the start of a snake or ladder, not the goal)."""
    jumps = set(board.snakes) | set(board.ladders)
    return np.array([s for s in range(1, board.n) if s not in jumps])
