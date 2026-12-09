"""Tabular agents (Stage 2).

Agents only see (state, reward, done) from the environment. They never import
bfs.py and never read env.jumps / env.snakes / env.ladders.
"""

from __future__ import annotations

import numpy as np


class TabularAgent:
    """Epsilon-greedy tabular base agent."""

    def __init__(
        self,
        n_states: int,
        n_actions: int = 6,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        decay_episodes: int = 1400,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Create the agent.

        Args:
            n_states: Board size N (squares 1..N).
            n_actions: Number of dice values (6).
            alpha: Learning rate.
            gamma: Discount factor.
            epsilon_start: Exploration rate at episode 0.
            epsilon_end: Floor after decay.
            decay_episodes: Episodes over which epsilon decays linearly.
            rng: Seeded numpy Generator (all randomness flows through it).
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.decay_episodes = max(1, int(decay_episodes))
        self.rng = rng if rng is not None else np.random.default_rng()
        self.epsilon: float = epsilon_start
        self.q = np.zeros((n_states + 1, n_actions + 1), dtype=float)

    def set_episode(self, episode: int) -> None:
        """Update epsilon for the given 0-based episode (linear decay)."""
        if episode >= self.decay_episodes:
            self.epsilon = self.epsilon_end
        else:
            frac = 1.0 - episode / self.decay_episodes
            self.epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * frac

    def select_action(self, state: int, greedy: bool = False) -> int:
        """Select dice 1..6 epsilon-greedily (ties broken randomly)."""
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(1, self.n_actions + 1))
        q_vals = self.q[state, 1 : self.n_actions + 1]
        best = float(np.max(q_vals))
        candidates = [i + 1 for i, v in enumerate(q_vals) if v == best]
        if len(candidates) == 1:
            return int(candidates[0])
        return int(candidates[int(self.rng.integers(0, len(candidates)))])

    def greedy_policy(self) -> dict[int, int]:
        """Return the greedy dice per square (smallest index breaks ties)."""
        policy: dict[int, int] = {}
        for s in range(1, self.n_states + 1):
            policy[s] = int(int(np.argmax(self.q[s, 1 : self.n_actions + 1])) + 1)
        return policy

    def update(self, *args: object, **kwargs: object) -> None:
        """Apply a one-step TD update (implemented by subclasses)."""
        raise NotImplementedError


class QLearningAgent(TabularAgent):
    """Off-policy Q-Learning."""

    def update(self, s: int, a: int, r: float, s2: int, done: bool) -> None:
        """Apply the Q-Learning update.

        Args:
            s: Current square, a: dice, r: reward, s2: next square.
            done: True only for a true terminal (goal). Timeouts must be
                passed as done=False so we bootstrap (truncation, not terminal).
        """
        target = float(r) if done else float(r) + self.gamma * float(np.max(self.q[s2, 1:]))
        self.q[s, a] += self.alpha * (target - self.q[s, a])


class SarsaAgent(TabularAgent):
    """On-policy SARSA."""

    def update(self, s: int, a: int, r: float, s2: int, a2: int, done: bool) -> None:
        """Apply the SARSA update using the behavior-policy next action a2."""
        target = float(r) if done else float(r) + self.gamma * float(self.q[s2, a2])
        self.q[s, a] += self.alpha * (target - self.q[s, a])


class ExpectedSarsaAgent(TabularAgent):
    """Expected SARSA (expectation over the epsilon-greedy policy)."""

    def update(self, s: int, a: int, r: float, s2: int, done: bool) -> None:
        """Apply the Expected-SARSA update."""
        if done:
            target = float(r)
        else:
            q_vals = self.q[s2, 1 : self.n_actions + 1]
            best = float(np.max(q_vals))
            is_max = np.array([v == best for v in q_vals])
            n_max = int(np.sum(is_max))
            eps = self.epsilon
            n = self.n_actions
            probs = np.full(n, eps / n, dtype=float)
            probs[is_max] += (1.0 - eps) / n_max
            expected = float(np.sum(probs * q_vals))
            target = float(r) + self.gamma * expected
        self.q[s, a] += self.alpha * (target - self.q[s, a])


def make_agent(
    name: str,
    n_states: int,
    n_actions: int = 6,
    alpha: float = 0.1,
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    decay_episodes: int = 1400,
    rng: np.random.Generator | None = None,
) -> TabularAgent:
    """Create an agent by name: qlearning | sarsa | expected_sarsa."""
    key = name.lower().replace("-", "_")
    if key in ("qlearning", "q_learning"):
        return QLearningAgent(n_states, n_actions, alpha, gamma, epsilon_start, epsilon_end, decay_episodes, rng)
    if key == "sarsa":
        return SarsaAgent(n_states, n_actions, alpha, gamma, epsilon_start, epsilon_end, decay_episodes, rng)
    if key in ("expected_sarsa", "expectedsarsa", "expected_sarsa_agent"):
        return ExpectedSarsaAgent(n_states, n_actions, alpha, gamma, epsilon_start, epsilon_end, decay_episodes, rng)
    raise ValueError(f"Unknown agent {name!r}; expected qlearning/sarsa/expected_sarsa")
