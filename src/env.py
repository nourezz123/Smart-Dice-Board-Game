"""Dice board game environment (Stage 1)."""

from __future__ import annotations

import numpy as np

from src.boards import BoardConfig
from src.config import MAX_STEPS_FACTOR, REWARD_PRESETS


class DiceBoardEnv:
    """Snakes-and-ladders env where the agent chooses the dice value 1..6."""

    n_actions: int = 6

    def __init__(
        self,
        board: BoardConfig,
        rewards: dict | str = "initial",
        max_steps: int | None = None,
        seed: int | None = None,
    ) -> None:
        """Create the environment.

        Args:
            board: Board configuration.
            rewards: Reward dict or a preset name in REWARD_PRESETS.
            max_steps: Episode step limit (defaults to int(0.5 * N)).
            seed: Seed for the internal numpy Generator.
        """
        self.board = board
        self.n = board.n
        self.snakes = dict(board.snakes)
        self.ladders = dict(board.ladders)
        self.jumps: dict[int, int] = {**self.snakes, **self.ladders}
        if isinstance(rewards, str):
            try:
                self.rewards: dict = dict(REWARD_PRESETS[rewards])
            except KeyError as exc:
                raise ValueError(f"Unknown reward preset {rewards!r}") from exc
        else:
            self.rewards = dict(rewards)
        self.max_steps = max_steps if max_steps is not None else int(MAX_STEPS_FACTOR * self.n)
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.state: int = 1
        self.steps: int = 0

    def reset(self) -> int:
        """Reset to square 1 and return the start state."""
        self.state = 1
        self.steps = 0
        return self.state

    def step(self, action: int) -> tuple[int, float, bool, dict]:
        """Apply dice value 1..6 and return (next_state, reward, done, info)."""
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"Action must be an int in 1..6, got {action!r}")
        if not 1 <= int(action) <= 6:
            raise ValueError(f"Action must be an int in 1..6, got {action!r}")
        action = int(action)
        s = self.state
        target = s + action
        self.steps += 1

        if target > self.n:
            reward = float(self.rewards.get("invalid", -10.0))
            next_state = s
            event = "invalid"
            invalid = True
        else:
            invalid = False
            next_state = self.jumps.get(target, target)
            if next_state == self.n:
                event = "goal"
                reward = float(self.rewards.get("goal", 100.0))
            elif target in self.ladders:
                event = "ladder"
                reward = float(self.rewards.get("ladder", 20.0))
            elif target in self.snakes:
                event = "snake"
                reward = float(self.rewards.get("snake", -20.0))
            else:
                event = "normal"
                reward = float(self.rewards.get("step", -1.0))
            # Optional shaped progress bonus: +coef * (s' - s), non-invalid only.
            coef = float(self.rewards.get("progress_coef", 0.0))
            if coef and not invalid:
                reward += coef * (next_state - s)

        done = next_state == self.n
        timeout = False
        if self.steps >= self.max_steps and not done:
            done = True
            timeout = True

        self.state = next_state
        info = {"invalid": invalid, "event": event, "timeout": timeout, "dice": action}
        return next_state, reward, done, info
