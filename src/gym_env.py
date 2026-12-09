"""Gymnasium wrapper around DiceBoardEnv (Stage 2B).

Wraps :class:`src.env.DiceBoardEnv` without duplicating game rules.
Observation is the 0-based square (SB3 Discrete has no start offset).
Action index i (0..5) means dice value i + 1.
"""

from __future__ import annotations

from typing import Any

import gymnasium
import numpy as np
from gymnasium import spaces

from src.boards import BoardConfig
from src.env import DiceBoardEnv


class DiceBoardGymEnv(gymnasium.Env):
    """Dice board game as a Gymnasium env wrapping DiceBoardEnv."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        board: BoardConfig,
        rewards: dict | str = "initial",
        max_steps: int | None = None,
        seed: int | None = None,
    ) -> None:
        """Create the wrapper.

        Args:
            board: Board configuration.
            rewards: Reward dict or preset name (passed to DiceBoardEnv).
            max_steps: Step limit (defaults to the core env default).
            seed: Seed for the core env RNG.
        """
        super().__init__()
        self.core = DiceBoardEnv(board=board, rewards=rewards, max_steps=max_steps, seed=seed)
        self.board = board
        self.observation_space: spaces.Discrete = spaces.Discrete(board.n)
        self.action_space: spaces.Discrete = spaces.Discrete(6)

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[Any, dict]:
        """Reset to square 1; return (0-based obs, info)."""
        super().reset(seed=seed)
        if seed is not None:
            self.core.rng = np.random.default_rng(seed)
            self.core.seed = seed
        square = self.core.reset()
        return square - 1, {}

    def step(self, action: int | np.integer) -> tuple[Any, float, bool, bool, dict]:
        """Apply action index 0..5 (dice = index + 1)."""
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"Action must be an int in 0..5, got {action!r}")
        idx = int(action)
        if not 0 <= idx <= 5:
            raise ValueError(f"Action must be an int in 0..5, got {action!r}")
        dice = idx + 1
        s2, reward, done, info = self.core.step(dice)
        terminated = bool(done and not info.get("timeout", False))
        truncated = bool(info.get("timeout", False))
        obs = s2 - 1
        out_info = {
            "dice": dice,
            "event": info.get("event"),
            "invalid": info.get("invalid"),
            "is_success": terminated,
            "timeout": truncated,
        }
        return obs, float(reward), terminated, truncated, out_info

    def render(self) -> str:
        """Return a one-line text board with the token marked."""
        return f"square {self.core.state}/{self.core.n}"
