"""Project-wide constants (Stage 0: data only, no logic).

Single source for reward presets and default hyperparameters
per SPEC.md sections 0.3 and 0.5.
"""

from __future__ import annotations

# Reward presets: keys are goal / ladder / snake / step / invalid.
# "shaped" uses the "initial" values plus a progress bonus of
# +0.1 * (s' - s) applied on non-invalid moves (see Stage 6a / shaping.py).
REWARD_PRESETS: dict[str, dict[str, float]] = {
    "initial": {"goal": 100.0, "ladder": 20.0, "snake": -20.0, "step": -1.0, "invalid": -10.0},
    "sparse": {"goal": 100.0, "ladder": 0.0, "snake": 0.0, "step": 0.0, "invalid": -10.0},
    "shaped": {
        "goal": 100.0,
        "ladder": 20.0,
        "snake": -20.0,
        "step": -1.0,
        "invalid": -10.0,
        "progress_coef": 0.1,
    },
    # Stage 6a presets (Challenge 6): a much harsher snake, and a very expensive step.
    "high_penalty": {"goal": 100.0, "ladder": 20.0, "snake": -50.0, "step": -1.0, "invalid": -10.0},
    "step_cost_heavy": {"goal": 100.0, "ladder": 20.0, "snake": -20.0, "step": -5.0, "invalid": -10.0},
}

# Default hyperparameters (SPEC 0.5).
DEFAULT_HPARAMS: dict[str, float] = {
    "alpha": 0.1,
    "gamma": 0.99,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    # Linear epsilon decay over the first 70% of episodes, then constant.
    "decay_fraction": 0.7,
}

# Training episodes per board id.
EPISODES_BY_BOARD: dict[int, int] = {1: 2000, 2: 5000, 3: 20000}

# Max steps per episode = int(MAX_STEPS_FACTOR * N).
# Chosen 0.5 (15/25/50 steps for boards 1/2/3): random success drops to
# ~62%/76%/71% (vs 100% at 10*N) while the BFS optimum (3/4/4 rolls)
# still fits with 5-12x headroom, so success + moves both show learning.
MAX_STEPS_FACTOR: float = 0.5

# Experiment seeds 0..9 (10 seeds).
SEEDS: list[int] = list(range(10))

# Periodic greedy evaluation cadence.
EVAL_EVERY: int = 50
EVAL_GAMES: int = 100

# DRL defaults (SPEC 0.5, Stage 2B starting points).
DRL_POLICY: str = "MlpPolicy"
DRL_NET_ARCH: list[int] = [64, 64]
DRL_DEVICE: str = "cpu"
DRL_TIMESTEPS_BY_BOARD: dict[int, int] = {1: 30_000, 2: 100_000, 3: 300_000}
DRL_SEEDS: list[int] = list(range(5))
DRL_EVAL_EVERY_STEPS: int = 1_000
DRL_HPARAMS: dict[str, dict[str, float | int]] = {
    "dqn": {
        "learning_rate": 1e-3,
        "buffer_size": 50_000,
        "learning_starts": 500,
        "batch_size": 64,
        "gamma": 0.99,
        "train_freq": 4,
        "target_update_interval": 250,
        "exploration_fraction": 0.3,
        "exploration_final_eps": 0.05,
    },
    "ppo": {
        "learning_rate": 3e-4,
        "n_steps": 128,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
    },
    "a2c": {
        "learning_rate": 7e-4,
        "n_steps": 8,
        "gamma": 0.99,
        "gae_lambda": 1.0,
        "ent_coef": 0.01,
        "vf_coef": 0.5,
    },
}
