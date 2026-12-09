"""Stable-Baselines3 deep RL (Stage 2B). Never imports bfs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.boards import get_board
from src.config import DRL_EVAL_EVERY_STEPS, DRL_HPARAMS, EVAL_GAMES
from src.gym_env import DiceBoardGymEnv
from src.train import TrainLog


def make_model(algo: str, env: Any, hparams: dict | None = None, seed: int = 0, device: str = "cpu") -> Any:
    """Create a DQN / PPO / A2C model with MlpPolicy and SPEC 0.5 defaults.

    Args:
        algo: One of dqn, ppo, a2c.
        env: Gym env (DiceBoardGymEnv or SB3 VecEnv).
        hparams: Overrides merged over DRL_HPARAMS[algo]; net_arch/device handled separately.
        seed: SB3 seed.
        device: Torch device (cpu by default).
    """
    from stable_baselines3 import A2C, DQN, PPO

    key = algo.lower()
    if key not in ("dqn", "ppo", "a2c"):
        raise ValueError(f"Unknown algo {algo!r}; expected dqn/ppo/a2c")
    base = dict(DRL_HPARAMS[key])
    if hparams:
        base.update(hparams)
    net_arch = base.pop("net_arch", [64, 64])
    policy_kwargs = {"net_arch": list(net_arch)}
    common = {"policy": "MlpPolicy", "env": env, "verbose": 0, "seed": seed, "device": device,
              "policy_kwargs": policy_kwargs}
    if key == "dqn":
        return DQN(
            **common,
            learning_rate=base.get("learning_rate", 1e-3),
            buffer_size=int(base.get("buffer_size", 50_000)),
            learning_starts=int(base.get("learning_starts", 500)),
            batch_size=int(base.get("batch_size", 64)),
            gamma=float(base.get("gamma", 0.99)),
            train_freq=int(base.get("train_freq", 4)),
            target_update_interval=int(base.get("target_update_interval", 250)),
            exploration_fraction=float(base.get("exploration_fraction", 0.3)),
            exploration_final_eps=float(base.get("exploration_final_eps", 0.05)),
        )
    if key == "ppo":
        return PPO(
            **common,
            learning_rate=base.get("learning_rate", 3e-4),
            n_steps=int(base.get("n_steps", 128)),
            batch_size=int(base.get("batch_size", 64)),
            n_epochs=int(base.get("n_epochs", 10)),
            gamma=float(base.get("gamma", 0.99)),
            gae_lambda=float(base.get("gae_lambda", 0.95)),
            clip_range=base.get("clip_range", 0.2),
            ent_coef=float(base.get("ent_coef", 0.01)),
        )
    return A2C(
        **common,
        learning_rate=base.get("learning_rate", 7e-4),
        n_steps=int(base.get("n_steps", 8)),
        gamma=float(base.get("gamma", 0.99)),
        gae_lambda=float(base.get("gae_lambda", 1.0)),
        ent_coef=float(base.get("ent_coef", 0.01)),
        vf_coef=float(base.get("vf_coef", 0.5)),
    )


class EpisodeLogger:
    """SB3 callback logging per-episode stats plus periodic deterministic evals."""

    def __init__(
        self,
        board: Any = None,
        rewards: dict | str = "initial",
        max_steps: int | None = None,
        eval_every_steps: int = DRL_EVAL_EVERY_STEPS,
        eval_games: int = EVAL_GAMES,
        step_callback: Any | None = None,
        episode_callback: Any | None = None,
    ) -> None:
        """Create the logger (not yet bound to a model)."""
        from stable_baselines3.common.callbacks import BaseCallback

        self._base = BaseCallback
        self.board = board
        self.rewards = rewards
        self.max_steps = max_steps
        self.eval_every_steps = eval_every_steps
        self.eval_games = eval_games
        self.step_callback = step_callback
        self.episode_callback = episode_callback
        self.ep_rewards: list[float] = []
        self.ep_moves: list[int] = []
        self.ep_success: list[bool] = []
        self.ep_end_timesteps: list[int] = []
        self.eval_timestep: list[int] = []
        self.eval_episode: list[int] = []
        self.eval_success: list[float] = []
        self.eval_moves: list[float] = []
        self.eval_reward: list[float] = []
        self._cur_r = 0.0
        self._cur_m = 0
        self._ep_idx = 0
        self._last_obs = 0
        self._next_eval = eval_every_steps
        self._cb_impl: BaseCallback | None = None

    def _make_impl(slf) -> Any:
        from stable_baselines3.common.callbacks import BaseCallback

        outer = slf

        class _Impl(BaseCallback):
            def _on_training_start(self) -> None:
                # SB3 resets the env itself; the first observation is square 1.
                outer._last_obs = 0

            def _on_step(self) -> bool:
                rewards = self.locals["rewards"]
                dones = self.locals["dones"]
                infos = self.locals["infos"]
                actions = self.locals["actions"]
                new_obs = self.locals["new_obs"]
                r = float(np.asarray(rewards).flatten()[0])
                done = bool(np.asarray(dones).flatten()[0])
                info = dict(infos[0])
                act_idx = int(np.asarray(actions).flatten()[0])
                dice = act_idx + 1
                # Post-reset observation (equals s2 when not done; reset obs when done).
                new_obs_int = int(np.asarray(new_obs).flatten()[0])
                term_obs = info.get("terminal_observation", None)
                if done and term_obs is not None:
                    s2obs = int(np.asarray(term_obs).flatten()[0])
                else:
                    s2obs = int(new_obs_int)
                outer._cur_r += r
                outer._cur_m += 1
                if outer.step_callback is not None:
                    outer.step_callback(
                        outer._ep_idx, outer._cur_m - 1,
                        int(outer._last_obs) + 1, int(dice), float(r),
                        int(s2obs) + 1, bool(done), self.model,
                    )
                # Next step starts from the post-reset observation SB3 already made.
                outer._last_obs = int(new_obs_int)
                if done:
                    if "is_success" in info:
                        success = bool(info["is_success"])
                    elif term_obs is not None and outer.board is not None:
                        success = bool(int(s2obs) == (outer.board.n - 1))
                    else:
                        success = False
                    outer.ep_rewards.append(float(outer._cur_r))
                    outer.ep_moves.append(int(outer._cur_m))
                    outer.ep_success.append(bool(success))
                    outer.ep_end_timesteps.append(int(self.num_timesteps))
                    if outer.episode_callback is not None:
                        partial = TrainLog(
                            reward=np.array(outer.ep_rewards, dtype=float),
                            moves=np.array(outer.ep_moves, dtype=int),
                            success=np.array(outer.ep_success, dtype=bool),
                            epsilon=np.zeros(len(outer.ep_rewards), dtype=float),
                            timesteps=np.array(outer.ep_end_timesteps, dtype=int),
                        )
                        outer.episode_callback(outer._ep_idx, partial)
                    outer._ep_idx += 1
                    outer._cur_r = 0.0
                    outer._cur_m = 0
                if self.num_timesteps >= outer._next_eval:
                    outer._run_eval(self.model, int(self.num_timesteps))
                    outer._next_eval += outer.eval_every_steps
                return True

        return _Impl()

    def _run_eval(self, model: Any, timestep: int) -> None:
        """Run a deterministic evaluation on a fresh env."""
        board = self.board
        if board is None:
            return
        eval_env = DiceBoardGymEnv(board=board, rewards=self.rewards, max_steps=self.max_steps, seed=0)
        wins = 0
        total_moves = 0
        total_reward = 0.0
        for _ in range(self.eval_games):
            obs, _ = eval_env.reset()
            done = False
            m = 0
            g = 0.0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                a = int(np.asarray(action).flatten()[0])
                obs, r, terminated, truncated, _ = eval_env.step(a)
                m += 1
                g += float(r)
                done = bool(terminated or truncated)
            total_moves += m
            total_reward += g
            if eval_env.core.state == board.n:
                wins += 1
        n = max(1, self.eval_games)
        self.eval_timestep.append(int(timestep))
        self.eval_episode.append(int(len(self.ep_rewards)))
        self.eval_success.append(wins / n)
        self.eval_moves.append(total_moves / n)
        self.eval_reward.append(total_reward / n)

    def callback(self) -> Any:
        """Return the SB3 callback implementation."""
        if self._cb_impl is None:
            self._cb_impl = self._make_impl()
        return self._cb_impl


def _deterministic_eval(model: Any, board: Any, rewards: dict | str, max_steps: int | None, games: int) -> tuple[float, float, float]:
    """Run deterministic games; return (success, avg_moves, avg_reward)."""
    eval_env = DiceBoardGymEnv(board=board, rewards=rewards, max_steps=max_steps, seed=0)
    wins = 0
    total_moves = 0
    total_reward = 0.0
    for _ in range(games):
        obs, _ = eval_env.reset()
        done = False
        m = 0
        g = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            a = int(np.asarray(action).flatten()[0])
            obs, r, terminated, truncated, _ = eval_env.step(a)
            m += 1
            g += float(r)
            done = bool(terminated or truncated)
        total_moves += m
        total_reward += g
        if eval_env.core.state == board.n:
            wins += 1
    n = max(1, games)
    return wins / n, total_moves / n, total_reward / n


def train_drl(
    algo: str,
    board_id: int,
    total_timesteps: int,
    seed: int,
    rewards: dict | str = "initial",
    hparams: dict | None = None,
    eval_every_steps: int = DRL_EVAL_EVERY_STEPS,
    eval_games: int = EVAL_GAMES,
    step_callback: Any | None = None,
    episode_callback: Any | None = None,
) -> tuple[Any, TrainLog]:
    """Train an SB3 agent and return (model, TrainLog-compatible log).

    Args:
        algo: dqn | ppo | a2c.
        board_id: 1, 2 or 3, or a BoardConfig (larger boards).
        total_timesteps: SB3 training budget.
        seed: Seed for env, model and eval.
        rewards: Reward preset or dict.
        hparams: Override hyperparameters.
        eval_every_steps: Deterministic eval cadence in timesteps.
        eval_games: Games per deterministic eval.
        step_callback: Optional (episode, step, s, a, r, s2, done, model).
        episode_callback: Optional (episode, partial_log).
    """
    board = board_id if hasattr(board_id, "snakes") else get_board(board_id)  # an int id or a BoardConfig (Stage 6d)
    train_env = DiceBoardGymEnv(board=board, rewards=rewards, seed=seed)
    max_steps = train_env.core.max_steps
    model = make_model(algo, train_env, hparams=hparams, seed=seed)
    logger = EpisodeLogger(
        board=board, rewards=rewards, max_steps=max_steps,
        eval_every_steps=eval_every_steps, eval_games=eval_games,
        step_callback=step_callback, episode_callback=episode_callback,
    )
    model.learn(total_timesteps=total_timesteps, callback=logger.callback())
    n = len(logger.ep_rewards)
    log = TrainLog(
        reward=np.array(logger.ep_rewards, dtype=float) if n else np.zeros(0),
        moves=np.array(logger.ep_moves, dtype=int) if n else np.zeros(0, dtype=int),
        success=np.array(logger.ep_success, dtype=bool) if n else np.zeros(0, dtype=bool),
        epsilon=np.zeros(n, dtype=float),
        eval_episode=list(logger.eval_episode),
        eval_success=list(logger.eval_success),
        eval_moves=list(logger.eval_moves),
        eval_reward=list(logger.eval_reward),
        q=None,
        timesteps=np.array(logger.ep_end_timesteps, dtype=int) if n else np.zeros(0, dtype=int),
        eval_timestep=list(logger.eval_timestep),
    )
    if not log.eval_timestep or log.eval_timestep[-1] < int(total_timesteps):
        s_rate, m_avg, r_avg = _deterministic_eval(model, board, rewards, max_steps, eval_games)
        log.eval_timestep.append(int(total_timesteps))
        log.eval_episode.append(int(n))
        log.eval_success.append(float(s_rate))
        log.eval_moves.append(float(m_avg))
        log.eval_reward.append(float(r_avg))
    return model, log


def policy_dict(model: Any, board: Any) -> dict[int, int]:
    """Return the deterministic dice per square 1..N."""
    policy: dict[int, int] = {}
    for s in range(1, board.n + 1):
        obs = s - 1
        action, _ = model.predict(obs, deterministic=True)
        idx = int(np.asarray(action).flatten()[0])
        policy[s] = int(idx) + 1
    return policy


def q_values(model: Any, state: int) -> np.ndarray:
    """Return the 6 Q-values for a 1-based square (DQN only)."""
    import torch

    if not hasattr(model.policy, "q_net"):
        raise ValueError("q_values is only available for DQN")
    with torch.no_grad():
        obs = torch.tensor([int(state) - 1], dtype=torch.long).to(model.device)
        q = model.policy.q_net(obs)
        return q.cpu().numpy()[0].astype(float)


def action_probs(model: Any, state: int) -> np.ndarray:
    """Return the 6 action probabilities for a 1-based square (PPO/A2C)."""
    import torch

    obs = np.array([int(state) - 1])
    with torch.no_grad():
        obs_t, _ = model.policy.obs_to_tensor(obs)
        dist = model.policy.get_distribution(obs_t)
        probs = dist.distribution.probs.detach().cpu().numpy()[0]
        return np.asarray(probs, dtype=float)


def save_model(model: Any, path: str | Path) -> Path:
    """Save an SB3 model (parents created); return the path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(p.with_suffix("")))
    return p


def load_model(algo: str, path: str | Path, env: Any | None = None) -> Any:
    """Load an SB3 model saved with save_model."""
    from stable_baselines3 import A2C, DQN, PPO

    key = algo.lower()
    spath = str(path.with_suffix("")) if isinstance(path, Path) else str(Path(path).with_suffix(""))
    if key == "dqn":
        return DQN.load(spath, env=env)
    if key == "ppo":
        return PPO.load(spath, env=env)
    if key == "a2c":
        return A2C.load(spath, env=env)
    raise ValueError(f"Unknown algo {algo!r}; expected dqn/ppo/a2c")
