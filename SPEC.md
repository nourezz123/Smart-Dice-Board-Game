# SPEC.md: Smart Dice Board Game (RL Course Project)

This file is the single source of truth for building the project. It is written so that an AI (or a person) can implement each file without guessing. Work through the **stages in order**. Do not start a stage until the previous stage's **Checkpoint** passes.

Source requirements: the course brief `Smart_Dice_Board_Game_RL_Course_Project.pdf` (kept in the original repo, not copied here).

**Second source:** the course project brief (summarized in section 0.9). It requires deep RL with Gymnasium and Stable-Baselines3. Where the two sources differ, this spec satisfies both (section 0.9).

**Status:** Stages 0, 1 and 2 are implemented and verified (24/24 tests; all three tabular agents reach the BFS optimum on Board 1). Continue from **Stage 2B**.

---

## 0. Global rules and constraints

### 0.1 Tech constraints
- Python 3.10+.
- Allowed libraries: `numpy`, `pandas`, `matplotlib`, `plotly`, `pytest`, and (from Stage 2B) `gymnasium`, `stable-baselines3`, `torch` (CPU is enough).
- All randomness goes through a seeded `numpy.random.Generator`. No global `np.random.seed`.
- Type hints and short docstrings on every public function.
- No agent may use BFS, shortest-path, or any knowledge of the board layout. Agents only see `(state, reward, done)` returned by the environment. BFS is used **only** for evaluation and baselines (`bfs.py`, `evaluate.py`, tests).
- Code is deterministic given a seed: the same seed must reproduce the same results.
- Deep RL agents (Stable-Baselines3) follow the same rule as tabular agents: they see only the observation, reward and termination signals from the Gymnasium env, never the board layout, BFS or the optimal policy. Seed SB3 with `seed=`. Exact reproducibility of neural-network training across machines is not guaranteed, so DRL results are reported as mean ± std over seeds.

### 0.2 Game rules (core version)
- Board has `N` squares numbered `1..N`. Start = square 1. Goal = square `N`.
- Each turn the agent **chooses** a dice value `a` in `{1,2,3,4,5,6}`.
- Transition for state `s` and action `a`:
  1. `target = s + a`.
  2. If `target > N`: **invalid move**. Rule: the move is **penalized and the state is unchanged** (`s' = s`). The episode continues.
  3. Else, if `target` is the start of a snake or ladder, `s' = jump[target]`. Otherwise `s' = target`. Jumps are applied once (no chains; the board generator guarantees no jump ends on another jump's start).
  4. `done = True` if `s' == N`. Exact landing on `N` is required.
- Episode also ends (`done = True`, `info["timeout"] = True`) when `steps >= max_steps`. A timed-out episode counts as a **failed** game.

### 0.3 Reward function (default, "initial" preset)
Reward is determined by the **outcome of the step**, checked in this order:

| Situation | Reward |
|---|---|
| Invalid move (target > N) | -10 |
| `s' == N` (reached goal) | +100 |
| Landed on a ladder start (jumped up) | +20 |
| Landed on a snake start (jumped down) | -20 |
| Otherwise (normal square) | -1 |

Rewards are configurable through a dict `{"goal":100,"ladder":20,"snake":-20,"step":-1,"invalid":-10}`. Named presets live in `env.py`: `"initial"` (above), `"sparse"` (goal +100, all else 0, invalid -10), `"shaped"` (initial plus a small bonus proportional to progress, defined in Stage 6).

### 0.4 Fixed boards (do not change; results must be reproducible)

Dictionary format: `{start_square: end_square}`. Snakes go down, ladders go up.

**Board 1 (N=30, 3 snakes, 3 ladders)**
- Ladders: `{3:12, 8:19, 17:26}`
- Snakes: `{14:4, 22:9, 28:11}`

**Board 2 (N=50, 5 snakes, 5 ladders)**
- Ladders: `{4:14, 9:31, 20:38, 28:44, 36:46}`
- Snakes: `{17:6, 25:12, 34:10, 41:22, 47:27}`

**Board 3 (N=100, 8 snakes, 8 ladders)**
- Ladders: `{2:23, 6:45, 20:59, 30:51, 52:72, 57:96, 71:92, 80:98}`
- Snakes: `{26:10, 47:25, 62:19, 64:36, 87:44, 93:73, 95:75, 99:78}`
- **Board 3 design note (reward loop):** the first Board 3 had snake `87:24`. With the PDF reward (+20 ladder, -20 snake, -1 normal) that layout contains a positive-reward cycle (ladders 30->51 and 52->72, then snake 87->24: +18 per 5 rolls), and Q-Learning learned to loop forever (0% success on all seeds, while SARSA and Expected SARSA solved it). The snake tail was moved to 44 so that no positive-reward cycle exists under the `initial` reward, which keeps the PDF reward values unchanged. The old layout is kept in the tests as a regression case and is a discussion point for report questions 3 and 6. Every board must pass `has_positive_reward_cycle(board) == False`.

Board validity rules (checked by `validate_board` and by tests): no jump starts at 1 or `N`; no start appears twice; no jump end equals any jump start; ladders go up, snakes go down; goal reachable from square 1 (BFS).

### 0.5 Default hyperparameters

| Name | Value |
|---|---|
| `alpha` (learning rate) | 0.1 |
| `gamma` (discount) | 0.99 |
| `epsilon_start` | 1.0 |
| `epsilon_end` | 0.05 |
| epsilon schedule | linear decay over the first 70% of episodes, then constant |
| `episodes` | Board 1: 2000, Board 2: 5000, Board 3: 20000 |
| `max_steps` per episode | `int(0.5 * N)` (15 / 25 / 50 for boards 1 / 2 / 3; changed from `10 * N` — see note) |
| Q-table init | zeros, shape `(N+1, 7)`; rows 1..N and columns 1..6 are used (index = square / dice value) |
| seeds for experiments | `0..9` (10 seeds) |
| evaluation | 100 greedy games (epsilon = 0) on a fresh env, run every 50 training episodes and at the end |

These values are starting points. If tuning is needed, change them in one place (`src/config.py`) and note the change in the report.

**DRL defaults (Stage 2B; starting points, tune and document):**

| Name | Value |
|---|---|
| policy | `MlpPolicy`, `net_arch=[64, 64]`, device `cpu` |
| `total_timesteps` | Board 1: 30,000; Board 2: 100,000; Board 3: 300,000 |
| seeds | `0..4` (5 seeds; DRL is slower than tabular) |
| evaluation | 100 deterministic games every 1,000 timesteps, on a fresh env with the same `max_steps` |
| DQN | `learning_rate=1e-3`, `buffer_size=50_000`, `learning_starts=500`, `batch_size=64`, `gamma=0.99`, `train_freq=4`, `target_update_interval=250`, `exploration_fraction=0.3`, `exploration_final_eps=0.05` |
| PPO | `learning_rate=3e-4`, `n_steps=128`, `batch_size=64`, `n_epochs=10`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `ent_coef=0.01` |
| A2C | `learning_rate=7e-4`, `n_steps=8`, `gamma=0.99`, `gae_lambda=1.0`, `ent_coef=0.01`, `vf_coef=0.5` |

Fairness rules for every comparison: same board, same reward preset, same `max_steps`, same evaluation protocol, results over several seeds. Plot DRL curves against both **episodes** and **timesteps**, since tabular and DRL methods use experience differently.

> Note (max_steps change): with `10 * N`, a random policy already wins 100% of
> games on every board (avg moves ~14.9 / ~19.7 / ~44.2), so success rate cannot
> show learning. Measured random success (2000 games, seed 0): at `N` steps
> 93.2% / 98.3% / 94.0%; at `N/2` steps 62.1% / 76.3% / 71.0%. Chose
> `MAX_STEPS_FACTOR = 0.5` (15 / 25 / 50 steps): random success is clearly below
> 100% on all boards, while the BFS optimum (3 / 4 / 4 rolls) still fits with
> 5-12x headroom. Keep the practical-convergence rule and also report average
> moves relative to the BFS optimum, since moves is the main learning signal.

### 0.6 Convergence criteria (used in all reports)
- **Practical convergence:** first training episode `e` such that the periodic greedy evaluation shows success rate >= 95% on **3 consecutive** evaluations.
- **Optimal convergence:** first evaluation where the greedy games always win and earn at least `optimal_return - 1` (`src/bfs.py: optimal_return`, exact DP over the best total reward within the step limit: 140 / 140 / 178 on Boards 1 / 2 / 3). This replaces the earlier "same number of rolls as BFS" rule, because the reward-optimal route can be longer than the BFS route (Board 3: 7 rolls earn 178, the 4-roll BFS route earns 139). The 1-point tolerance covers zero-sum ladder/snake loops that can add one point. The policy gap vs BFS (`learned_moves - optimal_moves`) is still reported as required by the PDF.
- Report both. If a run never reaches a criterion, store `None` and report "not converged" with the count.

### 0.7 Metrics (per board, per algorithm, mean ± std over seeds)
- Average moves per episode (successful episodes only, and all episodes).
- Success rate (%).
- Average cumulative reward per episode.
- Episodes to practical convergence and to optimal convergence.
- Policy gap vs BFS: `learned_moves - optimal_moves` for the greedy policy from square 1.

### 0.8 Final folder layout

```
Project 2/
├── SPEC.md
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── env.py
│   ├── boards.py
│   ├── bfs.py
│   ├── agents.py
│   ├── train.py
│   ├── evaluate.py
│   ├── gym_env.py
│   ├── drl.py
│   ├── metrics.py
│   ├── plots.py
│   └── extensions/
│       ├── __init__.py
│       ├── shaping.py
│       ├── stochastic.py
│       ├── dynamic.py
│       └── larger_boards.py
├── experiments/
│   ├── run_experiments.py
│   └── results/
├── app/
├── tests/
│   ├── test_env.py
│   ├── test_bfs.py
│   ├── test_agents.py
│   ├── test_gym_env.py
│   ├── test_drl.py
│   └── test_metrics.py
├── notebooks/
│   └── analysis.ipynb
└── report/
    └── report.md
```

(Change from the earlier plan: board data lives only in `src/boards.py`; there is no separate `configs/` folder.)

### 0.9 Project brief requirements and decisions

The course brief says (paraphrased): use RL to solve Sudoku, **the board game in the attached file**, or Angry Birds; search first for a **Gymnasium** implementation of the environment; use **Stable-Baselines3** for the RL models; try **three different deep RL algorithms**, compare the results, and **state why each algorithm was selected and the idea behind each**. The Kaggle datasets it lists are for Sudoku and Rubik's Cube and are **not used** here (say so in the report).

Decisions:
- **Game:** the Smart Dice Board Game from the PDF.
- **Environment:** a custom Gymnasium environment (`src/gym_env.py`) wrapping the existing `DiceBoardEnv`, so the rules exist in one place. A quick web search by Claude on 2026-11-26 found no ready-made snakes-and-ladders Gymnasium environment with agent-chosen dice (only arcade *Snake* environments, which are a different game). Re-check before submitting and state the keywords searched and the result in the report.
- **Main algorithms (the "three approaches"):** Stable-Baselines3 **DQN, PPO, A2C**.
- **Baselines:** the tabular Q-Learning and SARSA already built (the PDF requires a Q-Learning vs SARSA comparison) and Expected SARSA (optional), plus BFS as the optimal reference.
- **Why these three DRL algorithms** (repeat in the report):
  - **DQN:** value-based, off-policy; a neural network approximates Q(s,a), trained with experience replay and a target network. It is the deep counterpart of the tabular Q-Learning baseline, so the comparison is direct.
  - **PPO:** on-policy policy-gradient; learns the policy directly and limits each update with a clipped objective. A strong, stable default.
  - **A2C:** synchronous actor-critic; a policy gradient that uses a learned value function as baseline. Simpler and less constrained than PPO, so it shows what PPO's clipping buys.
  - Together they cover value-based vs policy-based vs actor-critic, and off-policy vs on-policy learning. All three support a discrete 6-action space.
- **Honest framing for the report:** this game is tiny (BFS optimum is 3 / 4 / 4 rolls), so deep RL is expected to be heavier than tabular methods without being better. Report that as a finding, not a failure.
- If the instructor says only one source applies, drop the other's extras; the code is organized so either can be removed without breaking the rest.

---

## Stage 0: Project setup

**Goal:** an empty, runnable skeleton.

### `requirements.txt`
`numpy`, `pandas`, `matplotlib`, `plotly`, `pytest`. (Add `torch` only at Stage 6.)

### `src/config.py`
- Constants from sections 0.3 and 0.5: `REWARD_PRESETS`, `DEFAULT_HPARAMS`, `EPISODES_BY_BOARD`, `SEEDS`, `EVAL_EVERY = 50`, `EVAL_GAMES = 100`.
- No logic, only data.

### `README.md`
How to install, run tests, run experiments, launch the app (filled in progressively).

**Checkpoint 0:** `python -c "import src.config"` works; `pytest` runs (0 tests is fine).

---

## Stage 1: Environment, boards, BFS baseline

**Goal:** a correct game and a ground-truth optimal solution.

### `src/boards.py`
- `BOARDS: dict[int, BoardConfig]` for ids 1, 2, 3 with fields `n`, `snakes`, `ladders` (exactly the data in 0.4).
- `get_board(board_id: int) -> BoardConfig`.
- `validate_board(cfg) -> None`: raises `ValueError` if any rule in 0.4 is violated.
- `random_board(n, n_snakes, n_ladders, rng) -> BoardConfig`: random valid board (used in Stage 6). Must satisfy `validate_board`.

### `src/env.py`
- `class DiceBoardEnv`:
  - `__init__(self, board: BoardConfig, rewards: dict | str = "initial", max_steps: int | None = None, seed: int | None = None)`
  - `reset(self) -> int` returns state `1`; resets step counter.
  - `step(self, action: int) -> tuple[int, float, bool, dict]` returns `(next_state, reward, done, info)`.
    - `action` must be in 1..6, else `ValueError`.
    - `info` keys: `"invalid"` (bool), `"event"` (`"normal" | "ladder" | "snake" | "goal" | "invalid"`), `"timeout"` (bool), `"dice"` (int).
  - Attributes: `n`, `n_actions = 6`, `jumps` (merged dict).
  - Implements exactly the rules in 0.2 and 0.3.
- Event precedence: if the move lands on `N` it is `"goal"`; invalid is checked first.

### `src/bfs.py`
- `shortest_path(board) -> tuple[int, list[int]]`: minimum number of rolls from 1 to N and one optimal sequence of squares (BFS over states, actions 1..6, same rules as the env, including invalid moves being skipped).
- `optimal_policy(board) -> dict[int, int]`: for each square, the dice value that starts a shortest path to N (BFS from the goal on the reverse graph or distance-to-goal table).
- `distance_to_goal(board) -> dict[int, int]`.
- Never imported by `agents.py` or `train.py`.

### Tests
- `tests/test_env.py`: start state is 1; ladder and snake transitions on each board; invalid move leaves state unchanged and gives -10; exact landing on N ends the game; timeout flag works; seed reproducibility; every reward preset.
- `tests/test_bfs.py`: BFS result is >= 1 and finite on all three boards; following `optimal_policy` in the env from square 1 reaches N in exactly `shortest_path` rolls; no board ever has unreachable goal.

### Checkpoint 1 (stop and verify before Stage 2)
- `pytest` all green.
- Print for each board: the optimal number of rolls and the optimal path. Sanity-check by hand that Board 1's answer is plausible (a small number of rolls, well below 30).
- Run a random-policy simulation (1000 episodes per board) and report its success rate and average moves. These are the "before training" baseline numbers.

---

## Stage 2: Agents, training, evaluation

**Goal:** three learning algorithms that provably learn on the smallest board.

### `src/agents.py`
- `class TabularAgent` (base):
  - `__init__(self, n_states: int, n_actions: int = 6, alpha, gamma, epsilon_start, epsilon_end, decay_episodes, rng)`
  - `q` array of shape `(n_states + 1, n_actions + 1)` (squares 1..N, dice 1..6; unused index 0 left at 0).
  - `select_action(self, state: int, greedy: bool = False) -> int`: epsilon-greedy (random action with probability epsilon, else `argmax` with ties broken randomly). When `greedy=True`, epsilon = 0.
  - `set_episode(self, episode: int)`: updates epsilon per the linear schedule in 0.5.
  - `update(...)`: abstract.
  - `greedy_policy(self) -> dict[int, int]`.
- `class QLearningAgent`: `update(s, a, r, s2, done)` with target `r + gamma * max_a' Q(s2, a')` (0 if done).
- `class SarsaAgent`: `update(s, a, r, s2, a2, done)` with target `r + gamma * Q(s2, a2)` (0 if done). The training loop must pass the next action chosen by the behavior policy.
- `class ExpectedSarsaAgent`: target uses the expectation of `Q(s2, ·)` under the current epsilon-greedy policy.
- A factory `make_agent(name: str, ...)` with names `"qlearning"`, `"sarsa"`, `"expected_sarsa"`.

### `src/train.py`
- `train(env, agent, episodes: int, eval_every: int = 50, eval_games: int = 100, step_callback=None, episode_callback=None, seed=0) -> TrainLog`.
- `TrainLog` (dataclass) holds per-episode arrays: `reward`, `moves`, `success`, `epsilon`, plus evaluation records `eval_episode`, `eval_success`, `eval_moves`, `eval_reward`, and a final copy of `q`.
- Handles the SARSA next-action requirement correctly (select `a2` before the update and reuse it as the next action).
- `step_callback(episode, step, s, a, r, s2, done, agent)` is called after every environment step (this is what lets the UI animate). `episode_callback(episode, log)` after every episode. Both optional, with no overhead when `None`.

### `src/evaluate.py`
- `evaluate_policy(env, agent_or_policy, games=100, greedy=True) -> dict` with `success_rate`, `avg_moves`, `avg_moves_success`, `avg_reward`.
- `play_episode(env, policy_fn, record=True) -> list[tuple]` returns the full trajectory (for the UI and the demo).
- `compare_with_bfs(board, agent) -> dict` with `learned_moves` (greedy path from square 1, or `None` if it loops or times out), `optimal_moves`, `gap`, and `match_fraction` (fraction of squares where the greedy action equals a BFS-optimal action; any dice value that keeps the optimal distance counts as a match).
- `random_policy_baseline(env, games=1000) -> dict`.

### Tests
- `tests/test_agents.py`:
  - Q-table shapes and epsilon schedule values at episode 0, at the end of decay, and after.
  - Epsilon-greedy picks only valid actions and respects `greedy=True`.
  - A hand-computed one-step update for each of Q-Learning, SARSA and Expected SARSA.
  - Q-Learning on Board 1 with seed 0 reaches >= 95% greedy success within the Board 1 episode budget.

### Checkpoint 2
- `pytest` green.
- On Board 1, all three algorithms reach practical convergence; Q-Learning reaches the BFS-optimal number of rolls (or within +1). Print the comparison.
- A quick learning curve sanity check: average reward over the last 200 episodes is clearly higher than over the first 200.
- If any of these fail, fix the agent or hyperparameters before moving on. Do not continue.

---

## Stage 2B: Gymnasium environment and Stable-Baselines3 deep RL

**Goal:** the same game behind the standard Gymnasium API, and three SB3 algorithms (DQN, PPO, A2C) that learn it, logging in the same format as the tabular agents so Stages 3 to 5 can treat all algorithms alike.

### `requirements.txt`
Add `gymnasium`, `stable-baselines3`, `torch` (CPU build is fine). Check with `python -c "import gymnasium, stable_baselines3, torch"`.

### `src/gym_env.py`
- `class DiceBoardGymEnv(gymnasium.Env)`:
  - `__init__(self, board: BoardConfig, rewards: dict | str = "initial", max_steps: int | None = None, seed: int | None = None)`; it **wraps** `DiceBoardEnv` and adds no game logic of its own.
  - `observation_space = Discrete(N)`; the observation is the **0-based** square (`square - 1`). SB3 one-hot encodes `Discrete` observations automatically. (SB3 does not support `Discrete` with `start != 0`, so use 0-based.)
  - `action_space = Discrete(6)`; action index `i` means dice value `i + 1`.
  - `reset(self, *, seed=None, options=None) -> (obs, info)`; call `super().reset(seed=seed)`.
  - `step(self, action) -> (obs, reward, terminated, truncated, info)`: `terminated=True` only when the goal is reached; `truncated=True` on timeout. `info` carries `dice`, `event`, `invalid`, and `is_success` (True when the goal was reached).
  - Optional `render()` returning a text board; optional `gym.register(id="DiceBoard-v0", ...)` taking a `board_id` kwarg.
- Must pass both `gymnasium.utils.env_checker.check_env` and `stable_baselines3.common.env_checker.check_env` without errors.

### `src/drl.py`
- `make_model(algo: str, env, hparams: dict | None = None, seed: int = 0, device: str = "cpu")` for `"dqn" | "ppo" | "a2c"` using `MlpPolicy` and the defaults in 0.5.
- `class EpisodeLogger(BaseCallback)`: records per-episode reward, moves and success (using the `is_success` flag), and the timestep at the end of each episode; every `eval_every_steps` timesteps runs a deterministic evaluation on a fresh env and stores `eval_timestep`, `eval_episode`, `eval_success`, `eval_moves`, `eval_reward`. It also calls the optional `step_callback` / `episode_callback` so the UI can update live.
- `train_drl(algo, board_id, total_timesteps, seed, rewards="initial", hparams=None, eval_every_steps=1000, step_callback=None, episode_callback=None) -> tuple[model, TrainLog]`.
  - `TrainLog` is extended with **optional** fields `timesteps` and `eval_timestep` (defaults keep all existing tabular code and tests working).
- `policy_dict(model, board) -> dict[int, int]`: the deterministic dice per square (1..N), so `compare_with_bfs` and the heatmap work unchanged.
- `q_values(model, state) -> np.ndarray` for DQN and `action_probs(model, state) -> np.ndarray` for PPO/A2C (for the UI panel).
- Save and load models under `experiments/results/models/`.
- Must not import `bfs.py`.

### Tests
- `tests/test_gym_env.py`: both `check_env` calls pass on all 3 boards; the wrapper and `DiceBoardEnv` give identical rewards and states under the same action script; `terminated` vs `truncated` semantics (goal vs timeout); action index to dice mapping; observation is 0-based and within range; same seed gives the same trajectory.
- `tests/test_drl.py`: a short smoke run (about 1,000 timesteps) works for each of DQN, PPO and A2C and returns logs of consistent lengths; save then load gives identical predictions; DQN on Board 1 reaches >= 95% greedy success within its budget (mark as slow); `drl.py` does not import `bfs`.

### Checkpoint 2B (stop and verify before Stage 3)
- `pytest` green, including both `check_env` runs.
- On Board 1, train DQN, PPO and A2C over several seeds and report for each: greedy success, greedy moves vs the BFS optimum (3), and episodes and timesteps to practical convergence.
- All three should end near the optimum. If one does not, tune its hyperparameters (document the change in `config.py` and the report) before moving on. If an algorithm still underperforms, report that honestly instead of hiding it.
- Compare timing: wall-clock seconds per run for DRL vs tabular.

---

## Stage 3: Metrics and plots

**Goal:** turn training logs into the exact numbers and plots the PDF requires.

### `src/metrics.py`
- `moving_average(x, window=100)`.
- `practical_convergence(log) -> int | None` and `optimal_convergence(log, board, ...) -> int | None` per 0.6.
- `summarize_run(log, board, agent_or_policy) -> dict` with every metric in 0.7. It must work for tabular agents and for DRL (use `policy_dict`), and for DRL also report timesteps to convergence.
- `aggregate(runs: list[dict]) -> dict` returning mean and std across seeds.
- `results_table(all_summaries) -> pandas.DataFrame` with one row per (board, algorithm).

### `src/plots.py` (Plotly figures, so the UI and the report share them)
- `plot_reward(logs_by_algo, window=100)`: total reward vs training episodes.
- `plot_moves(logs_by_algo, window=100)`: average moves vs training episodes.
- `plot_success(logs_by_algo, window=100)`: success rate vs training episodes.
- `plot_qlearning_vs_sarsa(logs_by_algo)`: direct comparison (reward and success, mean ± std band over seeds when multiple seeds are given).
- `plot_drl_comparison(logs_by_algo, x="episodes" | "timesteps")`: DQN vs PPO vs A2C (with the tabular baselines as thin reference lines) for reward, moves and success, mean ± std band over seeds.
- `plot_policy_heatmap(board, q)`: best dice value per square on the board grid.
- `board_figure(board, token_position=None)`: draws the board (snake/ladder arrows, optional token).
- `save_figures(figs, out_dir)`: exports PNG (or HTML if PNG export is unavailable).

### Tests
- `tests/test_metrics.py`: convergence functions on synthetic logs (never converges, converges at a known episode); `moving_average` length and values; `aggregate` mean/std on known inputs.

### Checkpoint 3
- All 4 required plots render for Board 1 using one seed per algorithm, and `plot_drl_comparison` renders for DQN, PPO and A2C on Board 1.
- Eyeball check: curves rise and flatten; Q-Learning and SARSA are both visible on the comparison plot; axes are labeled and titled.

---

## Stage 4: Experiments

**Goal:** the full results for the report.

### `experiments/run_experiments.py`
- CLI: `python experiments/run_experiments.py --boards 1 2 3 --algos qlearning sarsa expected_sarsa dqn ppo a2c --seeds 0-9 --drl-seeds 0-4 --out experiments/results`.
- For each board × algorithm × seed: build the env and agent (tabular, or SB3 via `train_drl`), train with the budget from 0.5, then run a final greedy/deterministic evaluation and `compare_with_bfs`. Also record wall-clock time per run.
- Saves per-run logs as `.npz` and summaries as one CSV (`summary.csv`) plus `results_table.csv` (aggregated by board and algorithm).
- Also saves the random-policy baseline for each board.
- Shows progress; supports resuming (skip runs whose output file already exists).

### `notebooks/analysis.ipynb`
- Loads `experiments/results/`, shows the results table, generates the 4 required plots for each board, and shows BFS vs learned policy side by side.
- Has a short markdown cell per question in Section "Report" below, linking each answer to a specific plot or number.

### Checkpoint 4
- `results_table.csv` has 18 rows (3 boards × 6 algorithms: Q-Learning, SARSA, Expected SARSA, DQN, PPO, A2C), none empty, with a wall-clock column.
- Board 1 and Board 2 reach practical convergence for at least Q-Learning; if Board 3 does not within 20000 episodes, report that honestly or increase the budget (and document the change).
- Q-Learning vs SARSA difference is visible and explainable (on-policy SARSA is more cautious near snakes while exploring). If there is no difference, say so in the report; do not invent one.

---

## Stage 5: Streamlit demo app (replaces the earlier custom web UI)

**Goal:** an interactive demo that runs the same code used for the results.

- `app/streamlit_app.py`: the Streamlit app. Run `streamlit run app/streamlit_app.py`.
- `src/demo_api.py`: data and actions (saved results, curves, games with Q-values/probabilities, live training thread). It imports `src.*` only and has no UI code.
- `src/app_logic.py`: game sessions, agent builders and choosers shared by the app and the tests.
- Tabs: Board; Before training (random policy, roll once / play to the end / replay / new game); Training (live Train button with progress and live curves); After training (greedy policy, Q-values for tabular/DQN, action probabilities for PPO/A2C, policy heatmap; saved DRL runs store only the policy, so the bars appear after live training); Compare algorithms (results table, curves from the saved runs, Q-Learning vs SARSA).

### Checkpoint 5
- `python experiments/checkpoint_5.py` prints ALL PASSED (the Streamlit app renders on all boards and algorithms, demo sequence, demo numbers equal headless replay).
- App launches without errors; all 5 tabs work on all 3 boards (check by eye once).
- Run the full demo script from the PDF (Section 8): show board, random play, training, learned play, Q-Learning vs SARSA. Record anything that breaks.
- The trained agent's numbers shown in the app match a headless `evaluate_policy` run with the same seed.

---

## Stage 6: Extensions (do in this order; each is optional but each has its own checkpoint)

### 6a. `src/extensions/shaping.py` (Challenge 6: reward optimization)
- Reward presets: `"sparse"`, `"shaped"` = initial reward plus `+0.1 * (s' - s)` progress bonus (applied only on non-invalid moves), `"high_penalty"` (snake -50), `"step_cost_heavy"` (step -5).
- Experiment script section comparing learning speed and final policy gap vs the default; document any unintended behavior (for example, an agent that avoids ladders because of shaping).
- **Checkpoint 6a:** a table of presets × (episodes to convergence, success, policy gap).

### 6b. `src/extensions/stochastic.py` (Challenge 1: random dice)
- `StochasticDiceEnv`: the environment rolls the dice uniformly in 1..6; the agent has **no action choice** (document this clearly). To keep the problem non-trivial, give the agent one decision: before each roll it may choose `"roll"` (same dice) or, as a documented variant, choose which of two dice policies to use. State the chosen formulation in the report. (Default recommendation: the game becomes a Markov reward process, and the agent only **evaluates** value; the deliverable is winning probability and expected game length.)
- Reference solution by value iteration or exact linear solve for expected rolls and win probability; compare with Monte Carlo and TD(0) estimates.
- **Checkpoint 6b:** TD estimates are within a stated tolerance of the exact values on Board 1.

### 6c. `src/extensions/dynamic.py` (Challenge 3: dynamic board)
- `DynamicBoardEnv`: new `random_board(...)` every `k` episodes. State may include a board-feature vector or the agent trains per board with a shared Q-table; document the choice.
- Measure adaptation (episodes to recover after a change) and generalization (success on unseen boards).
- **Checkpoint 6c:** plot of success rate across board changes.

### 6d. `src/extensions/larger_boards.py` (Challenge 5: DQN vs tabular on larger boards)
- DQN itself is now part of the main experiments (Stage 2B), so no custom DQN is written. This extension runs tabular Q-Learning and SB3 DQN (and optionally PPO) on larger generated boards (for example N=200 and N=500, using `random_board` with a fixed seed) and compares sample efficiency and wall-clock time.
- **Checkpoint 6d:** learning curves and a table for DQN vs tabular on at least one board larger than Board 3.

(Challenges 2 and 4 are not planned. Add them only if time remains: Challenge 2 adds a `snake_shield` flag to the state; Challenge 4 adds a second player with a rule-based opponent.)

---

## Stage 7: Report

### `report/report.md`
Sections: introduction, MDP formulation (state, action, reward, transition, terminal, invalid-move rule), algorithms, experimental setup (boards, hyperparameters, seeds, convergence criteria), results (the table and plots from Stage 4), discussion, extensions (whatever was completed), conclusion.

Answer **every** question from the PDF (numbering in the PDF starts at 5; keep it as given or renumber 1-10):
1. Why is this game an MDP?
2. State space vs action space.
3. How does the reward function affect the learned policy? (use Stage 6a results if done)
4. Role of epsilon-greedy exploration.
5. Q-Learning vs SARSA.
6. Why might Q-Learning converge to a different policy from SARSA?
7. How do the number and location of snakes and ladders affect learning?
8. Can the agent learn a good policy with fewer training episodes? (use a learning-curve cut-off or a budget sweep)
9. What happens when the board size increases?
10. How does the learned policy compare with the BFS optimal policy?

**Additional questions from the project brief:**
11. Why were DQN, PPO and A2C selected, and what is the idea of each? (use the text in 0.9)
12. How do the three DRL algorithms compare with each other, with the tabular methods and with BFS (final quality, speed in episodes and timesteps, stability across seeds, wall-clock cost)? Is deep RL worthwhile on a game this small?
13. Which environment implementations were searched for, and why was a custom Gymnasium environment built? (state the keywords, the date, and the result)
14. Which hyperparameters were tuned, and how sensitive are the results to them?
Also state that the Kaggle datasets in the brief (Sudoku, Rubik's Cube) were not applicable to this game.

Research question (graduate extension): why use RL when BFS solves the deterministic board? Discuss dynamic boards, stochastic dice, limited information; and when BFS is simpler. State the objective used for comparison (minimum rolls, in the core version).

Every claim in the report must be backed by a number or plot produced by the code. Do not claim results that were not measured.

### Checkpoint 7
- All 14 questions answered; every figure referenced exists in `experiments/results/` or the notebook; a fresh clone can reproduce the results table by following `README.md`.

---

## Summary of checkpoints (check in order)

| Stage | Passes when |
|---|---|
| 0 | Skeleton imports, `pytest` runs |
| 1 | Env and BFS tests green; BFS optimal rolls printed for each board; random-policy baseline recorded |
| 2 | Three agents learn on Board 1; Q-Learning matches (or is within 1 of) BFS optimum (done) |
| 2B | Gymnasium env passes both `check_env`; DQN, PPO and A2C learn Board 1 and are compared with the tabular baselines |
| 3 | The 4 required plots render and look sensible |
| 4 | 18-row results table (6 algorithms × 3 boards) complete; convergence reported honestly |
| 5 | Streamlit demo covers the full PDF demo script and matches headless numbers |
| 6 | Each chosen extension has its table/plot (optional) |
| 7 | All 14 questions answered with evidence |
