# 🎲 Smart Dice Board Game

**Reinforcement learning agents that learn to *choose* their dice roll on a snakes-and-ladders board.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Gymnasium](https://img.shields.io/badge/Gymnasium-custom%20env-green)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-DQN%20%7C%20PPO%20%7C%20A2C-orange)
![Streamlit](https://img.shields.io/badge/demo-Streamlit-red)
![Tests](https://img.shields.io/badge/tests-pytest-informational)

In this variant of snakes and ladders, the player picks a dice value from 1 to 6 on every turn instead of rolling. The project
trains six RL agents to play it and compares them against the exact optimum computed by breadth-first search (BFS):

| Family | Algorithms |
|---|---|
| Tabular | **Q-Learning**, **SARSA**, **Expected SARSA** |
| Deep RL (Stable-Baselines3) | **DQN**, **PPO**, **A2C** |
| Reference (evaluation only) | **BFS** shortest route, exact dynamic-programming best reward |

The agents never see the board layout, BFS or the optimal policy. They learn only from the `(state, reward, done)` signals of the environment.

---

## Table of contents

- [Highlights](#highlights)
- [The game as an MDP](#the-game-as-an-mdp)
- [Results](#results)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Project structure](#project-structure)
- [Extensions](#extensions)
- [Documentation](#documentation)

---

## Highlights

- **Every method solves every board.** All six agents reach **100% success** with their final greedy policy on all three boards and every seed.
- **Tabular methods train in seconds; deep RL takes 40–400× longer** on these boards. Tabular methods also reach the best reward in far fewer episodes on Boards 1 and 2.
- **"Fewest rolls" ≠ "most reward".** On Board 3 the agents learn a 7-roll route worth 178 reward rather than the 4-roll BFS route worth 139, because ladders pay +20. With a sparse reward they find the 4-roll route.
- **A reward-design trap, found and fixed.** An early Board 3 layout contained a positive-reward cycle. Q-Learning learned to loop forever (0% success), while SARSA still won (100%). A cycle detector (`bfs.has_positive_reward_cycle`) now validates every board.
- **Interactive Streamlit demo** showing the board, random vs trained play, live training curves and an algorithm comparison.
- **Reproducible:** all randomness is seeded, results are averaged over 10 tabular and 5 deep RL seeds, and every number in the report traces to a file in `experiments/results/`.

## The game as an MDP

| Element | Definition |
|---|---|
| **State** | Current square `1..N` (square `N` is terminal) |
| **Action** | Dice value `a ∈ {1, …, 6}` |
| **Transition** | `target = s + a`; if `target > N` the move is invalid and the token stays; otherwise the token moves, then follows any snake or ladder |
| **Episode limit** | `0.5 · N` rolls (15 / 25 / 50); hitting the limit counts as a loss |

**Reward (default `initial` preset)**

| Outcome | Reward |
|---|---|
| Reach the goal | **+100** |
| Land on a ladder | **+20** |
| Land on a snake | **−20** |
| Normal move | **−1** |
| Invalid move (overshoot) | **−10** |

Other presets: `sparse` (goal only), `shaped` (progress bonus), high snake penalty and heavy step cost.

**Boards**

| Board | Squares | Snakes | Ladders | BFS optimum | Best possible reward |
|---|---|---|---|---|---|
| 1 | 30 | 3 | 3 | 3 rolls | 140 |
| 2 | 50 | 5 | 5 | 4 rolls | 140 |
| 3 | 100 | 8 | 8 | 4 rolls | 178 |

Board layouts are defined only in [`src/boards.py`](src/boards.py).

## Results

The final greedy policy reached 100% success on every board. Values are means over seeds: 10 for tabular methods, 5 for deep RL. Source: [`experiments/results/results_table.csv`](experiments/results/results_table.csv).

| Board | Method | Rolls (BFS) | Final reward | Episodes to optimal | Train time (s) |
|---|---|---|---|---|---|
| 1 | Q-Learning | 3 (3) | 140 | 11 | 0.39 |
| 1 | SARSA | 3 | 140 | 14 | 0.39 |
| 1 | Expected SARSA | 3 | 140 | 12 | 0.48 |
| 1 | DQN | 3 | 140 | 262 | 23.8 |
| 1 | PPO | 3 | 140 | 418 | 28.7 |
| 1 | A2C | 3 | 140 | 103 | 28.5 |
| 2 | Q-Learning | 4 (4) | 139 | 50 | 0.64 |
| 2 | SARSA | 4 | 139 | 67.5 | 0.63 |
| 2 | Expected SARSA | 4 | 139 | 32.5 | 1.09 |
| 2 | DQN | 4 | 139 | 321 | 84.4 |
| 2 | PPO | 4 | 139 | 627 | 105.9 |
| 2 | A2C | 4 | 139 | 439 | 86.5 |
| 3 | Q-Learning | 7 (4) | 178 | 680 | 2.7 |
| 3 | SARSA | 7 | 178 | 8,320 | 1.6 |
| 3 | Expected SARSA | 7 | 178 | 12,220 | 4.2 |
| 3 | DQN | 7 | 178 | 375 | 175.5 |
| 3 | PPO | 6.8 | 174 | 5,500 | 352.8 |
| 3 | A2C | 7 | 178 | 14,087 | 639.4 |

For comparison, a random policy wins only **62.9% / 77.9% / 74.5%** of games on Boards 1 / 2 / 3.

Interactive Plotly charts are in [`experiments/results/checkpoint_3/`](experiments/results/checkpoint_3/):

- Learning curves: `reward.html`, `moves.html`, `success.html`
- Comparisons: `qlearning_vs_sarsa.html`, `drl_comparison_episodes.html`, `drl_comparison_timesteps.html`
- Board and policy: `board.html`, `policy_heatmap.html`

## Getting started

**Requirements:** Python 3.10 or newer. A CPU is enough; no GPU is needed.

```bash
git clone https://github.com/nourezz123/Smart-Dice-Board-Game.git
cd Smart-Dice-Board-Game
pip install -r requirements.txt
```

Main dependencies: `numpy`, `pandas`, `matplotlib`, `plotly`, `gymnasium`, `stable-baselines3`, `torch`, `streamlit`.

## Usage

### Run the demo app

```bash
streamlit run app/streamlit_app.py
```

| Tab | What it shows |
|---|---|
| **Board** | The board with its snakes and ladders |
| **Before training** | A random policy playing the game |
| **Training** | Live training with learning curves |
| **After training** | The learned policy with Q-values or action probabilities, plus a policy heatmap |
| **Compare algorithms** | Results table, learning curves, Q-Learning vs SARSA |

The app reads the saved runs in `experiments/results/`. Training started from the app runs in a background thread and uses the same code as the experiments.

### Reproduce the experiments

```bash
python experiments/run_experiments.py \
  --boards 1 2 3 \
  --algos qlearning sarsa expected_sarsa dqn ppo a2c \
  --seeds 0-9 --drl-seeds 0-4 \
  --out experiments/results
```

Extension experiments: `experiments/run_6a.py` (reward presets), `run_6b.py` (random dice), `run_6c.py` (dynamic boards), `run_6d.py` (larger boards), `run_sweeps.py` (hyperparameter sweeps).

### Run the tests

```bash
pytest -m "not slow"                 # fast unit tests
pytest                               # everything, including long-running tests
python experiments/checkpoint_5.py   # end-to-end check of the demo app
```

### Analysis notebook

```bash
pip install jupyter
cd notebooks
jupyter notebook analysis.ipynb
```

Choose **Run All**. The notebook loads `experiments/results/` and shows the results table, the learning curves for each board, the deep RL comparison and BFS vs learned policy. It is stored without outputs to keep the repository small.

## Project structure

```
Smart-Dice-Board-Game/
├── app/
│   └── streamlit_app.py      # Streamlit demo
├── src/
│   ├── env.py                # Core game environment and reward presets
│   ├── gym_env.py            # Gymnasium wrapper for Stable-Baselines3
│   ├── boards.py             # Fixed board layouts and validation
│   ├── bfs.py                # BFS optimum, exact best reward, reward-cycle detection
│   ├── agents.py             # Q-Learning, SARSA, Expected SARSA
│   ├── drl.py                # DQN / PPO / A2C training and evaluation
│   ├── train.py              # Tabular training loop
│   ├── evaluate.py           # Greedy evaluation and convergence checks
│   ├── metrics.py            # Aggregated metrics over seeds
│   ├── plots.py              # Plotly figures
│   ├── config.py             # Hyperparameters (single source)
│   ├── demo_api.py           # Data layer for the demo app
│   ├── app_logic.py          # Game sessions for the demo app
│   └── extensions/           # Reward shaping, random dice, dynamic and larger boards, sweeps
├── experiments/
│   ├── run_*.py              # Experiment scripts
│   ├── checkpoint_*.py       # Stage checkpoints
│   └── results/              # Tables (CSV), charts (HTML) and saved runs
├── tests/                    # pytest unit tests
├── notebooks/
│   └── analysis.ipynb        # Analysis notebook
├── report/
│   └── report.md             # Full written report
├── SPEC.md                   # Detailed specification
└── requirements.txt
```

## Extensions

| Extension | Question | Main finding |
|---|---|---|
| **Reward design** | How do reward presets change the learned policy? | The sparse reward gives the 4-roll BFS route; ladder bonuses favour longer, higher-reward routes |
| **Random dice** | What if the agent cannot choose the dice? | A prediction problem: TD(0) and Monte Carlo values match exact linear-solve results |
| **Dynamic boards** | Can an agent cope when the board keeps changing? | A Q-table that keeps its old values does worse than random right after a change; a board-aware feature agent adapts best but transfers to unseen boards unreliably |
| **Larger boards** | Does learning scale to N = 200 and N = 500? | Tabular Q-Learning stays 50–100× cheaper than DQN and finds routes at least as short |
| **Hyperparameter sweeps** | How sensitive are the results to exploration and board density? | SARSA, being on-policy, is far more sensitive to exploration than Q-Learning |

See [`report/report.md`](report/report.md) for the full analysis.

## Documentation

- [`report/report.md`](report/report.md): the full report, covering the MDP formulation, algorithms, setup, results, answers to the project questions, extensions and discussion
- [`SPEC.md`](SPEC.md): the specification, covering game rules, rewards, boards, hyperparameters, metrics and convergence criteria

## Author

**Nour Ezz** — Trends in AI course project, E-JUST
