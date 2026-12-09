# Smart Dice Board Game

Reinforcement learning agents that learn to choose a dice value (1-6) on a snakes-and-ladders board.
Tabular **Q-Learning**, **SARSA** and **Expected SARSA**, plus Stable-Baselines3 **DQN**, **PPO** and **A2C**,
compared against a BFS optimum on three boards (N = 30, 50, 100). Rules, rewards, hyperparameters and
the full plan are in `SPEC.md`; the written report is `report/report.md`.

This repo is the project with a **new Streamlit demo app**. The RL code, experiments, saved results and tests
are the same as in the original project.

## Install

```bash
pip install -r requirements.txt
```

Requires Python 3.10+.

## Run the demo app

```bash
streamlit run app/streamlit_app.py
```

Tabs follow the demo script of the brief: **Board**, **Before training** (random policy), **Training** (live, with
curves), **After training** (learned policy with Q-values or action probabilities and a policy heatmap), and
**Compare algorithms** (results table, curves, Q-Learning vs SARSA). The app reads the saved runs in
`experiments/results/`; training from the app runs in a background thread and uses the same code as the experiments.

## Run tests and checks

```bash
pytest -m "not slow"
python experiments/checkpoint_5.py   # app renders on all boards/algorithms; demo numbers equal a headless run
```

## Analysis notebook

```bash
pip install jupyter
jupyter notebook notebooks/analysis.ipynb
```

Run it from the `notebooks/` folder (Run All). It loads `experiments/results/`, shows the results table, the four required plots per board, the DRL comparison and BFS vs learned policy. It is saved without outputs to keep the repo small, so the plots appear after you run it. The Q1-Q14 answer cells are for you to fill in; `report/report.md` already has full answers.

## Run experiments

```bash
python experiments/run_experiments.py --boards 1 2 3 --algos qlearning sarsa expected_sarsa dqn ppo a2c --seeds 0-9 --drl-seeds 0-4 --out experiments/results
```

## Layout

```
app/streamlit_app.py   Streamlit demo
src/                   env, boards, BFS, agents, training, Gymnasium env, SB3 wrapper, metrics, plots,
                       demo_api.py (demo data layer), app_logic.py (game sessions), extensions/
experiments/           run scripts, checkpoints, results/ (tables, saved runs)
tests/                 unit tests
notebooks/analysis.ipynb  analysis notebook (outputs stripped)
report/report.md       report
```

Board data lives only in `src/boards.py`.
