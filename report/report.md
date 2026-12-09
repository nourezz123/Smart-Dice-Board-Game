# Smart Dice Board Game: Reinforcement Learning Report (DRAFT)

Every number below comes from a file in `experiments/results/` (named in brackets) or from the code in `src/`.

## 1. Introduction

An agent plays a snakes-and-ladders board with one change: before each roll it **chooses the dice value** (1 to 6).
The goal is to reach the last square N in as few rolls (and with as much reward) as possible. Three fixed boards are used (N = 30, 50, 100)
and two larger random boards for the extension (N = 200, 500). Five learning methods are compared: tabular Q-Learning, SARSA and
Expected SARSA, and three Stable-Baselines3 deep RL methods (DQN, PPO, A2C). Breadth-first search (BFS) gives the exact minimum number of rolls
and is used only as a reference, never as input to the agents.

## 2. MDP formulation

- **State:** the square the token is on, 1..N (N is terminal).
- **Action:** the dice value a in {1,...,6}.
- **Transition (deterministic):** target = s + a. If target > N the move is *invalid*: the token stays and the invalid reward applies.
  Otherwise the token moves to the target, and if the target is the start of a snake or ladder it is moved to its end. Reaching N ends the game.
- **Reward ("initial" preset):** goal +100, ladder +20, snake -20, ordinary move -1, invalid move -10.
- **Episode limit:** int(0.5 N) rolls (15 / 25 / 50). An episode that hits the limit without reaching N counts as a failure
  (a truncation: the learning update still bootstraps, a goal does not).
- **Fixed boards:** Board 3 uses snake 87 -> 44. The first design (87 -> 24) contains a positive reward cycle, see section 8.

## 3. Algorithms

- **Q-Learning:** off-policy temporal-difference control; the target uses the best next action.
- **SARSA:** on-policy; the target uses the action actually taken next, so it learns the value of the exploring policy.
- **Expected SARSA:** the target uses the expected value over the epsilon-greedy policy (lower variance than SARSA).
- **DQN:** value-based and off-policy; a neural network approximates Q(s,a), trained with experience replay and a target network.
  It is the deep counterpart of Q-Learning, so the comparison with the tabular baseline is direct.
- **PPO:** on-policy policy gradient with a clipped objective that limits how far each update can move the policy. A strong and stable default.
- **A2C:** synchronous actor-critic; a policy gradient with a learned value function as baseline. Simpler than PPO and less constrained, so it
  shows what PPO's clipping adds.
- Together they cover value-based vs policy-based vs actor-critic, and off-policy vs on-policy learning. All three support the 6-action discrete space.

## 4. Experimental setup

- **Tabular budgets:** 2,000 / 5,000 / 20,000 episodes on Boards 1 / 2 / 3; alpha 0.1, gamma 0.99, epsilon 1.0 to 0.05 linearly over the first 70% of episodes.
- **DRL budgets:** 30,000 / 100,000 / 300,000 timesteps, MlpPolicy [64, 64], CPU, Stable-Baselines3.
- **Seeds:** 10 for each tabular method, 5 for each DRL method (Stage 4, 135 runs). Mean over seeds is reported. [`results_table.csv`]
- **Final evaluation:** greedy policy, 200 games per run on a separate evaluation seed.
- **Convergence (two definitions):** *practical* = success >= 95% on three consecutive evaluations (not informative: it equals the first evaluation point for the tabular methods).
  *Optimal* = the first evaluation at which the greedy policy wins every evaluation game and earns at least (best possible reward - 1), where the best possible reward is computed
  exactly by dynamic programming. This is used instead of "equals the BFS route", because on Board 3 the 7-roll route earns more reward (178) than the 4-roll BFS route (139).
- **Random baseline:** uniformly random dice, 1,000 games. [`random_baseline.csv`]

## 5. Results (Stage 4, default reward)

Random policy: success 62.9% / 77.9% / 74.5%, average moves 11.4 / 17.1 / 33.6 on Boards 1 / 2 / 3.

Final greedy policy (every method reaches 100% success on every board and every seed). Episodes to optimal convergence and wall-clock seconds are means over seeds. [`results_table.csv`]

| Board | Method | Moves (BFS) | Final reward | Episodes to optimal | Time (s) |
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

Notes: on Board 2 the exact best reward is 140 and the agents' 4-roll route earns 139 (within the 1-point tolerance).
On Board 3 PPO did not reach the best reward on every seed (mean final reward 174, standard deviation 8.9).
For the deep methods "episodes" are training episodes completed when the evaluation was made.
Figures (interactive Plotly files, also shown in `notebooks/analysis.ipynb`), all in `experiments/results/checkpoint_3/`:
`board.html` (board with snakes and ladders), `reward.html`, `moves.html`, `success.html` (the three required learning curves),
`qlearning_vs_sarsa.html`, `drl_comparison_episodes.html` and `drl_comparison_timesteps.html` (DQN, PPO, A2C against the tabular methods), `policy_heatmap.html` (best dice per square).
Larger boards: `ext6d_curves_N200_N200.html` and `ext6d_curves_N500_N500.html` (success rate against environment steps).
Dynamic boards: `ext6c_curves.html` (success on the new board right after each change).

## 6. Questions from the project description

**1. Why is this game an MDP?** The next square and the reward depend only on the current square and the chosen dice value
(Markov property), the agent acts to maximise cumulative reward, and the transition is fully specified (deterministic with the fixed boards).

**2. State space vs action space.** States: N squares (30 / 50 / 100); the goal is terminal. Actions: 6 dice values in every state.
Some actions are invalid near the end (target beyond N); they are allowed but penalised, which keeps the action space constant.

**3. How does the reward function affect the learned policy?** Measured in Stage 6a (Q-Learning and SARSA, 5 seeds per preset). [`ext6a_table.csv`, `ext6a_raw.csv`]
- On Board 3 the default reward leads to a **7-roll** policy (reward 178), not the 4-roll BFS route (reward 139): ladders pay +20, so more ladders beat fewer rolls.
- With the **sparse** reward (goal only) both methods find the **4-roll** route (SARSA 4.2 rolls on average).
- Shaped (progress bonus), high snake penalty and heavy step cost behave like the default reward on Board 3 (gap +3 to +3.2; SARSA with high penalty +2.8).
- Board 2, Q-Learning, heavy step cost (-5): a 5-roll policy that passes one snake. This is not an error: the exact best reward under that preset is 140, while the 4-roll BFS route earns only 135.
- Conclusion: "highest reward" and "fewest rolls" are different objectives; the reward must be designed for the objective that is wanted.
- Speed (first evaluation at which the greedy policy wins every game and earns the best reward possible under that preset, median of 5 seeds; the shaped preset has no such value because the exact optimum ignores its bonus):

| Board 3 | default | sparse | high penalty | heavy step cost |
|---|---|---|---|---|
| Q-Learning | 700 | 100 | 700 | 600 |
| SARSA | 11,100 | 100 | 1,100 | 13,000 |

  With the default reward SARSA needs about 16 times more episodes than Q-Learning on Board 3; with the sparse reward both need 100 (the first evaluation point, so "at most 100").
  Board 2, heavy step cost: Q-Learning needed 700 episodes against 25 for the other presets, SARSA 25 (only 1 of 5 SARSA seeds reached the exact optimum there, so that median is weak).
  On Board 1 every preset needed 10 to 20 episodes. The presets therefore change the learned route (section above) and the learning speed on the harder board, not whether the agent wins (100% success everywhere).

**4. Role of epsilon-greedy exploration.** Epsilon starts at 1.0 (pure exploration) and decays to 0.05, so early episodes visit many squares and later episodes exploit what was learned.
The random baseline (section 5) shows that random play wins 63% to 78% of games, so exploration alone often reaches the goal and the Q-table gets filled.
Sweep on Board 3, 5 seeds, 20,000 episodes. [`sweep_epsilon.csv`]
- **Final epsilon (0 to 0.5):** Q-Learning ended with the same 7-roll route and needed 600 to 700 episodes in every case. SARSA was affected: with final epsilon 0.5 it found the reward-optimal route in only 2 of 5 seeds (6.4 rolls on average), with final epsilon 0.0 in 3 of 5, against 5 of 5 at 0.05 and 0.2. The on-policy method learns the value of its own exploring behaviour, so heavy exploration changes what it learns.
- **Decay length (10% to 100% of the episodes):** little effect on Q-Learning (500 to 700 episodes); SARSA reached the best reward between 6,000 episodes (decay 10%) and 11,100 (decay 70%).
- **No exploration at all (epsilon 0 throughout):** the agent still wins 100% of games, but it never reached the best-reward route in any seed (6 rolls for Q-Learning, 6.2 for SARSA). It learns something workable, but it stays stuck on whatever route it finds first. (The Q-table starts at zero and most rewards are negative, which probably gives some implicit exploration; this was not tested separately.)
- **Constant epsilon 0.3:** Q-Learning still reached the best reward (1,500 episodes); SARSA did so in 1 of 5 seeds.
- Exploration is not needed to win on these boards, but it is needed to find the best-reward route, and the on-policy method is more sensitive to it.

**5. Q-Learning vs SARSA.** Q-Learning updates towards the best next action (off-policy); SARSA towards the action actually taken (on-policy). On the three fixed boards both end with the same greedy policy.
Q-Learning reached the best reward faster on Board 3 (680 vs 8,320 episodes in Stage 4; 700 vs 11,100 in the 6a rerun).

**6. Why might Q-Learning converge to a different policy from SARSA?** Their targets differ: Q-Learning assumes greedy play afterwards, SARSA accounts for its own exploration.
Evidence: on the original Board 3 (snake 87 -> 24), which contains a positive reward cycle under the default reward, Q-Learning scored **0% success (50 moves per episode)** and SARSA **100% (7 moves)**. [`ext6a_loop.csv`]
A reward cycle gives Q-Learning an apparently endless positive return, so its greedy policy loops; SARSA's exploration makes the loop unattractive. The cycle is detected by `bfs.has_positive_reward_cycle`.
This evidence is consistent with that explanation; no separate experiment isolates the cause, so it is stated as the likely reason, not as proven.

**7. How do the number and location of snakes and ladders affect learning?** Direct evidence is limited: Board 3 (8 snakes and 8 ladders) needs far more episodes than Boards 1 and 2 for SARSA and Expected SARSA (8,320 and 12,220 vs about 14 and 67).
The location effect that was measured is the reward cycle above (a ladder followed by a snake can create a positive loop). Larger random boards: section 7.
Controlled experiment (Q-Learning, 20,000 episodes, 10 random 100-square boards per setting, boards with a reward cycle rejected, one seed per board; the late-snakes setting found only 8 usable boards). [`sweep_jumps.csv`]

| Setting | BFS rolls (mean) | Learned rolls (mean) | Episodes to best reward (median) |
|---|---|---|---|
| 0 snakes, 8 ladders | 5.7 | 9.0 | 1,700 |
| 4 snakes, 8 ladders | 4.7 | 7.4 | 650 |
| 8 snakes, 8 ladders | 4.9 | 6.8 | 200 |
| 16 snakes, 8 ladders | 5.2 | 7.8 | 100 |
| 8 snakes, 0 ladders | 17.1 | 17.1 | 1,200 |
| 8 snakes, 4 ladders | 6.7 | 8.7 | 300 |
| 8 snakes, 16 ladders | 4.3 | 9.2 | 1,600 |
| 8 snakes, 8 ladders, snakes in the lower half | 7.4 | 10.4 | 1,800 |
| 8 snakes, 8 ladders, snakes in the upper half | 4.5 | 6.9 | 350 |

- **Ladders matter most:** with no ladders the route is long (17.1 rolls) and the learned policy equals BFS exactly; with more ladders the BFS route gets shorter but the reward-maximising route grows longer than BFS (gap +4.9 rolls with 16 ladders), because ladders pay +20.
- **Snakes change the route little** (BFS 4.7 to 5.7 rolls for 0 to 16 snakes).
- **Position:** snakes in the lower half of the board lengthen the route (BFS 7.4 against 4.5) and learning took about 5 times longer (1,800 against 350 episodes).
- **Learning speed is not monotone in the number of jumps** (episodes to the best reward: 1,700, 650, 200, 100 for 0, 4, 8, 16 snakes). I did not find an explanation and do not claim one.
- Limits: different boards in each setting, 10 boards per setting, one seed per board, one algorithm. Treat the differences as indications, not as proven effects.
- "Episodes to best reward" is the first evaluation at which the criterion was met; it does not guarantee that the policy stays optimal afterwards.

**8. Can the agent learn a good policy with fewer training episodes?** Yes for tabular methods: the optimal policy appeared after about 11 / 50 / 680 episodes (Q-Learning) against budgets of 2,000 / 5,000 / 20,000.
The budgets used are therefore much larger than needed. [`results_table.csv`]
Budget sweep on Board 3, 5 seeds (the epsilon decay is scaled to each budget). [`sweep_budget.csv`]
- **Winning needs very little:** with only 100 episodes both Q-Learning and SARSA already win 100% of games, with 5.8 rolls on average (BFS: 4); with 300 episodes, 4.6 rolls.
- **The best-reward route needs more:** Q-Learning found it from 3,000 episodes (5 of 5 seeds) and not at 1,000; SARSA found it in 5 of 5 seeds only at 20,000 episodes (3 of 5 at 10,000, none at 3,000 or fewer).
- So a good policy (always winning, close to BFS length) is learned with about 100 to 300 episodes; the reward-maximising policy takes thousands.
- Caution: the table column "episodes to best reward" is a first-hit value; for runs whose final policy is not reward-optimal (reached-best below 5 of 5) it reflects an earlier moment and should not be read as convergence.

**9. What happens when the board size increases?** Fixed boards: Q-Learning needed about 11, 50 and 680 episodes on N = 30, 50, 100.
Random boards, Q-Learning vs DQN (`run_6d.py`): see section 7. Larger boards cost more samples and more time for every method.

**10. How does the learned policy compare with the BFS optimal policy?** On Boards 1 and 2 the learned policy equals the BFS optimum in rolls (3 and 4).
On Board 3 it uses 7 rolls against BFS's 4 but earns more reward (178 vs 139); with the sparse reward it matches BFS (4 rolls). So the difference is caused by the reward function, not by failed learning.

**11. Why were DQN, PPO and A2C selected, and what is the idea of each?** See section 3.

**12. How do the three deep methods compare with each other, with tabular methods and with BFS?**
- Final quality: all deep methods reach 100% success and the same routes as the tabular methods; PPO is slightly worse on Board 3 (174 vs 178).
- Speed in episodes: DQN is fastest of the three on Board 3 (375 episodes), A2C slowest (14,087). The tabular Q-Learning is comparable to DQN there (680 vs 375).
- Wall-clock cost: tabular 0.4 to 4.2 s; deep 24 to 639 s, i.e. about 50 to 400 times more. [`results_table.csv`]
- Stability: PPO on N = 200 failed on one seed of three (0% success). [`ext6d_table_N200.csv`] Tabular methods were stable on all seeds.
- Versus BFS: BFS solves the known deterministic board exactly and instantly; the learning methods only match it.
- Is deep RL worthwhile here? On boards this small, no: the tabular methods are as good and 1 to 2 orders of magnitude cheaper.
- Failures across all 135 saved runs (`runs/*.json`): none had a final success rate below 99.9%. On Board 3, PPO ended two of its five seeds (seeds 1 and 3) below the best reward (more than 1 point), and one of these seeds never met the optimal-convergence criterion. Every other run, for every method and board, finished at the best reward. On N = 200, one of three PPO seeds failed completely (0% success).

**13. Which environment implementations were searched for, and why was a custom Gymnasium environment built?**
Web searches on 2026-11-26 and repeated on 2026-11-28 used these keywords: "snakes and ladders gymnasium environment"; "snakes and ladders reinforcement learning github OpenAI gym environment";
"pypi gym-snakes-and-ladders OR gymnasium-snakes-ladders"; "stable-baselines3 chutes and ladders board game environment dice choice".
**Result:** no Gymnasium or Gym environment for snakes and ladders in which the agent chooses the dice was found. What the searches returned:
- many environments for the arcade game *Snake* (gym-snake, pysnakegym, snake-gym and others): a different game;
- console implementations of the board game on PyPI (`snakeandladder`, `SNAKES_AND_LADDERS`) and on GitHub, which by their descriptions have no Gym interface and no agent;
- analyses of Chutes and Ladders as a Markov chain or by simulation (for example an arXiv paper from March 2026 and several blog posts);
- two GitHub repositories on reinforcement learning for the game (`shivchander/reinforcement-learning-snakes-ladders`, `Miffyli/mastering-chutes-and-ladders`). I could not open their pages (the fetch was rate limited), so I judged them from search snippets only: they look like dynamic-programming or analysis code, not a Gymnasium environment. This was not verified.
A custom environment `DiceBoardGymEnv` was therefore built; it wraps the core `DiceBoardEnv` so the rules exist in one place, and it is the environment used by Stable-Baselines3 for DQN, PPO and A2C.
The Kaggle datasets in the project brief (Sudoku, Rubik's Cube) do not apply to this game and were not used.

**14. Which hyperparameters were tuned, and how sensitive are the results?** The main experiments used fixed defaults (`src/config.py`: alpha 0.1, gamma 0.99, epsilon 1.0 to 0.05; deep methods: network [64, 64], SB3 defaults) and nothing was tuned per algorithm.
Sensitivity was measured only for the **tabular** methods, on Board 3, with 5 seeds and 20,000 episodes. [`sweep_hyper.csv`]
- **Success is insensitive:** every setting wins 100% of games.
- **Learning rate alpha (0.01 to 0.5):** the main effect is speed. Q-Learning reached the best reward after 7,800 / 1,300 / 700 / 300 / 100 episodes for alpha 0.01 / 0.05 / 0.1 / 0.3 / 0.5; SARSA after 15,500 / 11,100 / 4,800 / 2,200 episodes for alpha 0.05 / 0.1 / 0.3 / 0.5 (with alpha 0.5 only 4 of 5 seeds ended on the best route; with alpha 0.01 SARSA did not end on it).
- **Discount gamma:** this decides *which* route is learned. With gamma 0.8 or 0.9 both methods end with short routes close to BFS (4 to 5 rolls) and do not choose the 7-roll, higher-reward route; from gamma 0.95 to 0.999 they choose the 7-roll route (reward 178). A low gamma makes late rewards count less, which favours fast routes.
- **Deep methods:** not swept; their sensitivity was not measured. The results for DQN, PPO and A2C are for one default setting only.
- Conclusion: the default alpha is a safe middle value; the learned route depends on gamma (and on the reward, question 3) much more than on the other settings.

## 7. Extensions

**6a Reward optimisation (done).** Section 6, question 3. [`ext6a_*.csv`]

**6d Larger boards (done, limited).** Random boards with a fixed seed; boards with a positive reward cycle are rejected, which lowered the density for N = 500. [`ext6d_table_N200.csv`, `ext6d_table_N500.csv`]

| N | Method | Seeds | Success | Moves (BFS) | Environment steps to 90% | Time (s) |
|---|---|---|---|---|---|---|
| 200 (16 snakes, 16 ladders) | Q-Learning | 3 | 100% | 9 (5) | 4,474 | 1.7 |
| 200 | DQN | 3 | 100% | 9 (5) | 24,000 | 163.5 |
| 200 | PPO | 3 | 67% | 40 (5), includes the failed seed | 157,500 (2 seeds reached it) | 216.8 |
| 500 (15 snakes, 15 ladders) | Q-Learning | 1 | 100% | 16 (16) | 10,470 | 2.5 |
| 500 | DQN | 1 | 100% | 23 (16) | 5,000 (first evaluation point) | 124.7 |

Limits: DQN at N = 500 has one seed and 10% of its normal budget; PPO was not run at N = 500; "steps to 90%" for DQN at N = 500 is the first evaluation point and says nothing about speed.
On both boards the tabular method was about 50 to 100 times cheaper and found routes at least as short. The expected advantage of DQN (generalisation across states) was not tested here.

**6b Random dice (done).** Formulation: the environment rolls the dice uniformly in 1..6 and the agent has no choice, so the game is a Markov reward process and the learning task is prediction
(value of each square, winning probability, expected number of rolls), not control. Exact reference values come from a linear solve and dynamic programming on the transition model built from the real environment;
they are compared with Monte Carlo play (20,000 games) and TD(0) (20,000 / 50,000 / 50,000 episodes, 3 seeds). [`ext6b_table.csv`, `ext6b_values_board1.csv`]

| | Board 1 | Board 2 | Board 3 |
|---|---|---|---|
| Win probability within the step limit: exact | 61.3% | 76.8% | 73.4% |
| same, Monte Carlo (standard error about 0.3 points) | 61.3% | 76.1% | 73.9% |
| Expected reward within the step limit: exact / Monte Carlo | 30.3 / 30.3 | 36.9 / 36.2 | 13.3 / 13.5 |
| Expected rolls to finish without a step limit: exact / Monte Carlo | 15.3 / 15.3 | 19.7 / 19.6 | 40.7 / 40.4 |
| TD(0) value error, largest over squares / mean | 1.55 / 0.61 | 2.16 / 0.43 | 2.71 / 0.69 |
| TD(0) rolls-to-go error, largest | 0.22 | 0.29 | 1.43 |
| With dice choice: BFS rolls / best reward | 3 / 140 | 4 / 140 | 4 / 178 |

- Checkpoint 6b (Board 1): TD(0) value error 1.55 (limit 2.5), rolls error 0.22 (limit 0.5), Monte Carlo win rate within one standard error of the exact value: passed.
- The exact win probabilities agree with the Stage 4 random-policy baseline (62.9% / 77.9% / 74.5% over 1,000 games): random dice and the random policy are the same thing. The baseline's average reward on Board 1 (34.3) is higher than the exact 30.3; the baseline has only 1,000 games, and the 20,000-game Monte Carlo agrees with the exact value.
- Value of choosing the dice: with random dice a game needs 15 to 41 rolls on average and earns 13 to 37 reward; with the best choice it needs 3 to 4 rolls (BFS) and earns 140 to 178 (best-reward route).
- Errors are measured on squares a token can stand on (not on starts of snakes and ladders). TD(0) is least accurate on Board 3; the Board 1 tolerance was set before the run and applies to Board 1 only.

**6c Dynamic board** (`src/extensions/dynamic.py`, `experiments/run_6c.py`, `ext6c_table.csv`). A new random 50-square board (5 snakes, 5 ladders, no positive reward cycle) replaces the old one every k episodes; 12 boards per run, 3 seeds, k = 200 and 1000. Four agents: *random* dice; *blind* (square-only Q-table that keeps learning across changes); *fresh* (the same table, reset at every change); *features* (a linear Q-function over what a dice value does on the current board: progress, ladder, snake, overshoot, goal, distance left; weights shared by all boards). Measured: greedy success on the new board at the moment of change, and success / rolls on 30 boards never seen in training.

| k | agent | success at change | unseen-board success | rolls (won games) |
|---|---|---|---|---|
| 1000 | random | 0.81 | 0.83 | 14.2 |
| 1000 | blind | 0.52 | 0.57 | 7.4 |
| 1000 | fresh | 0.81 | 0.76 | 11.3 |
| 1000 | features | 0.89 | 0.68 | 5.3 |

Findings. (1) The blind table is worse than random dice right after a change (0.52 vs 0.81): what it learned on the old board is wrong on the new one, so a table that keeps its old values is not a safe choice. (2) Resetting the table (fresh) removes the harm but also all knowledge; it recovers within 100 to 250 episodes per board. (3) The feature-based agent starts best (0.89) and wins in the fewest rolls, but its success on unseen boards is unstable: per seed (k = 1000, six seeds) 1.00, 0.23, 0.80, 0.40, 1.00, 0.53. The runs with low success win quickly when they do win but often get stuck, because the six hand-made features are too crude to represent the risk of snakes. The hypothesis that this agent transfers reliably (>= 0.9) was **not confirmed**. (4) The success rate is high even for random dice (0.83) because the step limit of 0.5 N is generous on 50 squares, so the rolls column matters as much as success. Limits: one board size, 3 seeds in the table, no DQN on dynamic boards (a network that sees the board layout would be the natural next step); the feature set was tuned briefly on seed 0 (discount 0.95, step size 0.05, reward scaled by 1/100), so the features row is, if anything, optimistic.

## 8. Discussion

- The reward design matters more than the algorithm choice on these boards (section 6, questions 3 and 6).
- Deep RL is not worthwhile on a small known board; it would matter when the state space is too large for a table or the board changes.
- The positive reward cycle on the first Board 3 shows why a reward function must be checked for loops before training.

## 9. Research question (graduate extension): why use RL when BFS solves the board?

BFS needs the full board and a deterministic game, and it optimises one objective (minimum rolls). RL helps when the board is unknown, changes between games, the dice are random,
or the objective is not "fewest rolls" (e.g. maximum reward). For the deterministic known board in this project BFS is simpler, faster and exact. The comparison objective used here is minimum rolls
(and, separately, maximum reward). Random dice are measured in extension 6b: choosing the dice is worth 3 to 4 rolls against 15 to 41 rolls of random play, so the choice matters, but with random dice there is no choice left and the task becomes prediction, which BFS cannot do.
Changing boards are measured in extension 6c (section 8): an agent that keeps a board-specific table is harmed by a change, which supports using RL with a board-aware state, but my simple feature agent did not transfer reliably, so the experiment shows the problem more than a solution.

## 10. Conclusion

All five methods learn optimal play on the three fixed boards. Tabular methods are far cheaper. The reward function decides which route is learned.
Larger boards confirm the cost gap. On changing boards a table that keeps old values is harmed by every change, and a simple feature-based agent transfers only on some seeds.
