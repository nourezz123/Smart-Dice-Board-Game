"""Smart Dice Board Game: Streamlit demo (Stage 5).

Run:  streamlit run app/streamlit_app.py

Follows the demo script of the course brief (section 8): board, random play before training, live training,
learned play after training, and the algorithm comparison. All numbers come from the same code and the same saved
runs as the experiments (src/demo_api.py), so nothing on screen is mocked.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.app_logic import ALGO_LABELS, DRL, TABULAR  # noqa: E402
from src.boards import get_board  # noqa: E402
from src.demo_api import ALGOS, DemoApi  # noqa: E402
from src.plots import algo_color, board_figure, plot_policy_heatmap, plot_qlearning_vs_sarsa  # noqa: E402
from src.results_io import load_logs  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
EVENT_ICON = {"normal": "▫️", "ladder": "🪜", "snake": "🐍", "invalid": "🚫", "goal": "🏁"}

st.set_page_config(page_title="Smart Dice Board Game", page_icon="🎲", layout="wide")


@st.cache_resource
def get_api() -> DemoApi:
    """One shared backend (saved results + the live training job)."""
    return DemoApi(RESULTS)


@st.cache_data(show_spinner=False)
def saved_logs(board_id: int):
    """Training logs of every saved run on a board (for the comparison plots)."""
    return load_logs(RESULTS, board_id, ALGOS)


api = get_api()
info = api.init()
boards = info["boards"]


# --------------------------------------------------------------------------- helpers
def pill(label: str, value: str) -> None:
    """Small metric card."""
    st.metric(label, value)


def board_with_token(board_id: int, square: int | None) -> go.Figure:
    """Board drawing with the pawn on `square`."""
    fig = board_figure(get_board(board_id), token_position=square)
    fig.update_layout(height=470, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def values_chart(values: list[float], kind: str, chosen: int) -> go.Figure:
    """Bars for the six dice values: Q-values or action probabilities of the square we rolled from."""
    colors = ["#2563eb" if d == chosen else "#94a3b8" for d in range(1, 7)]
    fig = go.Figure(go.Bar(x=[str(d) for d in range(1, 7)], y=values, marker_color=colors))
    fig.update_layout(height=230, margin=dict(l=10, r=10, t=30, b=10), title=kind, xaxis_title="Dice value", showlegend=False)
    return fig


def play_panel(key: str, board_id: int, algo: str, mode: str) -> None:
    """Step through one full game; used by the 'before' and 'after' tabs."""
    seed_key, pos_key, game_key = f"{key}_seed", f"{key}_pos", f"{key}_game"
    st.session_state.setdefault(seed_key, 0)
    sig = (board_id, algo, mode, st.session_state[seed_key], api.version)
    if st.session_state.get(f"{key}_sig") != sig:
        st.session_state[game_key] = api.game(board_id, algo, mode, st.session_state[seed_key])
        st.session_state[pos_key] = 0
        st.session_state[f"{key}_sig"] = sig
    game = st.session_state[game_key]
    if game.get("error"):
        st.warning(game["error"])
        return
    steps = game["steps"]
    pos = st.session_state[pos_key]          # number of rolls already shown
    b = boards[str(board_id)]

    c1, c2, c3, c4 = st.columns(4)
    if c1.button("🎲 Roll once", key=f"{key}_roll", disabled=pos >= len(steps), width="stretch"):
        st.session_state[pos_key] = pos = pos + 1
    auto = c2.button("▶ Play to the end", key=f"{key}_auto", disabled=pos >= len(steps), width="stretch")
    if c3.button("↺ Replay", key=f"{key}_reset", width="stretch"):
        st.session_state[pos_key] = pos = 0
    if c4.button("🔀 New game (next seed)", key=f"{key}_new", width="stretch"):
        st.session_state[seed_key] += 1
        st.rerun()

    left, right = st.columns([3, 2])
    board_slot, side_slot = left.empty(), right.empty()

    def draw(p: int) -> None:
        square = steps[p - 1]["to"] if p else 1
        board_slot.plotly_chart(board_with_token(board_id, square), width="stretch", key=f"{key}_b{p}_{time.time()}")
        with side_slot.container():
            if p == 0:
                st.info(f"Pawn on square 1. Goal: square {b['n']}. Limit: {b['max']} rolls. Press **Roll once**.")
                return
            s = steps[p - 1]
            st.markdown(f"### Roll {p}: 🎲 **{s['dice']}**")
            st.write(f"{EVENT_ICON.get(s['event'], '')} square **{s['from']}** → **{s['to']}** ({s['event']}), reward **{s['reward']:+g}**, total **{s['cum']:+g}**")
            if s.get("values") and any(s["values"]):
                st.plotly_chart(values_chart(s["values"], s["vkind"], s["dice"]), width="stretch", key=f"{key}_v{p}_{time.time()}")
            if p == len(steps):
                won = steps[-1]["event"] == "goal"
                (st.success if won else st.error)(
                    f"{'Reached the goal' if won else 'Time limit hit'} in {len(steps)} rolls (BFS optimum: {b['opt']}). Total reward {steps[-1]['cum']:+g}.")

    if auto:
        for p in range(pos + 1, len(steps) + 1):
            draw(p)
            time.sleep(0.7)
        st.session_state[pos_key] = len(steps)
    else:
        draw(pos)
    st.caption(f"Policy: **{game['source']}** · game seed {st.session_state[seed_key]}")
    if pos or auto:
        log = pd.DataFrame(steps[: st.session_state[pos_key]])
        if len(log):
            st.dataframe(log[["dice", "from", "to", "event", "reward", "cum"]].rename(columns={"from": "from sq.", "to": "to sq.", "cum": "total"}),
                         width="stretch", hide_index=True)


# --------------------------------------------------------------------------- sidebar
st.sidebar.title("🎲 Smart Dice Board Game")
board_id = st.sidebar.radio("Board", [1, 2, 3], format_func=lambda i: f"Board {i} (N={boards[str(i)]['n']})")
algo = st.sidebar.selectbox("Algorithm", ALGOS, index=0, format_func=lambda a: ALGO_LABELS[a])
st.sidebar.caption("Algorithm is used for the *Training* and *After training* tabs.")
st.sidebar.divider()
st.sidebar.caption("Tabular: Q-Learning, SARSA. Deep (Stable-Baselines3): DQN, PPO, A2C. BFS is used only as an optimal reference, never by the agents.")
B = boards[str(board_id)]

st.title("Learning to win the dice board game with reinforcement learning")
tab_board, tab_before, tab_train, tab_after, tab_cmp = st.tabs(
    ["1 · Board", "2 · Before training", "3 · Training", "4 · After training", "5 · Compare algorithms"])

# --------------------------------------------------------------------------- 1 board
with tab_board:
    left, right = st.columns([3, 2])
    left.plotly_chart(board_with_token(board_id, 1), width="stretch", key="board_overview")
    with right:
        st.subheader(f"Board {board_id}")
        c1, c2 = st.columns(2)
        with c1:
            pill("Squares", str(B["n"]))
            pill("Snakes / ladders", f"{len(B['snakes'])} / {len(B['ladders'])}")
            pill("Max rolls per game", str(B["max"]))
        with c2:
            pill("BFS optimum (rolls)", str(B["opt"]))
            pill("Optimal return", f"{B['optReward']:g}")
            pill("Random policy: success", f"{B['r0'] * 100:.0f}%")
        st.write("**Ladders** (green):", ", ".join(f"{k}→{v}" for k, v in B["ladders"].items()))
        st.write("**Snakes** (red):", ", ".join(f"{k}→{v}" for k, v in B["snakes"].items()))
        st.caption("Rules: the agent picks the dice value 1–6. A move past the last square is invalid (−10, stay). "
                   "Rewards: goal +100, ladder +20, snake −20, other −1.")

# --------------------------------------------------------------------------- 2 before
with tab_before:
    st.markdown("An **untrained** agent picks every dice value at random. This is the baseline the learned policy must beat.")
    st.caption(f"Over 1000 random games on this board: success {B['r0'] * 100:.1f}%, average {B['rm']} rolls, average reward {B['rr']}.")
    play_panel("before", board_id, algo, "before")

# --------------------------------------------------------------------------- 3 training
with tab_train:
    st.markdown("Train the chosen algorithm **live** on this board. Curves are smoothed and update while it learns.")
    default_total = B["ts"] if algo in DRL else B["ep"]
    unit = "timesteps" if algo in DRL else "episodes"
    c1, c2, c3 = st.columns([2, 1, 1])
    scale = c1.select_slider("Training budget (fraction of the full budget)", options=[0.05, 0.1, 0.25, 0.5, 1.0], value=0.25,
                             help=f"Full budget: {default_total:,} {unit}")
    seed = c2.number_input("Seed", 0, 99, 0)
    started = c3.button("▶ Train", type="primary", width="stretch")
    if started:
        res = api.start_training(board_id, algo, int(seed), float(scale))
        if not res["ok"]:
            st.warning(res["error"])

    @st.fragment(run_every=1)
    def training_monitor() -> None:
        """Poll the background job and draw progress plus live curves."""
        stt = api.training_status()
        if stt["state"] == "idle":
            st.info("No training run yet. Press **Train**.")
            return
        st.write(f"**{ALGO_LABELS[stt['algo']]}** on Board {stt['board']} · state: `{stt['state']}`")
        st.progress(min(1.0, stt["progress"]))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Episodes", stt["episode"])
        m2.metric("Timesteps" if stt["algo"] in DRL else "Budget (episodes)", stt["timestep"] if stt["algo"] in DRL else stt["total"])
        m3.metric("Epsilon", "n/a" if stt["epsilon"] is None else f"{stt['epsilon']:.2f}")
        m4.metric("Seconds", stt["seconds"])
        if stt["state"] == "error":
            st.error(stt["error"])
        cur = stt.get("curves")
        if cur and cur["success"]:
            xs = np.linspace(0, min(1.0, stt["progress"]), len(cur["success"])) * 100
            fig = go.Figure()
            for kind, label in (("success", "Success rate"), ("moves", "Avg moves"), ("reward", "Avg reward")):
                fig.add_trace(go.Scatter(x=xs, y=cur[kind], name=label, mode="lines", visible=True if kind == "success" else "legendonly",
                                         line=dict(color=algo_color(stt["algo"]))))
            fig.update_layout(height=320, xaxis_title="% of training", margin=dict(l=10, r=10, t=10, b=10),
                              legend=dict(orientation="h"))
            st.plotly_chart(fig, width="stretch", key=f"live_{time.time()}")
            st.caption("Click a legend entry to show or hide that curve.")
        if stt["state"] == "done" and st.session_state.get("seen_version") != stt["version"]:
            st.session_state["seen_version"] = stt["version"]
            st.success("Done. Open **After training** to watch the learned policy.")

    training_monitor()

# --------------------------------------------------------------------------- 4 after
with tab_after:
    live = api.live.get((board_id, algo))
    st.markdown("The agent now plays **greedily** (no exploration) with what it learned. "
                + ("Using the model you just trained." if live else "Using the saved run (seed 0) from the experiments; train live to use your own."))
    play_panel("after", board_id, algo, "after")
    # Policy heatmap: best dice per square
    policy = None
    if live is not None:
        from src.app_logic import policy_dict_of
        policy = policy_dict_of(algo, live["model"], board_id)
    else:
        from src.results_io import load_policy
        npz = RESULTS / "runs" / f"board{board_id}_{algo}_seed0.npz"
        policy = load_policy(npz) if npz.exists() else None
    if policy:
        st.subheader("Learned policy: best dice per square")
        st.plotly_chart(plot_policy_heatmap(get_board(board_id), policy), width="stretch", key="heat")

# --------------------------------------------------------------------------- 5 compare
with tab_cmp:
    st.markdown("Results from the saved experiments (10 seeds for tabular methods, 5 for deep RL). "
                "Convergence = first evaluation where the greedy policy always wins with (near) optimal return.")
    rows = []
    for a in ALGOS:
        t = info["table"][str(board_id)].get(a)
        if t:
            rows.append({"Algorithm": ALGO_LABELS[a], "Success %": t["succ"], "Avg moves (BFS " + str(B["opt"]) + ")": t["moves"],
                         "Episodes to optimal": t["conv"], "Runs that converged": f"{t['reached']}/{t['seeds']}",
                         "Time per run": t["time"]})
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info("No saved results found in experiments/results/.")
    curves = api.curves(board_id)
    if curves:
        c1, c2, c3 = st.columns(3)
        for col, kind, title in ((c1, "success", "Success rate"), (c2, "moves", "Average moves"), (c3, "reward", "Average reward")):
            fig = go.Figure()
            for a, cv in curves.items():
                fig.add_trace(go.Scatter(x=np.linspace(0, 100, len(cv[kind])), y=cv[kind], name=ALGO_LABELS[a], mode="lines",
                                         line=dict(color=algo_color(a))))
            fig.update_layout(title=title, height=330, xaxis_title="% of training budget", margin=dict(l=10, r=10, t=40, b=10),
                              legend=dict(orientation="h", y=-0.3))
            col.plotly_chart(fig, width="stretch", key=f"cmp_{kind}")
        st.caption("Tabular methods are measured in episodes and deep RL in timesteps, so both are shown as a share of their own full budget.")
    logs = saved_logs(board_id)
    if "qlearning" in logs and "sarsa" in logs:
        st.subheader("Q-Learning vs SARSA")
        st.plotly_chart(plot_qlearning_vs_sarsa({k: logs[k] for k in ("qlearning", "sarsa")}), width="stretch", key="qs")
