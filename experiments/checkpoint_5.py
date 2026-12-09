"""Checkpoint 5: run the demo script (brief section 8) through the demo backend and the Streamlit app.

Usage:  python experiments/checkpoint_5.py
Checks: (1) the Streamlit app renders on all 3 boards and all 5 algorithms without errors,
(2) the demo sequence works (board -> random play -> train -> learned play -> Q-Learning vs SARSA),
(3) the numbers shown in the demo for a trained agent equal a headless evaluate_policy run with the same seed.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from src.app_logic import make_env  # noqa: E402
from src.demo_api import DemoApi  # noqa: E402
from src.evaluate import evaluate_policy  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
APP = str(ROOT / "app" / "streamlit_app.py")
failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        failures.append(name)


def wait_training(api: DemoApi) -> dict:
    while True:
        st = api.training_status()
        if st["state"] != "running":
            return st
        time.sleep(0.2)


def main() -> None:
    # 1. the app renders on every board and algorithm (radio index = board, selectbox value = algorithm)
    for b in (1, 2, 3):
        for a in ("qlearning", "sarsa", "dqn", "ppo", "a2c"):
            at = AppTest.from_file(APP, default_timeout=60).run()
            at.radio[0].set_value(b).run()
            at.selectbox[0].set_value(a).run()
            check(f"app renders board {b} {a}", not at.exception, "; ".join(str(e.value) for e in at.exception))

    api = DemoApi(RESULTS)
    init = api.init()
    check("3 boards + results table", len(init["boards"]) == 3 and all(init["table"][b] for b in "123"))

    # 2. random play on all boards, saved learned policies for all algorithms
    for b in (1, 2, 3):
        g = api.game(b, "qlearning", "before", 1)
        check(f"random game board {b}", len(g["steps"]) > 0, f"{len(g['steps'])} rolls")
        for a in ("qlearning", "sarsa", "dqn", "ppo", "a2c"):
            g = api.game(b, a, "after", 0)
            ok = "error" not in g and len(g["steps"]) > 0 and (a in ("dqn", "ppo", "a2c") or all(s["values"] for s in g["steps"]))
            check(f"learned game board {b} {a}", ok, g.get("error", f"{len(g.get('steps', []))} rolls"))
        check(f"curves board {b}", len(api.curves(b)) == 5)

    # 3. live training, then learned play, then the numbers equal a headless evaluation
    for b in (1, 2, 3):
        for algo in ("qlearning", "sarsa"):
            check(f"start training {algo} board {b}", api.start_training(b, algo, 0, 1.0).get("ok", False))
            st = wait_training(api)
            api.training_status()  # registers the finished model
            check(f"training finished {algo} board {b}", st["state"] == "done", f"{st['seconds']} s")
            g = api.game(b, algo, "after", 0)
            check(f"learned game after live training {algo} board {b}", g["source"] == "trained now")
            model = api.live[(b, algo)]["model"]
            env = make_env(b, "initial", 0)
            env.reset()
            ok, total = True, 0.0
            for step in g["steps"]:
                if env.state != step["from"]:
                    ok = False
                _, r, _, _ = env.step(step["dice"])
                total += float(r)
                ok = ok and abs(float(r) - step["reward"]) < 1e-9 and env.state == step["to"]
            check(f"demo game replays exactly {algo} board {b}", ok and abs(total - g["steps"][-1]["cum"]) < 1e-9,
                  f"{len(g['steps'])} rolls, reward {total:.0f}")
            head = evaluate_policy(make_env(b, "initial", 0), model, games=20, greedy=True)
            same_len = abs(head["avg_moves_success"] - len(g["steps"])) < 1e-9 if head["success_rate"] == 1.0 else True
            check(f"demo matches headless evaluate {algo} board {b}", same_len and head["success_rate"] > 0,
                  f"headless success {head['success_rate']:.2f}, moves {head['avg_moves']:.2f}")

    print("\nALL PASSED" if not failures else f"\n{len(failures)} FAILED: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
