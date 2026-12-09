"""Tests for the demo backend (src/demo_api.py)."""

from pathlib import Path

from src.demo_api import DemoApi

RESULTS = Path(__file__).resolve().parents[1] / "experiments" / "results"


def test_init_has_three_boards():
    data = DemoApi(RESULTS).init()
    assert set(data["boards"]) == {"1", "2", "3"}
    assert data["boards"]["1"]["n"] == 30 and data["boards"]["3"]["cols"] == 10


def test_before_game_is_valid():
    g = DemoApi(RESULTS).game(1, "qlearning", "before", 0)
    assert g["steps"] and g["steps"][0]["from"] == 1
    assert all(1 <= s["dice"] <= 6 for s in g["steps"])


def test_live_training_finishes():
    import time
    api = DemoApi(RESULTS)
    assert api.start_training(1, "qlearning", 0, 0.1)["ok"]
    for _ in range(100):
        st = api.training_status()
        if st["state"] != "running":
            break
        time.sleep(0.1)
    assert st["state"] == "done"
    assert api.game(1, "qlearning", "after", 0)["source"] == "trained now"
