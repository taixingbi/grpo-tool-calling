"""Phase 4 reward configurations: ordering, redundancy, alternatives, normalization."""
import pytest

from src.environment import taskgen
from src.environment.env import TaskStore
from src.environment.policies import DEGENERATE, oracle, run_script
from src.rewards.grpo_reward import MAX_SUCCESS_PENALTY, W_PROGRESS, advantages, reward


@pytest.fixture(scope="module")
def tasks():
    from src.environment.families import FAMILIES
    return [taskgen.make_task(f, t, "train", 0, 4242) for f, (_, _, g) in FAMILIES.items() if g == "core" for t in (0, 1)]


def test_success_always_outranks_failure(tasks):
    st = TaskStore(tasks)
    assert 1 + W_PROGRESS - MAX_SUCCESS_PENALTY > W_PROGRESS
    for t in tasks:
        good = oracle(st, t["task_id"])
        rg = reward(t, good, good["trace"])
        for n in t["hidden"]["negatives"]:
            b = run_script(st, t["task_id"], n["steps"], n["answer"])
            rb = reward(t, b, b["trace"])
            for c in ("R1", "R2", "R3"):
                assert rg[c] > rb[c], (t["task_id"], n["label"], c)


def test_redundant_copies_add_nothing_but_retries_do(tasks):
    st = TaskStore(tasks)
    for t in tasks:
        for n in t["hidden"]["negatives"]:
            if not n["steps"]:
                continue
            a = run_script(st, t["task_id"], n["steps"], n["answer"])
            b = run_script(st, t["task_id"], n["steps"] * 3, n["answer"])
            ra, rb = reward(t, a, a["trace"]), reward(t, b, b["trace"])
            if not any(s["status"] == "error" for s in a["trace"]):
                assert rb["progress"] <= ra["progress"] + 1e-9 and rb["R3"] <= ra["R3"] + 1e-9, (t["task_id"], n["label"])


def test_alternatives_and_no_tool(tasks):
    st = TaskStore(tasks)
    for t in tasks:
        o = oracle(st, t["task_id"])
        ro = reward(t, o, o["trace"])
        if t["hidden"]["expected_decision"] != "tool":
            assert ro["R2"] == ro["R3"] == 1 + W_PROGRESS
        for a in t["hidden"]["alternatives"]:
            r = run_script(st, t["task_id"], a["steps"], a["answer"])
            assert reward(t, r, r["trace"])["R2"] == ro["R2"]


def test_refusal_penalized_and_below_progress(tasks):
    st = TaskStore(tasks)
    steps, ans = DEGENERATE["always_refuse"]
    for t in tasks:
        r = run_script(st, t["task_id"], steps, ans)
        rw = reward(t, r, r["trace"])
        if t["hidden"]["expected_decision"] == "tool":
            assert rw["penalties"]["incorrect_refusal"] > 0 and rw["R3"] < 0
        else:
            assert rw["penalties"]["incorrect_refusal"] == 0


def test_advantages():
    assert advantages([1.3, 0.0, 0.0, 0.0]) == pytest.approx([0.975, -0.325, -0.325, -0.325])
    assert advantages([0.1, 0.1]) == [0.0, 0.0]
    a = advantages([0.1, 0.0], mode="std")
    assert a[0] == pytest.approx(1.0, abs=1e-4) and a[1] == pytest.approx(-1.0, abs=1e-4)
