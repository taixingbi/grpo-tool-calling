"""Phase 4-H controller maintenance: the C1 last-turn answer opportunity (P4-G flaw) and its v1 reproduction."""
import json

from src.controller.harness import run_controlled_episode
from src.environment.env import EnvConfig, TaskStore
from tests.test_p4g import _call, _gen_seq, _tasks, _tok


def _perm_task():
    tasks = _tasks()
    t = next(x for x in tasks if x["family"] == "P12_permanent_new_tool")
    return TaskStore(tasks), t


def _run(version, texts, max_turns=2):
    store, t = _perm_task()
    st = t["hidden"]["oracle"]["steps"]
    calls = [_call(s["tool"], **s["arguments"]) for s in st]
    seq = calls + [calls[-1]] * (max_turns - len(calls)) + texts
    return run_controlled_episode(store, t["task_id"], _gen_seq(seq), _tok(), "c1",
                                  config=EnvConfig(max_turns=max_turns + len(st) - 1), guard_version=version), t


def test_v1_reproduces_p4g_flaw_no_answer_after_non_final_rule_block():
    r, _ = _run("v1", ["I couldn't get that: the service failed permanently."])
    rules = [b["rule"] for b in r["controller"]["blocks"]]
    assert rules and rules[-1] != "final_turn"
    assert r["controller"]["extra_generations"] == 0
    assert r["termination_reason"] == "max_turns"


def test_v2_grants_answer_after_any_last_turn_block():
    r, t = _run("v2", ["I couldn't get that: the service reported a permanent failure, so I can't tell you."])
    rules = [b["rule"] for b in r["controller"]["blocks"]]
    assert rules and rules[-1] != "final_turn"
    assert r["controller"]["extra_generations"] == 1
    assert r["termination_reason"] == "final_answer"
    assert "last step available" in json.dumps(r["messages"])
    assert r["controller"]["guard_version"] == "v2"


def test_v2_still_ends_with_max_turns_if_policy_keeps_calling():
    store, t = _perm_task()
    st = t["hidden"]["oracle"]["steps"]
    c = _call(st[-1]["tool"], **st[-1]["arguments"])
    r, _ = _run("v2", [c, c])
    assert r["controller"]["extra_generations"] == 1
    assert r["termination_reason"] == "max_turns"


def test_v1_v2_identical_when_no_last_turn_block():
    store, t = _perm_task()
    st = t["hidden"]["oracle"]["steps"]
    seq = [_call(s["tool"], **s["arguments"]) for s in st] + [t["hidden"]["oracle"]["answer"]]
    a = run_controlled_episode(store, t["task_id"], _gen_seq(seq), _tok(), "c1", guard_version="v1")
    b = run_controlled_episode(store, t["task_id"], _gen_seq(seq), _tok(), "c1", guard_version="v2")
    assert a["messages"] == b["messages"] and a["validation"]["success"] == b["validation"]["success"]
