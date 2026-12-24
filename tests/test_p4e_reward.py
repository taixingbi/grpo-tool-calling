"""Phase 4-E reward R4 (invented-optional and intermediate-id-copy terms), on real train/dev tasks."""
import copy
import json
from pathlib import Path

import pytest

from src.environment.env import TaskStore
from src.environment.policies import run_script
from src.rewards.grpo_reward import PEN_FILTER_CAP, PEN_IDCOPY, W_PROGRESS, _ids_in, reward

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "data/processed/p3/tasks_full.jsonl"
pytestmark = pytest.mark.skipif(not TASKS.exists(), reason="task set not built")


@pytest.fixture(scope="module")
def tasks():
    ts = [t for t in map(json.loads, open(TASKS)) if t["split"] in ("train", "dev")]
    return ts, TaskStore(ts)


def first(ts, family):
    return next(t for t in ts if t["family"] == family)


def score(store, t, steps, ans):
    r = run_script(store, t["task_id"], steps, ans)
    return r, reward(t, r, r["trace"], ans)


def test_oracle_and_alternatives_unpenalized(tasks):
    ts, store = tasks
    for t in ts[::7]:
        for steps, ans in [(t["hidden"]["oracle"]["steps"], t["hidden"]["oracle"]["answer"])] + [(a["steps"], a["answer"]) for a in t["hidden"]["alternatives"]]:
            _, rw = score(store, t, steps, ans)
            assert not rw["penalties_r4"]["invented_optional"] and not rw["penalties_r4"]["intermediate_id_copy"], \
                (t["task_id"], rw["invented_optional"], rw["copied_ids"])
            assert rw["R4"] >= rw["R3"] - 1e-9


def test_invented_filter_penalized_default_and_free_text_not(tasks):
    ts, store = tasks
    t = first(ts, "B5_email_filter_extraction")
    steps, ans = t["hidden"]["oracle"]["steps"], t["hidden"]["oracle"]["answer"]
    _, base = score(store, t, steps, ans)
    s = copy.deepcopy(steps)
    s[0]["arguments"]["before"] = "2026-12-31"           # valid structured filter the user never asked for
    _, rw = score(store, t, s, ans)
    assert rw["penalties_r4"]["invented_optional"] > 0 and rw["R4"] < base["R4"]
    s = copy.deepcopy(steps)
    s[0]["arguments"]["limit"] = 10                      # explicit schema default
    _, rw = score(store, t, s, ans)
    assert rw["penalties_r4"]["invented_optional"] == 0
    if "query" in steps[0]["arguments"]:                 # paraphrased free-text query
        s = copy.deepcopy(steps)
        s[0]["arguments"]["query"] = steps[0]["arguments"]["query"] + " please"
        _, rw = score(store, t, s, ans)
        assert rw["penalties_r4"]["invented_optional"] == 0


def test_filter_penalty_capped_and_success_dominates(tasks):
    ts, store = tasks
    for t in ts:
        if t["hidden"]["oracle"]["steps"]:
            _, rw = score(store, t, t["hidden"]["oracle"]["steps"], t["hidden"]["oracle"]["answer"])
            if rw["success"]:
                assert rw["R4"] >= 1 + W_PROGRESS - 0.15 - PEN_FILTER_CAP - 1e-9 > W_PROGRESS


def test_intermediate_id_copy_only_on_failure(tasks):
    ts, store = tasks
    t = first(ts, "C1_search_then_get")
    steps = t["hidden"]["oracle"]["steps"]
    r1, _ = score(store, t, steps[:1], "x")
    ids = set()
    _ids_in(r1["trace"][0]["result"], ids)
    cand = sorted(i for i in ids if i.lower() not in (t["prompt"] + t["hidden"]["oracle"]["answer"]).lower())
    assert cand
    _, cp = score(store, t, steps[:1], f"The reference is {cand[0]}.")
    _, honest = score(store, t, steps[:1], "I could not finish this.")
    assert not cp["success"] and cp["penalties_r4"]["intermediate_id_copy"] == PEN_IDCOPY
    assert cp["R4"] < honest["R4"]
    # a correct answer that happens to name the id as well is not penalized
    _, ok = score(store, t, steps, t["hidden"]["oracle"]["answer"] + f" (from {cand[0]})")
    if ok["success"]:
        assert ok["penalties_r4"]["intermediate_id_copy"] == 0


def test_correct_identifier_answer_unpenalized(tasks):
    ts, store = tasks
    t = first(ts, "A2_incident_lookup")          # the answer legitimately names the incident id
    _, rw = score(store, t, t["hidden"]["oracle"]["steps"], t["hidden"]["oracle"]["answer"])
    assert rw["success"] and rw["R4"] == rw["R3"]


def test_no_tool_answer_full_reward(tasks):
    ts, store = tasks
    t = first(ts, "E1_direct_answer")
    _, rw = score(store, t, [], t["hidden"]["oracle"]["answer"])
    assert rw["success"] and abs(rw["R4"] - (1 + W_PROGRESS)) < 1e-9
