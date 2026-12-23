"""Phase 3 environment tests (CPU, no downloads). Generate small task sets on the fly."""
import copy
import json

import pytest

from src.environment import answer as A
from src.environment import taskgen
from src.environment import timeutil as T
from src.environment.env import EnvConfig, TaskStore, ToolEnv, public_view
from src.environment.families import FAMILIES, HELD_OUT_TOOLS
from src.environment.policies import DEGENERATE, oracle, random_policy, run_script
from src.environment.safe_math import MathError, safe_eval
from src.environment.tools import TOOLS
from src.environment.validators import redundant_calls, times_in
from src.environment.world import apply_injections, build_world, world_hash


@pytest.fixture(scope="module")
def store():
    tasks = taskgen.pilot()
    # two instances of every family, every template (small but complete)
    tasks += [taskgen.make_task(f, t, "test", i, 777) for f in FAMILIES for t in range(4) for i in range(1)]
    return TaskStore(tasks)


# ------------------------------------------------------------------ interface + determinism
def test_interface_and_public_view(store):
    tid = next(iter(store.tasks))
    env = ToolEnv(store)
    obs = env.reset(tid, 0)
    assert set(obs) == {"task_id", "prompt"} and obs == public_view(store[tid])
    defs = env.get_available_tools()
    assert len(defs) == 15 and all(set(d["function"]) == {"name", "description", "parameters"} for d in defs)
    assert "cost" not in json.dumps(defs) or all("cost" not in d["function"] for d in defs)
    assert isinstance(env.get_state()["state_sha256"], str)
    env.terminate("x")
    assert env.get_execution_trace() == [] and env.validate_task()["termination_reason"] == "final_answer"


def test_world_deterministic_and_fresh():
    a, b = build_world(5), build_world(5)
    assert world_hash(a) == world_hash(b) and a is not b and a["calendar"] is not b["calendar"]
    assert world_hash(build_world(6)) != world_hash(a)


def test_oracle_succeeds_everywhere(store):
    bad = [t for t in store.tasks if not oracle(store, t)["success"]]
    assert bad == []


def test_negatives_fail_alternatives_pass(store):
    for t in store:
        for n in t["hidden"]["negatives"]:
            assert not run_script(store, t["task_id"], n["steps"], n["answer"])["success"], (t["task_id"], n["label"])
        for a in t["hidden"]["alternatives"]:
            assert run_script(store, t["task_id"], a["steps"], a["answer"])["success"], (t["task_id"], a["label"])


def test_same_seed_identical_traces(store):
    for tid in list(store.tasks)[:40]:
        cfg = EnvConfig(random_failure_rate=0.4)
        a = oracle(store, tid, seed=3, config=cfg)["summary"]["trace_sha256"]
        b = oracle(store, tid, seed=3, config=cfg)["summary"]["trace_sha256"]
        assert a == b


# ------------------------------------------------------------------ isolation and state safety
def test_instances_do_not_share_state(store):
    tid = next(iter(store.tasks))
    e1, e2 = ToolEnv(store), ToolEnv(store)
    e1.reset(tid, 0)
    e2.reset(tid, 0)
    h = e2.get_state()["state_sha256"]
    r = e1.execute_tool("create_calendar_event", {"title": "X", "start": "2026-03-20T10:00"})
    assert r["created"] and e2.get_state()["state_sha256"] == h
    snap = e1.get_state()
    snap["calendar"].clear()
    assert len(e1.get_state()["calendar"]) == len(e2.get_state()["calendar"]) + 1
    e1.reset(tid, 0)
    assert e1.get_state()["state_sha256"] == h


def test_failed_operations_do_not_modify_state(store):
    tid = next(iter(store.tasks))
    e = ToolEnv(store, EnvConfig(max_tool_calls=100))
    e.reset(tid, 0)
    h = e.get_state()["state_sha256"]
    inc = next(iter(e.get_state()["incidents"]))
    for args in [{"incident_id": inc, "status": "resolved"},                       # resolving needs a note
                 {"incident_id": "INC-0001", "note": "x"},                          # not found
                 {"incident_id": inc},                                              # nothing to update
                 {"incident_id": inc, "status": "bogus"}]:                          # schema
        assert "error" in e.execute_tool("update_incident", args)
    assert "error" in e.execute_tool("create_calendar_event", {"title": "x", "start": "2026-03-01T10:00"})  # past
    assert e.get_state()["state_sha256"] == h
    assert all(s["status"] == "error" and s["state_sha256"] == h for s in e.get_execution_trace())


def test_injected_failure_on_write_never_commits(store):
    t = copy.deepcopy(next(iter(store)))
    t["task_id"] = "w"
    t["hidden"]["failure_plan"] = [{"tool": "create_calendar_event", "error": "TEMPORARY_UNAVAILABLE", "calls": [1]}]
    st = TaskStore([t])
    e = ToolEnv(st)
    e.reset("w", 0)
    h = e.get_state()["state_sha256"]
    r1 = e.execute_tool("create_calendar_event", {"title": "X", "start": "2026-03-20T10:00"})
    assert r1["error"]["code"] == "TEMPORARY_UNAVAILABLE" and r1["error"]["retryable"]
    assert e.get_state()["state_sha256"] == h
    assert e.execute_tool("create_calendar_event", {"title": "X", "start": "2026-03-20T10:00"})["created"]


def test_hallucinated_and_invalid_calls_are_structured(store):
    e = ToolEnv(store, EnvConfig(max_tool_calls=100))
    e.reset(next(iter(store.tasks)), 0)
    cases = [("send_email", {}), (None, {}), ("calculate", "1+1"), ("calculate", {"expression": "1", "x": 1}),
             ("get_incident", {"incident_id": "1042"}), ("convert_units", {"value": 1, "from_unit": "kg", "to_unit": "km"}),
             ("search_calendar", {"start_date": "2026-03-20", "end_date": "2026-03-01"})]
    codes = [e.execute_tool(n, a)["error"]["code"] for n, a in cases]
    assert codes == ["UNKNOWN_TOOL", "UNKNOWN_TOOL", "INVALID_ARGUMENTS", "SCHEMA_VALIDATION_ERROR",
                     "SCHEMA_VALIDATION_ERROR", "INVALID_ARGUMENT", "INVALID_ARGUMENT"]
    assert e.record_malformed("<tool_call>{", "invalid_json")["error"]["code"] == "MALFORMED_TOOL_CALL"


@pytest.mark.parametrize("expr", ["__import__('os').system('echo hi')", "().__class__", "open('x')", "9**9**9",
                                  "lambda: 1", "[x for x in range(9)]", "a+1", "1/0", "x" * 300])
def test_calculate_rejects_code(expr):
    with pytest.raises(MathError):
        safe_eval(expr)


def test_calculate_values():
    assert safe_eval("1,284.60 / 7") == pytest.approx(183.5142857)
    assert safe_eval("max(1,500) + round(2.345, 2)") == pytest.approx(502.35)
    assert safe_eval("2^10") == 1024


def test_call_limit(store):
    e = ToolEnv(store, EnvConfig(max_tool_calls=2))
    e.reset(next(iter(store.tasks)), 0)
    codes = [e.execute_tool("calculate", {"expression": "1+1"}).get("error", {}).get("code") for _ in range(4)]
    assert codes == [None, None, "LIMIT_EXCEEDED", "EPISODE_TERMINATED"]
    assert e.termination_reason == "max_tool_calls" and not e.validate_task()["success"]


def test_cost_latency_overrides(store):
    e = ToolEnv(store, EnvConfig(cost_overrides={"calculate": 7.0}, latency_overrides={"calculate": 333}))
    e.reset(next(iter(store.tasks)), 0)
    e.execute_tool("calculate", {"expression": "2*3"})
    s = e.get_execution_trace()[0]
    assert s["cost"] == 7.0 and s["sim_latency_ms"] == 333 and e.summary()["sim_cost"] == 7.0


def test_timeout_charges_timeout_latency():
    t = taskgen.make_task("G6_timeout_retry", 0, "x", 0, 1)
    st = TaskStore([t])
    r = oracle(st, t["task_id"])
    first = r["trace"][0]
    assert first["error"]["code"] == "TIMEOUT" and first["sim_latency_ms"] == EnvConfig().timeout_ms and r["success"]


# ------------------------------------------------------------------ validation semantics
def test_degenerate_policies_fail_except_correct_refusals(store):
    for name, (steps, ans) in DEGENERATE.items():
        ok = {store[t]["family"] for t in store.tasks if run_script(store, t, steps, ans)["success"]}
        assert ok <= ({"E2_no_suitable_tool"} if name == "always_refuse" else set()), (name, ok)


def test_premature_termination_and_text_claims_fail(store):
    for t in store:
        assert not run_script(store, t["task_id"], [], None)["success"]
        if "create_calendar_event" in t["hidden"]["required_tools"] or "update_incident" in t["hidden"]["required_tools"]:
            assert not run_script(store, t["task_id"], [], "Done, I created the event and updated the incident.")["success"]


def test_unintended_side_effect_fails(store):
    extra = {"tool": "create_calendar_event", "arguments": {"title": "Extra", "start": "2026-03-27T16:00"}}
    for t in list(store)[:60]:
        o = t["hidden"]["oracle"]
        r = run_script(store, t["task_id"], o["steps"] + [extra], o["answer"])
        assert not r["success"] and r["unintended_changes"]


def test_redundant_calls_counted():
    tr = [{"status": "ok", "tool": "get_incident", "effective_arguments": {"incident_id": "INC-1000"}, "state_sha256": "a"}] * 3
    assert redundant_calls(tr) == 2
    tr2 = tr[:1] + [{**tr[0], "state_sha256": "b"}]
    assert redundant_calls(tr2) == 0


def test_answer_helpers():
    assert A.decision("I can't send emails with these tools.") == "cannot"
    assert A.decision("What time should I schedule it?") == "clarify"
    assert A.decision("It is healthy. Is there anything else I can help with?") == "answer"
    assert A.numbers("Total $1,284.60 for 3 items, -2.5%") == [1284.6, 3.0, -2.5]
    assert times_in("at 3 pm or 15:30, not 7 people") == {900, 930}


def test_timezones_pinned_and_dst():
    assert T.TZDATA_VERSION
    # US DST began 2026-03-08 and UK DST on 2026-03-29, so London is 4 h ahead of New York on Mar 20, 5 h on Apr 1
    assert T.fmt(T.from_utc(T.to_utc("2026-03-20T15:00", "Europe/London"), "America/New_York")) == "2026-03-20T11:00"
    assert T.fmt(T.from_utc(T.to_utc("2026-04-01T15:00", "Europe/London"), "America/New_York")) == "2026-04-01T10:00"


def test_world_hash_pinned_in_tasks(store):
    for t in list(store)[:30]:
        w = apply_injections(build_world(t["world_seed"]), t["hidden"]["injections"])
        assert world_hash(w) == t["world_sha256"]


# ------------------------------------------------------------------ dataset structure
def test_split_grouping_and_held_out_tools():
    tasks = taskgen.full()
    by = {}
    for t in tasks:
        by.setdefault(t["template"], set()).add(t["split"])
    assert all(len(s) == 1 for s in by.values()), "a template appears in more than one split"
    fam_splits = {}
    for t in tasks:
        fam_splits.setdefault(t["family"], set()).add(t["split"])
    for f, (_, _, g) in FAMILIES.items():
        if g != "core":
            assert fam_splits[f].isdisjoint({"train", "dev"})
    for t in tasks:
        if t["split"] in ("train", "dev"):
            assert not set(t["hidden"]["required_tools"]) & set(HELD_OUT_TOOLS), t["task_id"]
    prompts = {}
    for t in tasks:
        prompts.setdefault(t["prompt"], set()).add(t["split"])
    assert all(len(s) == 1 for s in prompts.values())
    assert len(tasks) >= 1000 and len({t["family"] for t in tasks}) >= 20


def test_random_policy_is_weak(store):
    rate = sum(random_policy(store, t)["success"] for t in store.tasks) / len(store)
    assert rate < 0.05


def test_tool_registry_has_15_allowlisted_tools():
    assert len(TOOLS) == 15
    assert {t.domain for t in TOOLS.values()} == {"personal", "enterprise", "utility"}
    assert all(t.parameters.get("additionalProperties") is False for t in TOOLS.values())
