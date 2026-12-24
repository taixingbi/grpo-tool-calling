"""Phase 4-G: evaluation families, new tools, backward compatibility."""
import json
from pathlib import Path

from src.environment.env import TaskStore, ToolEnv
from src.environment.p4g_families import P4G_FAMILIES, P4G_TOOL_LIST, make_task
from src.environment.tools import EXTRA_TOOLS, TOOLS

ROOT = Path(__file__).resolve().parents[1]


def _tasks():
    return [make_task(f, t, "p4g_test", i, 777) for f in P4G_FAMILIES for t in range(4) for i in range(2)]


def test_old_tasks_still_see_15_tools():
    t = make_task("P05_answer_from_context", 0, "x", 0, 1)
    old = dict(t, tools=None, task_id="old")
    old["hidden"] = dict(t["hidden"], injections={})
    old.pop("world_sha256")
    env = ToolEnv(TaskStore([old]))
    env.reset("old", 0)
    names = [d["function"]["name"] for d in env.get_available_tools()]
    assert names == list(TOOLS) and len(names) == 15
    assert env.execute_tool("get_on_call", {"team": "data"})["error"]["code"] == "UNKNOWN_TOOL"


def test_p4g_gates_pass():
    from scripts.p4g_build_eval import gates
    assert gates(_tasks()) == {}


def test_p4g_tools_shown_and_polling_is_legitimate():
    tasks = _tasks()
    store = TaskStore(tasks)
    t = next(x for x in tasks if x["family"] == "P04_report_polling")
    env = ToolEnv(store)
    env.reset(t["task_id"], 0)
    assert [d["function"]["name"] for d in env.get_available_tools()] == P4G_TOOL_LIST
    rid = t["hidden"]["oracle"]["steps"][0]["arguments"]["report_id"]
    first = env.execute_tool("get_report_status", {"report_id": rid})
    assert first["status"] == "running"
    outs = [env.execute_tool("get_report_status", {"report_id": rid}) for _ in range(3)]
    assert outs[-1]["status"] == "ready"
    # a fresh episode starts polling from zero again
    env.reset(t["task_id"], 0)
    assert env.execute_tool("get_report_status", {"report_id": rid})["status"] == "running"
    assert set(EXTRA_TOOLS) <= set(P4G_TOOL_LIST)


# ------------------------------------------------------------------ controllers
def _tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))


def _gen_seq(texts):
    from src.environment.rollout import GenResult
    it = iter(texts)

    def g(prompt, turn, sample):
        t = next(it, "Done.")
        return GenResult(t, 10, 5, 0.01, "stop")
    return g


def _call(name, **args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


def test_guard_blocks_duplicate_success_but_not_polling():
    from src.controller.harness import run_controlled_episode
    tasks = _tasks()
    store = TaskStore(tasks)
    tok = _tok()
    t = next(x for x in tasks if x["family"] == "P04_report_polling")
    rid = t["hidden"]["oracle"]["steps"][0]["arguments"]["report_id"]
    k = len(t["hidden"]["oracle"]["steps"])
    url = t["hidden"]["checks"][0]["any_of"][0]
    r = run_controlled_episode(store, t["task_id"], _gen_seq([_call("get_report_status", report_id=rid)] * k + [f"Ready: {url}"]), tok, "c1")
    assert r["controller"]["blocks"] == [] and r["validation"]["success"]
    t2 = next(x for x in tasks if x["family"] == "P03_holiday_check")
    a = t2["hidden"]["oracle"]["steps"][0]["arguments"]
    r2 = run_controlled_episode(store, t2["task_id"], _gen_seq([_call("get_public_holidays", **a)] * 3 + ["No."]), tok, "c1")
    assert [b["rule"] for b in r2["controller"]["blocks"]] == ["duplicate_success", "duplicate_success"]
    assert r2["validation"]["n_attempted_calls"] == 1   # blocked calls never reach the environment


def test_c2_soft_veto_and_c3_consult_points():
    from src.controller.harness import run_controlled_episode
    tasks = _tasks()
    store = TaskStore(tasks)
    tok = _tok()
    t = next(x for x in tasks if x["family"] == "P07_missing_argument")
    calls = []

    def judge(msgs):
        calls.append(msgs)
        return '{"decision": "CLARIFY", "reason": "missing"}', 100, 10, 0.02
    gen = _gen_seq([_call("get_on_call", team="data"), _call("get_on_call", team="data"), "Which team?"])
    r = run_controlled_episode(store, t["task_id"], gen, tok, "c2", judge)
    assert len(r["controller"]["objections"]) == 1          # one objection, then the policy's choice is accepted
    assert r["controller"]["extra_generations"] == 1 and r["controller"]["judge_prompt_tokens"] > 0
    assert "Assistant check" in json.dumps(r["messages"])
    # hidden spec never reaches the judge
    assert all(json.dumps(t["hidden"]["checks"]) not in json.dumps(m) for m in calls)
    calls.clear()
    t2 = next(x for x in tasks if x["family"] == "P01_shipment_eta")
    st = t2["hidden"]["oracle"]["steps"]
    gen2 = _gen_seq([_call(s["tool"], **s["arguments"]) for s in st] + ["It arrives soon."])
    run_controlled_episode(store, t2["task_id"], gen2, tok, "c3", lambda m: (calls.append(m) or '{"decision": "CALL"}', 1, 1, 0.0))
    # c3 consults on the first call and on the answer only
    assert len(calls) == 2


def test_bfcl_mt_guard_blocks_identical_consecutive_steps():
    from scripts import p4g_bfcl_mt_guard as G
    from src.inference.client import Completion

    class FakeCl:
        def __init__(self):
            self.n = 0

        def complete(self, prompt, seed=42):
            self.n += 1
            txt = _call("ls", a=1) if self.n <= 4 else "done"
            return Completion(txt, "stop", 5, 3, 0.01)

    class FakeSide:
        def call(self, msg):
            return {"results": ["ok"] * len(msg.get("calls", []))}

    class Tok:
        def apply_chat_template(self, *a, **k):
            return "p"
    e = {"id": "x", "variant": "base", "scenario": 0, "initial_config": {}, "involved_classes": [], "long_context": False,
         "function": [], "missed_function": {}, "question": [[{"role": "user", "content": "list"}]]}
    r = G.run_entry(e, FakeCl(), Tok(), FakeSide(), "m", "c1")
    assert r["guard_blocks"] == 2 and r["result"] == [[_call("ls", a=1)]] and not r["force_quit"]
    r0 = G.run_entry(e, FakeCl(), Tok(), FakeSide(), "m", "c0")
    assert r0["guard_blocks"] == 0 and len(r0["result"][0]) == 5
