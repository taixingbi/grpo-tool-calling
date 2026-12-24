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
