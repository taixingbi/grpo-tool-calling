"""Phase 4-H: domain tools, families, gates, semantic metric, backward compatibility."""
from src.environment.env import TaskStore, ToolEnv
from src.environment.p4h_families import FAMILIES, make_task, tool_list
from src.environment.p4h_tools import DOMAINS, domain_tool_names
from src.environment.tools import TOOLS


def _tasks(split="p4h_dev", n=1, tpls=(0, 1)):
    return [make_task(f, t, split, i) for f in FAMILIES for t in tpls for i in range(n)]


def test_gates_pass_all_domains():
    from scripts.p4g_build_eval import gates
    for split in ("p4h_train", "p4h_dev", "p4h_confirm"):
        assert gates(_tasks(split)) == {}, split


def test_domains_disjoint_and_old_tasks_unchanged():
    names = [set(domain_tool_names(d)) for d in DOMAINS]
    assert not (names[0] & names[1]) and not (names[0] & names[2]) and not (names[1] & names[2])
    assert all(not (n & set(TOOLS)) for n in names)
    t = make_task("H13_no_tool_context", 0, "p4h_dev", 0)
    old = dict(t, tools=None, task_id="old")
    old["hidden"] = dict(t["hidden"], injections={})
    old.pop("world_sha256")
    env = ToolEnv(TaskStore([old]))
    env.reset("old", 0)
    assert [d["function"]["name"] for d in env.get_available_tools()] == list(TOOLS)
    assert env.execute_tool("get_order", {"order_id": "ORD-123456"})["error"]["code"] == "UNKNOWN_TOOL"
    assert tool_list("orders")[-5:] == domain_tool_names("orders")


def test_semantic_metric_detects_omitted_timezone_and_matched_worlds():
    from src.evaluation.p4h_semantic import episode, oracle_semantic_ok
    tasks = _tasks("p4h_confirm", 2)
    assert all(oracle_semantic_ok(t) for t in tasks)
    t = next(x for x in tasks if x["family"] == "H07_tz_write")
    D = DOMAINS["support"]
    step = t["hidden"]["oracle"]["steps"][-1]
    env = ToolEnv(TaskStore([t]))
    env.reset(t["task_id"], 0)
    bad = {k: v for k, v in step["arguments"].items() if k != D["w_tz"]}
    env.execute_tool(step["tool"], bad)
    env.terminate("Booked.", "final_answer")
    ep = {"trace": env.get_execution_trace(), "messages": [{"role": "user", "content": t["prompt"]}], "final_answer": "Booked.",
          "validation": env.validate_task()}
    assert ep["validation"]["success"] is False
    assert episode(t, ep)["semantic_ok"] is False
    # matched contrast: same scenario index -> same fixtures across families
    a = make_task("H07_tz_write", 0, "p4h_train", 3)
    b = make_task("H09_clarify_missing", 1, "p4h_train", 3)
    assert a["hidden"]["injections"]["p4h"] == b["hidden"]["injections"]["p4h"]
