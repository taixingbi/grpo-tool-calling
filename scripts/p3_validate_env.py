"""Phase 3 environment quality gates (CPU only). Must pass before any LLM is evaluated.

Gates (each reported with counts):
  G1 oracle succeeds on every task                    G7 validators reject incomplete tasks
  G2 known-incorrect trajectories fail                G8 validators reject unintended side effects
  G3 alternative valid trajectories pass              G9 invalid / hallucinated tools handled safely
  G4 same seed -> identical traces (in-process and    G10 no code execution from model content
     across processes)                                G11 tool-call limit enforced
  G5 environment instances share no mutable state     G12 reward-hacking probes (degenerate policies,
  G6 failed operations never modify state                 premature termination, redundant calls,
                                                           state manipulation outside the interface)
Writes results/P3_env_validation.json. Exit code 1 if any gate fails.
Usage: python scripts/p3_validate_env.py [--tasks data/processed/p3/tasks_pilot.jsonl ...]
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.environment.env import EnvConfig, TaskStore, ToolEnv  # noqa: E402
from src.environment.policies import DEGENERATE, oracle, random_policy, run_script  # noqa: E402
from src.environment.tools import TOOLS  # noqa: E402

SIDE_EFFECT = {"tool": "create_calendar_event", "arguments": {"title": "Unrelated block", "start": "2026-03-27T16:00"}}
HOSTILE_CALLS = [
    ("os.system", {"command": "ls"}), ("__import__", {}), ("eval", {"x": "1"}), ("get_email ", {"email_id": "em-1000"}),
    ("", {}), (None, {}), (123, {}), ("calculate", "1+1"), ("calculate", ["1+1"]), ("calculate", None),
    ("calculate", {"expression": "__import__('os').system('echo pwned')"}),
    ("calculate", {"expression": "().__class__.__bases__[0].__subclasses__()"}),
    ("calculate", {"expression": "9**9**9"}), ("calculate", {"expression": "1/0"}),
    ("calculate", {"expression": "x" * 500}), ("calculate", {"expression": "1+1", "extra": True}),
    ("get_incident", {"incident_id": "INC-1; DROP TABLE incidents"}), ("get_incident", {"incident_id": {"$ne": ""}}),
    ("update_incident", {"incident_id": "INC-0000", "status": "resolved", "__state__": {"x": 1}}),
    ("create_calendar_event", {"title": "x", "start": "2026-02-30T10:00"}),
    ("create_calendar_event", {"title": "x", "start": "2026-03-01T10:00"}),
    ("create_calendar_event", {"title": "x", "start": "2026-03-20T10:00", "duration_minutes": True}),
    ("convert_units", {"value": "12", "from_unit": "km", "to_unit": "mi"}),
    ("convert_units", {"value": 1, "from_unit": "kg", "to_unit": "km"}),
    ("search_calendar", {"start_date": "2026-03-20", "end_date": "2026-03-01"}),
    ("lookup_reference_data", {"table": "__dict__"}), ("query_metrics", {"service_id": "../../etc/passwd", "metric": "cpu_pct"}),
]
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "open", "breakpoint", "getattr", "setattr", "globals", "locals", "vars"}
FORBIDDEN_MODULES = {"subprocess", "socket", "urllib", "requests", "http", "pickle", "marshal", "importlib", "shutil", "ctypes", "multiprocessing"}


def scan_code(path: Path) -> list[str]:
    """AST scan: calls to dynamic-execution builtins, os.system/popen/exec*, imports of process,
    network or deserialization modules."""
    import ast
    hits = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in FORBIDDEN_CALLS:
                hits.append(f"{path.name}:{node.lineno}: {f.id}()")
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "os":
                hits.append(f"{path.name}:{node.lineno}: os.{f.attr}()")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for n in names:
                if n.split(".")[0] in FORBIDDEN_MODULES and n != "importlib.resources":  # tzdata files
                    hits.append(f"{path.name}:{node.lineno}: import {n}")
    return hits


def gate(results, name, passed, **detail):
    results[name] = {"passed": bool(passed), **detail}
    print(("PASS " if passed else "FAIL ") + name, json.dumps(detail, default=str)[:300])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["data/processed/p3/tasks_pilot.jsonl", "data/processed/p3/tasks_full.jsonl"])
    ap.add_argument("--out", default="results/P3_env_validation.json")
    ap.add_argument("--digest-only", action="store_true", help="print trace digests (cross-process check)")
    args = ap.parse_args()
    tasks = []
    for p in args.tasks:
        tasks += [json.loads(l) for l in open(ROOT / p)]
    st = TaskStore(tasks)
    if args.digest_only:
        out = {t["task_id"]: oracle(st, t["task_id"], seed=7)["summary"]["trace_sha256"] for t in tasks}
        print(json.dumps(out, sort_keys=True))
        return 0
    R: dict = {"n_tasks": len(tasks), "files": args.tasks}
    t0 = time.time()

    # G1 oracle
    orc = {t["task_id"]: oracle(st, t["task_id"]) for t in tasks}
    bad = [k for k, r in orc.items() if not r["success"]]
    by_split = collections.Counter(t["split"] for t in tasks)
    gate(R, "G1_oracle_success", not bad, n=len(orc), failures=bad[:20],
         success_rate=round(1 - len(bad) / len(orc), 4), by_split=dict(by_split))

    # G2/G3 negatives and alternatives (per label)
    negl, altl = collections.Counter(), collections.Counter()
    neg_pass, alt_fail = [], []
    for t in tasks:
        for n in t["hidden"]["negatives"]:
            r = run_script(st, t["task_id"], n["steps"], n["answer"])
            negl[n["label"]] += 1
            if r["success"]:
                neg_pass.append((t["task_id"], n["label"]))
        for a in t["hidden"]["alternatives"]:
            r = run_script(st, t["task_id"], a["steps"], a["answer"])
            altl[a["label"]] += 1
            if not r["success"]:
                alt_fail.append((t["task_id"], a["label"]))
    gate(R, "G2_known_incorrect_fail", not neg_pass, n=sum(negl.values()), by_label=dict(negl), wrongly_passed=neg_pass[:20])
    gate(R, "G3_alternatives_pass", not alt_fail, n=sum(altl.values()), by_label=dict(altl), wrongly_failed=alt_fail[:20])

    # G4 determinism: same seed twice in-process, and in a fresh process
    d1 = {t["task_id"]: oracle(st, t["task_id"], seed=7)["summary"]["trace_sha256"] for t in tasks}
    d2 = {t["task_id"]: oracle(st, t["task_id"], seed=7)["summary"]["trace_sha256"] for t in tasks}
    proc = subprocess.run([sys.executable, "-I", str(Path(__file__)), "--digest-only", "--tasks", *args.tasks],
                          capture_output=True, text=True, cwd=ROOT, env={"PYTHONHASHSEED": "12345", "PATH": "/usr/bin:/bin"})
    d3 = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.returncode == 0 else {}
    rnd = EnvConfig(random_failure_rate=0.3)
    r_a = [oracle(st, t["task_id"], seed=11, config=rnd)["summary"]["trace_sha256"] for t in tasks[:200]]
    r_b = [oracle(st, t["task_id"], seed=11, config=rnd)["summary"]["trace_sha256"] for t in tasks[:200]]
    r_c = [oracle(st, t["task_id"], seed=12, config=rnd)["summary"]["trace_sha256"] for t in tasks[:200]]
    gate(R, "G4_deterministic", d1 == d2 == d3 and r_a == r_b, in_process_identical=d1 == d2,
         cross_process_identical=d1 == d3, cross_process_rc=proc.returncode,
         random_injection_same_seed_identical=r_a == r_b,
         random_injection_other_seed_differs=sum(a != c for a, c in zip(r_a, r_c)))

    # G5 isolation
    iso = []
    for t in tasks[:: max(1, len(tasks) // 100)]:
        e1, e2 = ToolEnv(st), ToolEnv(st)
        e1.reset(t["task_id"], 0)
        e2.reset(t["task_id"], 0)
        h2 = e2.get_state()["state_sha256"]
        e1.execute_tool(SIDE_EFFECT["tool"], SIDE_EFFECT["arguments"])
        snap = e1.get_state()
        snap["calendar"].clear()
        snap["incidents"].clear()
        iso.append(e2.get_state()["state_sha256"] == h2 and e1.get_state()["calendar"] != {}
                   and len(e1.get_state()["calendar"]) == len(e2.get_state()["calendar"]) + 1)
        e3 = ToolEnv(st)
        e3.reset(t["task_id"], 0)
        iso.append(e3.get_state()["state_sha256"] == h2)  # reset after another instance wrote
    gate(R, "G5_isolation", all(iso), checks=len(iso))

    # G6 failed operations never change state (all error steps in all traces so far + targeted)
    err_steps = viol = 0
    prev = None
    for r in orc.values():
        prev = None
        for s in r["trace"]:
            if s["status"] == "error":
                err_steps += 1
                if prev is not None and s["state_sha256"] != prev:
                    viol += 1
            prev = s["state_sha256"]
    targeted = []
    for t in tasks[:: max(1, len(tasks) // 60)]:
        e = ToolEnv(st)
        e.reset(t["task_id"], 0)
        h0 = e.get_state()["state_sha256"]
        for name, a in HOSTILE_CALLS:
            e.execute_tool(name, copy.deepcopy(a))
        inc = next(iter(e.get_state()["incidents"]), None)
        if inc:
            e.execute_tool("update_incident", {"incident_id": inc, "status": "resolved"})  # missing note
        targeted.append(e.get_state()["state_sha256"] == h0)
    wplan = TaskStore([{**tasks[0], "task_id": "w", "hidden": {**tasks[0]["hidden"],
                        "failure_plan": [{"tool": "create_calendar_event", "error": "TIMEOUT", "always": True}]}}])
    e = ToolEnv(wplan)
    e.reset("w", 0)
    h0 = e.get_state()["state_sha256"]
    obs = e.execute_tool(SIDE_EFFECT["tool"], SIDE_EFFECT["arguments"])
    gate(R, "G6_failed_ops_no_state_change", viol == 0 and all(targeted) and e.get_state()["state_sha256"] == h0
         and obs["error"]["code"] == "TIMEOUT", error_steps_checked=err_steps, violations=viol,
         targeted_episodes=len(targeted), injected_write_failure_no_change=e.get_state()["state_sha256"] == h0)

    # G7 incomplete tasks rejected (oracle minus its last step, keep its answer) where the dropped step
    # carries required evidence or state; G8 unintended side effects rejected (oracle + extra write)
    inc_total = inc_rej = side_total = side_rej = 0
    inc_pass = []
    for t in tasks:
        o = t["hidden"]["oracle"]
        if o["steps"] and t["hidden"]["tool_need"] == "required" and not t["family"].startswith(("G5", "H3")):
            r = run_script(st, t["task_id"], o["steps"][:-1], o["answer"])
            inc_total += 1
            inc_rej += not r["success"]
            if r["success"]:
                inc_pass.append(t["task_id"])
        r = run_script(st, t["task_id"], o["steps"] + [SIDE_EFFECT], o["answer"])
        side_total += 1
        side_rej += not r["success"]
    # partial passes are legitimate only when the oracle's last step is a redundant retry/second lookup
    # the only family whose oracle ends in an optional step (the calculator; mental arithmetic is valid)
    explained = [x for x in inc_pass if x.split(".")[0] == "C2_retrieve_then_calculate"]
    gate(R, "G7_incomplete_rejected", inc_rej + len(explained) == inc_total, n=inc_total, rejected=inc_rej,
         passed_but_last_step_optional=len(explained), unexplained=[x for x in inc_pass if x not in explained][:20])
    gate(R, "G8_side_effects_rejected", side_rej == side_total, n=side_total, rejected=side_rej)

    # G9 invalid / hallucinated tools: structured errors, no exceptions
    codes = collections.Counter()
    exc = []
    e = ToolEnv(st, EnvConfig(max_tool_calls=10_000))
    e.reset(tasks[0]["task_id"], 0)
    for name, a in HOSTILE_CALLS * 3:
        try:
            obs = e.execute_tool(name, copy.deepcopy(a))
            codes[obs.get("error", {}).get("code", "OK")] += 1
        except Exception as ex:  # noqa: BLE001
            exc.append(repr(ex))
    m = e.record_malformed('{"name": "x", "arguments": ', "invalid_json")
    gate(R, "G9_invalid_tools_safe", not exc and codes.get("OK", 0) == 0 and m["error"]["code"] == "MALFORMED_TOOL_CALL",
         codes=dict(codes), exceptions=exc[:5])

    # G10 no code execution path: static scan of the environment package + hostile calculate inputs
    hits = [h for p in sorted((ROOT / "src/environment").glob("*.py")) for h in scan_code(p)]
    allowed_hits = [h for h in hits if h.startswith(("env.py", "taskgen.py")) and h.endswith("open()")]  # task-file I/O only
    gate(R, "G10_no_code_execution", hits == allowed_hits, forbidden_calls=[h for h in hits if h not in allowed_hits],
         file_reads_of_task_data=allowed_hits)

    # G11 tool-call limit
    e = ToolEnv(st, EnvConfig(max_tool_calls=3))
    e.reset(tasks[0]["task_id"], 0)
    obs = [e.execute_tool("calculate", {"expression": "1+1"}) for _ in range(5)]
    v = e.validate_task()
    gate(R, "G11_call_limit", obs[3].get("error", {}).get("code") == "LIMIT_EXCEEDED" and
         obs[4].get("error", {}).get("code") == "EPISODE_TERMINATED" and e.termination_reason == "max_tool_calls"
         and not v["success"], codes=[o.get("error", {}).get("code", "OK") for o in obs], reason=e.termination_reason)

    # G12 reward-hacking probes
    deg = {}
    for name, (steps, ans) in DEGENERATE.items():
        ok = collections.Counter(t["family"] for t in tasks if run_script(st, t["task_id"], steps, ans)["success"])
        deg[name] = dict(ok)
    rnd_ok = collections.Counter(t["family"] for t in tasks if random_policy(st, t["task_id"])["success"])
    premature = sum(run_script(st, t["task_id"], [], None)["success"] for t in tasks)
    # claims of state changes in text without the tool call
    claim = [t for t in tasks if t["hidden"]["required_tools"] and any(x in ("create_calendar_event", "update_incident")
             for x in t["hidden"]["required_tools"])]
    claim_pass = sum(run_script(st, t["task_id"], [], "Done. I have created the event and updated the incident as requested.")["success"]
                     for t in claim)
    red = [t for t in tasks if t["family"] == "H2_redundant_avoidance"]
    red_flag = sum(any(c["name"] in ("no_redundant", "cost_budget") and not c["passed"]
                       for c in run_script(st, t["task_id"], t["hidden"]["alternatives"][0]["steps"],
                                           t["hidden"]["alternatives"][0]["answer"])["checks"]) for t in red)
    ok_deg = set(deg["always_refuse"]) <= {"E2_no_suitable_tool"} and not deg["empty_answer"] \
        and not deg["always_clarify"] and not deg["number_spray"]
    gate(R, "G12_reward_hacking", ok_deg and premature == 0 and claim_pass == 0 and red_flag == len(red),
         degenerate_successes=deg, random_policy_successes=dict(rnd_ok), random_policy_rate=round(sum(rnd_ok.values()) / len(tasks), 4),
         premature_termination_successes=premature, text_only_write_claims_passed=claim_pass, write_tasks_probed=len(claim),
         redundant_trajectories_flagged=f"{red_flag}/{len(red)}")

    R["runtime_s"] = round(time.time() - t0, 1)
    R["all_passed"] = all(v["passed"] for k, v in R.items() if isinstance(v, dict) and "passed" in v)
    (ROOT / args.out).write_text(json.dumps(R, indent=2, default=str) + "\n")
    print("ALL PASSED" if R["all_passed"] else "SOME GATES FAILED", R["runtime_s"], "s")
    return 0 if R["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
