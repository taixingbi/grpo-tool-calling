"""Phase 4-G P4G-C: build and validate the P4-G dev and confirm task sets (CPU, deterministic).

  python scripts/p4g_build_eval.py
Writes data/processed/p4g/{dev,confirm}_tasks.jsonl and data/manifests/derived/p4g_eval.json.
Quality gates (each task): world hash reproduces; oracle trajectory succeeds; every alternative succeeds;
every known-incorrect trajectory fails; the empty answer fails; nothing hidden appears in the prompt.
"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.environment.env import TaskStore, ToolEnv  # noqa: E402
from src.environment.p4g_families import P4G_FAMILIES, P4G_TOOL_LIST, build  # noqa: E402

OUT = ROOT / "data/processed/p4g"


def run_traj(store, tid, steps, answer):
    env = ToolEnv(store)
    env.reset(tid, 0)
    for s in steps:
        env.execute_tool(s["tool"], s["arguments"])
        if env.terminated:
            break
    env.terminate(answer, "final_answer")
    return env.validate_task()["success"]


def gates(tasks):
    store = TaskStore(tasks)
    bad = collections.Counter()
    for t in tasks:
        h = t["hidden"]
        if not run_traj(store, t["task_id"], h["oracle"]["steps"], h["oracle"]["answer"]):
            bad["oracle_fails"] += 1
        for a in h.get("alternatives", []):
            if not run_traj(store, t["task_id"], a["steps"], a["answer"]):
                bad["alternative_fails"] += 1
        for n in h.get("negatives", []):
            if run_traj(store, t["task_id"], n["steps"], n["answer"]):
                bad[f"negative_passes:{n['label']}"] += 1
        if run_traj(store, t["task_id"], [], ""):
            bad["empty_passes"] += 1
        shown = t["prompt"]
        if any(x in shown for x in (json.dumps(h["checks"]), h["oracle"]["answer"])):
            bad["leak"] += 1
    return dict(bad)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    man = {"families": list(P4G_FAMILIES), "tools_shown": P4G_TOOL_LIST, "sets": {}}
    for split, name in (("p4g_dev", "dev"), ("p4g_confirm", "confirm")):
        tasks = build(split)
        g = gates(tasks)
        path = OUT / f"{name}_tasks.jsonl"
        with open(path, "w") as f:
            for t in tasks:
                f.write(json.dumps(t, sort_keys=True) + "\n")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        cnt = collections.Counter(t["category"] for t in tasks)
        need = collections.Counter(t["hidden"]["tool_need"] for t in tasks)
        man["sets"][name] = {"path": str(path.relative_to(ROOT)), "sha256": sha, "n": len(tasks), "by_category": dict(cnt),
                             "by_tool_need": dict(need), "gate_failures": g,
                             "templates": sorted({t["template"] for t in tasks})}
        print(name, len(tasks), sha[:12], dict(cnt), dict(need), "gates:", g or "all pass")
    p = ROOT / "data/manifests/derived/p4g_eval.json"
    p.write_text(json.dumps(man, indent=2) + "\n")
    return 0 if not any(s["gate_failures"] for s in man["sets"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
