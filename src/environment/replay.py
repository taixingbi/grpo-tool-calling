"""Re-execute a recorded episode in a fresh environment (deterministic replay).

Used to (1) re-score recorded LLM episodes under the current validators without regenerating, and
(2) check determinism on real model traces: every replayed result must hash-match the recording.
"""
from __future__ import annotations

import hashlib
import json

from .env import EnvConfig, TaskStore, ToolEnv


def _h(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def replay(store: TaskStore, episode: dict, config: EnvConfig | None = None) -> dict:
    env = ToolEnv(store, config)
    env.reset(episode["task_id"], episode.get("seed", 0))
    mism = 0
    for s in episode["trace"]:
        if s["status"] == "error" and s["error"]["code"] == "EPISODE_TERMINATED":
            continue
        if s["tool"] == "<malformed>":
            obs = env.record_malformed(s["arguments"] if isinstance(s["arguments"], str) else json.dumps(s["arguments"]),
                                       s["error"]["message"])
        else:
            obs = env.execute_tool(s["tool"], s["arguments"])
        rec = s["result"] if s["status"] == "ok" else {"error": s["error"]}
        mism += _h(obs) != _h(rec)
    env.terminate(episode["final_answer"], episode["termination_reason"] or "max_turns")
    v = env.validate_task()
    return {"validation": v, "trace": env.get_execution_trace(), "result_mismatches": mism,
            "trace_sha256_match": env.summary()["trace_sha256"] == episode["summary"]["trace_sha256"]}
