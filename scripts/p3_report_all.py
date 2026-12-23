"""Phase 3 aggregation after the full window (CPU). Produces
  results/P3_baseline_metrics.json       environment metrics: base, e2, oracle, random (+ E2 T=1 sampling)
  results/P3_failure_transitions.csv     base -> e2 per task, by failure reason
  results/P3_bfcl_multiturn.json         BFCL v4 multi-turn (official checker, safe executor), cluster stats
  results/P3_general_capability.json     general-capability regression baseline
  results/P3_execution_traces.jsonl      compact traces of every greedy episode (no tool payloads)
  results/P3_gpu_windows.json            window downtime, GPU memory, restoration checks
Usage: python scripts/p3_report_all.py [--run-dir results/p3_runs/w2] [--pilot-dir results/p3_runs/w1]
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import random
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.p2_evaluate import mcnemar_exact  # noqa: E402

PY = [str(ROOT / ".venv/bin/python"), "-I"]
BFCL = [str(ROOT / ".venv-bfcl/bin/python"), "-I"]


def run(cmd):
    print("+", " ".join(cmd[1:]))
    subprocess.run(cmd, check=True, cwd=ROOT)


def bfcl_stats(run_dir: Path):
    entries = ROOT / "data/processed/p3/bfcl_mt_entries.jsonl"
    scored = {}
    for m in ("base", "e2"):
        src = run_dir / f"{m}_bfcl_mt.jsonl"
        dst = run_dir / f"{m}_bfcl_mt.scored.jsonl"
        run(BFCL + ["scripts/bfcl_mt/score.py", "score", str(entries), str(src), str(dst)])
        scored[m] = {r["id"]: r for r in map(json.loads, open(dst))}
        meta = json.loads((run_dir / f"{m}_bfcl_mt.jsonl.meta.json").read_text())
        scored[m + "_meta"] = meta
    out = {"n_entries": len(scored["base"]), "models": {}}
    variants = sorted({r["variant"] for r in scored["base"].values()})
    for m in ("base", "e2"):
        S = scored[m]
        d = {"overall": round(sum(r["valid"] for r in S.values()) / len(S), 4)}
        for v in variants:
            ids = [i for i in S if S[i]["variant"] == v]
            d[v] = round(sum(S[i]["valid"] for i in ids) / len(ids), 4)
        d["error_types"] = dict(collections.Counter(r["error_type"] or "valid" for r in S.values()).most_common())
        meta = scored[m + "_meta"]
        d["force_quit"] = meta["force_quit"]
        d["inference_errors"] = meta["inference_errors"]
        d["generations"] = meta["generations"]
        d["wall_s"] = meta["wall_s"]
        d["sidecar_stats"] = meta["sidecar_stats"]
        out["models"][m] = d
    # paired, clustered by scenario (4 correlated variants per scenario)
    A, B = scored["base"], scored["e2"]
    ids = sorted(A)
    fixed = sum(not A[i]["valid"] and B[i]["valid"] for i in ids)
    broken = sum(A[i]["valid"] and not B[i]["valid"] for i in ids)
    groups = collections.defaultdict(list)
    for i in ids:
        groups[A[i]["scenario"]].append(i)
    keys = sorted(groups)
    rnd = random.Random(0)
    deltas = []
    for _ in range(10000):
        pick = [i for k in (rnd.choice(keys) for _ in keys) for i in groups[k]]
        deltas.append(sum(B[i]["valid"] - A[i]["valid"] for i in pick) / len(pick))
    deltas.sort()
    sc_a = {k: sum(A[i]["valid"] for i in groups[k]) for k in keys}
    sc_b = {k: sum(B[i]["valid"] for i in groups[k]) for k in keys}
    up, down = sum(sc_b[k] > sc_a[k] for k in keys), sum(sc_b[k] < sc_a[k] for k in keys)
    out["paired"] = {"delta_pp": round(100 * (sum(B[i]["valid"] for i in ids) - sum(A[i]["valid"] for i in ids)) / len(ids), 2),
                     "scenario_cluster_ci95_pp": [round(100 * deltas[250], 2), round(100 * deltas[9749], 2)],
                     "fixed": fixed, "broken": broken, "mcnemar_p_entries_naive": mcnemar_exact(fixed, broken),
                     "scenario_sign_test": {"better": up, "worse": down, "p": mcnemar_exact(up, down)},
                     "note": "entries within a scenario are correlated (4 variants); use the cluster CI / scenario sign test"}
    return out


def compact_traces(run_dir: Path, out_p: Path):
    n = 0
    with open(out_p, "w") as f:
        for m in ("base", "e2"):
            for r in map(json.loads, open(run_dir / f"{m}_env_full.jsonl")):
                tr = [{"tool": s["tool"], "arguments": s["arguments"], "status": s["status"],
                       "error": (s["error"] or {}).get("code"), "cost": s["cost"], "sim_latency_ms": s["sim_latency_ms"],
                       "wall_ms": s["wall_ms"], "state_changed": s["state_changed"], "injected": s["injected_failure"],
                       "result_sha256": hashlib.sha256(json.dumps(s["result"], sort_keys=True).encode()).hexdigest()[:16] if s["result"] is not None else None}
                      for s in r["trace"]]
                f.write(json.dumps({"model": m, "task_id": r["task_id"], "split": r["split"], "family": r["family"],
                                    "success": r["validation"]["success"], "termination": r["termination_reason"],
                                    "final_answer": (r["final_answer"] or "")[:500], "n_turns": len(r["turns"]),
                                    "prompt_tokens": r["n_prompt_tokens"], "output_tokens": r["n_output_tokens"],
                                    "trace_sha256": r["summary"]["trace_sha256"], "trace": tr}, ensure_ascii=False) + "\n")
                n += 1
    return n


def gpu_windows(dirs):
    out = {}
    for d in dirs:
        d = Path(d)
        wl = d / "window.log"
        if not wl.exists():
            continue
        txt = wl.read_text()
        stops = re.findall(r"\[(\S+)\] open: stopping service", txt)
        heal = re.findall(r"\[(\S+)\] close: .*?(?:healthy|health 200)", txt)
        info = {"window_log_tail": txt.strip().splitlines()[-12:]}
        dt = re.findall(r"downtime[^0-9]*(\d+)\s*s", txt)
        if dt:
            info["downtime_s_logged"] = [int(x) for x in dt]
        mem = {}
        for g in d.glob("p3_*.gpu.csv"):
            vals = [int(m) for m in re.findall(r", (\d+) MiB", g.read_text())]
            if vals:
                mem[g.name.split(".")[0]] = {"max_mib": max(vals), "samples": len(vals)}
        info["gpu_memory"] = mem
        walls = {w.name.split(".")[0]: int(w.read_text().strip()) for w in d.glob("p3_*.wall_s")}
        info["job_wall_s"] = walls
        info["stopped_at"] = stops
        out[d.name] = info
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="results/p3_runs/w2")
    ap.add_argument("--pilot-dir", default="results/p3_runs/w1")
    a = ap.parse_args()
    rd = ROOT / a.run_dir
    run(PY + ["scripts/p3_evaluate.py", "--tasks", "data/processed/p3/tasks_full.jsonl",
              "--runs", f"base={a.run_dir}/base_env_full.jsonl", f"e2={a.run_dir}/e2_env_full.jsonl",
              f"e2_T1_n4={a.run_dir}/e2_env_train_T1_n4.jsonl", "--scripted", "--compare", "base", "e2",
              "--out", "results/P3_baseline_metrics.json", "--transitions", "results/P3_failure_transitions.csv"])
    run(PY + ["scripts/p3_evaluate.py", "--tasks", "data/processed/p3/tasks_pilot.jsonl",
              "--runs", f"base={a.pilot_dir}/base_env_pilot.jsonl", f"e2={a.pilot_dir}/e2_env_pilot.jsonl",
              "--compare", "base", "e2", "--out", "results/P3_pilot_metrics.json"])
    lat = {}
    for m in ("base", "e2"):
        rows = [json.loads(l) for l in open(rd / f"{m}_env_latency.jsonl")]
        per_req = sorted(t["latency_s"] for r in rows for t in r["turns"])
        per_ep = sorted(r["inference_latency_s"] for r in rows)
        lat[m] = {"episodes": len(rows), "requests": len(per_req),
                  "request_latency_s": {"mean": round(sum(per_req) / len(per_req), 4), "p50": per_req[len(per_req) // 2],
                                        "p90": per_req[int(0.9 * (len(per_req) - 1))]},
                  "episode_inference_s": {"mean": round(sum(per_ep) / len(per_ep), 4), "p50": per_ep[len(per_ep) // 2]},
                  "episode_tool_wall_ms_mean": round(sum(r["tool_wall_ms"] for r in rows) / len(rows), 4),
                  "episode_sim_latency_ms_mean": round(sum(r["validation"]["sim_latency_ms"] for r in rows) / len(rows), 1)}
    m = json.loads((ROOT / "results/P3_baseline_metrics.json").read_text())
    m["sequential_latency"] = lat
    (ROOT / "results/P3_baseline_metrics.json").write_text(json.dumps(m, indent=2) + "\n")
    run(PY + ["scripts/p3_general_suite.py", "score", f"base={a.run_dir}/base_general.jsonl", f"e2={a.run_dir}/e2_general.jsonl",
              "--out", "results/P3_general_capability.json"])
    bf = bfcl_stats(rd)
    (ROOT / "results/P3_bfcl_multiturn.json").write_text(json.dumps(bf, indent=2) + "\n")
    n = compact_traces(rd, ROOT / "results/P3_execution_traces.jsonl")
    gw = gpu_windows([ROOT / a.pilot_dir, rd])
    (ROOT / "results/P3_gpu_windows.json").write_text(json.dumps(gw, indent=2) + "\n")
    print("traces", n, "bfcl", bf["models"]["base"]["overall"], bf["models"]["e2"]["overall"], bf["paired"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
