"""Paper 1 / PT-R6 (D-078): why GRPO after SFT adds little: reward-signal analysis (CPU, training prompts and dev only).

  python paper1-post-training/eval/pt_r6_reward_signal.py      # -> results/pt_runs/r1/reward_signal.json
Inputs
  probes  results/pt_runs/r{1,2}/probe/<model>.{pool,dev}.jsonl (pt_reward_probe.py: n = 8 samples at T = 1 per prompt,
          the GRPO rollout distribution, unchanged 0/1 reward)
  logs    GRPO train_log.jsonl of C (seed 42, steps 1-300), C seeds 43/44, D, D2 (and Granite runs if present)
Measures per probed checkpoint: share of all-correct / all-wrong / mixed groups; mean group reward variance p(1-p);
by track, label, candidate-set size K and dev hard track; expected informative (mixed) groups per GRPO step
(8 prompts x P(mixed)); always-wrong prompts (0 of 8 correct: candidates for label noise or genuine difficulty).
From the logs: zero-variance groups, reward, KL, entropy and gradient norm over training (10-step means).
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/pt_runs"


def group_stats(rows):
    n = len(rows)
    if not n:
        return None
    p = [r["successes"] / r["n"] for r in rows]
    return {"n": n, "all_correct": round(sum(x == 1 for x in p) / n, 4), "all_wrong": round(sum(x == 0 for x in p) / n, 4),
            "mixed": round(sum(0 < x < 1 for x in p) / n, 4), "mean_success": round(sum(p) / n, 4),
            "mean_group_var": round(sum(x * (1 - x) for x in p) / n, 4)}


def main() -> int:
    out = {"decision": "D-078", "probes": {}, "logs": {}}
    for d in (R / "r1" / "probe", R / "r2" / "probe"):
        for p in sorted(d.glob("*.jsonl")) if d.exists() else []:
            model, kind = p.name.split(".")[0], p.name.split(".")[1]
            rows = [json.loads(l) for l in open(p)]
            rec = {"overall": group_stats(rows), "informative_groups_per_step": round(8 * group_stats(rows)["mixed"], 2)}
            for key in ("track", "label", "k"):
                by = defaultdict(list)
                for r in rows:
                    by[str(r[key])].append(r)
                rec[f"by_{key}"] = {k: group_stats(v) for k, v in sorted(by.items())}
            wrong = [r for r in rows if r["successes"] == 0]
            rec["always_wrong"] = {"n": len(wrong), "by_track": {t: sum(r["track"] == t for r in wrong) for t in sorted({r["track"] for r in wrong})},
                                   "dominant_outcome": {o: sum(r["outcomes"].get(o, 0) for r in wrong) for o in
                                                        ("wrong_tool", "unnecessary_call", "missed_call", "invalid_output")}}
            out["probes"][f"{d.parent.name}:{model}:{kind}"] = rec
    logs = {"C_s42": R / "r1/node_logs/grpoC.train_log.jsonl", "D_s42": R / "r1/node_logs/grpoD.train_log.jsonl",
            "D2_s42": R / "r1/node_logs/grpoD2.train_log.jsonl", "C_s43": R / "r1/node_logs/grpoC_s43.train_log.jsonl",
            "C_s44": R / "r1/node_logs/grpoC_s44.train_log.jsonl", "Cx_s42_301_500": R / "r2/grpoCx.train_log.jsonl",
            "granite_C": R / "r2/node_logs/g_grpo.train_log.jsonl", "granite_D": R / "r2/node_logs/g_grpoD.train_log.jsonl"}
    for name, p in logs.items():
        if not p.exists():
            continue
        L = [json.loads(l) for l in open(p)]
        if name.startswith("Cx"):
            L = [r for r in L if r["step"] > 300]
        win = []
        for s in range(0, len(L), 10):
            w = L[s:s + 10]
            win.append({"steps": f"{w[0]['step']}-{w[-1]['step']}", "zero_var_frac": round(statistics.mean(r["zero_variance_groups"] / r["groups"] for r in w), 4),
                        "reward": round(statistics.mean(r["reward_mean"] for r in w), 4),
                        "reward_tool": round(statistics.mean(r["reward_tool_prompts"] for r in w if r["reward_tool_prompts"] is not None), 4),
                        "reward_nocall": round(statistics.mean(r["reward_nocall_prompts"] for r in w if r["reward_nocall_prompts"] is not None), 4),
                        "kl": round(statistics.mean(r["kl_per_token"] for r in w), 6), "entropy": round(statistics.mean(r["entropy_est"] for r in w), 4),
                        "grad_norm": round(statistics.mean(r["grad_norm"] for r in w), 4), "valid": round(statistics.mean(r["valid_rate"] for r in w), 4),
                        "nocall_out": round(statistics.mean(r["nocall_output_rate"] for r in w), 4), "t_step_s": round(statistics.mean(r["t_step_s"] for r in w), 2)})
        out["logs"][name] = {"steps": len(L), "zero_var_frac_mean": round(statistics.mean(r["zero_variance_groups"] / r["groups"] for r in L), 4),
                             "informative_groups_per_step_mean": round(statistics.mean(r["groups"] - r["zero_variance_groups"] for r in L), 3),
                             "peak_reserved_gb": max((r.get("gpu_max_reserved_gb") or 0) for r in L), "windows": win}
    (R / "r1/reward_signal.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out["probes"].items():
        o = v["overall"]
        print(f"{k:28s} allC {o['all_correct']:.3f} allW {o['all_wrong']:.3f} mixed {o['mixed']:.3f} succ {o['mean_success']:.3f} info/step {v['informative_groups_per_step']}")
    for k, v in out["logs"].items():
        print(f"log {k:16s} steps {v['steps']} zero-var {v['zero_var_frac_mean']:.3f} informative/step {v['informative_groups_per_step_mean']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
