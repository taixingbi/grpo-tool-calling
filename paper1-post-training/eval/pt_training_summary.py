"""Paper 1 / PT: collect training logs from gpu-node-1 after the window and summarise them (no model outputs).

  python paper1-post-training/eval/pt_training_summary.py   -> results/pt_runs/w1/training_summary.json
Fetches ckpt/pt/{sft/run_summary.json, grpoC/*, grpoD/*} (logs only, never weights) and uses the window's
runs/pt_w1_*.gpu.csv (timestamp, memory MiB, utilisation %, power W[, temperature C]) already copied by the driver.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "results/pt_runs/w1"
NODE = "~/grpo-tool-calling"


def fetch(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.run(["scp", "-q", f"gpu-node-1:{NODE}/{src}", str(dst)], stdin=subprocess.DEVNULL).returncode == 0


def gpu_stats(p):
    if not p.exists():
        return None
    mem, ut, pw, tc = [], [], [], []
    for r in csv.reader(open(p)):
        try:
            mem.append(float(r[1].split()[0]))
            ut.append(float(r[2].split()[0]))
            pw.append(float(r[3].split()[0]))
            if len(r) > 4:
                tc.append(float(r[4].split()[0]))
        except (ValueError, IndexError):
            continue
    if not mem:
        return None
    return {"samples_s": len(mem), "max_mem_mib": max(mem), "mean_util_pct": round(sum(ut) / len(ut), 1),
            "energy_wh": round(sum(pw) / 3600, 1), "max_temp_c": max(tc) if tc else None,
            "mean_temp_c": round(sum(tc) / len(tc), 1) if tc else None}


def grpo(d):
    log = [json.loads(l) for l in open(d / "train_log.jsonl")] if (d / "train_log.jsonl").exists() else []
    summ = json.loads((d / "run_summary.json").read_text()) if (d / "run_summary.json").exists() else {}
    if not log:
        return {"status": "missing"}
    def m(k, part):
        v = [r[k] for r in part if r.get(k) is not None]
        return round(sum(v) / len(v), 4) if v else None
    first, last = log[:10], log[-10:]
    keys = ("reward_mean", "reward_tool_prompts", "reward_nocall_prompts", "zero_variance_groups", "valid_rate", "nocall_output_rate",
            "kl_per_token", "entropy_est", "grad_norm", "mean_completion_len", "t_step_s")
    return {"steps_done": len(log), "first10": {k: m(k, first) for k in keys}, "last10": {k: m(k, last) for k in keys},
            "per_step": [{k: r[k] for k in ("step",) + keys} for r in log],
            "max_gpu_reserved_gb": max((r["gpu_max_reserved_gb"] or 0) for r in log),
            "train_wall_s": summ.get("train_wall_s"), "rollouts": summ.get("rollouts"), "tokens_processed": summ.get("tokens_processed"),
            "stopped_early": summ.get("stopped_early"), "init": summ.get("init")}


def main() -> int:
    tmp = W / "node_logs"
    fetch("ckpt/pt/sft/run_summary.json", tmp / "sft_run_summary.json")
    for arm in ("grpoC", "grpoD", "grpoD2"):
        fetch(f"ckpt/pt/{arm}/train_log.jsonl", tmp / arm / "train_log.jsonl")
        fetch(f"ckpt/pt/{arm}/run_summary.json", tmp / arm / "run_summary.json")
    fetch("ckpt/pt/sft_sel_merged/merge_info.json", tmp / "merge_info.json")
    out = {}
    p = tmp / "sft_run_summary.json"
    if p.exists():
        s = json.loads(p.read_text())
        out["sft"] = {k: s.get(k) for k in ("train_s", "s_per_step", "train_loss_mean", "first_losses", "last_losses", "grad_norm",
                                             "gpu_max_reserved_gb", "samples_seen", "epochs", "trainable_params", "train_rows", "reload_check",
                                             "train_content_sha256", "adapter_sha256")}
        out["sft"]["eval_loss"] = [{"step": h.get("step"), **{k: v for k, v in h.items() if k.startswith("eval_") and k.endswith("loss")}}
                                   for h in s.get("eval_log", [])]
        out["sft"]["optimizer_steps"] = s.get("config", {}).get("max_steps")
        man = json.loads((ROOT / "data/manifests/derived/pt_train_inputs.json").read_text())
        rep = (W / "sel_rep.txt").read_text().strip() if (W / "sel_rep.txt").exists() else None
        if rep:
            out["sft"]["train_tokens_epoch"] = man[rep]["sft_tokens_total"]
            out["sft"]["supervised_tokens_epoch"] = man[rep]["sft_supervised_tokens"]
    for arm in ("grpoC", "grpoD", "grpoD2"):
        out[arm] = grpo(tmp / arm)
    pf = ROOT / "data/processed/pt/grpo_R_name_D2.jsonl.stats.json"
    if pf.exists():
        out["grpoD2"]["filtered_pool"] = json.loads(pf.read_text())
    if (tmp / "merge_info.json").exists():
        out["sft_selected_merge"] = json.loads((tmp / "merge_info.json").read_text())
    out["gpu"] = {p.name.replace(".gpu.csv", ""): gpu_stats(p) for p in sorted(list(W.glob("pt_w1_*.gpu.csv")) + list(W.glob("pt_w2_*.gpu.csv")))}
    out["job_wall_s"] = {p.name.replace(".wall_s", ""): float(p.read_text().strip() or 0) for p in sorted(list(W.glob("pt_w1_*.wall_s")) + list((W.parent / "w2").glob("pt_w2_*.wall_s")))}
    (W / "training_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: (v if k in ("job_wall_s", "gpu") else "ok") for k, v in out.items()}, indent=0)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
