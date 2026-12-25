"""Paper 1 / PT-R2, PT-R3 (D-078): training-compute accounting for every run of both cycles (CPU; logs only, no weights).

  python paper1-post-training/eval/pt_r_compute.py      # -> results/pt_runs/r1/training_compute.json
Fetches run summaries and GRPO train logs from gpu-node-1 and reads the window GPU CSVs copied by the driver.
Per run: training wall time (excluding model loading and evaluation), optimizer steps, examples / prompts, tokens
processed (SFT: prompt + completion tokens of every example; GRPO: rollout sequences, each processed by generation, the
reference forward and the policy forward/backward), generated rollout tokens, peak reserved memory, GPU-job statistics.
Per checkpoint: cumulative GPU seconds (SFT: linear in steps; GRPO: cumulative logged step time incl. rollout generation)
and cumulative tokens, so accuracy can be plotted against GPU hours, optimizer steps and tokens.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/pt_runs"
NODE = "~/grpo-tool-calling"
CACHE = R / "r1/node_logs"
SFT = {"sft_s42": ("local", R / "w1/node_logs/sft_run_summary.json", "w1/pt_w1_sft"),
       "sft_s43": ("ckpt/pt/r/sft_s43/run_summary.json", None, "r1/pt_r1_sft43"),
       "sft_s44": ("ckpt/pt/r/sft_s44/run_summary.json", None, "r1/pt_r1_sft44"),
       "sftP1200": ("ckpt/pt/r/sftP1200/run_summary.json", None, "r1/pt_r1_sftP1200"),
       "sftP2400": ("ckpt/pt/r/sftP2400/run_summary.json", None, "r1/pt_r1_sftP2400"),
       "granite_sft": ("ckpt/pt/r/g_sft/run_summary.json", None, "r2/pt_r2_gsft")}
GRPO = {"grpoC_s42": ("local", R / "r1/node_logs/grpoC.train_log.jsonl", "w1/pt_w1_grpoC"),
        "grpoC_s43": ("ckpt/pt/r/grpoC_s43/train_log.jsonl", None, "r1/pt_r1_grpo43"),
        "grpoC_s44": ("ckpt/pt/r/grpoC_s44/train_log.jsonl", None, "r1/pt_r1_grpo44"),
        "grpoD_s42": ("local", R / "r1/node_logs/grpoD.train_log.jsonl", "w1/pt_w1_grpoD"),
        "grpoD2_s42": ("local", R / "r1/node_logs/grpoD2.train_log.jsonl", None),
        "grpoCx_s42": ("ckpt/pt/r/grpoCx/train_log.jsonl", None, "r2/pt_r2_qext400"),
        "granite_grpo": ("ckpt/pt/r/g_grpo/train_log.jsonl", None, "r2/pt_r2_ggrpo"),
        "granite_grpoD": ("ckpt/pt/r/g_grpoD/train_log.jsonl", None, "r2/pt_r2_ggrpoD")}
MEAN_PROMPT = json.loads((ROOT / "data/manifests/derived/pt_train_inputs.json").read_text())["R_name"]["mean_len"]


def fetch(name, src):
    dst = CACHE / (name + (".train_log.jsonl" if src.endswith(".jsonl") else ".run_summary.json"))
    if not dst.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        subprocess.run(["scp", "-q", f"gpu-node-1:{NODE}/{src}", str(dst)], stdin=subprocess.DEVNULL, capture_output=True)
    return dst if dst.exists() else None


def gpu_stats(stem):
    p = R / f"{stem}.gpu.csv" if stem else None
    if not p or not p.exists():
        return None
    mem, ut, tc = [], [], []
    for r in csv.reader(open(p)):
        try:
            mem.append(float(r[1].split()[0]))
            ut.append(float(r[2].split()[0]))
            if len(r) > 4:
                tc.append(float(r[4]))
        except (ValueError, IndexError):
            pass
    wall = (R / f"{stem}.wall_s")
    return {"job_wall_s": int(wall.read_text()) if wall.exists() else None, "peak_mem_gb": round(max(mem) / 1024, 2) if mem else None,
            "mean_util": round(sum(ut) / len(ut), 1) if ut else None, "max_temp_c": max(tc) if tc else None}


def main() -> int:
    out = {"decision": "D-078", "sft": {}, "grpo": {}}
    for name, (src, local, stem) in SFT.items():
        p = local if src == "local" else fetch(name, src)
        if not p:
            continue
        s = json.loads(Path(p).read_text())
        steps = s["config"]["max_steps"]
        eff = s["config"]["per_device_train_batch_size"] * s["config"]["gradient_accumulation_steps"]
        tok_ex = s.get("train_tokens_epoch")
        if tok_ex is None:
            man = json.loads((ROOT / "data/manifests/derived/pt_r_inputs.json").read_text())
            key = {"sftP1200": ("P1200",), "sftP2400": ("P2400",), "granite_sft": ("granite", "sft")}.get(name)
            if key:
                m = man
                for k in key:
                    m = m[k]
                tok_ex = m["tokens_total"]
            else:
                tok_ex = json.loads((ROOT / "data/manifests/derived/pt_train_inputs.json").read_text())["R_name"]["sft_tokens_total"]
        per_ex = tok_ex / s["train_rows"]
        ck = sorted({e["step"] for e in s.get("eval_log", [])} | {steps})
        out["sft"][name] = {"model": s["model"], "seed": s["config"]["seed"], "train_s": s["train_s"], "s_per_step": s["s_per_step"], "steps": steps,
                            "effective_batch": eff, "per_device_batch": s["config"]["per_device_train_batch_size"], "examples": steps * eff,
                            "tokens_processed": round(steps * eff * per_ex), "peak_reserved_gb": s["gpu_max_reserved_gb"],
                            "grad_norm_max": s["grad_norm"]["max"], "nonfinite": s["grad_norm"]["any_nonfinite"],
                            "train_loss_mean": s["train_loss_mean"],
                            "eval_loss": [{"step": e["step"], "loss": e.get("eval_val_dev_loss")} for e in s.get("eval_log", [])],
                            "checkpoints": {str(c): {"gpu_s": round(s["train_s"] * c / steps, 1), "tokens": round(c * eff * per_ex), "examples": c * eff} for c in ck},
                            "job": gpu_stats(stem)}
    for name, (src, local, stem) in GRPO.items():
        p = local if src == "local" else fetch(name, src)
        if not p:
            continue
        L = [json.loads(l) for l in open(p)]
        if name == "grpoCx_s42":
            L = [r for r in L if r["step"] > 300]
        if not L:
            continue
        cum, tok, gen, roll, ck = 0.0, 0, 0, 0, {}
        for r in L:
            cum += r["t_step_s"]
            n_roll = r["groups"] * 8
            gen += r["completion_tokens"]
            tok += round(n_roll * MEAN_PROMPT) + r["completion_tokens"]
            roll += n_roll
            if r["step"] % 50 == 0:
                ck[str(r["step"])] = {"gpu_s": round(cum, 1), "tokens_approx": tok, "rollouts": roll, "prompts": r["step"] * r["groups"]}
        out["grpo"][name] = {"steps": len(L), "first_step": L[0]["step"], "last_step": L[-1]["step"], "train_s": round(cum, 1),
                             "s_per_step": round(cum / len(L), 2),
                             "t_rollout_share": round(sum(r["t_rollout_s"] for r in L) / cum, 3),
                             "t_ref_share": round(sum(r["t_ref_s"] for r in L) / cum, 3), "t_train_share": round(sum(r["t_train_s"] for r in L) / cum, 3),
                             "rollouts": roll, "generated_tokens": gen, "tokens_processed_approx": tok,
                             "peak_reserved_gb": max((r.get("gpu_max_reserved_gb") or 0) for r in L),
                             "grad_norm_max": max(r["grad_norm"] for r in L), "valid_rate_min": min(r["valid_rate"] for r in L),
                             "checkpoints": ck, "job": gpu_stats(stem)}
    (R / "r1/training_compute.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in {**out["sft"], **out["grpo"]}.items():
        print(f"{k:14s} train_s {v['train_s']:8.1f}  s/step {v['s_per_step']}  peak {v['peak_reserved_gb']} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
