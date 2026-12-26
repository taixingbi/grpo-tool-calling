"""Paper 1 final confirmation (D-095): write the method / protocol freeze BEFORE any confirm2 output exists.

  .venv/bin/python paper1-post-training/benchmark/confirm2_freeze.py -> results/PT_confirm2_freeze.json
Refuses to run if any confirm2 output already exists (local, 7B, CPU or Kimi). Records: dataset hash and the registered
exclusion; every frozen method with its checkpoint sha256 (registry, verified on the node), served alias, protocol and output
path; calibration / router thresholds COPIED from D-094 (fitted on N2 dev; never refit); CPU-router thresholds copied from
the D-094 metadata; decoding settings; seed groups; the five primary contrasts and the multiplicity rule; the Kimi budget
rule; sha256 of the analysis code, evaluator, CPU-router code, plan and jobs.
"""
from __future__ import annotations

import glob
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utrb_common as U  # noqa: E402
import utrb_registry as R  # noqa: E402

ROOT = U.ROOT
OUT = ROOT / "results/PT_confirm2_freeze.json"
LOCAL = {"qwen15_base": "n7sft", "sft_orig": "sftconv", "sft_orig_s43": "s43_500", "sft_orig_s44": "s44_500", "grpo_orig": "gC150",
         "grpo_orig_s43": "g43_150", "grpo_orig_s44": "g44_150", "grpo_extended": "gC300", "sft_ctrl": "ctrl248", "sft_hn": "hn248",
         "sft_cur": "cur186", "sft_then_grpo": "gD050", "grpo_filtered": "gD2050", "sft_hn_merged": "n7grpo", "grpo_uni": "uni025",
         "grpo_dyn": "dyn050", "grpo_anc": "anc025"}
CPU = {"random_uniform": "random_uniform", "random_prior": "random_prior", "keyword": "keyword", "bm25": "bm25", "bge_m3": "embedding",
       "supervised_lr": "supervised_lr", "supervised_lr_emb": "supervised_lr_emb"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    existing = [p for p in glob.glob(str(ROOT / "results/pt_runs/confirm2*/**/*.jsonl"), recursive=True)]
    existing += [d for d in glob.glob(str(U.BEDROCK / "*/manifest.json")) if json.load(open(d)).get("split") == "confirm2"]
    if existing:
        raise SystemExit(f"confirm2 outputs already exist; a freeze must precede them: {existing[:3]}")
    if OUT.exists():
        raise SystemExit("freeze already written")
    reg = {m["id"]: m for m in json.load(open(ROOT / "paper1-post-training/benchmark/registry/models.json"))["models"]}
    comp = json.load(open(ROOT / "results/UTRB_comparison.json"))
    _, _, _, _, _, _, held_names = U.registry()
    held_valid = {}
    for m in R.M:
        tr = [t for t in m[5] if t in U.TRAIN]
        g, c = U.tool_sets([p for t in tr for p in U.TRAIN[t]]) if tr else (set(), set())
        held_valid[m[0]] = not bool((g | c) & held_names)
    methods = {}
    for m, alias in LOCAL.items():
        methods[m] = {"kind": "local", "served_alias": alias, "checkpoint": reg[m]["checkpoint"], "sha256": reg[m]["sha256"],
                      "protocol": "joint routing + forced choice (pt_eval --forced)", "forced": True,
                      "output": f"results/pt_runs/confirm2/sealed/c2.{alias}.R_name.confirm2.jsonl", "held_out_family_valid": held_valid[m]}
    methods["qwen7b_base"] = {"kind": "shared7b", "served_alias": "Qwen/Qwen2.5-7B-Instruct", "checkpoint": "shared vLLM service :8000",
                              "protocol": "joint + forced, 8 workers", "forced": True, "held_out_family_valid": True,
                              "output": "results/pt_runs/confirm2_7b/sealed/c2.Qwen2.5-7B-Instruct.R_name.confirm2.jsonl"}
    for m, name in CPU.items():
        meta = json.load(open(ROOT / f"results/pt_runs/utrb_cpu/{name}.meta.json"))
        methods[m] = {"kind": "cpu", "router": name, "tau_n2dev_frozen": meta["tau_n2dev"], "config": meta["config"], "forced": True,
                      "output": f"results/pt_runs/confirm2_cpu/{name}.jsonl", "held_out_family_valid": held_valid.get(m, True)}
    for m, d in comp["derived"].items():
        methods[m] = {"kind": "derived", "detector": d["detector"], "chooser": d["chooser"], "tau_s1_n2dev": d["tau_s1_n2dev"],
                      "held_out_family_valid": held_valid.get(d["detector"], False) and held_valid.get(d["chooser"], False)}
    methods["kimi_k31"] = {"kind": "kimi", "model": "us.moonshotai.kimi-k3.1", "protocol": "joint routing only (R_name prompt / parser)",
                           "held_out_family_valid": None, "budget_rule": "runs only within an amount explicitly approved by the user; "
                           "the dry-run estimate ($25.73) exceeds the $13-15 approved on 2026-12-26, so Kimi waits for a revised approval"}
    files = ["paper1-post-training/benchmark/confirm2_analyze.py", "paper1-post-training/benchmark/utrb_common.py",
             "paper1-post-training/benchmark/utrb_compare.py", "paper1-post-training/eval/pt_eval.py",
             "paper1-post-training/benchmark/utrb_cpu_baselines.py", "paper1-tool-routing/routing/conditions.py",
             "paper1-tool-routing/routing/baselines.py", "scripts/gpu/plans/confirm2_w1.plan", "scripts/gpu/plans/confirm2_w1_jobs.txt"]
    ds = ROOT / "data/processed/pt/n8/confirm2.jsonl"
    fr = {"decision": "D-095", "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "statement": "written before any confirm2 output exists (checked); no method may be added after this freeze",
          "dataset": {"path": "data/processed/pt/n8/confirm2.jsonl", "sha256": sha(ds), "items": 3050, "requests": 610},
          "exclusions": {"pids": ["p034485"], "reason": "TF-IDF 0.842 near-duplicate of an N2 train_hn request (results/PT_N9_confirm2_exclusions.json)",
                         "eligible": "609 requests x 5 K = 3,045 items (primary); all 610 as a sensitivity"},
          "prompt": "R_name (routing/conditions.py SYSTEM_NAME, parse_greedy)", "decoding": {"temperature": 0, "top_p": 1, "seed": 42, "max_tokens_joint": 32,
                                                                                         "max_tokens_forced": 64, "forced": "structured_outputs.choice over candidate names"},
          "methods": methods,
          "seed_groups": {"sft_orig (3 seeds)": ["sft_orig", "sft_orig_s43", "sft_orig_s44"], "grpo_orig (3 seeds)": ["grpo_orig", "grpo_orig_s43", "grpo_orig_s44"]},
          "primary_metric": "joint routing accuracy (correct tool or correct NO_CALL) on the 3,045 eligible items",
          "primary_contrasts": [
              {"name": "C1 original SFT vs base 1.5B", "a": "sft_orig", "b": "qwen15_base"},
              {"name": "C2 calibrated hard-negative SFT vs calibrated original SFT", "a": "cal_sft_hn", "b": "cal_sft_orig"},
              {"name": "C3 best GRPO variant (anchoring; frozen from UTRB-v1, tie with uniform broken by the N7-B registered pair) vs its SFT start",
               "a": "grpo_anc", "b": "sft_hn_merged"},
              {"name": "C4 original SFT vs Qwen 7B", "a": "sft_orig", "b": "qwen7b_base"},
              {"name": "C5 original SFT vs Kimi K3.1", "a": "sft_orig", "b": "kimi_k31"}],
          "multiplicity": "Holm across the primary contrasts at alpha 0.05 (paired request-clustered bootstrap, two-sided). If the user declines the "
                          "revised Kimi budget, C5 is dropped and Holm runs over C1-C4 (registered here, before any output).",
          "secondary": ["forced choice (local models)", "by K", "NO_CALL", "tool tracks", "high density", "held-out family (8 requests; valid only "
                        "where held_out_family_valid)", "all-610 sensitivity", "multi-seed mean / sd"],
          "caveats_registered": ["NO_CALL accuracy reflects the N2 abstention convention (UTRB failure analysis)", "Kimi: joint only, no call scores"],
          "sealed_registries": ["results/pt_runs/confirm2/sealed/SEALED.json", "results/pt_runs/confirm2_7b/sealed/SEALED.json", "results/pt_runs/confirm2_cpu/SEALED.json"],
          "analysis_code_sha256": {f: sha(ROOT / f) for f in files},
          "checkpoint_verification": "sha256 of every local checkpoint is re-verified on gpu-node-1 immediately before the window"}
    OUT.write_text(json.dumps(fr, indent=1) + "\n")
    print(json.dumps({k: fr[k] for k in ("written_utc", "dataset", "exclusions")}, indent=1), len(methods), "methods frozen")


if __name__ == "__main__":
    main()
