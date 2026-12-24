"""Execution-grounded multi-turn GRPO with LoRA (runs on gpu-node-1 in .venv-gpu).

Per optimizer step:
  1. pick `tasks_per_step` training tasks (curriculum schedule) and start G episodes each, every one
     with its own ToolEnv;
  2. roll out all episodes synchronously: batched sampling (HF generate, T=1, top_p=1, top_k off) of one
     assistant turn per round for every unfinished episode; tool calls are executed in the episode's
     environment and the real observations appended (src/training/grpo/episode.py);
  3. reward = R3 on the validated episode (src/rewards/grpo_reward.py); advantage = reward minus the
     group mean (D-044);
  4. lp_old (policy, no grad), lp_ref (adapter disabled = the starting checkpoint, no grad);
  5. one pass of the clipped GRPO objective with k3 KL over policy tokens only; gradient clipping; AdamW.
Usage:
  python -m src.training.grpo_train --config configs/grpo.yaml --init base|PATH --pool POOL.jsonl --out DIR
         [--steps N] [--save-every K] [--cpu-test]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import yaml  # noqa: E402

from src.environment.env import EnvConfig, TaskStore  # noqa: E402
from src.rewards.grpo_reward import advantages, reward  # noqa: E402
from src.training.grpo.episode import EpisodeBuilder, run_rollouts  # noqa: E402
from src.training.grpo.loss import episode_loss, seq_logprobs  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
STAGES = [  # curriculum (P4-B): single step -> semantic args -> two dependent calls -> recovery -> longer chains
    ["A1_service_status", "A2_incident_lookup", "D1_notes_vs_kb", "D2_metrics_vs_logs", "H1_cheap_vs_expensive", "E1_direct_answer", "E2_no_suitable_tool"],
    ["B1_unit_conversion", "B2_arithmetic", "B3_relative_date_event", "B4_metric_entity_resolution", "B5_email_filter_extraction",
     "F1_default_params", "F2_required_missing", "F3_optional_missing"],
    ["C1_search_then_get", "C3_retrieve_then_update", "H2_redundant_avoidance", "G2_invalid_arg_recovery", "G3_missing_record"],
    ["G1_transient_retry", "G6_timeout_retry", "G5_permanent_failure"],
    ["C2_retrieve_then_calculate"],
]


TARGET_FAMILIES = ("C1_search_then_get", "C2_retrieve_then_calculate", "G1_transient_retry", "G6_timeout_retry")


def schedule(step: int, n_steps: int, n_tasks: int, pool_by_family: dict, rng: random.Random, curriculum: bool,
             stages: list | None = None):
    STAGES_ = stages or STAGES
    fams = [f for st in STAGES_ for f in st if f in pool_by_family]
    if not curriculum:
        return [rng.choice(pool_by_family[rng.choice(fams)])["task_id"] for _ in range(n_tasks)], 0
    stage = min(len(STAGES_) - 1, (step - 1) * len(STAGES_) // n_steps)
    cur = [f for f in STAGES_[stage] if f in pool_by_family]
    seen = [f for st in STAGES_[: stage + 1] for f in st if f in pool_by_family]
    out = []
    for k in range(n_tasks):  # half from the current stage, half replayed from all stages so far
        fam = rng.choice(cur) if k % 2 == 0 else rng.choice(seen)
        out.append(rng.choice(pool_by_family[fam])["task_id"])
    return out, stage + 1


def make_generate(model, tok, max_new_tokens, device, chunk=32):
    eot = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    pad = tok.convert_tokens_to_ids("<|endoftext|>")

    @torch.no_grad()
    def generate(batch_ids):
        outs = []
        for i in range(0, len(batch_ids), chunk):
            part = batch_ids[i:i + chunk]
            L = max(len(x) for x in part)
            ids = torch.full((len(part), L), pad, dtype=torch.long)
            att = torch.zeros((len(part), L), dtype=torch.long)
            for j, x in enumerate(part):  # left padding
                ids[j, L - len(x):] = torch.tensor(x)
                att[j, L - len(x):] = 1
            g = model.generate(input_ids=ids.to(device), attention_mask=att.to(device), do_sample=True, temperature=1.0,
                               top_p=1.0, top_k=0, repetition_penalty=1.0, max_new_tokens=max_new_tokens,
                               eos_token_id=eot, pad_token_id=pad, use_cache=True)
            for row in g[:, L:].tolist():
                cut = next((k + 1 for k, t in enumerate(row) if t in eot), len(row))
                outs.append(row[:cut])  # keep the end-of-turn token the policy sampled
        return outs
    return generate


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/grpo.yaml")
    ap.add_argument("--init", required=True, help="'base' or a local merged checkpoint dir (E2, E2+ExecSFT)")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--cpu-test", action="store_true", help="tiny random model on CPU (pipeline test only)")
    ap.add_argument("--lr", type=float, default=None, help="override the config learning rate (P4-E smoke KL rule, D-052)")
    ap.add_argument("--stop-if-no-target-success-by", type=int, default=0,
                    help="P4-E stop rule: end the run (saving the adapter) if no rollout of the target families "
                         "(C1/C2/G1/G6) has succeeded by this step; 0 = off")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.lr:
        cfg["learning_rate"] = a.lr
    RK = cfg.get("reward", "R3")  # reward configuration used for advantages (R3 in Phase 4; R4 in Phase 4-E)
    assert RK in ("R1", "R2", "R3", "R4"), RK
    steps = a.steps or cfg["max_steps"]
    save_every = a.save_every or cfg.get("save_every", 10)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cuda = torch.cuda.is_available() and not a.cpu_test
    device = torch.device("cuda" if cuda else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION) if not a.cpu_test else \
        AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    t0 = time.time()
    if a.cpu_test:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        mc = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=16384, tie_word_embeddings=True)
        model = Qwen2ForCausalLM(mc)
        init_desc = "tiny-random"
    else:
        kw = {"pretrained_model_name_or_path": MODEL, "revision": REVISION} if a.init == "base" else {"pretrained_model_name_or_path": a.init}
        model = AutoModelForCausalLM.from_pretrained(**kw, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        init_desc = a.init
        if a.init != "base" and (Path(a.init) / "model.safetensors").exists():
            init_desc += " sha256=" + hashlib.sha256((Path(a.init) / "model.safetensors").read_bytes()).hexdigest()
    model.to(device)
    lcfg = LoraConfig(r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0,  # 0: train/eval forwards identical
                      target_modules=cfg["lora_target_modules"], bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    clm = model.get_base_model()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=0.0, betas=(0.9, 0.99))
    pool = [json.loads(l) for l in open(a.pool)]
    store = TaskStore(pool)
    by_fam = {}
    for t in pool:
        by_fam.setdefault(t["family"], []).append(t)
    env_cfg = EnvConfig(max_turns=cfg["max_turns"], max_tool_calls=cfg["max_tool_calls"], max_prompt_tokens=cfg["max_prompt_tokens"])
    builder = EpisodeBuilder(store, tok, env_cfg, max_new_tokens=cfg["max_new_tokens"])
    gen = make_generate(model, tok, cfg["max_new_tokens"], device, chunk=cfg.get("gen_chunk", 32))
    rng = random.Random(cfg["seed"])
    G, n_tasks = cfg["group_size"], cfg["tasks_per_step"]
    load_s = time.time() - t0
    log = open(out / "train_log.jsonl", "a")
    eplog = open(out / "episodes.jsonl", "a")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    target_seen, target_succ, stopped = {}, {}, None
    for step in range(1, steps + 1):
        ts = time.time()
        tids, stage = schedule(step, steps, n_tasks, by_fam, rng, cfg.get("curriculum", True), cfg.get("stages"))
        torch.manual_seed(cfg["seed"] * 1000 + step)
        model.eval()
        eps = run_rollouts(builder, [(t, g) for t in tids for g in range(G)], gen)
        t_roll = time.time() - ts
        rw = []
        for e in eps:
            v = e.env.validate_task()
            rw.append((v, reward(store[e.task_id], v, e.env.get_execution_trace(), e.env.final_answer)))
        adv = []
        for k in range(0, len(eps), G):
            adv += advantages([r[RK] for _, r in rw[k:k + G]], mode=cfg.get("advantage", "center"))
        n_tok = sum(e.n_policy_tokens for e in eps)
        # old-policy and reference log-probs (no grad)
        t1 = time.time()
        lp_old, lp_ref = [], []
        with torch.no_grad():
            for e in eps:
                lp_old.append(seq_logprobs(clm, e.ids, e.mask, device))
                with model.disable_adapter():
                    lp_ref.append(seq_logprobs(clm, e.ids, e.mask, device))
        t_ref = time.time() - t1
        model.train()
        opt.zero_grad(set_to_none=True)
        t2 = time.time()
        kl_sum = clipped = 0.0
        ratio_dev = dev_sum = 0.0
        loss_total = 0.0
        for e, lo, lr_, A in zip(eps, lp_old, lp_ref, adv):
            if e.n_policy_tokens == 0:
                continue
            lp = seq_logprobs(clm, e.ids, e.mask, device)
            d = (lp.detach() - lo).abs()
            ratio_dev = max(ratio_dev, d.max().item())
            dev_sum += d.sum().item()
            # One optimisation pass per batch (on-policy): the old policy IS the current policy, so its
            # log-prob is this forward detached (ratio exactly 1). The separate no-grad pass `lo` differs
            # only by bf16 kernel numerics (grad vs no-grad SDPA path) and is kept as a diagnostic (D-046).
            loss, st = episode_loss(lp, lp.detach(), lr_, A, n_tok, cfg["clip_eps"], cfg["kl_beta"])
            loss.backward()
            loss_total += loss.item()
            kl_sum += st["kl_sum"]
            clipped += st["clipped"]
        gnorm = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"]).item()
        opt.step()
        t_train = time.time() - t2
        succ = [r["success"] for _, r in rw]
        groups = [[r[RK] for _, r in rw[k:k + G]] for k in range(0, len(eps), G)]
        rec = {"step": step, "stage": stage, "tasks": tids, "episodes": len(eps), "policy_tokens": n_tok,
               "success": round(sum(succ) / len(succ), 4), "R1": round(sum(r["R1"] for _, r in rw) / len(rw), 4),
               "R3": round(sum(r["R3"] for _, r in rw) / len(rw), 4), "reward_key": RK,
               "R": round(sum(r[RK] for _, r in rw) / len(rw), 4),
               "invented_optional_calls": sum(len(r.get("invented_optional", [])) for _, r in rw),
               "id_copy_episodes": sum(bool(r.get("copied_ids")) for _, r in rw),
               "zero_variance_groups": sum(max(g) - min(g) < 1e-9 for g in groups), "groups": len(groups),
               "refusals": sum(r["penalties"]["incorrect_refusal"] > 0 for _, r in rw),
               "loss": round(loss_total, 6), "kl_per_token": round(kl_sum / max(1, n_tok), 6),
               "clip_frac": round(clipped / max(1, n_tok), 4), "grad_norm": round(gnorm, 4),
               "max_abs_ratio_logdev": ratio_dev, "mean_abs_ratio_logdev": round(dev_sum / max(1, n_tok), 6), "terminations": {},
               "t_rollout_s": round(t_roll, 1), "t_ref_s": round(t_ref, 1), "t_train_s": round(t_train, 1),
               "t_step_s": round(time.time() - ts, 1), "max_len": max(len(e.ids) for e in eps),
               "gpu_max_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
               "gpu_max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2) if cuda else None}
        for e in eps:
            rec["terminations"][e.reason] = rec["terminations"].get(e.reason, 0) + 1
        assert math.isfinite(rec["loss"]) and math.isfinite(gnorm), rec
        log.write(json.dumps(rec) + "\n")
        log.flush()
        for e, (v, r), A in zip(eps, rw, adv):
            eplog.write(json.dumps({"step": step, "task_id": e.task_id, "sample": e.sample, "success": r["success"], "R3": r["R3"], "R": r[RK],
                                    "progress": r["progress"], "adv": round(A, 4), "reason": e.reason, "n_turns": len(e.turns),
                                    "policy_tokens": e.n_policy_tokens, "trace": [(s["tool"], s["status"]) for s in e.env.get_execution_trace()],
                                    "final": (e.env.final_answer or "")[:300]}) + "\n")
        eplog.flush()
        print(json.dumps({k: rec[k] for k in ("step", "stage", "success", "R3", "zero_variance_groups", "kl_per_token", "grad_norm",
                                              "t_step_s", "gpu_max_reserved_gb")}), flush=True)
        for e, (v, r) in zip(eps, rw):
            fam_ = e.task_id.split(".")[0]
            if fam_ in TARGET_FAMILIES:
                target_seen[fam_] = target_seen.get(fam_, 0) + 1
                target_succ[fam_] = target_succ.get(fam_, 0) + r["success"]
        stop_now = bool(a.stop_if_no_target_success_by and step >= a.stop_if_no_target_success_by
                        and sum(target_seen.values()) > 0 and sum(target_succ.values()) == 0)
        if step % save_every == 0 or step == steps or stop_now:
            d = out / f"step{step:03d}"
            model.save_pretrained(str(d))
            (d / "init.txt").write_text(init_desc + "\n")
        if stop_now:
            stopped = {"step": step, "reason": "no successful target-family rollout", "target_rollouts": dict(target_seen)}
            print(json.dumps({"stopped": stopped}), flush=True)
            break
    summary = {"init": init_desc, "config": cfg, "steps": steps, "load_s": round(load_s, 1), "pool": a.pool,
               "pool_sha256": hashlib.sha256(open(a.pool, "rb").read()).hexdigest(), "cuda": cuda,
               "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
               "gpu_max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2) if cuda else None,
               "trainable_params": sum(p.numel() for p in params), "reward_key": RK,
               "target_family_rollouts": target_seen, "target_family_successes": target_succ, "stopped_early": stopped}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
