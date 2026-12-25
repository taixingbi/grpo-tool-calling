"""Paper 1 / PT-E: single-decision routing GRPO with LoRA (runs on gpu-node-1, .venv-gpu).

  python paper1-post-training/train/grpo_routing.py --config paper1-post-training/configs/pt_grpo.yaml \
      --init base|MERGED_DIR --pool data/processed/pt/grpo_R_id.jsonl --out ckpt/pt/grpoC [--resume] [--cpu-test]
Per optimizer step:
  1. draw `prompts_per_step` prompts from the pool (seeded); G samples each (HF generate, T = 1, top_p = 1, top_k off);
  2. reward = 1 if the parsed decision is correct (correct NO_CALL or correct Tool ID), else 0 (wrong tool, unnecessary or
     missed call, invalid output). Correct NO_CALL and correct Tool ID are rewarded equally. No other reward terms;
  3. advantage = reward - group mean (no std division; as in the Phase 4 trainer, D-044);
  4. clipped GRPO objective with k3 KL to the starting checkpoint (adapter disabled), token mean over the batch,
     one on-policy pass (src/training/grpo/loss.py); gradient clipping; AdamW.
Monitoring per step (train_log.jsonl): reward mean / variance, class rewards (tool vs NO_CALL prompts), zero-variance groups,
valid-output rate, NO_CALL output rate, KL per token, entropy estimate (mean sampled-token NLL), gradient norm, clip
fraction, GPU memory, timings. N4-G (D-087) adds group-type counts (all-correct / all-wrong / mixed; drawn, pre-anchor and
trained, by prompt label), non-zero advantages, within-group reward variance and learning signal per GPU-minute; and
--gen-chunk / --preflight (memory only: rollouts, rewards, advantages and the objective are unchanged). Checkpoints every `save_every` steps: LoRA adapter + optimizer + RNG state (--resume).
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
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))

import torch  # noqa: E402
import yaml  # noqa: E402

from routing import conditions as C  # noqa: E402
from routing.core import NO_CALL, outcome  # noqa: E402
from src.training.grpo.loss import episode_loss, seq_logprobs  # noqa: E402

sys.path.insert(0, str(ROOT / "paper1-post-training/train"))
from pt_make_sft import target as TARGET  # noqa: E402  (gold completion text for label anchoring)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def reward_of(text, ex):
    pred = C.parse_greedy(text, ex, ex["cond"])
    o = outcome(pred, ex)
    return (1.0 if o in ("correct_tool", "correct_no_call") else 0.0), pred, o


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=0, help="save and stop after this wall time (0 = off)")
    ap.add_argument("--cpu-test", action="store_true", help="tiny random model on CPU (pipeline test only)")
    # PT-R2 / PT-R5 (D-078): replication seeds and a second model family. Defaults reproduce the frozen seed-42 Qwen run exactly.
    ap.add_argument("--seed", type=int, default=None, help="override the config seed; also seeds the LoRA initialisation")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--eot", default="<|im_end|>,<|endoftext|>", help="end-of-turn tokens (first = pad unless --pad)")
    ap.add_argument("--pad", default="<|endoftext|>")
    # N4-G (D-087): memory-only options. --gen-chunk overrides the config's generation chunk (how many rollouts are generated
    # in one HF generate call); it does not change the rollouts per step, the group size or the objective.
    # --preflight runs one full step (rollouts, reference pass, backward, optimizer step) on the P * dyn_oversample prompts
    # with the longest token length (K = 100), writes the peak memory to the given JSON file and exits without saving.
    ap.add_argument("--gen-chunk", type=int, default=None)
    ap.add_argument("--preflight", default=None, metavar="JSON")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.gen_chunk is not None:
        cfg["gen_chunk"] = a.gen_chunk
    steps = a.steps or cfg["max_steps"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cuda = torch.cuda.is_available() and not a.cpu_test
    device = torch.device("cuda" if cuda else "cpu")
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer")) if a.cpu_test else \
        AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    t0 = time.time()
    if a.cpu_test:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                                             tie_word_embeddings=True))
        init_desc = "tiny-random"
    else:
        kw = {"pretrained_model_name_or_path": a.model, "revision": a.revision} if a.init == "base" else {"pretrained_model_name_or_path": a.init}
        model = AutoModelForCausalLM.from_pretrained(**kw, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        init_desc = a.init
        if a.init != "base" and (Path(a.init) / "model.safetensors").exists():
            init_desc += " sha256=" + hashlib.sha256((Path(a.init) / "model.safetensors").read_bytes()).hexdigest()
    model.to(device)
    lcfg = LoraConfig(r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0,
                      target_modules=cfg["lora_target_modules"], bias="none", task_type="CAUSAL_LM")
    start = 1
    ckpts = sorted(out.glob("step*/adapter_model.safetensors"), key=lambda q: int(q.parent.name[4:])) if a.resume else []
    if ckpts:
        last = ckpts[-1].parent
        model = PeftModel.from_pretrained(model, str(last), is_trainable=True)
        start = int(last.name[4:]) + 1
    else:
        if a.seed is not None:
            torch.manual_seed(a.seed)                   # seeded LoRA-A initialisation (replication seeds)
        model = get_peft_model(model, lcfg)
    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    clm = model.get_base_model()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=0.0, betas=(0.9, 0.99))
    if ckpts and (last / "optimizer.pt").exists():
        opt.load_state_dict(torch.load(last / "optimizer.pt", map_location=device))
    pool = [json.loads(l) for l in open(a.pool)]
    rng = random.Random(cfg["seed"])
    order = list(range(len(pool)))
    rng.shuffle(order)                                  # epoch order fixed by the seed; resume continues the same order
    P, G = cfg["prompts_per_step"], cfg["group_size"]
    if a.preflight:   # worst case for memory: the longest prompts of the pool, one step only
        lens = [len(tok(ex["prompt"], add_special_tokens=False)["input_ids"]) for ex in pool]
        order = sorted(range(len(pool)), key=lambda i: -lens[i])
        steps, start = 1, 1
    eot = [tok.convert_tokens_to_ids(t) for t in a.eot.split(",")]
    pad = tok.convert_tokens_to_ids(a.pad)
    assert all(isinstance(t, int) and t >= 0 for t in eot + [pad]), (a.eot, a.pad)
    log = open(out / "train_log.jsonl", "a")
    load_s = time.time() - t0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    tw = time.time()
    tokens_total = rollouts_total = 0
    sig = {"mixed_groups": 0, "nonzero_adv": 0, "gpu_min": 0.0, "drawn_mixed": 0, "drawn_groups": 0}

    def gtypes(gs, prefix):   # group-type counts for a list of groups (each a list of episodes)
        d = {f"{prefix}all_correct": 0, f"{prefix}all_wrong": 0, f"{prefix}mixed": 0}
        for lab in ("tool", "no_call"):
            d.update({f"{prefix}{lab}_all_correct": 0, f"{prefix}{lab}_all_wrong": 0, f"{prefix}{lab}_mixed": 0})
        for g in gs:
            rr = [e["r"] for e in g]
            t = "mixed" if max(rr) != min(rr) else ("all_correct" if rr[0] == 1.0 else "all_wrong")
            d[f"{prefix}{t}"] += 1
            d[f"{prefix}{g[0]['ex']['label']}_{t}"] += 1
        return d
    stopped = None
    for step in range(start, steps + 1):
        ts = time.time()
        # N4 (D-085): dyn_oversample > 1 draws P * dyn_oversample prompts and trains on P groups, preferring groups with
        # reward variance (dynamic sampling, DAPO / Reinforce-Rej style); 1 = the original uniform sampling (unchanged)
        OS = int(cfg.get("dyn_oversample", 1))
        idx = [order[((step - 1) * P * OS + j) % len(order)] for j in range(P * OS)]
        exs = [pool[i] for i in idx]
        prompts = [tok(ex["prompt"], add_special_tokens=False)["input_ids"] for ex in exs]
        torch.manual_seed(cfg["seed"] * 1000 + step)
        model.eval()
        batch = [p for p in prompts for _ in range(G)]
        comps = []
        with torch.no_grad():
            for i in range(0, len(batch), cfg.get("gen_chunk", 64)):
                part = batch[i:i + cfg.get("gen_chunk", 64)]
                L = max(map(len, part))
                ids = torch.full((len(part), L), pad, dtype=torch.long)
                att = torch.zeros((len(part), L), dtype=torch.long)
                for j, x in enumerate(part):
                    ids[j, L - len(x):] = torch.tensor(x)
                    att[j, L - len(x):] = 1
                g = model.generate(input_ids=ids.to(device), attention_mask=att.to(device), do_sample=True, temperature=1.0, top_p=1.0,
                                   top_k=0, max_new_tokens=cfg["max_new_tokens"], eos_token_id=eot, pad_token_id=pad, use_cache=True)
                for row in g[:, L:].tolist():
                    cut = next((k + 1 for k, t in enumerate(row) if t in eot), len(row))
                    comps.append(row[:cut])
        t_roll = time.time() - ts
        eps = []
        for k, c in enumerate(comps):
            ex = exs[k // G]
            r, pred, o = reward_of(tok.decode(c, skip_special_tokens=True), ex)
            eps.append({"ids": prompts[k // G] + c, "mask": [0] * len(prompts[k // G]) + [1] * len(c), "r": r, "pred": pred, "o": o, "ex": ex, "n": len(c)})
        n_drawn_groups = len(eps) // G
        gt_drawn = gtypes([eps[k:k + G] for k in range(0, len(eps), G)], "drawn_")
        info_drawn = sum(max(e["r"] for e in eps[k:k + G]) != min(e["r"] for e in eps[k:k + G]) for k in range(0, len(eps), G))
        if OS > 1:   # keep P groups: informative (mixed) first, then the rest in draw order
            gl = [eps[k:k + G] for k in range(0, len(eps), G)]
            mixed = [g for g in gl if max(e["r"] for e in g) != min(e["r"] for e in g)]
            rest = [g for g in gl if max(e["r"] for e in g) == min(e["r"] for e in g)]
            gl = (mixed + rest)[:P]
            eps = [e for g in gl for e in g]
        n_anchor = 0
        gt_pre = gtypes([eps[k:k + G] for k in range(0, len(eps), G)], "pre_anchor_")   # trained groups before anchoring
        if cfg.get("anchor"):   # N4 (D-085): label anchoring -- an all-wrong group gets the gold decision as its last member
            for k in range(0, len(eps), G):
                g = eps[k:k + G]
                if max(e["r"] for e in g) == 0.0:
                    ex = g[-1]["ex"]
                    gold_ids = tok(TARGET(ex, ex["cond"]), add_special_tokens=False)["input_ids"] + [eot[0]]
                    plen = len(g[-1]["ids"]) - g[-1]["n"]
                    pr = g[-1]["ids"][:plen]
                    r, pred, o = reward_of(tok.decode(gold_ids, skip_special_tokens=True), ex)
                    assert r == 1.0, (ex["id"], pred, o)
                    eps[k + G - 1] = {"ids": pr + gold_ids, "mask": [0] * plen + [1] * len(gold_ids), "r": r, "pred": pred, "o": o,
                                      "ex": ex, "n": len(gold_ids), "anchored": True}
                    n_anchor += 1
        groups = [[e["r"] for e in eps[k:k + G]] for k in range(0, len(eps), G)]
        adv = []
        for g_ in groups:
            m = sum(g_) / len(g_)
            adv += [x - m for x in g_]
        gt_train = gtypes([eps[k:k + G] for k in range(0, len(eps), G)], "train_")
        n_nonzero_adv = sum(abs(x) > 1e-9 for x in adv)
        within_var = sum(sum((x - sum(g_) / len(g_)) ** 2 for x in g_) / len(g_) for g_ in groups) / len(groups)
        n_tok = sum(e["n"] for e in eps)
        t1 = time.time()
        lp_ref = []
        with torch.no_grad():
            with model.disable_adapter():
                for e in eps:
                    lp_ref.append(seq_logprobs(clm, e["ids"], e["mask"], device))
        t_ref = time.time() - t1
        model.train()
        opt.zero_grad(set_to_none=True)
        t2 = time.time()
        kl_sum = clipped = nll = 0.0
        loss_total = 0.0
        for e, lr_, A in zip(eps, lp_ref, adv):
            lp = seq_logprobs(clm, e["ids"], e["mask"], device)
            nll += -lp.detach().sum().item()
            loss, st = episode_loss(lp, lp.detach(), lr_, A, n_tok, cfg["clip_eps"], cfg["kl_beta"])
            loss.backward()
            loss_total += loss.item()
            kl_sum += st["kl_sum"]
            clipped += st["clipped"]
        gnorm = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"]).item()
        opt.step()
        t_train = time.time() - t2
        tokens_total += sum(len(e["ids"]) for e in eps)
        rollouts_total += len(eps)
        step_min = (time.time() - ts) / 60
        sig["mixed_groups"] += gt_train["train_mixed"]
        sig["nonzero_adv"] += n_nonzero_adv
        sig["gpu_min"] += step_min
        sig["drawn_mixed"] += gt_drawn["drawn_mixed"]
        sig["drawn_groups"] += n_drawn_groups
        tool_eps = [e for e in eps if e["ex"]["label"] == "tool"]
        tool = [e["r"] for e in eps if e["ex"]["label"] == "tool"]
        ncl = [e["r"] for e in eps if e["ex"]["label"] == "no_call"]
        rs = [e["r"] for e in eps]
        mean = sum(rs) / len(rs)
        rec = {"step": step, "drawn_groups": n_drawn_groups, "informative_drawn": info_drawn, "anchored_groups": n_anchor,
               "reward_mean": round(mean, 4), "reward_var": round(sum((x - mean) ** 2 for x in rs) / len(rs), 4),
               "reward_tool_prompts": round(sum(tool) / len(tool), 4) if tool else None,
               "reward_nocall_prompts": round(sum(ncl) / len(ncl), 4) if ncl else None,
               "zero_variance_groups": sum(max(g_) - min(g_) < 1e-9 for g_ in groups), "groups": len(groups),
               **gt_drawn, **gt_pre, **gt_train, "nonzero_adv": n_nonzero_adv, "within_group_reward_var": round(within_var, 4),
               "mixed_groups_per_gpu_min": round(gt_train["train_mixed"] / max(1e-9, step_min), 3),
               "nonzero_adv_per_gpu_min": round(n_nonzero_adv / max(1e-9, step_min), 2),
               "tool_prompt_nocall_rate": round(sum(e["pred"] == NO_CALL for e in tool_eps) / len(tool_eps), 4) if tool_eps else None,
               "valid_rate": round(sum(e["o"] != "invalid_output" for e in eps) / len(eps), 4),
               "nocall_output_rate": round(sum(e["pred"] == NO_CALL for e in eps) / len(eps), 4),
               "outcomes": {o: sum(e["o"] == o for e in eps) for o in ("correct_tool", "correct_no_call", "unnecessary_call", "missed_call", "wrong_tool", "invalid_output")},
               "completion_tokens": n_tok, "mean_completion_len": round(n_tok / len(eps), 2),
               "kl_per_token": round(kl_sum / max(1, n_tok), 6), "entropy_est": round(nll / max(1, n_tok), 4),
               "clip_frac": round(clipped / max(1, n_tok), 4), "grad_norm": round(gnorm, 4), "loss": round(loss_total, 6),
               "t_rollout_s": round(t_roll, 1), "t_ref_s": round(t_ref, 1), "t_train_s": round(t_train, 1), "t_step_s": round(time.time() - ts, 1),
               "gpu_max_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
               "gpu_max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2) if cuda else None}
        assert math.isfinite(rec["loss"]) and math.isfinite(gnorm), rec
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps({k: rec[k] for k in ("step", "reward_mean", "reward_tool_prompts", "reward_nocall_prompts", "zero_variance_groups",
                                              "valid_rate", "nocall_output_rate", "kl_per_token", "grad_norm", "t_step_s", "gpu_max_reserved_gb")}), flush=True)
        if a.preflight:
            pf = {"ok": True, "gen_chunk": cfg.get("gen_chunk", 64), "prompts": len(exs), "rollouts_generated": len(comps),
                  "k_of_prompts": sorted({ex["k"] for ex in exs}), "max_prompt_tokens": max(map(len, prompts)),
                  "gpu_max_alloc_gb": rec["gpu_max_alloc_gb"], "gpu_max_reserved_gb": rec["gpu_max_reserved_gb"],
                  "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2) if cuda else None,
                  "t_step_s": rec["t_step_s"], "config": a.config}
            Path(a.preflight).write_text(json.dumps(pf, indent=2) + "\n")
            print(json.dumps(pf), flush=True)
            return 0
        over = a.max_minutes and (time.time() - tw) / 60 > a.max_minutes
        if step % cfg["save_every"] == 0 or step == steps or over:
            d = out / f"step{step:03d}"
            model.save_pretrained(str(d))
            torch.save(opt.state_dict(), d / "optimizer.pt")
            (d / "init.txt").write_text(init_desc + "\n")
        if over:
            stopped = {"step": step, "reason": f"time limit {a.max_minutes} min"}
            break
    summary = {"init": init_desc, "model": a.model, "revision": a.revision, "seed_override": a.seed, "config": cfg, "steps_planned": steps, "start_step": start, "stopped_early": stopped,
               "load_s": round(load_s, 1), "train_wall_s": round(time.time() - tw, 1), "pool": a.pool,
               "pool_sha256": hashlib.sha256(open(a.pool, "rb").read()).hexdigest(), "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
               "gpu_max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2) if cuda else None,
               "trainable_params": sum(p.numel() for p in params), "rollouts": rollouts_total, "tokens_processed": tokens_total,
               "signal": {**sig, "gpu_min": round(sig["gpu_min"], 2),
                          "mixed_groups_per_gpu_min": round(sig["mixed_groups"] / max(1e-9, sig["gpu_min"]), 3),
                          "nonzero_adv_per_gpu_min": round(sig["nonzero_adv"] / max(1e-9, sig["gpu_min"]), 2),
                          "drawn_mixed_ratio": round(sig["drawn_mixed"] / max(1, sig["drawn_groups"]), 4)}}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
