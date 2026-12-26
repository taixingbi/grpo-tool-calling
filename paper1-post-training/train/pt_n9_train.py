"""Paper 1 / N9-C (D-092): LoRA SFT with an optional candidate-discrimination term (E1, E1w, E2, E3). PREPARED, NOT RUN.

  python pt_n9_train.py --config paper1-post-training/configs/pt_n9_e2.yaml --train data/processed/pt/n9/n9_train.inputs.jsonl.gz \
      --val data/processed/pt/n9/n9_val.inputs.jsonl.gz --out ckpt/pt/n9/e2 [--max-steps N] [--preflight] [--cpu-dry-run]
Every arm uses this trainer, the same rows, order, seed, LoRA and optimiser (pt_n3_sft.yaml settings); arms differ only in
the `n9` block of the config:
  pack         gold   score only the gold completion (plain SFT)
               negs   gold + the item's loss negatives (<= 8 ND distractors)
               all    every candidate (K continuations)
  aux          none | softmax    softmax CE of the gold over the packed candidates, temperature tau (pt_n9_losses)
  lam, tau     weight and temperature of the aux term (per-token units: divided by the batch's supervised tokens)
  tool_weight  weight of the SFT term on tool examples (E1w); NO_CALL examples always weight 1
Logits are computed only at supervised / candidate positions (chunked log-softmax), never for the whole sequence.
--preflight: one optimisation step on the longest rows (max K, all candidates packed), print peak memory, no save.
Writes <out>/run_summary.json (compute accounting: forward tokens, supervised tokens, candidate tokens, steps,
forward/backward passes, wall time, peak memory, aux / margin traces).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pt_n9_losses import candidate_scores, collate_packed, softmax_ce, token_logprobs  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def read_gz(p):
    with gzip.open(p, "rt") as f:
        return [json.loads(l) for l in f]


def select_cands(r, pack):
    """the candidate token lists packed for row r, gold first"""
    g = r["cands"][r["gold_c"]]
    if r["label"] != "tool" or pack == "gold":
        return [g]
    if pack == "negs":
        return [g] + [r["cands"][j] for j in r["neg_c"]]
    return [g] + [c for j, c in enumerate(r["cands"]) if j != r["gold_c"]]


class Collator:
    def __init__(self, n9, pad_id, dtype):
        self.n9, self.pad_id, self.dtype = n9, pad_id, dtype

    def __call__(self, rows):
        ex = [{"prompt": r["prompt"], "cands": select_cands(r, self.n9["pack"])} for r in rows]
        b = collate_packed(ex, self.pad_id, self.dtype)
        starts, k = [], 0
        for e in ex:
            starts.append(k)
            k += len(e["cands"])
        b["ex_start"] = torch.tensor(starts)
        b["ex_ncand"] = torch.tensor([len(e["cands"]) for e in ex])
        b["ex_tool"] = torch.tensor([r["label"] == "tool" for r in rows])
        # `labels` only lets the Trainer count supervised tokens across gradient accumulation (num_items_in_batch)
        n = max(len(r["cands"][r["gold_c"]]) for r in rows)
        lab = torch.full((len(rows), n), -100, dtype=torch.long)
        for i, r in enumerate(rows):
            g = r["cands"][r["gold_c"]]
            lab[i, :len(g)] = torch.tensor(g)
        b["labels"] = lab
        return b


def n9_loss(model, b, n9, norm, stats=None):
    """( sum_tok w * nll + lam * sum_ex aux ) / norm"""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hid = base.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"].to(base.dtype),
                     position_ids=b["position_ids"], use_cache=False).last_hidden_state
    lp = token_logprobs(hid, base.lm_head, b["tok_b"], b["tok_q"], b["tok_y"], checkpoint=model.training)
    s = candidate_scores(lp, b["tok_c"], b["n_cands"])
    gold_glob = b["ex_start"]
    is_gold_tok = torch.isin(b["tok_c"], gold_glob)
    w_ex = torch.where(b["ex_tool"], torch.tensor(float(n9.get("tool_weight", 1.0)), device=lp.device), torch.tensor(1.0, device=lp.device))
    w_tok = w_ex[b["tok_b"]]
    sft = -(lp * is_gold_tok * w_tok).sum()
    aux = lp.new_zeros(())
    n_aux, margins, top1 = 0, [], []
    if n9.get("aux", "none") != "none" and n9.get("lam", 0) > 0:
        for i in range(len(gold_glob)):
            if not bool(b["ex_tool"][i]) or int(b["ex_ncand"][i]) < 2:
                continue
            st, nc = int(b["ex_start"][i]), int(b["ex_ncand"][i])
            si = s[st:st + nc]
            aux = aux + softmax_ce(si, 0, None, float(n9.get("tau", 1.0)))
            n_aux += 1
            with torch.no_grad():
                margins.append(float(si[0] - si[1:].max()))
                top1.append(float(si[0] > si[1:].max()))
    loss = (sft + float(n9.get("lam", 0.0)) * aux) / norm
    if stats is not None:
        stats["sft_sum"] += float(sft)
        stats["aux_sum"] += float(aux)
        stats["n_aux"] += n_aux
        stats["margin_sum"] += sum(margins)
        stats["top1_sum"] += sum(top1)
        stats["tokens_forward"] += int(b["n_tokens"])
        stats["cand_tokens"] += int((~is_gold_tok).sum())
        stats["sup_tokens"] += int(is_gold_tok.sum())
    return loss


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--batch", type=int, default=None, help="per-device batch (OOM fallback); accumulation scaled to keep the effective batch 16")
    ap.add_argument("--cpu-dry-run", action="store_true")
    ap.add_argument("--tiny-model", default=None, help="tests only: a local tiny model directory instead of the pinned base")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    n9 = cfg["n9"]
    if args.max_steps:
        cfg["max_steps"] = args.max_steps
    if args.batch:
        eff = cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]
        assert eff % args.batch == 0
        cfg["per_device_train_batch_size"], cfg["gradient_accumulation_steps"] = args.batch, eff // args.batch
    dry = args.cpu_dry_run
    if dry:
        cfg.update(max_steps=2, gradient_accumulation_steps=2)
    cuda = torch.cuda.is_available() and not dry
    dtype = torch.bfloat16 if cuda else torch.float32
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed
    set_seed(cfg["seed"])
    src = {"pretrained_model_name_or_path": args.tiny_model} if args.tiny_model else {"pretrained_model_name_or_path": MODEL, "revision": REVISION}
    tok = AutoTokenizer.from_pretrained(**src)
    rows = read_gz(args.train)
    val = read_gz(args.val)[: 4 if dry else None]
    if dry:
        rows = sorted(rows, key=lambda r: -len(r["cands"]))[:2] + rows[:6]
    if args.preflight:
        kmax = max(len(r["cands"]) for r in rows)
        rows = sorted([r for r in rows if len(r["cands"]) == kmax], key=lambda r: -(len(r["prompt"]) + sum(map(len, r["cands"]))))
        rows = rows[: cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]]
        cfg["max_steps"] = 1
        n9 = dict(n9, pack="all")       # worst case: every candidate packed
    for r in rows[:50]:
        assert r["cands"][r["gold_c"]][-1] == tok.convert_tokens_to_ids("<|im_end|>")
        assert len(r["prompt"]) + sum(map(len, r["cands"])) <= cfg["max_seq_length"] + 4096
    model = AutoModelForCausalLM.from_pretrained(**src, torch_dtype=dtype, attn_implementation=cfg.get("attn", "sdpa"))
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                                             target_modules=cfg["lora_target_modules"], bias="none", task_type="CAUSAL_LM"))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    stats = {k: 0 for k in ("sft_sum", "aux_sum", "n_aux", "margin_sum", "top1_sum", "tokens_forward", "cand_tokens", "sup_tokens")}
    stats["micro_batches"] = 0
    trace = []

    class N9Trainer(Trainer):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.model_accepts_loss_kwargs = True      # we divide by num_items_in_batch ourselves

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            norm = num_items_in_batch if num_items_in_batch is not None else (inputs["labels"] != -100).sum()
            st = stats if model.training else None
            if st is not None:
                stats["micro_batches"] += 1
            loss = n9_loss(model, inputs, n9, norm.to(inputs["input_ids"].device) if torch.is_tensor(norm) else norm, st)
            return (loss, None) if return_outputs else loss

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            inputs = self._prepare_inputs(inputs)
            with torch.no_grad():
                loss = n9_loss(model, inputs, n9, (inputs["labels"] != -100).sum())
            return loss.detach(), None, None

    class Log(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            if logs is not None and "loss" in logs:
                n = max(1, stats["n_aux"])
                rec = {"step": state.global_step, "loss": logs["loss"], "aux_mean": stats["aux_sum"] / n,
                       "margin_mean": stats["margin_sum"] / n, "gold_top1_packed": stats["top1_sum"] / n}
                if cuda:
                    rec["gpu_max_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
                trace.append(rec)
                print(json.dumps(rec), flush=True)

    steps = cfg["max_steps"]
    save = cfg.get("save_steps", 62)
    targs = TrainingArguments(
        output_dir=str(out / "trainer"), per_device_train_batch_size=cfg["per_device_train_batch_size"], per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"], learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler_type"], warmup_ratio=cfg["warmup_ratio"], weight_decay=cfg["weight_decay"],
        max_grad_norm=cfg["max_grad_norm"], max_steps=steps, bf16=cuda, use_cpu=not cuda,
        gradient_checkpointing=cfg["gradient_checkpointing"], gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=cfg.get("logging_steps", 5) if not dry else 1, eval_strategy="no" if args.preflight else "steps",
        eval_steps=save if not dry else 2, save_strategy="no" if args.preflight else "steps", save_steps=save if not dry else 2,
        save_total_limit=None, seed=cfg["seed"], data_seed=cfg["seed"], report_to=[], remove_unused_columns=False,
        dataloader_num_workers=0, optim="adamw_torch", save_only_model=True)
    for k in ("per_device_train_batch_size", "gradient_accumulation_steps", "learning_rate", "max_steps", "warmup_ratio", "max_grad_norm", "seed"):
        assert getattr(targs, k) == cfg[k], k
    tr = N9Trainer(model=model, args=targs, train_dataset=rows, eval_dataset=None if args.preflight else val,
                   data_collator=Collator(n9, tok.pad_token_id, dtype), callbacks=[Log()])
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    res = tr.train()
    train_s = time.time() - t1
    summary = {"config": cfg, "n9": n9, "preflight": args.preflight, "cpu_dry_run": dry,
               "gpu": torch.cuda.get_device_name(0) if cuda else "cpu", "torch": torch.__version__,
               "train_rows": len(rows), "train_sha256": hashlib.sha256(Path(args.train).read_bytes()).hexdigest(),
               "trainable_params": n_train, "optimizer_steps": steps,
               "samples_seen": steps * cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"],
               "forward_backward_passes": stats["micro_batches"], "train_s": round(train_s, 1),
               "gpu_hours": round(train_s / 3600, 4), "s_per_step": round(train_s / steps, 3),
               "tokens_forward": stats["tokens_forward"], "supervised_tokens": stats["sup_tokens"],
               "candidate_scoring_tokens": stats["cand_tokens"], "train_loss_mean": res.training_loss,
               "gpu_max_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3) if cuda else None,
               "gpu_max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3) if cuda else None,
               "trace": trace, "finite": all(math.isfinite(t["loss"]) for t in trace)}
    if not args.preflight:
        tr.save_model(str(out / "adapter"))
        summary["adapter_sha256"] = hashlib.sha256((out / "adapter" / "adapter_model.safetensors").read_bytes()).hexdigest()
    (out / ("preflight.json" if args.preflight else "run_summary.json")).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("train_s", "s_per_step", "gpu_max_reserved_gb", "tokens_forward", "candidate_scoring_tokens", "finite")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
