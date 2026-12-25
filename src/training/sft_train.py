"""LoRA SFT on pre-tokenized, pre-masked rows (scripts/p2_make_mixtures.py). Runs on gpu-node-1.

  python sft_train.py --config cfg.yaml --train E1.train.jsonl.gz --val-dir mix/ --out ckpt/E1

Steps: load base (pinned revision, bf16) -> LoRA (all linear projections) -> HF Trainer with an
assistant-only-masked collator -> save adapter -> reload check (logits equal) -> merge into a bf16
copy for vLLM -> quick greedy generation on a few validation prompts.
Writes <out>/run_summary.json (timings, GPU memory, loss/grad trace, config, hashes).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import shutil
import time
from pathlib import Path

import torch
import yaml

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
IGNORE = -100


def read_gz(p: Path) -> list[dict]:
    with gzip.open(p, "rt") as f:
        return [json.loads(l) for l in f]


def content_sha(p: Path) -> str:
    h = hashlib.sha256()
    with gzip.open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Rows(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return {"input_ids": r["input_ids"], "labels": r["labels"]}


def make_collator(pad_id: int):
    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), IGNORE, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for k, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[k, :L] = torch.tensor(b["input_ids"])
            lab[k, :L] = torch.tensor(b["labels"])
            att[k, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return collate


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--eval-steps", type=int, default=None)
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--base-model", default=None,
                    help="local merged checkpoint to fine-tune (Phase 4 execution SFT from E2); default: pinned base")
    ap.add_argument("--eval-before", action="store_true", help="evaluate val losses before training (base model)")
    # Paper 1 PT-R2 / PT-R5 (D-078): replication seeds and a second model family; defaults unchanged
    ap.add_argument("--seed", type=int, default=None, help="override the config seed")
    ap.add_argument("--model", default=None, help="hub model id (default: the pinned Qwen base)")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--eot", default="<|im_end|>", help="token that must end every supervised completion")
    ap.add_argument("--batch", type=int, default=None, help="per-device batch; accumulation is scaled to keep the effective batch")
    ap.add_argument("--no-shuffle", action="store_true", help="train in file order (curriculum; N3, D-085)")
    ap.add_argument("--cpu-dry-run", action="store_true",
                    help="pre-window code check on CPU: 2 steps, accumulation 2, 4 val rows per set, fp32")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.max_steps:
        cfg["max_steps"] = args.max_steps
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.batch:
        eff = cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]
        assert eff % args.batch == 0
        cfg["per_device_train_batch_size"], cfg["gradient_accumulation_steps"] = args.batch, eff // args.batch
    mname, mrev = (args.model or MODEL), (args.revision if args.model else REVISION)
    dry = args.cpu_dry_run
    if dry:
        cfg.update(max_steps=2, gradient_accumulation_steps=2)
        args.eval_steps = 2
    cuda = torch.cuda.is_available() and not dry
    dtype = torch.bfloat16 if cuda else torch.float32
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback,
                              TrainingArguments, set_seed)

    set_seed(cfg["seed"])
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(mname, revision=mrev)
    train_rows = read_gz(Path(args.train))
    vals = {p.name.replace(".jsonl.gz", ""): Rows(read_gz(p)[: 4 if dry else None])
            for p in sorted(Path(args.val_dir).glob("val_*.jsonl.gz"))}
    for r in train_rows[:50]:  # sanity: masking present and terminator supervised
        sup = [i for i, l in zip(r["input_ids"], r["labels"]) if l != IGNORE]
        assert sup and sup[-1] == tok.convert_tokens_to_ids(args.eot) and len(r["input_ids"]) <= cfg["max_seq_length"]

    src_kw = {"pretrained_model_name_or_path": args.base_model} if args.base_model else \
        {"pretrained_model_name_or_path": mname, "revision": mrev}
    model = AutoModelForCausalLM.from_pretrained(**src_kw, torch_dtype=dtype, attn_implementation="sdpa")
    model.config.use_cache = False
    lcfg = LoraConfig(r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                      target_modules=cfg["lora_target_modules"], bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    load_s = time.time() - t0

    mem_trace = []

    class Mem(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            if cuda:
                logs = logs if logs is not None else {}
                logs["gpu_max_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
                logs["gpu_max_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
                mem_trace.append({"step": state.global_step, **{k: logs[k] for k in ("gpu_max_alloc_gb", "gpu_max_reserved_gb")}})

    steps = cfg["max_steps"]
    targs = TrainingArguments(
        output_dir=str(out / "trainer"), per_device_train_batch_size=cfg["per_device_train_batch_size"],
        # eval batch 1: batch 4 peaked at 23.1 GB reserved (fp32 full-vocab logits) in the smoke run
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"], lr_scheduler_type=cfg["lr_scheduler_type"],
        warmup_ratio=cfg["warmup_ratio"], weight_decay=cfg["weight_decay"], max_grad_norm=cfg["max_grad_norm"],
        max_steps=steps, bf16=cuda, use_cpu=not cuda, gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=cfg.get("logging_steps", 1),
        eval_strategy="steps", eval_steps=args.eval_steps or max(1, steps // 4),
        save_strategy="steps", save_steps=args.eval_steps or max(1, steps // 4), save_total_limit=None,
        seed=cfg["seed"], data_seed=cfg["seed"], report_to=[], remove_unused_columns=False,
        dataloader_num_workers=0, optim="adamw_torch", save_only_model=True,
    )
    # Guard (P2 incident, D-026): the effective optimisation setup must equal the config.
    for k in ("per_device_train_batch_size", "gradient_accumulation_steps", "learning_rate", "max_steps",
              "warmup_ratio", "lr_scheduler_type", "max_grad_norm", "seed"):
        got = getattr(targs, k)
        got = got.value if hasattr(got, "value") else got
        assert got == cfg[k], f"TrainingArguments.{k}={got!r} != config {cfg[k]!r}"
    print(f"effective batch = {targs.per_device_train_batch_size * targs.gradient_accumulation_steps}, "
          f"optimizer steps = {targs.max_steps}, samples = {targs.max_steps * targs.per_device_train_batch_size * targs.gradient_accumulation_steps}",
          flush=True)
    TrainerCls = Trainer
    if args.no_shuffle:
        from torch.utils.data import SequentialSampler

        class TrainerCls(Trainer):   # noqa: F811  (curriculum: keep the file order; one epoch)
            def _get_train_sampler(self, *a, **k):
                return SequentialSampler(self.train_dataset)
    trainer = TrainerCls(model=model, args=targs, train_dataset=Rows(train_rows), eval_dataset=vals,
                      data_collator=make_collator(tok.pad_token_id), callbacks=[Mem()])
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    eval_before = trainer.evaluate() if args.eval_before else None
    t1 = time.time()
    res = trainer.train()
    train_s = time.time() - t1
    trainer.save_model(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))

    # --- checkpoint loading check: reloaded adapter reproduces the trained model's logits
    model.eval()
    probe_rows = int(os.environ.get("SFT_PROBE_ROWS", "2"))      # P4-E: 1 row x 1,024 tokens for 4k-token demos
    probe_len = int(os.environ.get("SFT_PROBE_MAX_TOKENS", "0"))  # (the P4 arm E probe ran out of memory)
    rows_ = [vals[next(iter(vals))][i] for i in range(probe_rows)]
    if probe_len:
        rows_ = [{k: (v[:probe_len] if isinstance(v, list) else v) for k, v in r.items()} for r in rows_]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    probe = make_collator(tok.pad_token_id)(rows_)
    probe = {k: v.to(model.device) for k, v in probe.items()}
    with torch.no_grad():
        ref = model(input_ids=probe["input_ids"], attention_mask=probe["attention_mask"]).logits.float()
    base = AutoModelForCausalLM.from_pretrained(**src_kw, torch_dtype=dtype, attn_implementation="sdpa").to(model.device)
    re_m = PeftModel.from_pretrained(base, str(out / "adapter")).eval()
    with torch.no_grad():
        got = re_m(input_ids=probe["input_ids"], attention_mask=probe["attention_mask"]).logits.float()
    m = probe["attention_mask"].bool()
    reload_diff = (ref - got).abs()[m].max().item()
    same_argmax = (ref.argmax(-1) == got.argmax(-1))[m].float().mean().item()
    # exact comparison of the saved/reloaded adapter tensors with the in-memory trained ones
    from peft import get_peft_model_state_dict
    sd_a, sd_b = get_peft_model_state_dict(model), get_peft_model_state_dict(re_m)
    tensor_max_diff = max((sd_a[k].float() - sd_b[k].float()).abs().max().item() for k in sd_a)
    dtypes = {"in_memory": str(next(iter(sd_a.values())).dtype), "reloaded": str(next(iter(sd_b.values())).dtype)}

    # --- quick greedy generation on a few validation prompts (tool + no-tool)
    gens = []
    for vname in [v for v in ("val_xlam", "val_when2call") if v in vals]:
        for i in range(1 if dry else 2):
            r = vals[vname].rows[i]
            k = next(j for j, l in enumerate(r["labels"]) if l != IGNORE)
            ids = torch.tensor([r["input_ids"][:k]], device=model.device)
            with torch.no_grad():
                o = re_m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=16 if dry else 160, do_sample=False,
                                  eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id])
            gens.append({"val": vname, "sample_id": r["sample_id"],
                         "generated": tok.decode(o[0, k:], skip_special_tokens=False),
                         "target": tok.decode([t for t, l in zip(r["input_ids"], r["labels"]) if l != IGNORE],
                                              skip_special_tokens=False)})

    merged_dir = None
    merge_s = 0.0
    merge_check = None
    if not args.no_merge:
        t2 = time.time()
        merged = re_m.merge_and_unload()
        with torch.no_grad():
            mg = merged(input_ids=probe["input_ids"], attention_mask=probe["attention_mask"]).logits.float()
        merge_check = {"max_abs_logit_diff_vs_unmerged": (mg - got).abs()[m].max().item(),
                       "argmax_agreement_vs_unmerged": (mg.argmax(-1) == got.argmax(-1))[m].float().mean().item()}
        merged_dir = out / "merged"
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tok.save_pretrained(str(merged_dir))
        # keep the original generation_config.json (vLLM is run with generation_config="vllm" anyway)
        merge_s = time.time() - t2
        del merged
    del re_m, base

    hist = trainer.state.log_history
    train_log = [h for h in hist if "loss" in h]
    eval_log = [h for h in hist if any(k.startswith("eval_") for k in h)]
    gn = [h["grad_norm"] for h in train_log if "grad_norm" in h]
    summary = {
        "host": platform.node(), "gpu": torch.cuda.get_device_name(0) if cuda else "cpu (dry run)",
        "torch": torch.__version__, "cpu_dry_run": dry,
        "model": args.base_model or mname, "revision": None if args.base_model else mrev, "config": cfg, "train_file": Path(args.train).name,
        "train_content_sha256": content_sha(Path(args.train)), "train_rows": len(train_rows),
        "val_sets": {k: len(v) for k, v in vals.items()},
        "trainable_params": n_train, "all_params": n_all, "trainable_frac": n_train / n_all,
        "samples_seen": steps * cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"],
        "epochs": steps * cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"] / len(train_rows),
        "load_s": round(load_s, 1), "train_s": round(train_s, 1), "merge_s": round(merge_s, 1),
        "s_per_step": round(train_s / steps, 3), "train_loss_mean": res.training_loss,
        "first_losses": [h["loss"] for h in train_log[:5]], "last_losses": [h["loss"] for h in train_log[-5:]],
        "grad_norm": {"first": gn[:5], "last": gn[-5:], "max": max(gn) if gn else None,
                      "any_nonfinite": any(not math.isfinite(g) for g in gn)},
        "eval_before_training": eval_before, "eval_log": eval_log, "train_log": train_log,
        "gpu_max_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3) if cuda else None,
        "gpu_max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3) if cuda else None,
        "mem_trace": mem_trace[-3:],
        "reload_check": {"adapter_tensors_keys": len(sd_a), "adapter_tensors_max_abs_diff": tensor_max_diff,
                         "adapter_dtypes": dtypes, "max_abs_logit_diff": reload_diff,
                         "argmax_agreement": same_argmax},
        "merge_check": merge_check,
        "generations": gens, "adapter_dir": str(out / "adapter"),
        "merged_dir": str(merged_dir) if merged_dir else None,
        "adapter_sha256": hashlib.sha256((out / "adapter" / "adapter_model.safetensors").read_bytes()).hexdigest(),
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    shutil.rmtree(out / "trainer", ignore_errors=True) if os.environ.get("P2_DROP_TRAINER_CKPTS") else None
    print(json.dumps({k: summary[k] for k in ("train_s", "s_per_step", "train_loss_mean", "gpu_max_reserved_gb",
                                              "reload_check")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
