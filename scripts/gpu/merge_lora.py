"""Merge a LoRA adapter into its starting checkpoint (bf16) for vLLM evaluation.
Usage: python scripts/gpu/merge_lora.py --init base|DIR --adapter DIR --out DIR"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, REV = "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
ap = argparse.ArgumentParser()
ap.add_argument("--init", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default=MODEL)      # Paper 1 PT-R5 (D-078): second model family
ap.add_argument("--revision", default=REV)
a = ap.parse_args()
kw = {"pretrained_model_name_or_path": a.model, "revision": a.revision} if a.init == "base" else {"pretrained_model_name_or_path": a.init}
m = AutoModelForCausalLM.from_pretrained(**kw, torch_dtype=torch.bfloat16)
m = PeftModel.from_pretrained(m, a.adapter).merge_and_unload()
out = Path(a.out)
m.save_pretrained(str(out), safe_serialization=True, max_shard_size="20GB")
AutoTokenizer.from_pretrained(a.model, revision=a.revision).save_pretrained(str(out))
sha = hashlib.sha256((out / "model.safetensors").read_bytes()).hexdigest()
(out / "merge_info.json").write_text(json.dumps({"init": a.init, "adapter": a.adapter, "sha256": sha}, indent=2) + "\n")
print(json.dumps({"out": str(out), "sha256": sha}))
