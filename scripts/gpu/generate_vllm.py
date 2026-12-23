"""Offline vLLM generation for Phase 1 (runs on gpu-node-1 in ~/grpo-tool-calling/.venv-gpu).

Reads pre-rendered prompt JSONL (scripts/render_prompts.py), generates with deterministic greedy
decoding, writes one JSON row per prompt plus a run-metadata JSON.

Modes:
  batch      : all selected prompts in one llm.generate call (throughput run)
  sequential : one prompt at a time (single-stream end-to-end latency)

Usage:
  python generate_vllm.py --prompts P.jsonl --out O.jsonl --select smoke|dev|holdout|all
                          [--mode batch|sequential] [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", default="all", choices=["smoke", "dev", "holdout", "all"])
    ap.add_argument("--mode", default="batch", choices=["batch", "sequential"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default=None,
                    help="local merged-checkpoint dir (Phase 2); default: pinned base model")
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.prompts).read_text().splitlines() if l.strip()]
    if args.select == "smoke":
        rows = [r for r in rows if r["smoke"]]
    elif args.select in ("dev", "holdout"):
        rows = [r for r in rows if r["split"] == args.select]
    if args.limit:
        rows = rows[: args.limit]
    for r in rows:  # prompts must be exactly what was rendered and hashed locally
        assert hashlib.sha256(r["prompt"].encode()).hexdigest() == r["prompt_sha256"], r["sample_id"]

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    t_load = time.time()
    model_kw = ({"model": args.model} if args.model else
                {"model": MODEL, "revision": REVISION, "tokenizer_revision": REVISION})
    llm = LLM(**model_kw, dtype="bfloat16",
              max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
              seed=args.seed, generation_config="vllm", enable_prefix_caching=False)
    load_s = time.time() - t_load
    sp = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, repetition_penalty=1.0, n=1,
                        max_tokens=args.max_tokens, seed=args.seed)
    prompts = [r["prompt"] for r in rows]

    outs, lat = [], []
    t0 = time.time()
    if args.mode == "batch":
        outs = llm.generate(prompts, sp, use_tqdm=False)
    else:
        for p in prompts:
            s = time.time()
            outs += llm.generate([p], sp, use_tqdm=False)
            lat.append(time.time() - s)
    gen_s = time.time() - t0

    n_in = n_out = n_trunc = 0
    with open(args.out, "w") as f:
        for i, (r, o) in enumerate(zip(rows, outs)):
            c = o.outputs[0]
            n_in += len(o.prompt_token_ids)
            n_out += len(c.token_ids)
            n_trunc += c.finish_reason == "length"
            f.write(json.dumps({
                "sample_id": r["sample_id"], "id": r["id"], "category": r["category"], "split": r["split"],
                "prompt_sha256": r["prompt_sha256"], "completion": c.text, "finish_reason": c.finish_reason,
                "stop_reason": c.stop_reason, "n_prompt_tokens": len(o.prompt_token_ids),
                "n_output_tokens": len(c.token_ids),
                "latency_s": lat[i] if lat else None}) + "\n")

    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    meta = {
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(), "gpu": smi, "model": args.model or MODEL,
        "revision": None if args.model else REVISION,
        "weights_sha256": (hashlib.sha256((Path(args.model) / "model.safetensors").read_bytes()).hexdigest()
                           if args.model and (Path(args.model) / "model.safetensors").exists() else None),
        "vllm": vllm.__version__, "torch": torch.__version__,
        "engine": {"dtype": "bfloat16", "max_model_len": args.max_model_len,
                   "gpu_memory_utilization": args.gpu_memory_utilization,
                   "generation_config": "vllm (model generation_config.json defaults NOT applied)",
                   "enable_prefix_caching": False},
        "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0,
                     "max_tokens": args.max_tokens, "seed": args.seed},
        "prompts_file": Path(args.prompts).name,
        "prompts_file_sha256": hashlib.sha256(Path(args.prompts).read_bytes()).hexdigest(),
        "select": args.select, "mode": args.mode, "n": len(rows),
        "model_load_s": round(load_s, 2), "generation_wall_s": round(gen_s, 2),
        "prompt_tokens": n_in, "output_tokens": n_out, "truncated": n_trunc,
        "output_tokens_per_s": round(n_out / gen_s, 1) if gen_s else None,
        "requests_per_s": round(len(rows) / gen_s, 2) if gen_s else None,
        "torch_cuda_max_mem_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)
        if torch.cuda.is_available() else None,
    }
    if lat:
        s = sorted(lat)
        meta["latency_s"] = {"mean": round(sum(s) / len(s), 3), "p50": round(s[len(s) // 2], 3),
                             "p90": round(s[int(0.9 * (len(s) - 1))], 3), "max": round(s[-1], 3)}
    Path(args.out + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("n", "generation_wall_s", "output_tokens", "truncated",
                                           "output_tokens_per_s")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
