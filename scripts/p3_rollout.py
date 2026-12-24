"""Run LLM episodes in the Phase 3 environment through an OpenAI-compatible server.

Usage:
  python scripts/p3_rollout.py --tasks data/processed/p3/tasks_full.jsonl --splits dev holdout_id \
      --model base --out results/p3_runs/base_full.jsonl [--workers 32] [--temperature 0] [--samples 1]
      [--limit N] [--sequential]
Every episode gets a fresh ToolEnv (isolation). Greedy decoding by default; with --samples K and
--temperature T each sample uses its own request seed (task, sample, turn) for reproducibility.
Output: one JSON row per episode (turns, messages, trace, validation) + OUT.meta.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.environment.env import EnvConfig, TaskStore, config_dict  # noqa: E402
from src.environment.rollout import SYSTEM_PROMPT_SHA256, GenResult, run_episode  # noqa: E402
from src.inference.client import CompletionClient  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18100")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--format", default="env", choices=["env", "plain"], help="prompt condition (P4-F)")
    ap.add_argument("--sequential", action="store_true", help="one episode at a time (latency measurement)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    tasks = [json.loads(l) for l in open(a.tasks)]
    if a.splits:
        tasks = [t for t in tasks if t["split"] in a.splits]
    tasks = tasks[: a.limit]
    store = TaskStore(tasks)
    cfg = EnvConfig()
    cl = CompletionClient(a.endpoint, a.model, max_tokens=a.max_tokens, temperature=a.temperature)
    served = cl.models()
    assert a.model in served, (a.model, served)

    def episode(job):
        tid, k = job
        def gen(prompt, turn, sample):
            seed = int(hashlib.sha256(f"{tid}:{sample}:{turn}".encode()).hexdigest()[:8], 16) if a.temperature > 0 else 42
            c = cl.complete(prompt, seed=seed)
            return GenResult(c.text, c.n_prompt_tokens, c.n_output_tokens, c.latency_s, c.finish_reason)
        r = run_episode(store, tid, gen, tok, cfg, seed=0, sample=k, prompt_format=a.format)
        r.update({"model": a.model, "split": store[tid]["split"], "family": store[tid]["family"],
                  "category": store[tid]["category"]})
        return r

    jobs = [(t["task_id"], k) for t in tasks for k in range(a.samples)]
    t0 = time.time()
    if a.sequential:
        rows = [episode(j) for j in jobs]
    else:
        with ThreadPoolExecutor(a.workers) as ex:
            rows = list(ex.map(episode, jobs))
    wall = time.time() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"model": a.model, "served": served, "tasks_file": a.tasks,
            "tasks_sha256": hashlib.sha256(open(a.tasks, "rb").read()).hexdigest(), "splits": a.splits,
            "n_tasks": len(tasks), "samples": a.samples, "temperature": a.temperature, "max_tokens": a.max_tokens,
            "workers": 1 if a.sequential else a.workers, "env_config": config_dict(cfg),
            "system_prompt_sha256": SYSTEM_PROMPT_SHA256, "prompt_format": a.format, "wall_s": round(wall, 1),
            "success_rate": round(sum(r["validation"]["success"] for r in rows) / max(1, len(rows)), 4),
            "prompt_tokens": sum(r["n_prompt_tokens"] for r in rows), "output_tokens": sum(r["n_output_tokens"] for r in rows),
            "errors": sum(any(t["finish_reason"].startswith("error") for t in r["turns"]) for r in rows)}
    Path(a.out + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("model", "n_tasks", "samples", "wall_s", "success_rate", "errors")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
