"""Phase 4-G: run (controlled) episodes through an OpenAI-compatible policy server and, for C2/C3, a judge server.

  python scripts/p4g_rollout.py --tasks data/processed/p4g/dev_tasks.jsonl --model s20w --controller c1 \
      --out results/p4g_runs/w1/s20w_c1_dev.jsonl [--judge-endpoint http://127.0.0.1:18101 --judge-model judge]
Greedy decoding for both. Output rows = run_controlled_episode() rows + model/split/family; OUT.meta.json has
aggregate success, policy and judge token counts, wall time.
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

from src.controller.harness import CONTROLLERS, run_controlled_episode  # noqa: E402
from src.environment.env import EnvConfig, TaskStore, config_dict  # noqa: E402
from src.environment.rollout import SYSTEM_PROMPT_SHA256, GenResult  # noqa: E402
from src.inference.client import CompletionClient  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--controller", default="c0", choices=CONTROLLERS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18100")
    ap.add_argument("--judge-endpoint", default="http://127.0.0.1:18101")
    ap.add_argument("--judge-model", default="judge")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--judge-max-tokens", type=int, default=96)
    ap.add_argument("--format", default="env", choices=["env", "plain"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--guard-version", default="v2", choices=["v1", "v2"],
                    help="v1 = Phase 4-G as run (last-turn flaw); v2 = fixed last-turn answer opportunity (Phase 4-H)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    tasks = [json.loads(l) for l in open(a.tasks)]
    if a.splits:
        tasks = [t for t in tasks if t["split"] in a.splits]
    tasks = tasks[: a.limit]
    store = TaskStore(tasks)
    cfg = EnvConfig()
    cl = CompletionClient(a.endpoint, a.model, max_tokens=a.max_tokens)
    assert a.model in cl.models(), cl.models()
    judge = None
    if a.controller in ("c2", "c3"):
        jc = CompletionClient(a.judge_endpoint, a.judge_model, max_tokens=a.judge_max_tokens)
        for _ in range(60):  # the judge server starts after the policy server (serve_pair.sh)
            try:
                if a.judge_model in jc.models():
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(5)
        assert a.judge_model in jc.models()

        def judge(msgs):
            p = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            c = jc.complete(p, seed=42)
            return c.text, c.n_prompt_tokens, c.n_output_tokens, c.latency_s

    def episode(tid):
        def gen(prompt, turn, sample):
            c = cl.complete(prompt, seed=42)
            return GenResult(c.text, c.n_prompt_tokens, c.n_output_tokens, c.latency_s, c.finish_reason)
        r = run_controlled_episode(store, tid, gen, tok, a.controller, judge, cfg, prompt_format=a.format,
                                   guard_version=a.guard_version)
        r.update({"model": a.model, "split": store[tid]["split"], "family": store[tid]["family"], "category": store[tid]["category"]})
        return r

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(episode, [t["task_id"] for t in tasks]))
    wall = time.time() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ctl = [r["controller"] for r in rows]
    meta = {"model": a.model, "controller": a.controller, "guard_version": a.guard_version, "judge_model": a.judge_model if judge else None, "tasks_file": a.tasks,
            "tasks_sha256": hashlib.sha256(open(a.tasks, "rb").read()).hexdigest(), "n_tasks": len(tasks), "prompt_format": a.format,
            "env_config": config_dict(cfg), "system_prompt_sha256": SYSTEM_PROMPT_SHA256, "wall_s": round(wall, 1),
            "success_rate": round(sum(r["validation"]["success"] for r in rows) / max(1, len(rows)), 4),
            "prompt_tokens": sum(r["n_prompt_tokens"] for r in rows), "output_tokens": sum(r["n_output_tokens"] for r in rows),
            "judge_prompt_tokens": sum(c["judge_prompt_tokens"] for c in ctl), "judge_output_tokens": sum(c["judge_output_tokens"] for c in ctl),
            "judge_calls": sum(len(c["consults"]) for c in ctl if c["controller"] in ("c2", "c3")),
            "blocks": sum(len(c["blocks"]) for c in ctl), "objections": sum(len(c["objections"]) for c in ctl),
            "extra_generations": sum(c["extra_generations"] for c in ctl), "judge_parse_failures": sum(c["judge_parse_failures"] for c in ctl),
            "errors": sum(any(t["finish_reason"].startswith("error") for t in r["turns"]) for r in rows)}
    Path(a.out + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("model", "controller", "n_tasks", "wall_s", "success_rate", "blocks", "objections", "judge_calls", "errors")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
