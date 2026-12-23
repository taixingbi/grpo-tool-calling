"""Single-turn generation for pre-rendered prompts (general-capability suite) via the server.
Usage: python scripts/p3_generate.py PROMPTS.jsonl OUT.jsonl --model NAME [--endpoint URL] [--workers 32] [--limit N]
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

from src.inference.client import CompletionClient  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts")
    ap.add_argument("out")
    ap.add_argument("--model", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18100")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.prompts)][: a.limit]
    for r in rows:
        assert hashlib.sha256(r["prompt"].encode()).hexdigest() == r["prompt_sha256"]
    cl = CompletionClient(a.endpoint, a.model)
    served = cl.models()
    assert a.model in served, (a.model, served)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        outs = list(ex.map(lambda r: cl.complete(r["prompt"], seed=42, max_tokens=r["max_tokens"]), rows))
    wall = time.time() - t0
    with open(a.out, "w") as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps({"id": r["id"], "completion": o.text, "finish_reason": o.finish_reason,
                                "n_prompt_tokens": o.n_prompt_tokens, "n_output_tokens": o.n_output_tokens,
                                "latency_s": round(o.latency_s, 4)}) + "\n")
    meta = {"model": a.model, "endpoint_models": served, "n": len(rows), "wall_s": round(wall, 1),
            "output_tokens": sum(o.n_output_tokens for o in outs), "truncated": sum(o.finish_reason == "length" for o in outs),
            "errors": sum(o.finish_reason.startswith("error") for o in outs),
            "prompts_sha256": hashlib.sha256(open(a.prompts, "rb").read()).hexdigest()}
    Path(a.out + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
