"""BFCL v4 multi-turn inference (evaluation only) through the server, with execution isolated in
.venv-bfcl sidecar processes (scripts/bfcl_mt/sidecar.py, safe_exec: literal-only AST calls,
explicit per-entry registry). Mirrors BaseHandler.inference_multi_turn_prompting @6ea5797:
  per turn: append the turn's user message (miss_func holdout turns: add the held-out function
  docs and the official "I have updated some more functions..." message); then loop: generate,
  decode with QwenFCHandler semantics (bfcl-mode parser), stop the turn when decoding fails or
  yields no call, else execute and append each result as a `tool` message; force-quit after
  MAXIMUM_STEP_LIMIT=20 steps (the entry is then scored as force-terminated).
Prompt condition: the native Qwen2.5 chat template with the entry's function docs as tools
(D-017 primary condition), no system prompt, as in Phase 1/2.
Usage: python scripts/p3_bfcl_multiturn.py --model base --out runs/base_bfcl_mt.jsonl [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.normalize import normalize_json_schema  # noqa: E402
from src.evaluation.parser import parse_tool_calls  # noqa: E402
from src.inference.client import CompletionClient  # noqa: E402

MAX_STEPS = 20
ADDED_FUNCS_MSG = "I have updated some more functions you can choose from. What about now?"


class Sidecar:
    def __init__(self):
        self.p = subprocess.Popen([str(ROOT / ".venv-bfcl/bin/python"), "-I", str(ROOT / "scripts/bfcl_mt/sidecar.py")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, cwd=str(ROOT))
        self.lock = threading.Lock()

    def call(self, msg):
        with self.lock:
            self.p.stdin.write(json.dumps(msg) + "\n")
            self.p.stdin.flush()
            r = json.loads(self.p.stdout.readline())
        if not r["ok"]:
            raise RuntimeError(r["error"])
        return r

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=30)


def to_tools(funcs):
    return [{"type": "function", "function": {"name": f["name"], "description": f.get("description", ""),
                                              "parameters": normalize_json_schema(f.get("parameters") or {"type": "object", "properties": {}})}}
            for f in funcs]


def call_strings(calls):  # bfcl_eval.model_handler.utils.convert_to_function_call
    return [f"{c['name']}({','.join(f'{k}={v!r}' for k, v in c['arguments'].items())})" for c in calls]


def run_entry(e, cl, tok, side, model):
    key = f"{model}::{e['id']}"
    side.call({"op": "init", "key": key, "initial_config": e["initial_config"], "involved_classes": e["involved_classes"],
               "long_context": e["long_context"]})
    funcs = list(e["function"])
    msgs, result, log = [], [], []
    force_quit, err = False, None
    n_in = n_out = 0
    lat = []
    for t, turn in enumerate(e["question"]):
        if str(t) in e["missed_function"]:
            funcs += e["missed_function"][str(t)]
            turn = [{"role": "user", "content": ADDED_FUNCS_MSG}]
        msgs += turn
        tools = to_tools(funcs)
        resp, steps = [], 0
        while True:
            prompt = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False)
            c = cl.complete(prompt, seed=42)
            if c.finish_reason.startswith("error"):
                err = c.finish_reason[:300]
                break
            n_in += c.n_prompt_tokens
            n_out += c.n_output_tokens
            lat.append(c.latency_s)
            resp.append(c.text)
            msgs.append({"role": "assistant", "content": c.text})
            parsed = parse_tool_calls(c.text, mode="bfcl")
            if parsed.decode_failed or not parsed.calls:
                log.append({"turn": t, "step": steps, "stop": "decode_failed" if parsed.decode_failed else "no_call"})
                break
            res = side.call({"op": "exec", "key": key, "calls": call_strings(parsed.calls)})["results"]
            for r in res:
                msgs.append({"role": "tool", "content": r})
            log.append({"turn": t, "step": steps, "n_calls": len(parsed.calls)})
            steps += 1
            if steps > MAX_STEPS:
                force_quit = True
                break
        result.append(resp)
        if force_quit or err:
            break
    side.call({"op": "drop", "key": key})
    return {"id": e["id"], "variant": e["variant"], "scenario": e["scenario"], "model": model, "result": result,
            "force_quit": force_quit, "inference_error": err, "n_turns": len(e["question"]), "log": log,
            "prompt_tokens": n_in, "output_tokens": n_out, "latency_s": round(sum(lat), 3), "n_generations": len(lat)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default="data/processed/p3/bfcl_mt_entries.jsonl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18100")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--sidecars", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    entries = [json.loads(l) for l in open(ROOT / a.entries)]
    if a.limit:  # smoke: first N scenarios of every variant
        entries = [e for e in entries if e["scenario"] < a.limit]
    cl = CompletionClient(a.endpoint, a.model, max_tokens=a.max_tokens)
    assert a.model in cl.models()
    sides = [Sidecar() for _ in range(a.sidecars)]
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda ie: run_entry(ie[1], cl, tok, sides[ie[0] % len(sides)], a.model), enumerate(entries)))
    wall = time.time() - t0
    stats = [s.call({"op": "stats"}) for s in sides]
    for s in sides:
        s.close()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    meta = {"model": a.model, "n": len(rows), "wall_s": round(wall, 1), "entries_sha256": hashlib.sha256(open(ROOT / a.entries, "rb").read()).hexdigest(),
            "force_quit": sum(r["force_quit"] for r in rows), "inference_errors": sum(bool(r["inference_error"]) for r in rows),
            "generations": sum(r["n_generations"] for r in rows), "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
            "output_tokens": sum(r["output_tokens"] for r in rows), "sidecar_stats": [s["stats"] for s in stats],
            "live_instances_after": sum(s["live_instances"] for s in stats), "max_tokens": a.max_tokens}
    Path(a.out + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("model", "n", "wall_s", "force_quit", "inference_errors", "generations", "live_instances_after")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
