"""Phase 4-G: BFCL Multi-Turn with the deterministic guard (C1-MT). Wraps scripts/p3_bfcl_multiturn.py unchanged.

  python scripts/p4g_bfcl_mt_guard.py --entries data/processed/p4f/bfcl_mt_confirm_entries.jsonl --model s20w \
      --controller c1 --out results/p4g_runs/w1/s20w_c1_bfcl_mt_confirm.jsonl
c0 = the original loop (identical to p3_bfcl_multiturn.run_entry). c1 adds one observable rule for BFCL, where
the 589/800 s20w force-quits are single calls repeated >= 10 times: a response whose call list is IDENTICAL to the
previous step's call list in the same user turn is not executed; the model gets a tool message saying so and may
re-decide. Blocked responses are dropped from `result` (the official scorer re-executes `result`, so it sees exactly
what was executed). After 2 blocks in one turn the turn ends (as if the model had stopped calling).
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

from scripts.p3_bfcl_multiturn import ADDED_FUNCS_MSG, MAX_STEPS, Sidecar, call_strings, to_tools  # noqa: E402
from src.evaluation.parser import parse_tool_calls  # noqa: E402
from src.inference.client import CompletionClient  # noqa: E402

BLOCK_MSG = ("Not executed: this is exactly the same call as your previous step, and it would return the same result. "
             "Use the result above: continue with a different call if the task needs one, otherwise stop calling tools and "
             "reply to the user.")
MAX_BLOCKS_PER_TURN = 2


def run_entry(e, cl, tok, side, model, controller):
    key = f"{model}::{controller}::{e['id']}"
    side.call({"op": "init", "key": key, "initial_config": e["initial_config"], "involved_classes": e["involved_classes"],
               "long_context": e["long_context"]})
    funcs = list(e["function"])
    msgs, result, log = [], [], []
    force_quit, err = False, None
    n_in = n_out = 0
    lat = []
    n_blocks = 0
    for t, turn in enumerate(e["question"]):
        if str(t) in e["missed_function"]:
            funcs += e["missed_function"][str(t)]
            turn = [{"role": "user", "content": ADDED_FUNCS_MSG}]
        msgs += turn
        tools = to_tools(funcs)
        resp, steps, prev, blocks_t = [], 0, None, 0
        while True:
            prompt = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False)
            c = cl.complete(prompt, seed=42)
            if c.finish_reason.startswith("error"):
                err = c.finish_reason[:300]
                break
            n_in += c.n_prompt_tokens
            n_out += c.n_output_tokens
            lat.append(c.latency_s)
            parsed = parse_tool_calls(c.text, mode="bfcl")
            if parsed.decode_failed or not parsed.calls:
                resp.append(c.text)
                msgs.append({"role": "assistant", "content": c.text})
                log.append({"turn": t, "step": steps, "stop": "decode_failed" if parsed.decode_failed else "no_call"})
                break
            cs = call_strings(parsed.calls)
            if controller == "c1" and prev is not None and cs == prev:
                n_blocks += 1
                blocks_t += 1
                msgs.append({"role": "assistant", "content": c.text})
                for _ in cs:
                    msgs.append({"role": "tool", "content": BLOCK_MSG})
                log.append({"turn": t, "step": steps, "blocked": True})
                steps += 1
                if blocks_t >= MAX_BLOCKS_PER_TURN:
                    log.append({"turn": t, "step": steps, "stop": "guard_end_turn"})
                    break
                if steps > MAX_STEPS:
                    force_quit = True
                    break
                continue
            resp.append(c.text)
            msgs.append({"role": "assistant", "content": c.text})
            res = side.call({"op": "exec", "key": key, "calls": cs})["results"]
            for r in res:
                msgs.append({"role": "tool", "content": r})
            log.append({"turn": t, "step": steps, "n_calls": len(parsed.calls)})
            prev = cs
            steps += 1
            if steps > MAX_STEPS:
                force_quit = True
                break
        result.append(resp)
        if force_quit or err:
            break
    side.call({"op": "drop", "key": key})
    return {"id": e["id"], "variant": e["variant"], "scenario": e["scenario"], "model": model, "controller": controller,
            "result": result, "force_quit": force_quit, "inference_error": err, "n_turns": len(e["question"]), "log": log,
            "guard_blocks": n_blocks, "prompt_tokens": n_in, "output_tokens": n_out, "latency_s": round(sum(lat), 3),
            "n_generations": len(lat)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--controller", default="c1", choices=["c0", "c1"])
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
    if a.limit:
        entries = [e for e in entries if e["scenario"] < a.limit]
    cl = CompletionClient(a.endpoint, a.model, max_tokens=a.max_tokens)
    assert a.model in cl.models()
    sides = [Sidecar() for _ in range(a.sidecars)]
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda ie: run_entry(ie[1], cl, tok, sides[ie[0] % len(sides)], a.model, a.controller), enumerate(entries)))
    wall = time.time() - t0
    for s in sides:
        s.close()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    meta = {"model": a.model, "controller": a.controller, "n": len(rows), "wall_s": round(wall, 1),
            "entries_sha256": hashlib.sha256(open(ROOT / a.entries, "rb").read()).hexdigest(),
            "force_quit": sum(r["force_quit"] for r in rows), "guard_blocks": sum(r["guard_blocks"] for r in rows),
            "inference_errors": sum(bool(r["inference_error"]) for r in rows), "generations": sum(r["n_generations"] for r in rows),
            "prompt_tokens": sum(r["prompt_tokens"] for r in rows), "output_tokens": sum(r["output_tokens"] for r in rows)}
    Path(a.out + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
