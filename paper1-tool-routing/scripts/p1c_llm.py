"""Paper 1 / P1-C, P1-D: frozen-LLM routing through a vLLM endpoint (workstation side, greedy decoding).

  python paper1-tool-routing/scripts/p1c_llm.py --model base --mode zero --suite main --out results/paper1_runs/w1/base_zero_main.jsonl
Suites:
  main        dev + confirm (all tracks)
  robust      confirm seen + unseen_tool items x VARIANTS (description, Tool-ID form, ordering)
  retrieval   confirm scale K=100 items filtered to the top-k candidates by BM25 or embedding (k = 5, 10)
  latency     200 confirm items (K = 10), one request at a time (P50 / P95 latency without batching)
Output rows: id, split, track, label, variant, raw, pred, outcome, latency_s, n_prompt, n_out (per-item outputs are
gitignored; only aggregates are published).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing import llm as L  # noqa: E402
from routing.core import outcome  # noqa: E402
from src.inference.client import CompletionClient  # noqa: E402

BENCH = ROOT / "data/processed/paper1/bench"


def load(split):
    return [json.loads(l) for l in open(BENCH / f"{split}.jsonl")]


def retrieval_items(confirm, emb_path=None):
    import copy
    from routing.baselines import BM25Router, EmbeddingRouter
    reg = [json.loads(l) for l in open(ROOT / "data/processed/paper1/registry.jsonl")]
    bm = BM25Router([f"{t['name']}: {t['description']}" for t in reg])
    rts = [("bm25", bm)]
    if emb_path and Path(emb_path).exists():
        from routing.embed import load_embeddings
        rts.append(("embedding", EmbeddingRouter(load_embeddings(emb_path))))
    out = []
    for ex in confirm:
        if ex["track"] != "scale" or ex["k"] != 100:
            continue
        for name, r in rts:
            sc = r.scores(ex)
            order = sorted(range(len(sc)), key=lambda i: -sc[i])
            for k in (5, 10):
                e = copy.deepcopy(ex)
                e["candidates"] = [ex["candidates"][i] for i in order[:k]]
                e["k"] = k
                e["id"] = f"{ex['id']}::ret_{name}_{k}"
                e["variant"] = f"ret_{name}_{k}"
                e["retrieval_recall"] = (ex["label"] == "no_call") or any(c["tool_id"] in ex["gold"] for c in e["candidates"])
                out.append(e)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", default="zero", choices=["zero", "few", "native"])
    ap.add_argument("--suite", default="main", choices=["main", "robust", "retrieval", "latency"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18100")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--max-prompt-tokens", type=int, default=30000)
    ap.add_argument("--emb", default=None)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N items only")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    shots = L.pick_shots(load("train")) if a.mode == "few" else ()
    if a.suite == "main":
        items = load("dev") + load("confirm")
    elif a.suite == "robust":
        base = [e for e in load("confirm") if e["track"] in ("seen", "unseen_tool")]
        items = [dict(e, variant="default") for e in base] + [L.variant(e, v) for e in base for v in L.VARIANTS]
    elif a.suite == "retrieval":
        items = retrieval_items(load("confirm"), a.emb)
    else:
        items = [e for e in load("confirm") if e["track"] in ("seen", "unseen_tool")][:200]
        a.workers = 1
    if a.limit:
        items = items[: a.limit]
    max_tokens = 128 if a.mode == "native" else a.max_tokens
    cl = CompletionClient(a.endpoint, a.model, max_tokens=max_tokens)   # the client appends /v1/completions
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    def one(ex):
        p = L.render(tok, ex, a.mode, shots)
        n = len(tok(p)["input_ids"])
        if n > a.max_prompt_tokens:
            return ex, None, n, 0, 0.0, "skipped_context"
        t0 = time.perf_counter()
        c = cl.complete(p, max_tokens=max_tokens)
        return ex, c.text, c.n_prompt_tokens or n, c.n_output_tokens, time.perf_counter() - t0, None

    t0 = time.perf_counter()
    rows = []
    with cf.ThreadPoolExecutor(a.workers) as pool:
        for ex, text, npr, nout, lat, skip in pool.map(one, items):
            pred = "SKIPPED" if skip else L.parse(text, ex, a.mode)
            rows.append({"id": ex["id"], "split": ex["split"], "track": ex["track"], "label": ex["label"], "k": ex["k"],
                         "variant": ex.get("variant", "default"), "raw": (text or "")[:200], "pred": pred,
                         "outcome": "skipped" if skip else outcome(pred, ex), "latency_s": round(lat, 4), "n_prompt": npr,
                         "n_out": nout, **({"retrieval_recall": ex["retrieval_recall"]} if "retrieval_recall" in ex else {})})
    wall = time.perf_counter() - t0
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    meta = {"model": a.model, "mode": a.mode, "suite": a.suite, "n": len(rows), "wall_s": round(wall, 2), "workers": a.workers,
            "throughput_per_s": round(len(rows) / wall, 2), "skipped": sum(r["outcome"] == "skipped" for r in rows),
            "accuracy_all": round(sum(r["outcome"] in ("correct_tool", "correct_no_call") for r in rows) / max(1, len(rows)), 4)}
    Path(a.out + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
