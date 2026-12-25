"""Paper 1 / P1-E: derive the LLM evaluation suites from the frozen P1-E sets (CPU, deterministic).

  python paper1-tool-routing/scripts/p1e_items.py [--emb data/processed/paper1/embeddings.npz,data/processed/paper1/p1e_embeddings.npz]
Writes data/processed/paper1/bench_e/llm/<suite>.jsonl (gitignored):
  main      every non-scale P1-E item (dev + confirm, all tracks) + the cross-domain set
  scale     nested registry-size items K = 5 / 10 / 20 / 50 / 100
  rot       paired position study on a fixed subset of single-gold K = 10 items: 10 cyclic rotations (the gold visits
            every position exactly once), reversed order and BM25-ranked order; NO_CALL items are rotated the same way
  ret_bm25  BM25 top-k subsets (retrieval-ranked order): core K = 10 items (k = 3, 5) and scale items (k = 3/5/10/20 < K)
  ret_emb   the same with bge-m3 embedding retrieval (needs --emb)
  latency   40 dev scale items per K in {3, 5, 10, 20, 50, 100} (single-stream latency only; not scored)
  regress   600 P1-B confirm items (seen + unseen_tool, the P1-D robustness base) to re-check the P1-C pipeline
Every derived item keeps the base item's split, gold and label, and records base_id, variant and retrieval_recall.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-tool-routing/scripts"))
from routing.baselines import BM25Router, EmbeddingRouter  # noqa: E402

BE = ROOT / "data/processed/paper1/bench_e"
OUT = BE / "llm"
ROT_TRACKS = ("std", "similar", "lex_low", "nc_irrelevant", "nc_removed")
ROT_N = {"e_dev": (100, 40), "e_confirm": (250, 90)}      # (tool, no_call) items per split


def load(p):
    return [json.loads(l) for l in open(p)]


def registry_bm25():
    from p1b_build import tool_group
    reg = [json.loads(l) for l in open(ROOT / "data/processed/paper1/registry.jsonl")]
    return BM25Router([f"{t['name']}: {t['description']}" for t in reg if tool_group(t["name"]) != "paper2"])


def load_emb(paths):
    from routing.embed import load_embeddings
    emb = {}
    for p in paths.split(","):
        if Path(p).exists():
            emb.update(load_embeddings(p))
    return emb


def derive(ex, cands, variant):
    e = copy.deepcopy(ex)
    e["candidates"] = cands
    e["k"] = len(cands)
    e["base_id"] = ex["id"]
    e["id"] = f"{ex['id']}::{variant}"
    e["variant"] = variant
    e["retrieval_recall"] = ex["label"] == "no_call" or any(c["tool_id"] in ex["gold"] for c in cands)
    return e


def retrieval(items, router, name, ks_for):
    out = []
    for ex in items:
        sc = router.scores(ex)
        order = sorted(range(len(sc)), key=lambda i: (-sc[i], i))
        for k in ks_for(ex):
            out.append(derive(ex, [ex["candidates"][i] for i in order[:k]], f"ret_{name}_{k}"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default=None)
    ap.add_argument("--only", default=None, help="comma list of suites to (re)write")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    dev, conf = load(BE / "dev.jsonl"), load(BE / "confirm.jsonl")
    xd = load(BE / "xdomain_dev.jsonl") + load(BE / "xdomain_confirm.jsonl")
    allx = dev + conf
    core = [e for e in allx if e["track"] in ("std", "nc_irrelevant", "nc_removed", "similar", "lex_low", "family")]
    scale = [e for e in allx if e["track"] == "scale"]
    suites = {}
    suites["main"] = [dict(e, variant="default", base_id=e["id"]) for e in allx if e["track"] != "scale"] + \
                     [dict(e, variant="default", base_id=e["id"]) for e in xd]
    suites["scale"] = [dict(e, variant="default", base_id=e["id"]) for e in scale]
    bm = registry_bm25()
    # position study
    rot = []
    for split, (nt, nn) in ROT_N.items():
        pool = [e for e in allx if e["split"] == split and e["track"] in ROT_TRACKS and e["k"] == 10 and len(e["gold"]) == 1]
        rng = random.Random(f"p1e_rot:{split}")
        rng.shuffle(pool)
        pick = [e for e in pool if e["label"] == "tool"][:nt] + [e for e in pool if e["label"] == "no_call"][:nn]
        for ex in pick:
            c = ex["candidates"]
            p0 = next((i for i, x in enumerate(c) if x["tool_id"] in ex["gold"]), 0)
            for r in range(10):
                s = (p0 - r) % 10           # rotate so that the gold lands at position r
                rot.append(dict(derive(ex, c[s:] + c[:s], f"rot{r}"), gold_pos=r if ex["label"] == "tool" else None))
            rot.append(dict(derive(ex, c[::-1], "reversed"), gold_pos=9 - p0 if ex["label"] == "tool" else None))
            sc = bm.scores(ex)
            order = sorted(range(10), key=lambda i: (-sc[i], i))
            rot.append(dict(derive(ex, [c[i] for i in order], "bm25_ranked"),
                            gold_pos=order.index(p0) if ex["label"] == "tool" else None))
            rot.append(dict(derive(ex, c, "original"), gold_pos=p0 if ex["label"] == "tool" else None))
    suites["rot"] = rot
    ks_core = lambda ex: (3, 5)  # noqa: E731
    ks_scale = lambda ex: [k for k in (3, 5, 10, 20) if k < ex["k"]]  # noqa: E731
    suites["ret_bm25"] = retrieval(core, bm, "bm25", ks_core) + retrieval(scale, bm, "bm25", ks_scale)
    if a.emb:
        emb = load_emb(a.emb)
        missing = sum(e["request"] not in emb for e in core + scale)
        if missing:
            raise SystemExit(f"{missing} requests have no embedding")
        er = EmbeddingRouter(emb)
        suites["ret_emb"] = retrieval(core, er, "emb", ks_core) + retrieval(scale, er, "emb", ks_scale)
    lat = []
    for K in (3, 5, 10, 20, 50, 100):
        if K in (3,):
            src = retrieval([e for e in scale if e["split"] == "e_dev" and e["k"] == 10], bm, "bm25", lambda ex: (3,))
        else:
            src = [e for e in scale if e["split"] == "e_dev" and e["k"] == K]
        lat += [dict(e, variant=f"lat_k{K}", base_id=e.get("base_id", e["id"])) for e in src[:40]]
    suites["latency"] = lat
    old = [e for e in load(ROOT / "data/processed/paper1/bench/confirm.jsonl") if e["track"] in ("seen", "unseen_tool")]
    random.Random("p1e_regress").shuffle(old)
    suites["regress"] = [dict(e, variant="default", base_id=e["id"]) for e in old[:600]]
    OUT.mkdir(parents=True, exist_ok=True)
    for k, v in suites.items():
        if only and k not in only:
            continue
        with open(OUT / f"{k}.jsonl", "w") as f:
            for e in v:
                f.write(json.dumps(e, sort_keys=True) + "\n")
        print(k, len(v), "recall" if k.startswith("ret") else "",
              round(sum(e["retrieval_recall"] for e in v) / len(v), 3) if k.startswith("ret") else "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
