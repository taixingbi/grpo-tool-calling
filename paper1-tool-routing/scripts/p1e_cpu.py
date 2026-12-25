"""Paper 1 / P1-E: non-LLM routers on the P1-E sets (CPU). Stores every candidate score so that thresholds, margins
and confidence gates can be fitted later on dev only. Confirm rows are written under sealed/ (D-069).

  python paper1-tool-routing/scripts/p1e_cpu.py --emb data/processed/paper1/embeddings.npz,data/processed/paper1/p1e_embeddings.npz
Routers: keyword, bm25 (registry IDF), embedding (bge-m3 cosine; the request embedding is precomputed, its cost is
measured separately), supervised_lr_emb (P1-C two-stage reference trained on the P1-B training split; its call
gate threshold is re-tuned on P1-E dev). Suites: main (incl. cross-domain) and scale.
Per-item CPU time is measured on one workstation core (Apple Silicon), excluding the embedding forward pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-tool-routing/scripts"))
from routing import baselines as RB  # noqa: E402

LLM = ROOT / "data/processed/paper1/bench_e/llm"
OUT = ROOT / "results/paper1_runs/p1e/cpu"


def split_class(s):
    return "confirm" if s in ("e_confirm", "x_confirm") else "dev"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default=None)
    a = ap.parse_args()
    from p1b_build import tool_group
    reg = [json.loads(l) for l in open(ROOT / "data/processed/paper1/registry.jsonl")]
    bm = RB.BM25Router([f"{t['name']}: {t['description']}" for t in reg if tool_group(t["name"]) != "paper2"])
    routers = [RB.KeywordRouter(), bm]
    emb = None
    if a.emb:
        from routing.embed import load_embeddings
        E = {}
        for p in a.emb.split(","):
            E.update(load_embeddings(p))
        emb = RB.EmbeddingRouter(E)
        routers.append(emb)
        tr = [json.loads(l) for l in open(ROOT / "data/processed/paper1/bench/train.jsonl")]
        sup = RB.SupervisedRouter(bm, emb).fit(tr)
        sup.name = "supervised_lr_emb"
    items = [json.loads(l) for s in ("main", "scale") for l in open(LLM / f"{s}.jsonl")]
    (OUT / "sealed").mkdir(parents=True, exist_ok=True)
    sealed = {}
    for r in routers + ([sup] if emb else []):
        rows = []
        for ex in items:
            t0 = time.perf_counter()
            if emb is not None and r is sup:
                pc, F = sup.p_call(ex)
                sc = [float(x) for x in sup._rank_scores(F)]
                extra = {"p_call": pc}
            else:
                sc = [float(x) for x in r.scores(ex)]
                extra = {}
            dt = time.perf_counter() - t0
            rows.append({"id": ex["id"], "split": ex["split"], "track": ex["track"], "label": ex["label"], "k": ex["k"],
                         "domain": ex.get("domain"), "scores": [round(x, 5) for x in sc],
                         "tool_ids": [c["tool_id"] for c in ex["candidates"]], "cpu_s": round(dt, 6), **extra})
        for sc_ in ("dev", "confirm"):
            rs = [x for x in rows if split_class(x["split"]) == sc_]
            p = (OUT / "sealed" if sc_ == "confirm" else OUT) / f"{r.name}.{sc_}.jsonl"
            with open(p, "w") as f:
                for x in rs:
                    f.write(json.dumps(x) + "\n")
            if sc_ == "confirm":
                sealed[p.name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n": len(rs),
                                  "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        print(r.name, len(rows), "mean cpu ms", round(1000 * sum(x["cpu_s"] for x in rows) / len(rows), 3), flush=True)
    (OUT / "sealed" / "SEALED.json").write_text(json.dumps(sealed, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
