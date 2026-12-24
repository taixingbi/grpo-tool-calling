"""Paper 1 / P1-C: non-LLM baselines (CPU). NO_CALL thresholds are tuned on dev only; confirm is scored once.

  python paper1-tool-routing/scripts/p1c_baselines.py [--emb data/processed/paper1/embeddings.npz]
Per-item predictions -> results/paper1_runs/cpu/<router>.jsonl (gitignored); a summary is printed. Routers:
random_uniform, random_prior, keyword, bm25, [embedding], supervised_lr (lexical features), [supervised_lr_emb].
Latency: wall time per item on one CPU core of the workstation (Apple Silicon), excluding embedding computation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing import baselines as RB  # noqa: E402
from routing.core import metrics, outcome  # noqa: E402

BENCH = ROOT / "data/processed/paper1/bench"
OUT = ROOT / "results/paper1_runs/cpu"


def load(s):
    return [json.loads(l) for l in open(BENCH / f"{s}.jsonl")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default=None)
    a = ap.parse_args()
    tr, dv, cf = load("train"), load("dev"), load("confirm")
    reg = [json.loads(l) for l in open(ROOT / "data/processed/paper1/registry.jsonl")]
    sys.path.insert(0, str(ROOT / "paper1-tool-routing/scripts"))
    from p1b_build import tool_group
    reg_texts = [f"{t['name']}: {t['description']}" for t in reg if tool_group(t["name"]) != "paper2"]
    bm = RB.BM25Router(reg_texts)
    routers = [RB.RandomRouter(0), RB.RandomRouter(0, p_no_call=sum(e["label"] == "no_call" for e in tr) / len(tr)),
               RB.KeywordRouter(), bm]
    emb = None
    if a.emb:
        from routing.embed import load_embeddings
        emb = RB.EmbeddingRouter(load_embeddings(a.emb))
        routers.append(emb)
    sup = RB.SupervisedRouter(bm).fit(tr)
    routers.append(sup)
    if emb:
        s2 = RB.SupervisedRouter(bm, emb).fit(tr)
        s2.name = "supervised_lr_emb"
        routers.append(s2)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for r in routers:
        if hasattr(r, "tune"):
            r.tune(dv)
        rows = []
        for split, data in (("dev", dv), ("confirm", cf)):
            t0 = time.perf_counter()
            preds = {}
            for ex in data:
                preds[ex["id"]] = r.route_ex(ex)
            per = (time.perf_counter() - t0) / len(data)
            for ex in data:
                rows.append({"id": ex["id"], "split": split, "track": ex["track"], "label": ex["label"], "k": ex["k"],
                             "variant": "default", "pred": preds[ex["id"]], "outcome": outcome(preds[ex["id"]], ex)})
            m = metrics(data, preds)
            summary[f"{r.name}:{split}"] = {"joint": m["joint_accuracy"], "ms_per_item": round(1000 * per, 3),
                                            "tau": getattr(r, "tau", None)}
        with open(OUT / f"{r.name}.jsonl", "w") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")
        (OUT / f"{r.name}.meta.json").write_text(json.dumps({"router": r.name, "tau": getattr(r, "tau", None),
                                                             "ms_per_item": {k.split(":")[1]: v["ms_per_item"] for k, v in summary.items() if k.startswith(r.name + ":")}}, default=float) + "\n")
    if hasattr(sup, "w"):
        print("supervised weights", [round(float(x), 3) for x in sup.w])
    for k, v in summary.items():
        print(k, v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
