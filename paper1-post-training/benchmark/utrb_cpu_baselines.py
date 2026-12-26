"""Paper 1 UTRB (D-094): traditional / retrieval baselines on the N2 eval file (UTRB-v1 superset), CPU only.

  .venv/bin/python paper1-post-training/benchmark/utrb_cpu_baselines.py -> results/pt_runs/utrb_cpu/<router>.jsonl + .meta.json
The P1-B implementations, unchanged (paper1-tool-routing/routing/baselines.py; p1c_baselines.py construction):
  random_uniform  uniform over candidates + NO_CALL (seed 0)
  random_prior    NO_CALL with the Baseline-train NO_CALL share, else a uniform candidate (seed 0)
  keyword         count of request content tokens in "name: description"
  bm25            BM25 (k1 1.2, b 0.75) with document frequencies over the registry minus the Paper 2 group (as P1-B)
  embedding       bge-m3 cosine (dense CLS, L2-normalised; revision in manifests/utrb_embeddings.json), request vs "name: description"
  supervised_lr / supervised_lr_emb  the P1-C two-stage logistic regression, fitted on the Baseline TRAIN split exactly as
                  in P1-C (deterministic numpy gradient descent); reproduction is checked against the stored P1-C predictions
NO_CALL thresholds: tuned on N2 dev only (max dev joint accuracy, ties -> smaller threshold; the P1-B rule). Each row
also stores the forced choice (argmax score; random: a uniform candidate) and the gold's rank (recall@3 / @5).
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("", "paper1-tool-routing", "paper1-tool-routing/scripts"):
    sys.path.insert(0, str(ROOT / p))
from routing import baselines as RB  # noqa: E402
from routing.core import NO_CALL, outcome  # noqa: E402

OUT = ROOT / "results/pt_runs/utrb_cpu"
EMB = ["data/processed/paper1/embeddings.npz", "data/processed/pt/n2_embeddings.npz", "data/processed/paper1/p1e_embeddings.npz",
       "data/processed/pt/utrb/utrb_embeddings.npz", "data/processed/pt/utrb/confirm2_embeddings.npz"]


def rows(p):
    return [json.loads(l) for l in open(ROOT / p)]


def load_emb():
    E = {}
    for f in EMB:
        if not (ROOT / f).exists():
            continue
        d = np.load(ROOT / f, allow_pickle=False)
        V = d["vectors"].astype(np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
        E.update(zip(json.loads(str(d["texts"])), V))
    return E


def scores_of(r, ex):
    if isinstance(r, RB.SupervisedRouter):
        F, _, _ = r.feats(ex)
        return list(r._rank_scores(F))
    return r.scores(ex)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/processed/pt/n2/eval.jsonl")
    ap.add_argument("--out", default=None, help="output directory (default results/pt_runs/utrb_cpu)")
    ap.add_argument("--frozen-tau-from", default=None, help="directory of <router>.meta.json whose tau_n2dev is reused (no retuning)")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = ROOT / a.out
    if "/pt/n8/" in a.items and __import__("os").environ.get("PT_N8_CONFIRM_APPROVED") != "1":
        raise SystemExit("refusing to evaluate the sealed N2-confirm2 set without PT_N8_CONFIRM_APPROVED=1")
    from p1b_build import tool_group
    reg = [json.loads(l) for l in open(ROOT / "data/processed/paper1/registry.jsonl")]
    bm = RB.BM25Router([f"{t['name']}: {t['description']}" for t in reg if tool_group(t["name"]) != "paper2"])
    emb = RB.EmbeddingRouter(load_emb())
    btr, bdv, bcf = rows("data/processed/paper1/bench/train.jsonl"), rows("data/processed/paper1/bench/dev.jsonl"), rows("data/processed/paper1/bench/confirm.jsonl")
    sup = RB.SupervisedRouter(bm).fit(btr)
    sup.name = "supervised_lr"
    sup2 = RB.SupervisedRouter(bm, emb).fit(btr)
    sup2.name = "supervised_lr_emb"
    # reproduction of the frozen P1-C supervised baselines (Baseline dev threshold -> Baseline confirm predictions)
    repro = {}
    for r in (sup, sup2):
        r.tune(bdv)
        old = {x["id"]: x["pred"] for x in rows(f"results/paper1_runs/cpu/{r.name}.jsonl") if x["split"] == "confirm"}
        new = {ex["id"]: r.route_ex(ex) for ex in bcf}
        repro[r.name] = {"baseline_confirm_items": len(old), "identical_predictions": sum(new[i] == old[i] for i in old),
                         "tau_baseline_dev": float(r.tau)}
    dev, ev = rows("data/processed/pt/n2/dev.jsonl"), rows(a.items)
    p_nc = sum(e["label"] == "no_call" for e in btr) / len(btr)
    routers = [RB.RandomRouter(0), RB.RandomRouter(0, p_no_call=p_nc), RB.KeywordRouter(), bm, emb, sup, sup2]
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"decision": "D-094", "reproduction_of_p1c_supervised": repro, "routers": {}}
    for r in routers:
        tau = None
        if hasattr(r, "tune"):
            if a.frozen_tau_from:
                tau = json.load(open(ROOT / a.frozen_tau_from / f"{r.name}.meta.json"))["tau_n2dev"]
                r.tau = tau
            else:
                tau = float(r.tune(dev))
        frng = random.Random(1)
        out = []
        t0 = time.perf_counter()
        for ex in ev:
            pred = r.route_ex(ex)
            if isinstance(r, RB.RandomRouter):
                f, rank = frng.choice(ex["candidates"])["tool_id"], None
            else:
                s = scores_of(r, ex)
                order = list(np.argsort(-np.array(s), kind="stable"))
                f = ex["candidates"][int(order[0])]["tool_id"]
                g = [k for k, c in enumerate(ex["candidates"]) if c["tool_id"] in ex["gold"]]
                rank = (order.index(g[0]) + 1) if g else None
            row = {"id": ex["id"], "split": ex["split"], "track": ex["track"], "label": ex["label"], "k": ex["k"], "cond": "cpu_router",
                   "model": r.name, "pred": pred, "outcome": outcome(pred, ex), "gold_rank": rank}
            if ex["label"] == "tool":
                row.update(forced=f, forced_outcome="correct_tool" if f in ex["gold"] else "wrong_tool")
            out.append(row)
        ms = 1000 * (time.perf_counter() - t0) / len(ev)
        for x in out:
            x["latency_ms_cpu"] = round(ms, 4)
        with open(OUT / f"{r.name}.jsonl", "w") as fh:
            for x in out:
                fh.write(json.dumps(x) + "\n")
        meta = {"router": r.name, "tau_n2dev": tau, "ms_per_item_cpu_one_core": round(ms, 4),
                "config": {"random_uniform": "seed 0", "random_prior": f"seed 0, p_no_call {p_nc:.4f} (Baseline train)",
                           "keyword": "request content tokens in name: description", "bm25": "k1 1.2, b 0.75, registry IDF minus Paper 2 group",
                           "embedding": "bge-m3 dense CLS cosine (revision 5617a9f6; request embeddings CPU, see manifests/utrb_embeddings.json)",
                           "supervised_lr": "P1-C two-stage LR (lexical), fitted on Baseline train", "supervised_lr_emb": "P1-C two-stage LR (lexical + bge-m3), fitted on Baseline train"}[r.name],
                "calibration": ("frozen N2-dev threshold copied from " + a.frozen_tau_from if a.frozen_tau_from else "NO_CALL threshold maximising N2-dev joint accuracy (ties -> smaller)") if tau is not None else "none", "items": a.items}
        (OUT / f"{r.name}.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        summary["routers"][r.name] = meta
        print(r.name, meta["tau_n2dev"], meta["ms_per_item_cpu_one_core"])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(repro, indent=1))


if __name__ == "__main__":
    main()
