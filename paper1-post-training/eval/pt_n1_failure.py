"""Paper 1 / N1 (D-084): failure-mechanism analysis from existing predictions, probes and train logs (CPU, no new runs).

  python paper1-post-training/eval/pt_n1_failure.py      # -> results/PT_N1_failure_mechanisms.json
Uses: Paper 1 confirm predictions (SFT x3, GRPO x3, base, SFT->GRPO, 7B, Kimi), Baseline scale predictions
(matched R_name interface), dev reward probes (n = 8 samples at T = 1), GRPO train logs, bge-m3 tool embeddings
(data/processed/paper1/embeddings.npz + data/processed/pt/n2_embeddings.npz).
Per wrong-tool error: cosine(gold, chosen) and description-token Jaccard; rank of the chosen tool among all distractors by
similarity to the gold (rank 1 = the most gold-like distractor); BM25 agreement; gold / chosen position.
"""
from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-post-training/eval"))
from routing import evalx as X  # noqa: E402
from routing.core import tokens  # noqa: E402
import pt_r_subsets as SUB  # noqa: E402

R = ROOT / "results/pt_runs"
PT = ROOT / "data/processed/pt"
BED = Path("/Volumes/kingston/paper/model-serving/bedrock-runtime/results/tool_routing")


def emb():
    E = {}
    for f in (ROOT / "data/processed/paper1/embeddings.npz", PT / "n2_embeddings.npz"):
        if f.exists():
            d = np.load(f, allow_pickle=False)
            V = d["vectors"].astype(np.float32)
            V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
            E.update(zip(json.loads(str(d["texts"])), V))
    return E


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))} if Path(p).exists() else None


def kimi(run):
    p = BED / run / "results.jsonl"
    out = {}
    for r in map(json.loads, open(p)):
        if r["ok"]:
            out[r["id"]] = {"pred": r["pred"]}
    return out


def jac(a, b):
    return len(a & b) / max(1, len(a | b))


def analyse_errors(name, rows, items, E, tags=None):
    """wrong-tool errors: similarity of the chosen tool to the gold relative to the other distractors"""
    recs = []
    for i, e in items.items():
        r = rows.get(i)
        if r is None or e["label"] != "tool":
            continue
        o = X.outcome_x(r["pred"], e)
        if o != "wrong_tool":
            continue
        g = next(c for c in e["candidates"] if c["tool_id"] in e["gold"])
        ch = next(c for c in e["candidates"] if c["tool_id"] == r["pred"])
        tx = lambda c: f"{c['name']}: {c['description']}"  # noqa: E731
        dis = [c for c in e["candidates"] if c["tool_id"] not in e["gold"]]
        if tx(g) in E and all(tx(c) in E for c in dis):
            sims = sorted(((float(E[tx(g)] @ E[tx(c)]), c["tool_id"]) for c in dis), reverse=True)
            rank = next(k for k, (_, t) in enumerate(sims) if t == ch["tool_id"]) + 1
            cos = float(E[tx(g)] @ E[tx(ch)])
            med = float(np.median([s for s, _ in sims]))
        else:
            rank, cos, med = None, None, None
        recs.append({"id": i, "track": e["track"], "k": e["k"], "cos_gold_chosen": cos, "median_cos_gold_distractor": med,
                     "chosen_rank_by_gold_similarity": rank, "jaccard_gold_chosen": jac(set(tokens(g["description"])), set(tokens(ch["description"]))),
                     "gold_pos": e["candidates"].index(g), "chosen_pos": e["candidates"].index(ch),
                     "bm25_agrees": (tags or {}).get(i, {}).get("lex_agrees")})
    n = len(recs)
    if not n:
        return {"n_wrong_tool": 0}
    rk = [x["chosen_rank_by_gold_similarity"] for x in recs if x["chosen_rank_by_gold_similarity"]]
    cs = [x["cos_gold_chosen"] for x in recs if x["cos_gold_chosen"] is not None]
    md = [x["median_cos_gold_distractor"] for x in recs if x["median_cos_gold_distractor"] is not None]
    return {"n_wrong_tool": n, "embedding_coverage": len(rk),
            "chosen_is_most_gold_similar_distractor": round(sum(r_ == 1 for r_ in rk) / len(rk), 3) if rk else None,
            "chosen_in_top3_gold_similar": round(sum(r_ <= 3 for r_ in rk) / len(rk), 3) if rk else None,
            "mean_cos_gold_chosen": round(statistics.mean(cs), 3) if cs else None,
            "mean_median_cos_gold_distractor": round(statistics.mean(md), 3) if md else None,
            "mean_jaccard_gold_chosen": round(statistics.mean(x["jaccard_gold_chosen"] for x in recs), 3),
            "chosen_pos_last_quartile": round(sum(x["chosen_pos"] >= 0.75 * x["k"] for x in recs) / n, 3),
            "gold_pos_last_quartile": round(sum(x["gold_pos"] >= 0.75 * x["k"] for x in recs) / n, 3),
            "by_track": dict(collections.Counter(x["track"] for x in recs)), "by_k": dict(sorted(collections.Counter(x["k"] for x in recs).items())),
            "bm25_agrees_share": round(sum(bool(x["bm25_agrees"]) for x in recs) / n, 3) if tags else None}


def main() -> int:
    E = emb()
    out = {"decision": "D-084", "embeddings_loaded": len(E)}
    conf = {e["id"]: e for e in map(json.loads, open(PT / "confirm.jsonl"))}
    T = SUB.tags_for("confirm")
    c = lambda m: R / "r1/sealed" / f"conf.{m}.R_name.confirm.jsonl"  # noqa: E731
    runs = {"SFT s42": load(c("sftsel")), "SFT s43": load(c("s43_500")), "SFT s44": load(c("s44_500")), "GRPO s42": load(c("gC150")),
            "Base": load(c("base")), "7B": load(R / "shared7b/sealed/conf7b.Qwen2.5-7B-Instruct.R_name.confirm.jsonl"),
            "Kimi": kimi("20261225T174347Z-56167f")}
    out["confirm_wrong_tool"] = {n: analyse_errors(n, r, conf, E, T) for n, r in runs.items()}
    # random-distractor reference: how often would a random distractor be rank 1?
    hard = [e for e in conf.values() if e["track"] == "hard"]
    out["confirm_hard_mean_k"] = statistics.mean(e["k"] for e in hard)
    sc = {e["id"]: e for e in map(json.loads, open(PT / "f_scale.jsonl"))}
    f = lambda m: R / "f1/sealed" / f"fscale.{m}.R_name.confirm.jsonl"  # noqa: E731
    sruns = {"SFT s42": load(f("sft42")), "GRPO s42": load(f("g42")), "Base": load(f("fbase")),
             "7B": load(R / "shared7b/sealed/fscale7b.Qwen2.5-7B-Instruct.R_name.confirm.jsonl"), "Kimi": kimi("20261225T180404Z-f9e597")}
    out["scale_wrong_tool"] = {}
    for n, r in sruns.items():
        out["scale_wrong_tool"][n] = {f"K={K}": analyse_errors(n, r, {i: e for i, e in sc.items() if e["k"] == K}, E) for K in (20, 100)}
    # probes: does the gold appear in any of 8 sampled rollouts? (dev items; training-pool composition)
    P = {}
    for m in ("base", "sftsel", "gC150", "gC300"):
        p = R / "r1/probe" / f"{m}.dev.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in open(p)]
        P[m] = {}
        for tr in ("seen_tool", "unseen_tool", "nocall", "family", "hard"):
            rr = [x for x in rows if x["track"] == tr]
            if rr:
                P[m][tr] = {"n": len(rr), "gold_in_any_sample": round(sum(x["successes"] > 0 for x in rr) / len(rr), 3),
                            "all_correct": round(sum(x["successes"] == x["n"] for x in rr) / len(rr), 3),
                            "mixed": round(sum(0 < x["successes"] < x["n"] for x in rr) / len(rr), 3),
                            "all_wrong": round(sum(x["successes"] == 0 for x in rr) / len(rr), 3)}
    out["dev_probe_by_track"] = P
    pool = [json.loads(l) for l in open(PT / "grpo_R_name.jsonl")]
    out["grpo_pool_composition"] = {"tracks": dict(collections.Counter(e["track"] for e in pool)), "k": dict(sorted(collections.Counter(len(e["candidates"]) for e in pool).items()))}
    # entropy / exploration from train logs
    ent = {}
    for name, p in (("C_s42", R / "r1/node_logs/grpoC.train_log.jsonl"), ("D_s42", R / "r1/node_logs/grpoD.train_log.jsonl"),
                    ("D2_s42", R / "r1/node_logs/grpoD2.train_log.jsonl")):
        if p.exists():
            L = [json.loads(l) for l in open(p)]
            ent[name] = {"entropy_first10": round(statistics.mean(r["entropy_est"] for r in L[:10]), 4),
                         "entropy_last10": round(statistics.mean(r["entropy_est"] for r in L[-10:]), 4),
                         "mean_completion_len": round(statistics.mean(r["mean_completion_len"] for r in L), 2)}
    out["entropy"] = ent
    (ROOT / "results/PT_N1_failure_mechanisms.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
