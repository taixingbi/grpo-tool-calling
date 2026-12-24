"""Paper 1 / P1-B: benchmark independence and shortcut audit (CPU).

  python paper1-tool-routing/scripts/p1b_audit.py  -> results/P1B_independence_audit.json (aggregates only)
  * request overlap train / dev / confirm (exact, entity-normalised skeleton, word 3-gram Jaccard >= 0.6), per track
  * request overlap with the project's earlier SFT data (P2 xLAM / When2Call / Glaive training rows)
  * tool leakage: unseen-track tools and Paper-2-reserved tools in any training file
  * shortcut checks: gold position, Tool-ID form, lexical-overlap separability of call vs NO_CALL (AUC of the best
    BM25 candidate score), share of tool items whose gold is the top lexical match
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-tool-routing/scripts"))
from routing.core import BM25, norm_name, tokens  # noqa: E402
from scripts.p4g_audit import compare, p2_prompts  # noqa: E402


def load(split):
    return [json.loads(l) for l in open(ROOT / f"data/processed/paper1/bench/{split}.jsonl")]


def auc(pos, neg):
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    r, rank_sum, i = 0, 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        rank_sum += avg * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    n1, n0 = len(pos), len(neg)
    return round((rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0), 4) if n1 and n0 else None


def item_bm25(ex):
    bm = BM25([tokens(c["name"] + " " + c["description"]) for c in ex["candidates"]])
    q = tokens(ex["request"])
    return [bm.score_doc(q, i) for i in range(len(ex["candidates"]))]


def main() -> int:
    tr, dv, cf = load("train"), load("dev"), load("confirm")
    P = lambda rows: [{"text": r["request"], "tools": set(), "family": None} for r in rows]  # noqa: E731
    cache: dict = {}
    PTR, PDV = P(tr), P(dv)   # keep references alive: compare() caches by id()
    out = {"request_overlap": {}, "vs_project_sft": {}, "tool_leakage": {}, "shortcuts": {}, "duplicates": {}}
    for name, rows in (("dev", dv), ("confirm", cf)):
        by = collections.defaultdict(list)
        for r in rows:
            by[r["track"]].append(r)
        out["request_overlap"][f"{name}_vs_train"] = {t: compare(P(v), PTR, cache) for t, v in sorted(by.items())}
    byc = collections.defaultdict(list)
    for r in cf:
        byc[r["track"]].append(r)
    out["request_overlap"]["confirm_vs_dev"] = {t: compare(P(v), PDV, cache) for t, v in sorted(byc.items())}
    sft = {k: p2_prompts(ROOT / f"data/processed/p2/{k}.train.jsonl") for k in ("xlam", "when2call", "glaive_notool")}
    for name, rows in (("dev", dv), ("confirm", cf)):
        out["vs_project_sft"][name] = {k: compare(P(rows), v, cache) for k, v in sft.items()}
        out["vs_project_sft"][name]["items_flagged_used_in_project_sft"] = sum(r["provenance"]["used_in_project_sft"] for r in rows)
    # duplicates inside eval splits (same request text in two items of different tracks, excluding scale nesting)
    for name, rows in (("dev", dv), ("confirm", cf)):
        seen = collections.Counter(r["request"].strip().lower() for r in rows if r["track"] != "scale")
        out["duplicates"][name] = sum(v - 1 for v in seen.values() if v > 1)
    # tool leakage
    train_names = {norm_name(c["name"]) for r in tr for c in r["candidates"]}
    from p1b_build import tool_group as tg  # noqa: E402
    for name, rows in (("dev", dv), ("confirm", cf)):
        un = [r for r in rows if r["track"] == "unseen_tool"]
        out["tool_leakage"][name] = {
            "unseen_track_gold_names_in_train": sum(norm_name(r["gold_name"]) in train_names for r in un if r["gold_name"]),
            "unseen_track_candidate_names_in_train": sum(norm_name(c["name"]) in train_names for r in un for c in r["candidates"]),
            "paper2_tools_anywhere": sum(tg(c["name"]) == "paper2" for r in rows for c in r["candidates"]
                                         if r["track"] not in ("unseen_family",)),
            "seen_track_gold_names_in_train": round(sum(norm_name(r["gold_name"]) in train_names for r in rows
                                                        if r["track"] == "seen" and r["gold_name"]) /
                                                    max(1, sum(1 for r in rows if r["track"] == "seen" and r["gold_name"])), 4)}
    out["tool_leakage"]["train_paper2_tools"] = sum(tg(c["name"]) == "paper2" for r in tr for c in r["candidates"])
    # shortcuts
    for name, rows in (("dev", dv), ("confirm", cf)):
        S = {}
        by = collections.defaultdict(list)
        for r in rows:
            by[r["track"]].append(r)
        for t, v in sorted(by.items()):
            pos = collections.Counter()
            top_lex = n_tool = 0
            mx_tool, mx_nc = [], []
            for r in v:
                sc = item_bm25(r)
                if r["label"] == "tool":
                    i = next(k for k, c in enumerate(r["candidates"]) if c["tool_id"] == r["gold"][0])
                    pos[round(i / max(1, len(r["candidates"]) - 1), 1) if len(r["candidates"]) > 1 else "k1"] += 1
                    n_tool += 1
                    top_lex += sc[i] == max(sc) and sc[i] > 0
                    mx_tool.append(max(sc))
                else:
                    mx_nc.append(max(sc) if sc else 0.0)
            S[t] = {"gold_relative_position_hist": dict(sorted(pos.items(), key=lambda x: str(x[0]))),
                    "gold_is_top_lexical_match": round(top_lex / n_tool, 4) if n_tool else None,
                    "call_vs_nocall_auc_of_max_bm25": auc(mx_tool, mx_nc)}
        out["shortcuts"][name] = S
    ids = [c["tool_id"] for r in cf for c in r["candidates"]]
    out["shortcuts"]["tool_id_form"] = {"pattern": "t_[a-z0-9]{5}", "distinct_ids": len(set(ids)), "n_ids": len(ids),
                                        "gold_ids_distinct": len({r["gold"][0] for r in cf if r["label"] == "tool"})}
    (ROOT / "results/P1B_independence_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out["request_overlap"].items():
        print(k, {t: (x["exact"], x["skeleton_shared"], x["near_dup_j60"]) for t, x in v.items()})
    for k, v in out["vs_project_sft"].items():
        print("sft", k, {t: ((x["exact"], x["skeleton_shared"], x["near_dup_j60"]) if isinstance(x, dict) else x) for t, x in v.items()})
    print("dups", out["duplicates"]); print("leak", out["tool_leakage"])
    for k in ("dev", "confirm"):
        print("shortcut", k, {t: (x["gold_is_top_lexical_match"], x["call_vs_nocall_auc_of_max_bm25"]) for t, x in out["shortcuts"][k].items()})
    print(out["shortcuts"]["tool_id_form"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
