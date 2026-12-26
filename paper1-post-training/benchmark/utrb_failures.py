"""Paper 1 UTRB (D-094): failure analysis on UTRB-v1 from stored predictions (CPU) -> results/UTRB_failures.json

Wrong-tool picks (joint routing, tool items): is the chosen tool a near-duplicate of the gold (bge-m3 cosine >= 0.70), is the
item flagged / lexically ambiguous, distribution by K. Unnecessary calls (NO_CALL items): how close the chosen tool is to the
request (bge-m3 cosine request vs "name: description", and its BM25 rank among the candidates), compared with correct calls on
tool items: a high similarity means the NO_CALL item offers a plausibly applicable tool (label-validity question, D-085 caveat).
Complementarity: items Kimi gets right and the strongest small models get wrong, and vice versa.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utrb_common as U  # noqa: E402
import utrb_compare as C  # noqa: E402
import utrb_cpu_baselines as CB  # noqa: E402

MODELS = ["sft_orig", "sft_hn", "grpo_anc", "grpo_orig", "qwen7b_base", "kimi_k31", "bm25", "bge_m3"]


def main():
    from routing.baselines import tool_text
    man = json.load(open(C.BM / "manifests/utrb_v1.json"))
    sup = json.load(open(C.BM / "manifests/utrb_v1_supplementary.json"))["items"]
    ann, ids = man["annotations"], man["item_ids"]
    items = {e["id"]: e for e in U.rows(U.DATASETS["n2_eval"][0])}
    Emb = CB.load_emb()
    rows = {}
    for m in MODELS:
        if m in C.JOINT:
            rows[m] = {r["id"]: r for r in U.rows(C.RUN / f"{C.JOINT[m]}.jsonl")}
        elif m == "kimi_k31":
            rows[m] = C.kimi_rows()[0]
        else:
            rows[m] = {r["id"]: r for r in U.rows(C.RUN / f"utrb_cpu/{'embedding' if m == 'bge_m3' else m}.jsonl")}
    tool = [i for i in ids if ann[i]["label"] == "tool"]
    nc = [i for i in ids if ann[i]["label"] == "no_call"]

    def cand(e, tid):
        return next((c for c in e["candidates"] if c["tool_id"] == tid), None)

    def cos(a, b):
        return float(Emb[a] @ Emb[b]) if a in Emb and b in Emb else None
    out = {}
    for m, rs in rows.items():
        wrong = [i for i in tool if rs[i]["outcome"] == "wrong_tool"]
        nd, gc = [], []
        for i in wrong:
            e = items[i]
            g, ch = U.gold_tool(e), cand(e, rs[i]["pred"])
            c_ = cos(tool_text(g), tool_text(ch)) if ch else None
            if c_ is not None:
                gc.append(c_)
                nd.append(c_ >= 0.70)
        un = [i for i in nc if rs[i]["outcome"] == "unnecessary_call"]
        rq_un = [cos(items[i]["request"], tool_text(cand(items[i], rs[i]["pred"]))) for i in un if cand(items[i], rs[i]["pred"])]
        ok = [i for i in tool if rs[i]["outcome"] == "correct_tool"]
        rq_ok = [cos(items[i]["request"], tool_text(cand(items[i], rs[i]["pred"]))) for i in ok]
        out[m] = {"wrong_tool_items": len(wrong),
                  "wrong_pick_is_near_duplicate_share": round(float(np.mean(nd)), 3) if nd else None,
                  "wrong_pick_gold_cosine_mean": round(float(np.mean(gc)), 3) if gc else None,
                  "wrong_on_flagged_or_lexically_ambiguous_share": round(float(np.mean([ann[i]["flag_ambiguous"] or sup[i]["lexically_ambiguous"] for i in wrong])), 3) if wrong else None,
                  "wrong_by_k": dict(collections.Counter(str(ann[i]["k"]) for i in wrong)),
                  "unnecessary_calls": len(un),
                  "unnecessary_call_request_tool_cosine_mean": round(float(np.nanmean([x for x in rq_un if x is not None])), 3) if rq_un else None,
                  "correct_call_request_tool_cosine_mean": round(float(np.nanmean([x for x in rq_ok if x is not None])), 3) if rq_ok else None,
                  "missed_calls": sum(rs[i]["outcome"] == "missed_call" for i in tool)}
    # complementarity on tool items (joint correct tool)
    comp = {}
    ct = {m: {i: rows[m][i]["outcome"] == "correct_tool" for i in tool} for m in rows}
    for s in ("sft_orig", "grpo_anc", "qwen7b_base"):
        both = sum(ct["kimi_k31"][i] and ct[s][i] for i in tool)
        k_only = sum(ct["kimi_k31"][i] and not ct[s][i] for i in tool)
        s_only = sum(ct[s][i] and not ct["kimi_k31"][i] for i in tool)
        k_only_hd = sum(ct["kimi_k31"][i] and not ct[s][i] for i in tool if ann[i]["high_density"])
        comp[f"kimi_vs_{s}"] = {"both_correct": both, "kimi_only": k_only, "small_only": s_only, "neither": len(tool) - both - k_only - s_only,
                                "kimi_only_high_density": k_only_hd}
    # NO_CALL item kinds (Kimi vs N2-trained arm)
    kinds = collections.Counter()
    for i in nc:
        kinds[(rows["kimi_k31"][i]["outcome"], rows["sft_hn"][i]["outcome"])] += 1
    res = {"decision": "D-094", "per_model": out, "complementarity_tool_items": comp,
           "nocall_items_kimi_x_sft_hn": {f"kimi:{a} | sft_hn:{b}": n for (a, b), n in kinds.items()}}
    (U.ROOT / "results/UTRB_failures.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
