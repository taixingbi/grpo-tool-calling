"""Paper 1 / PT-F2 (D-081): overlap audit of the Baseline P1-B scale benchmark against Paper 1 training data (CPU).

  python paper1-post-training/data/pt_f2_scale_audit.py      # -> results/PT_F2_scale_audit.json
The P1-B scale track holds 300 requests, each shown with K = 5, 10, 20, 50 and 100 candidates (1,500 items). Before
the trained routers are evaluated on it, check for every one of the 300 requests:
  exact      normalised request text equal to a train_sft / train_grpo request
  pid        same source row as a training item
  template   same request skeleton (pt_build skeleton) as a training request
  near_dup   word-trigram Jaccard >= 0.6 with a training request (the pt_build near-duplicate rule)
  gold_tool  gold tool name (normalised) is a TRAINING tool (seen in train_sft / train_grpo candidates)
  cand_tool  share of the item's candidate names that are training tools (per K)
A request with exact / pid / template / near-duplicate overlap would invalidate an unseen-request claim; gold-tool
overlap limits the claim to "unseen requests over (partly) trained tools" (not unseen tools).
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing.core import norm_name  # noqa: E402
from scripts.p4g_audit import grams, norm as anorm, skeleton  # noqa: E402


def main() -> int:
    scale = [e for e in map(json.loads, open(ROOT / "data/processed/paper1/bench/confirm.jsonl")) if e["track"] == "scale"]
    train = [e for s in ("train_sft", "train_grpo") for e in map(json.loads, open(ROOT / f"data/processed/pt/{s}.jsonl"))]
    t_txt = {" ".join(e["request"].lower().split()) for e in train}
    t_pid = {e["provenance"]["pid"] for e in train}
    t_sk = {skeleton(e["request"]) for e in train}
    t_tools = {norm_name(c["name"]) for e in train for c in e["candidates"]}
    t_gr = [grams(anorm(e["request"])) for e in train]
    inv = collections.defaultdict(list)
    for k, g in enumerate(t_gr):
        for x in g:
            inv[x].append(k)

    def near(text):
        g = grams(anorm(text))
        cand = collections.Counter(k for x in g for k in inv.get(x, ())[:4000])
        return max((len(g & t_gr[k]) / max(1, len(g | t_gr[k])) for k, _ in cand.most_common(40)), default=0.0)
    by_req = collections.defaultdict(list)
    for e in scale:
        by_req[e["provenance"]["pid"]].append(e)
    rows = []
    for pid, es in by_req.items():
        e = es[0]
        gold = next((c["name"] for c in e["candidates"] if c["tool_id"] in e["gold"]), None) if e["label"] == "tool" else None
        rows.append({"pid": pid, "label": e["label"], "exact": " ".join(e["request"].lower().split()) in t_txt, "pid_overlap": pid in t_pid,
                     "template": skeleton(e["request"]) in t_sk, "near_dup_max_jaccard": round(near(e["request"]), 3),
                     "gold_tool_trained": (norm_name(gold) in t_tools) if gold else None,
                     "cand_trained_share": {str(x["k"]): round(sum(norm_name(c["name"]) in t_tools for c in x["candidates"]) / len(x["candidates"]), 3) for x in es}})
    n = len(rows)
    tool_rows = [r for r in rows if r["label"] == "tool"]
    out = {"decision": "D-081", "requests": n, "items": len(scale), "k_values": sorted({e["k"] for e in scale}),
           "by_label": dict(collections.Counter(r["label"] for r in rows)),
           "exact_overlap": sum(r["exact"] for r in rows), "pid_overlap": sum(r["pid_overlap"] for r in rows),
           "template_overlap": sum(r["template"] for r in rows), "near_duplicate_ge_0.6": sum(r["near_dup_max_jaccard"] >= 0.6 for r in rows),
           "near_dup_max_jaccard_p95": sorted(r["near_dup_max_jaccard"] for r in rows)[int(0.95 * n)],
           "gold_tool_is_training_tool": {"n_tool_requests": len(tool_rows), "trained": sum(bool(r["gold_tool_trained"]) for r in tool_rows)},
           "mean_candidate_share_trained_tools_by_k": {k: round(sum(r["cand_trained_share"][k] for r in rows) / n, 3) for k in ("5", "10", "20", "50", "100")},
           "same_requests_at_every_k": all(len(es) == 5 for es in by_req.values())}
    bad = out["exact_overlap"] + out["pid_overlap"] + out["template_overlap"] + out["near_duplicate_ge_0.6"]
    out["verdict"] = ("request-level overlap found: scale results for trained models are DESCRIPTIVE only" if bad else
                      "no request-level overlap (exact / source row / template / near duplicate) with Paper 1 training data")
    (ROOT / "results/PT_F2_scale_audit.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
