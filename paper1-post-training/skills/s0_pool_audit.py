"""S0 (D-096): CPU-only audit of the requests still unused anywhere in the project, for a future independent
skill-optimization confirmation set. Reads data only; writes results/S0_pool_audit.json (counts only, no request text).

A pool request is a candidate for the future set iff:
  - category single_tool or no_call (the routing-eligible rows of data/processed/paper1/pool.jsonl);
  - request region (pt_build.region, by template skeleton) is "eval" or "train", counted separately (the "p2" region is
    reserved for Paper 2 and skipped; a future confirmation set must come from "eval", skill-optimization feedback from
    "train");
  - its pid is not in any processed file (Baseline bench / bench_e, every PT / N2 / N8 / N9 split, confirm2) and not in
    the Paper 2 reserved pid list;
  - its text is not an exact normalised match, a template match, a trigram-Jaccard >= 0.5 near-duplicate or a
    TF-IDF >= 0.80 match of any earlier request (utrb_common.TextIndex), nor of an already accepted candidate's template.
confirm2 is read for exclusion only (pid and request text), as in the N9 builder.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-post-training/benchmark"))
import utrb_common as U  # noqa: E402
from pt_build import region  # noqa: E402
from scripts.p4g_audit import skeleton  # noqa: E402
from routing.core import norm_name  # noqa: E402


def prior_files():
    fs = sorted((ROOT / "data/processed/paper1").glob("bench*/**/*.jsonl")) + sorted((ROOT / "data/processed/pt").glob("**/*.jsonl"))
    return [f for f in fs if f.name not in ("pool.jsonl", "registry.jsonl")]


def main() -> int:
    texts, pids, per_file = [], set(), {}
    for f in prior_files():
        n = 0
        for l in open(f):
            e = json.loads(l)
            if "request" not in e:
                continue
            texts.append(e["request"])
            pids.add(U.pid(e))
            n += 1
        if n:
            per_file[str(f.relative_to(ROOT))] = n
    reserved = set(json.load(open(ROOT / "data/processed/paper1/bench/paper2_reserved_pids.json"))["pids"])
    idx = U.TextIndex(texts, pids)
    st = collections.Counter()
    by = collections.Counter()
    golds = collections.defaultdict(set)
    new_sk = set()
    reqgold = collections.defaultdict(list)
    sft_golds = {norm_name(e["gold_name"]) for e in U.rows(U.PT / "train_sft.jsonl") if e.get("label") == "tool"}
    for l in open(ROOT / "data/processed/paper1/pool.jsonl"):
        r = json.loads(l)
        if r["category"] not in ("single_tool", "no_call"):
            continue
        reg = region(r["request"])
        st[f"eligible_{reg}"] += 1
        if reg == "p2":
            continue
        if r["pid"] in pids:
            st[f"{reg}_reject_pid_used"] += 1
            continue
        if r["pid"] in reserved:
            st[f"{reg}_reject_paper2_reserved"] += 1
            continue
        h = idx.hits(r["request"], r["pid"])
        bad = next((k for k in ("exact_normalised", "template", "trigram_j50", "tfidf_80") if h[k]), None)
        if bad:
            st[f"{reg}_reject_{bad}"] += 1
            continue
        sk = skeleton(r["request"])
        if sk in new_sk:
            st[f"{reg}_reject_template_within_new"] += 1
            continue
        new_sk.add(sk)
        lab = "tool" if r["category"] == "single_tool" else f"no_call:{r['nocall_kind']}"
        by[(reg, r["source"], lab, bool(r.get("used_in_project_sft")))] += 1
        if lab == "tool":
            golds[(reg, r["source"])].add(r["gold_name"])
            reqgold[reg].append(norm_name(r["gold_name"]))
    out = {"decision": "D-096", "prior_files": per_file, "n_prior_requests": len(texts), "n_prior_pids": len(pids),
           "n_paper2_reserved": len(reserved), "stats": dict(st),
           "independent_candidates": [{"region": g, "source": s, "label": lab, "used_in_earlier_project_sft": u, "n": n}
                                      for (g, s, lab, u), n in sorted(by.items(), key=lambda kv: -kv[1])],
           "independent_by_region": {g: {"total": sum(n for k, n in by.items() if k[0] == g),
                                         "tool": sum(n for k, n in by.items() if k[0] == g and k[2] == "tool"),
                                         "no_call": sum(n for k, n in by.items() if k[0] == g and k[2] != "tool"),
                                         "tool_xlam60k_not_in_earlier_sft": sum(n for k, n in by.items() if k[0] == g and k[2] == "tool" and k[1] == "xlam60k" and not k[3]),
                                         "distinct_gold_tools": len(set().union(*[v for (gg, s), v in golds.items() if gg == g] or [set()]))}
                                     for g in ("eval", "train")},
           "eval_tool_requests_whose_gold_is_a_pt_train_sft_gold": sum(t in sft_golds for t in reqgold["eval"]),
           "n_pt_train_sft_gold_tools": len(sft_golds)}
    p = ROOT / "results/S0_pool_audit.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("stats", "independent_by_region", "eval_tool_requests_whose_gold_is_a_pt_train_sft_gold", "n_pt_train_sft_gold_tools")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
