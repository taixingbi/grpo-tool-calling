"""Paper 1 UTRB (D-093): dataset inventory and training-contamination audit of every evaluation set (CPU; reads only).

  .venv/bin/python paper1-post-training/benchmark/utrb_audit.py -> results/UTRB_inventory.json, results/UTRB_contamination.json
Inventory per dataset: rows, independent requests (pid), candidate-set variants per request, labels, tracks, K, sources and
licences, gold tool group (seen / unseen / exposed), held-out-family golds (N2 families), distractor density (cosine >= 0.70),
ambiguity flags, and requests shared with every other dataset (pid / template skeleton).
Contamination per (dataset, training set): request-level (pid, exact normalised, template, trigram >= 0.5, TF-IDF >= 0.80)
and tool-level (gold appears as a training gold / anywhere in a training candidate list). confirm2 and N9 diag are read only
to count; nothing from them is written except counts.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utrb_common as U  # noqa: E402


def main():
    from routing.core import norm_name
    from scripts.p4g_audit import skeleton
    reg, M, E, grp, is_held, n2i, held_names = U.registry()
    G = {n: grp[i] for n, i in ((norm_name(t["name"]), k) for k, t in enumerate(reg))}
    data = {k: U.rows(p) for k, (p, _) in U.DATASETS.items()}
    inv = {}
    for name, rs in data.items():
        p, role = U.DATASETS[name]
        pids = [U.pid(e) for e in rs]
        per = collections.Counter(pids)
        gold = [U.gold_tool(e) for e in rs]
        dens = [U.density70(e) for e in rs if e.get("label") == "tool"]
        dens_ok = [d for d in dens if d is not None]
        srcs = collections.Counter((e.get("provenance") or {}).get("source") for e in rs)
        inv[name] = {
            "path": str(p.relative_to(U.ROOT)), "role": role, "sha256": U.sha(p), "rows": len(rs),
            "independent_requests": len(per), "candidate_variants_per_request": dict(sorted(collections.Counter(per.values()).items())),
            "labels": dict(collections.Counter(e.get("label") for e in rs)),
            "requests_by_label": dict(collections.Counter(next(e.get("label") for e in rs if U.pid(e) == q) for q in per)) if len(per) < 4000 else None,
            "tracks": dict(collections.Counter(e.get("track") for e in rs)),
            "k": {str(k): v for k, v in sorted(collections.Counter(e.get("k", len(e["candidates"])) for e in rs).items())},
            "sources": dict(srcs), "licences": dict(collections.Counter(U.licence(s) for s in srcs.elements())),
            "gold_group": dict(collections.Counter(G.get(norm_name(g["name"]), "not_in_registry") for g in gold if g)),
            "gold_in_n2_held_out_family": sum(1 for g in gold if g and norm_name(g["name"]) in held_names),
            "density70": {"computable": len(dens_ok), "of_tool_items": len(dens), "mean": round(sum(dens_ok) / max(1, len(dens_ok)), 2),
                          "share_ge1": round(sum(d >= 1 for d in dens_ok) / max(1, len(dens_ok)), 3),
                          "share_ge5": round(sum(d >= 5 for d in dens_ok) / max(1, len(dens_ok)), 3)},
            "flag_ambiguous": sum(bool((e.get("provenance") or {}).get("flag_ambiguous")) for e in rs),
        }
    # requests shared between datasets (pid, template skeleton)
    P = {k: {U.pid(e) for e in rs} for k, rs in data.items()}
    S = {k: {skeleton(e["request"]) for e in rs} for k, rs in data.items()}
    shared = {f"{a}|{b}": {"pid": len(P[a] & P[b]), "template": len(S[a] & S[b])} for a in data for b in data if a < b}
    # ---- contamination vs every training set
    cont = {}
    tools = {t: U.tool_sets(ps) for t, ps in U.TRAIN.items()}
    for t, ps in U.TRAIN.items():
        tr = [e for p in ps for e in U.rows(p)]
        idx = U.TextIndex([e["request"] for e in tr], [U.pid(e) for e in tr])
        tg, tc = tools[t]
        for name, rs in data.items():
            reqs = {U.pid(e): e["request"] for e in rs}
            c = collections.Counter()
            bad = set()
            for q, text in reqs.items():
                h = idx.hits(text, q)
                for k, v in h.items():
                    c[k] += v
                if any(h.values()):
                    bad.add(q)
            gold_items = [(U.pid(e), U.gold_tool(e)) for e in rs if U.gold_tool(e)]
            cont[f"{name}|{t}"] = {"requests": len(reqs), "request_overlap": dict(c), "requests_with_any_overlap": len(bad),
                                   "tool_items": len(gold_items),
                                   "gold_is_training_gold": sum(norm_name(g["name"]) in tg for _, g in gold_items),
                                   "gold_in_training_candidates": sum(norm_name(g["name"]) in tc for _, g in gold_items),
                                   "overlapping_request_pids_sample": sorted(bad)[:5] if name not in ("confirm2", "n9_diag") else None}
    out = {"decision": "D-093", "datasets": inv, "shared_requests": shared}
    (U.ROOT / "results/UTRB_inventory.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    (U.ROOT / "results/UTRB_contamination.json").write_text(json.dumps({"decision": "D-093", "training_sets": {k: [str(p.relative_to(U.ROOT)) for p in v] for k, v in U.TRAIN.items()},
                                                                         "pairs": cont}, indent=1) + "\n")
    for n, v in inv.items():
        print(n, v["rows"], v["independent_requests"], v["labels"], v["k"], v["gold_group"], v["gold_in_n2_held_out_family"], v["density70"], v["flag_ambiguous"])
    for k, v in cont.items():
        if v["requests_with_any_overlap"] or k.startswith("n2_eval"):
            print(k, v["requests_with_any_overlap"], v["request_overlap"], v["gold_is_training_gold"], v["gold_in_training_candidates"], v["tool_items"])


if __name__ == "__main__":
    main()
