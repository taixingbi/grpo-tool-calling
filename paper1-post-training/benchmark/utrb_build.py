"""Paper 1 UTRB v1 (D-093): the fixed primary benchmark, as a manifest over existing N2-eval items (CPU, deterministic).

  .venv/bin/python paper1-post-training/benchmark/utrb_build.py -> paper1-post-training/benchmark/manifests/utrb_v1.json
Primary pool = the N2 eval items, unchanged (ids, candidates, descriptions, order), so stored predictions stay usable.
Exclusions (a request is removed at every K, keeping the design matched across K = 5 ... 100):
  E1  any request-level overlap (pid, exact normalised, template, trigram Jaccard >= 0.5, TF-IDF >= 0.80, either direction)
      with the UNION of all training sets: PT SFT, PT GRPO, N2 hn / ctrl / curriculum / GRPO pool, N9 train (prepared),
      Baseline train (CPU supervised baselines)
  E2  duplicated template skeleton inside the pool (all but the first request)
Annotations (not exclusions; reported as columns / subsets):
  unseen_tool_alias   unseen-track gold with bge-m3 cosine >= 0.88 to any training gold of any model (functional alias):
                      such items are not counted in the "unseen tools" column
  held_out_family     gold in an N2 held-out family; clean only for models whose training never contains those tools
  density70, high_density  distractors with cosine >= 0.70 to the gold; high = top tercile of density70 within each K
  flag_ambiguous      the N2 rule (a distractor at cosine 0.80-0.88), never relabelled
The benchmark has been inspected (N2 eval, D-086 onward): it is the development-era primary benchmark, NOT a confirmation set.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utrb_common as U  # noqa: E402

OUT = Path(__file__).resolve().parent / "manifests"


def main():
    from routing.core import norm_name
    from scripts.p4g_audit import skeleton
    from pt_n8_build import Tfidf
    reg, M, E, grp, is_held, n2i, held_names = U.registry()
    pool_p = U.DATASETS["n2_eval"][0]
    items = U.rows(pool_p)
    reqs = {}
    for e in items:
        reqs.setdefault(U.pid(e), e["request"])
    train = [e for ps in U.TRAIN.values() for p in ps for e in U.rows(p)]
    idx = U.TextIndex([e["request"] for e in train], [U.pid(e) for e in train])
    reason = {}
    for q, t in reqs.items():
        h = idx.hits(t, q)
        if any(h.values()):
            reason[q] = "E1:" + ",".join(k for k, v in h.items() if v)
    # reverse TF-IDF direction: training requests whose best match is a pool request
    tfp = Tfidf(list(reqs.values()))
    keys = list(reqs)
    for e in train:
        q = tfp._w(tfp._f(e["request"]))
        hits = collections.Counter(k for w in q for k in tfp.inv.get(w, ())[:3000])
        for k, _ in hits.most_common(30):
            if sum(x * tfp.vecs[k].get(w, 0.0) for w, x in q.items()) >= 0.80:
                reason.setdefault(keys[k], "E1:tfidf_80_reverse")
    seen_sk = set()
    for q, t in reqs.items():
        sk = skeleton(t)
        if sk in seen_sk and q not in reason:
            reason[q] = "E2:duplicate_template"
        seen_sk.add(sk)
    # functional aliases of unseen golds
    tr_gold = set()
    for ps in U.TRAIN.values():
        tr_gold |= U.tool_sets(ps)[0]
    tg_idx = [i for i, t in enumerate(reg) if norm_name(t["name"]) in tr_gold]
    TG = M[tg_idx]
    kept, ann = [], {}
    for e in items:
        q = U.pid(e)
        if q in reason:
            continue
        g = U.gold_tool(e)
        alias = None
        if g is not None and e["track"] == "unseen_tool" and (g["name"], g["description"]) in E:
            alias = float((TG @ E[(g["name"], g["description"])]).max()) >= 0.88
        ann[e["id"]] = {"pid": q, "track": e["track"], "label": e["label"], "k": e["k"], "density70": U.density70(e),
                        "flag_ambiguous": bool(e["provenance"].get("flag_ambiguous")),
                        "held_out_family": bool(g is not None and norm_name(g["name"]) in held_names),
                        "unseen_tool_alias": alias}
        kept.append(e["id"])
    cuts = {}
    for K in (5, 10, 20, 50, 100):
        d = [a["density70"] for a in ann.values() if a["k"] == K and a["density70"] is not None]
        cuts[K] = float(np.quantile(d, 2 / 3))
    for a in ann.values():
        a["high_density"] = a["density70"] is not None and a["density70"] > cuts[a["k"]] if a["label"] == "tool" else None
    by = lambda f: dict(sorted(collections.Counter(f(a) for a in ann.values()).items(), key=lambda x: str(x[0])))  # noqa: E731
    man = {"decision": "D-093", "name": "UTRB-v1 (Paper 1 Unified Tool Routing Benchmark, development-era primary)",
           "status": "fixed primary benchmark; previously inspected (N2 eval, D-086 onward); NOT a confirmation set",
           "source_file": str(pool_p.relative_to(U.ROOT)), "source_sha256": U.sha(pool_p),
           "training_sets_audited": {k: [str(p.relative_to(U.ROOT)) for p in v] for k, v in U.TRAIN.items()},
           "pool_requests": len(reqs), "excluded_requests": len(reason),
           "exclusion_reasons": dict(collections.Counter(r.split(":")[0] + ":" + r.split(":")[1].split(",")[0] for r in reason.values())),
           "excluded_pids": sorted(reason), "excluded_detail": reason,
           "items": len(kept), "requests": len({a["pid"] for a in ann.values()}),
           "by_track": by(lambda a: a["track"]), "by_k": by(lambda a: a["k"]), "by_label": by(lambda a: a["label"]),
           "requests_by_track": dict(collections.Counter(a["track"] for a in {a["pid"]: a for a in ann.values()}.values())),
           "high_density_cut_by_k": cuts, "high_density_items": sum(bool(a["high_density"]) for a in ann.values()),
           "flag_ambiguous_items": sum(a["flag_ambiguous"] for a in ann.values()),
           "unseen_tool_alias_items": sum(bool(a["unseen_tool_alias"]) for a in ann.values()),
           "held_out_family_items": sum(a["held_out_family"] for a in ann.values()),
           "item_ids": kept, "annotations": ann}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "utrb_v1.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: v for k, v in man.items() if k not in ("item_ids", "annotations", "excluded_pids", "excluded_detail")}, indent=1))


if __name__ == "__main__":
    main()
