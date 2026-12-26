"""Paper 1 / N9-B (D-092): independent quality and contamination audit of the N9 data (CPU; reads only).

  <venv with transformers>/bin/python paper1-post-training/data/pt_n9_audit.py   -> results/PT_N9_audit.json (exit 1 on a violation)
Checks
  integrity   train NO_CALL rows identical to N2 train_hn (candidates, request, label); train tool rows keep the N2
              request, gold tool and K; unique names per item; exactly one gold; gold present among candidates
  density     n_near_dup per level and K equals the specification; low items have no distractor with cos >= 0.70;
              triples nested (mid ND subset of high ND; the random base shared); no `equivalent` ND distractor (re-tagged)
  length      rendered R_name prompt tokens (Qwen2.5 tokenizer) within each matched triple: low and mid vs high
  position    gold position by K (chi-square vs uniform slots)
  contamination  dev / diag vs every earlier request, vs N9 train, dev vs diag, and N9 (all splits) vs N2-confirm2:
              pid, exact normalised text, template skeleton, trigram Jaccard >= 0.5, TF-IDF >= 0.80. confirm2 is read
              only to count overlaps here; nothing from it is written except counts.
  ambiguity   flag prevalence by split, level and K; relation-tag distribution of the ND distractors
"""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("", "paper1-tool-routing", "paper1-tool-routing/scripts", "paper1-post-training/data"):
    sys.path.insert(0, str(ROOT / p))
from routing.core import norm_name  # noqa: E402
from scripts.p4g_audit import grams, norm as anorm, skeleton  # noqa: E402
from pt_n8_build import Tfidf, prior_requests  # noqa: E402
from pt_n9_build import DENS, ND_LO, load_registry  # noqa: E402
from pt_n9_relations import relation  # noqa: E402

PT = ROOT / "data/processed/pt"
N9 = PT / "n9"


def overlap(a_texts, a_pids, b_texts, b_pids):
    """counts of a-items overlapping any b-item"""
    bn = {anorm(t) for t in b_texts}
    bs = {skeleton(t) for t in b_texts}
    bg = [grams(anorm(t)) for t in b_texts]
    inv = collections.defaultdict(list)
    for k, g in enumerate(bg):
        for x in g:
            inv[x].append(k)
    tf = Tfidf(list(b_texts))
    c = collections.Counter()
    for t, p in zip(a_texts, a_pids):
        c["pid"] += p in b_pids
        c["exact_normalised"] += anorm(t) in bn
        c["template"] += skeleton(t) in bs
        g = grams(anorm(t))
        cand = collections.Counter(k for x in g for k in inv.get(x, ())[:4000])
        c["trigram_j50"] += any(len(g & bg[k]) / max(1, len(g | bg[k])) >= 0.5 for k, _ in cand.most_common(40))
        c["tfidf_80"] += tf.best(t) >= 0.80
    return dict(c)


def main() -> int:
    from transformers import AutoTokenizer
    from routing import conditions as C
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    S = {s: [json.loads(l) for l in open(N9 / f"{s}.jsonl")] for s in ("train", "dev", "diag")}
    n2 = {e["provenance"]["pid"]: e for e in map(json.loads, open(PT / "n2/train_hn.jsonl"))}
    reg, M = load_registry()
    idx = {}
    for i, t in enumerate(reg):
        idx.setdefault((t["name"], t["description"]), i)
    V = []
    res = {"decision": "D-092", "violations": V}
    # ---- integrity
    integ = collections.Counter()
    pool = {}
    for l in open(ROOT / "data/processed/paper1/pool.jsonl"):
        r = json.loads(l)
        pool[r["pid"]] = r
    tr_tool_pids = {json.loads(l)["provenance"]["pid"] for s in ("train_sft", "train_grpo") for l in open(PT / f"{s}.jsonl")
                    if json.loads(l)["label"] == "tool"}
    for e in S["train"]:
        pid = e["provenance"]["pid"]
        if e["label"] == "no_call":
            o = n2[pid]
            same = o["candidates"] == e["candidates"] and o["request"] == e["request"] and o["label"] == e["label"]
            integ["nocall_identical_to_n2"] += same
            if not same:
                V.append(f"train NO_CALL row differs from N2: {e['id']}")
        else:
            ng = next(c for c in e["candidates"] if c["tool_id"] in e["gold"])
            r = pool[pid]
            ok = pid in tr_tool_pids and ng["name"] == r["gold_name"] and e["request"] == r["request"] and e["k"] == len(e["candidates"])
            integ["tool_from_training_region_with_pool_gold"] += ok
            if not ok:
                V.append(f"train tool row not a training-region request with its pool gold: {e['id']}")
    integ["nocall_rows"] = sum(e["label"] == "no_call" for e in S["train"])
    for s, rs in S.items():
        for e in rs:
            nm = [norm_name(c["name"]) for c in e["candidates"]]
            if len(set(nm)) != len(nm) or len(e["gold"]) != 1 or (e["label"] == "tool" and e["gold"][0] not in {c["tool_id"] for c in e["candidates"]}):
                V.append(f"{s} item malformed: {e['id']}")
    res["integrity"] = dict(integ)
    # ---- density, nesting, equivalence, ambiguity
    dens = collections.Counter()
    tags = collections.Counter()
    amb = collections.defaultdict(lambda: [0, 0])
    trip = collections.defaultdict(dict)
    for s, rs in S.items():
        for e in rs:
            if e["label"] != "tool":
                continue
            m = e["n9"]
            lvl, K = m["density"], e["k"]
            spec = dict(zip(("low", "mid", "high"), DENS[K]))[lvl]
            if s != "train" and m["n_near_dup"] != spec:
                V.append(f"{s} density mismatch {e['id']}")
            if s == "train" and m["n_near_dup"] != spec:
                V.append(f"train density not the specification {e['id']}")
            if lvl == "low" and m["density70"] != 0:
                V.append(f"low item with a cos>=0.70 distractor {e['id']}")
            g = next(c for c in e["candidates"] if c["tool_id"] in e["gold"])
            for tid, tag in m["relations"].items():
                c = next(c for c in e["candidates"] if c["tool_id"] == tid)
                t2 = relation(g, c)[0]
                tags[(s, t2)] += 1
                if t2 == "equivalent":
                    V.append(f"{s} equivalent ND distractor {e['id']}")
            dens[(s, lvl)] += 1
            a = amb[(s, lvl, K)]
            a[0] += e["provenance"]["flag_ambiguous"]
            a[1] += 1
            if s != "train":
                trip[(s, m["triple"])][lvl] = e
    nest = collections.Counter()
    lens = collections.defaultdict(list)
    for (s, tid), d in trip.items():
        if set(d) != {"low", "mid", "high"}:
            V.append(f"{s} incomplete triple {tid}")
            continue
        names = {l: {(c["name"], c["description"]) for c in d[l]["candidates"]} for l in d}
        ndn = {l: {(c["name"], c["description"]) for c in d[l]["candidates"] if c["tool_id"] in d[l]["n9"]["relations"]} for l in d}
        base = names["high"] - ndn["high"]
        ok = ndn["mid"] <= ndn["high"] and base <= names["mid"] and base <= names["low"] and not ndn["low"]
        nest["nested"] += ok
        if not ok:
            V.append(f"{s} triple not nested {tid}")
        L = {l: len(tok(C.render(tok, d[l], "R_name"), add_special_tokens=False)["input_ids"]) for l in d}
        K = d["high"]["k"]
        for l in ("low", "mid"):
            lens[(s, K, l)].append((L[l] - L["high"]) / L["high"])
        lens[(s, K, "high_tokens")].append(L["high"])
    res["density_items"] = {f"{s}:{l}": n for (s, l), n in sorted(dens.items())}
    res["nesting"] = dict(nest)
    res["length_matching"] = {f"{s}:k{K}:{l}": ({"median_rel_diff_vs_high": round(float(np.median(v)), 4),
                                                 "p90_abs_rel_diff": round(float(np.quantile(np.abs(v), .9)), 4)}
                                                if l != "high_tokens" else {"mean": round(float(np.mean(v)), 1), "max": int(max(v))})
                              for (s, K, l), v in sorted(lens.items())}
    worst = max(abs(x["median_rel_diff_vs_high"]) for k, x in res["length_matching"].items() if "median_rel_diff_vs_high" in x)
    res["length_matching_worst_median"] = worst
    if worst > 0.05:
        V.append(f"triple length matching median difference {worst:.3f} > 5%")
    res["ambiguity_flag_rate"] = {f"{s}:{l}:k{K}": round(a / n, 3) for (s, l, K), (a, n) in sorted(amb.items())}
    res["ambiguity_by_split_level"] = {}
    for (s, l, K), (a, n) in amb.items():
        x = res["ambiguity_by_split_level"].setdefault(f"{s}:{l}", [0, 0])
        x[0] += a
        x[1] += n
    res["ambiguity_by_split_level"] = {k: {"flagged": a, "n": n, "rate": round(a / n, 3)} for k, (a, n) in sorted(res["ambiguity_by_split_level"].items())}
    tot = collections.Counter()
    for (s, t), n in tags.items():
        tot[s] += n
    res["relation_tags"] = {s: {t: {"n": n, "share": round(n / tot[s], 3)} for (s2, t), n in sorted(tags.items(), key=lambda x: -x[1]) if s2 == s} for s in tot}
    # ---- gold position
    pos = {}
    for s in ("dev", "diag"):
        for K in sorted({e["k"] for e in S[s]}):
            rs = [e for e in S[s] if e["k"] == K]
            q = collections.Counter(min(3, 4 * [c["tool_id"] for c in e["candidates"]].index(e["gold"][0]) // K) for e in rs)
            share = [sum(1 for i in range(K) if min(3, 4 * i // K) == b) / K for b in range(4)]
            chi = sum((q[b] - len(rs) * share[b]) ** 2 / (len(rs) * share[b]) for b in range(4))
            pos[f"{s}:k{K}"] = {"quartile_counts": [q[b] for b in range(4)], "chi2_df3": round(chi, 2), "p_gt_0.01": chi < 11.34}
            if chi >= 16.27:
                V.append(f"gold position imbalance {s} K={K} (chi2 {chi:.1f})")
    res["gold_position"] = pos
    # ---- contamination (counts only)
    prior, prior_pids, _ = prior_requests()
    prior += [e["request"] for e in n2.values()]
    c2 = [json.loads(l) for l in open(PT / "n8/confirm2.jsonl")]
    c2t, c2p = [c["request"] for c in c2], {c["provenance"]["pid"] for c in c2}
    del c2
    uniq = {s: {e["provenance"]["pid"]: e["request"] for e in rs} for s, rs in S.items()}
    cont = {}
    for s in ("dev", "diag"):
        cont[f"{s}_vs_prior"] = overlap(list(uniq[s].values()), list(uniq[s]), prior, prior_pids)
        cont[f"{s}_vs_n9_train"] = overlap(list(uniq[s].values()), list(uniq[s]), list(uniq["train"].values()), set(uniq["train"]))
    cont["dev_vs_diag"] = overlap(list(uniq["dev"].values()), list(uniq["dev"]), list(uniq["diag"].values()), set(uniq["diag"]))
    for s in ("train", "dev", "diag"):
        cont[f"{s}_vs_confirm2"] = overlap(list(uniq[s].values()), list(uniq[s]), c2t, c2p)
    # train requests are the N2 train_hn requests (inherited, already trained by S-HN); a train-side match to confirm2
    # is a pre-existing overlap: record the confirm2 pid(s) for exclusion from any future confirm2 analysis (ids only)
    excl = []
    if any(cont["train_vs_confirm2"].values()):
        tf = Tfidf(c2t)
        c2pl = [json.loads(l)["provenance"]["pid"] for l in open(PT / "n8/confirm2.jsonl")]
        c2n = {anorm(t): k for k, t in enumerate(c2t)}
        for pid, t in uniq["train"].items():
            q = tf._w(tf._f(t))
            sc = [sum(x * v.get(w, 0.0) for w, x in q.items()) for v in tf.vecs]
            k = int(np.argmax(sc))
            if sc[k] >= 0.80 or anorm(t) in c2n:
                excl.append({"n9_train_pid": pid, "inherited_from_n2_train_hn": pid in n2, "confirm2_pid": c2pl[k],
                             "tfidf": round(float(sc[k]), 3)})
        (ROOT / "results/PT_N9_confirm2_exclusions.json").write_text(json.dumps(
            {"decision": "D-092", "note": "confirm2 requests near-duplicating an (inherited N2) training request; exclude from "
             "any future confirm2 analysis as a registered sensitivity (primary analysis: report with and without)",
             "pairs": excl}, indent=1) + "\n")
    res["confirm2_preexisting_train_overlap"] = excl
    for k, v in cont.items():
        if k == "train_vs_confirm2" and excl and all(x["inherited_from_n2_train_hn"] for x in excl) and len(excl) >= sum(v.values()):
            continue                      # pre-existing (N2) overlap, recorded above; not introduced by N9
        if any(v.values()):
            V.append(f"contamination {k}: {v}")
    res["contamination"] = cont
    res["ok"] = not V
    out = ROOT / "results/PT_N9_audit.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"ok": res["ok"], "violations": V[:20], "contamination": cont, "length_worst": worst,
                      "ambiguity": res["ambiguity_by_split_level"], "nesting": res["nesting"]}, indent=1))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
