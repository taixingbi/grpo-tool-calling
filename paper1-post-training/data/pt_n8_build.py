"""Paper 1 / N8-A (D-090): fresh, independent confirmation set N2-confirm2 (CPU, deterministic). NOT FOR EVALUATION in D-090.

  python paper1-post-training/data/pt_n8_build.py   # -> data/processed/pt/n8/confirm2.jsonl (gitignored, sealed by convention)
                                                     #    data/manifests/derived/pt_n8.json, results/PT_N8_audit.json
Sources (frozen pool, public datasets only; licences in THIRD_PARTY_NOTICES.md): tool rows from Salesforce xLAM-60k
(CC BY 4.0); NO_CALL rows from the datasets' own irrelevance / no-call rows: MadeAgents xlam-irrelevance (CC BY 4.0),
nvidia When2Call train (CC BY 4.0), glaive-function-calling-v2 (Apache 2.0). Paper 2 reserved pids are NOT used.
Independence (against EVERY earlier request: Paper 1 bench + PT splits, all N2 files, all Baseline files):
  source row (pid), normalised exact text, template skeleton, word-trigram near duplicate (Jaccard >= 0.5, stricter than
  N2's 0.6), TF-IDF cosine >= 0.80 (lexical-semantic proxy; request embeddings are not computable on this CPU host);
  the same four checks within the new set.
Tracks (sampling unit = request; every request at K = 5, 10, 20, 50, 100):
  seen_tool      gold name appears in a training candidate list of the studied models (PT train_sft / train_grpo, N2)
  unseen_tool    gold name never in any training candidate list AND not a functional alias (bge-m3 cosine < 0.88 to every
                 trained tool)
  unseen_family  unseen_tool AND none of the gold's 5 nearest registry tools has a trained name (neighbourhood hold-out;
                 cluster-level hold-out is impossible: every k-means cluster is >= 49% trained names, D-090)
  nocall         genuine dataset no-call rows (no constructed gold-removed items); candidates include the row's own offered
                 tools (marked unsuitable by the source) plus neighbours of those tools, BM25 and random tools
Balance: tool : NO_CALL = 1 : 1 at every K. Distractors: the N2 rule (semantic 40% / lexical 20% / random; name-equal,
description Jaccard >= 0.25, name Jaccard >= 0.34 and cosine >= 0.88 to the gold excluded).
Flags (never relabelled; no human annotation): flag_ambiguous (tool: a distractor with cosine 0.80-0.88 to the gold;
NO_CALL: a registry-added candidate with request token Jaccard >= 0.30, or whose >= 2 name tokens all occur in the request;
NO_CALL candidate sets use no request-BM25 tools); fine_grained (tool: most gold-similar distractor cosine >= 0.75).
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-tool-routing/scripts"))
sys.path.insert(0, str(ROOT / "paper1-post-training/data"))
import p1b_build as PB  # noqa: E402
from routing.core import norm_name, tokens  # noqa: E402
from scripts.p4g_audit import grams, norm as anorm, skeleton  # noqa: E402
from pt_build import BASELINE_FILES  # noqa: E402

PROC = ROOT / "data/processed/paper1"
PT = ROOT / "data/processed/pt"
OUT = PT / "n8"
SEED = 88001
KS = (5, 10, 20, 50, 100)
TARGET = {"seen_tool": 600, "unseen_tool": 600, "unseen_family": 600, "nocall": 900}  # collected, then balanced 1:1 (see BALANCE)
COS_MAX, COS_FLAG, COS_FINE = 0.88, 0.80, 0.75
NEAR_J, TFIDF_MAX = 0.5, 0.80
NC_SOURCES = ("xlam_irrelevance", "when2call_train", "glaive_v2")
LICENSE = {"xlam60k": "CC BY 4.0", "xlam_irrelevance": "CC BY 4.0", "when2call_train": "CC BY 4.0", "glaive_v2": "Apache 2.0"}


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


def wtok(s):
    return re.findall(r"[a-z0-9]+", s.lower())


class Tfidf:
    """sparse TF-IDF (word unigrams + bigrams) with an inverted index; cosine of a query to its best match"""

    def __init__(self, docs):
        self.df = collections.Counter()
        feats = [self._f(d) for d in docs]
        for f in feats:
            self.df.update(f.keys())
        self.N = len(docs)
        self.vecs = [self._w(f) for f in feats]
        self.inv = collections.defaultdict(list)
        for k, v in enumerate(self.vecs):
            for t in sorted(v, key=lambda t: self.df[t])[:6]:      # index each doc under its rarest features
                self.inv[t].append(k)

    @staticmethod
    def _f(d):
        w = wtok(d)
        return collections.Counter(w + [" ".join(w[i:i + 2]) for i in range(len(w) - 1)])

    def _w(self, f):
        v = {t: c * math.log((1 + self.N) / (1 + self.df.get(t, 0))) for t, c in f.items()}
        n = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / n for t, x in v.items()}

    def best(self, d):
        q = self._w(self._f(d))
        cand = collections.Counter(k for t in q for k in self.inv.get(t, ())[:3000])
        best = 0.0
        for k, _ in cand.most_common(60):
            v = self.vecs[k]
            best = max(best, sum(x * v.get(t, 0.0) for t, x in q.items()))
        return best

    def add(self, d):
        v = self._w(self._f(d))
        k = len(self.vecs)
        self.vecs.append(v)
        for t in sorted(v, key=lambda t: self.df.get(t, 0))[:6]:
            self.inv[t].append(k)


def prior_requests():
    """every earlier request text and pid (Paper 1 bench + PT splits, N2 files, Baseline files)"""
    files = [PROC / "bench" / f for f in ("train.jsonl", "dev.jsonl", "confirm.jsonl")]
    files += [PT / f"{s}.jsonl" for s in ("train_sft", "train_grpo", "dev", "test", "confirm")]
    files += [PT / "n2" / f"{s}.jsonl" for s in ("train_hn", "train_ctrl", "grpo_pool_hn", "dev", "eval", "final_confirm_hard", "final_scale_k50_100")]
    files += list(BASELINE_FILES)
    reqs, pids, per_file = [], set(), {}
    for f in files:
        if not Path(f).exists():
            continue
        n = 0
        for l in open(f):
            e = json.loads(l)
            reqs.append(e["request"])
            pids.add(e.get("provenance", {}).get("pid") or e.get("pid"))
            n += 1
        per_file[str(Path(f).relative_to(ROOT))] = n
    return reqs, pids, per_file


def main() -> int:
    rng = random.Random(SEED)
    reg = [json.loads(l) for l in open(PROC / "registry.jsonl")]
    tx = lambda t: f"{t['name']}: {t['description']}"  # noqa: E731
    E = {}
    for f in (PROC / "embeddings.npz", PT / "n2_embeddings.npz"):
        d = np.load(f, allow_pickle=False)
        V = d["vectors"].astype(np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
        E.update(zip(json.loads(str(d["texts"])), V))
    reg = [t for t in reg if t["description"] and tx(t) in E]
    M = np.stack([E[tx(t)] for t in reg])
    NN = [norm_name(t["name"]) for t in reg]
    trained = set()
    for f in [PT / "train_sft.jsonl", PT / "train_grpo.jsonl"] + [PT / "n2" / f"{s}.jsonl" for s in ("train_hn", "train_ctrl", "grpo_pool_hn")]:
        for l in open(f):
            for c in json.loads(l)["candidates"]:
                trained.add(norm_name(c["name"]))
    exposed = set()
    for f in BASELINE_FILES:
        for l in open(f):
            for c in json.loads(l)["candidates"]:
                exposed.add(norm_name(c["name"]))
    inT = np.array([n in trained for n in NN])
    maxcos_T = (M @ M[inT].T).max(1)                       # functional-alias check against every trained tool
    nbr5 = np.argsort(-(M @ M.T), axis=1)[:, 1:6]
    grp = np.where(inT, "seen", np.where(maxcos_T >= COS_MAX, "alias", np.where(~inT[nbr5].any(1), "unseen_family", "unseen_tool")))
    name2idx = {}
    for i, t in enumerate(reg):
        name2idx.setdefault((t["name"], t["description"]), i)
    BM = PB.BM25([tokens(t["name"] + " " + t["description"]) for t in reg])
    DT = [frozenset(tokens(t["description"])) for t in reg]
    NT = [frozenset(tokens(t["name"])) for t in reg]
    cand_mask = np.array([n not in exposed for n in NN])  # as N2: Baseline-shown tools are never candidates

    def valid(i, j, cos):
        if NN[i] == NN[j] or cos >= COS_MAX:
            return False
        return not (jac(DT[i], DT[j]) >= 0.25 or jac(NT[i], NT[j]) >= 0.34)

    def build(req, gold, K, irng, offered=()):
        need = K - (1 if gold is not None else 0)
        pick, names, flag = [], set(), False
        maxc = 0.0
        if gold is not None:
            names.add(NN[gold])

        def take(i, cos):
            nonlocal flag, maxc
            if not cand_mask[i] or NN[i] in names or i == gold:
                return False
            if gold is not None:
                if not valid(i, gold, cos):
                    return False
                flag = flag or cos >= COS_FLAG
                maxc = max(maxc, cos)
            names.add(NN[i])
            pick.append(i)
            return True
        for i in offered:                                  # NO_CALL: the source's own unsuitable tools first
            if len(pick) < need:
                take(i, 0.0)
        anchors = [gold] if gold is not None else list(offered)
        # NO_CALL: no request-BM25 tools (they are the likeliest to actually fulfil the request); neighbours of the
        # source-offered (unsuitable) tools stand in for the lexical share
        n_sem, n_lex = (round(0.4 * need), round(0.2 * need)) if gold is not None else (round(0.6 * need), 0)
        if anchors:
            sims = np.max(np.stack([M @ M[a] for a in anchors]), 0)
            got = 0
            for i in np.argsort(-sims)[:1500]:
                if got >= n_sem or len(pick) >= need:
                    break
                got += take(int(i), float(M[i] @ M[gold]) if gold is not None else 0.0)
        got = 0
        for i, _ in BM.top(tokens(req), 400):
            if got >= n_lex or len(pick) >= need:
                break
            got += take(i, float(M[i] @ M[gold]) if gold is not None else 0.0)
        pool_idx = np.flatnonzero(cand_mask)
        tries = 0
        while len(pick) < need and tries < 60 * need:
            tries += 1
            i = int(pool_idx[irng.randrange(len(pool_idx))])
            take(i, float(M[i] @ M[gold]) if gold is not None else 0.0)
        if len(pick) < need:
            return None
        cands = ([reg[gold]] if gold is not None else []) + [reg[i] for i in pick]
        if gold is None:                                   # NO_CALL lexical ambiguity heuristic (registry-added candidates only;
            rq = set(wtok(req))                            # the source's own offered tools are unsuitable by construction)
            off = {(reg[i]["name"], reg[i]["description"]) for i in offered}
            for t in cands:
                if (t["name"], t["description"]) in off:
                    continue
                ct = set(wtok(t["name"] + " " + t["description"]))
                nt = set(wtok(t["name"].replace("_", " ")))
                if jac(rq, ct) >= 0.30 or (len(nt) >= 2 and nt <= rq):
                    flag = True
                    break
        return cands, flag, maxc

    def finalize(base, cands, gold, irng):
        ids, out = set(), []
        for t in cands:
            while True:
                tid = "t_" + "".join(irng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(5))
                if tid not in ids:
                    ids.add(tid)
                    break
            out.append({"tool_id": tid, "name": t["name"], "description": t["description"]})
        irng.shuffle(out)
        g = [c["tool_id"] for c in out if gold is not None and c["name"] == gold["name"] and c["description"] == gold["description"]]
        return dict(base, candidates=out, gold=g if gold is not None else ["NO_CALL"], label="tool" if gold is not None else "no_call",
                    gold_name=gold["name"] if gold is not None else None, k=len(out))
    # ---------------------------------------------------------------- independence filters
    prior, prior_pids, per_file = prior_requests()
    prior_norm = {anorm(r) for r in prior}
    prior_sk = {skeleton(r) for r in prior}
    gr = [grams(anorm(r)) for r in prior]
    inv = collections.defaultdict(list)
    for k, g_ in enumerate(gr):
        for x in g_:
            inv[x].append(k)
    TF = Tfidf(prior)
    reserved = set(json.load(open(PROC / "bench/paper2_reserved_pids.json"))["pids"])
    stats = collections.Counter()
    new_sk, new_gr = set(), []

    def near(text):
        g_ = grams(anorm(text))
        cand = collections.Counter(k for x in g_ for k in inv.get(x, ())[:4000])
        if any(len(g_ & gr[k]) / max(1, len(g_ | gr[k])) >= NEAR_J for k, _ in cand.most_common(40)):
            return True
        return any(len(g_ & h) / max(1, len(g_ | h)) >= NEAR_J for h in new_gr[-5000:] if g_ & h)

    def independent(r):
        t = r["request"]
        if r["pid"] in prior_pids or r["pid"] in reserved:
            stats["reject_pid_or_reserved"] += 1
            return False
        if anorm(t) in prior_norm:
            stats["reject_exact_normalised"] += 1
            return False
        sk = skeleton(t)
        if sk in prior_sk or sk in new_sk:
            stats["reject_template"] += 1
            return False
        if near(t):
            stats["reject_near_duplicate"] += 1
            return False
        if TF.best(t) >= TFIDF_MAX:
            stats["reject_tfidf"] += 1
            return False
        new_sk.add(sk)
        new_gr.append(grams(anorm(t)))
        TF.add(t)
        return True
    pool = [json.loads(l) for l in open(PROC / "pool.jsonl")]
    rng.shuffle(pool)

    def gold_idx(r):
        g = next((t for t in r["offered"] if t["name"] == r["gold_name"]), None)
        return name2idx.get((g["name"], g["description"])) if g else None
    by_track = collections.defaultdict(list)
    used_gold = collections.Counter()
    need = dict(TARGET)
    for r in pool:
        if r["source"] not in LICENSE:
            continue
        if r["category"] == "single_tool" and r["source"] == "xlam60k":
            gi = gold_idx(r)
            if gi is None:
                continue
            tr = {"seen": "seen_tool", "unseen_tool": "unseen_tool", "unseen_family": "unseen_family"}.get(grp[gi])
            if tr is None:
                stats[f"skip_gold_{grp[gi]}"] += 1
                continue
            if len(by_track[tr]) >= need[tr] or used_gold[gi] >= 2:      # at most 2 requests per gold tool
                continue
        elif r["category"] == "no_call" and r["source"] in NC_SOURCES:
            tr, gi = "nocall", None
            if len(by_track[tr]) >= need[tr]:
                continue
        else:
            continue
        if not independent(r):
            continue
        offered = [name2idx[(t["name"], t["description"])] for t in r.get("offered") or [] if (t["name"], t["description"]) in name2idx] if gi is None else []
        items = []
        for K in KS:
            irng = random.Random(f"{SEED}:{r['pid']}:{K}")
            b = build(r["request"], gi, K, irng, offered=offered[:max(0, K - 1)])
            if not b:
                break
            base = {"id": f"n8.confirm2.{tr}.{r['pid']}.k{K}", "request": r["request"], "split": "confirm2", "track": tr,
                    "provenance": {"pid": r["pid"], "source": r["source"], "source_id": r.get("source_id"), "license": LICENSE[r["source"]],
                                   "flag_ambiguous": b[1], "fine_grained": bool(gi is not None and b[2] >= COS_FINE),
                                   "max_gold_distractor_cos": round(b[2], 4) if gi is not None else None,
                                   "gold_group": grp[gi] if gi is not None else None, "n_source_offered_in_candidates": len(offered[:max(0, K - 1)])}}
            items.append(finalize(base, b[0], reg[gi] if gi is not None else None, irng))
        if len(items) < len(KS):
            stats[f"skip_build_{tr}"] += 1
            continue
        by_track[tr].append(items)
        if gi is not None:
            used_gold[gi] += 1
        if all(len(by_track[t]) >= need[t] for t in need):
            break
    # BALANCE: tool : NO_CALL = 1 : 1. Keep every unseen-family and unseen-tool request, fill with seen-tool requests up
    # to the NO_CALL count; if tool requests are fewer, trim NO_CALL (in collection order) to the tool count.
    collected = {t: len(by_track[t]) for t in need}
    n_tool = sum(collected[t] for t in ("seen_tool", "unseen_tool", "unseen_family"))
    n_bal = min(n_tool, collected["nocall"])
    keep_seen = max(0, n_bal - collected["unseen_tool"] - collected["unseen_family"])
    by_track["seen_tool"] = by_track["seen_tool"][:keep_seen]
    by_track["nocall"] = by_track["nocall"][:n_bal]
    stats.update({f"collected_{t}": v for t, v in collected.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [e for t in ("seen_tool", "unseen_tool", "unseen_family", "nocall") for its in by_track[t] for e in its]
    p = OUT / "confirm2.jsonl"
    with open(p, "w") as f:
        for e in rows:
            f.write(json.dumps(e, sort_keys=True) + "\n")
    (OUT / "SEALED_DO_NOT_EVALUATE.txt").write_text("N2-confirm2 (D-090): confirmation data. Not to be evaluated or inspected for method selection "
                                                    "without explicit approval and a registered freeze. pt_eval.py refuses this directory unless "
                                                    "PT_N8_CONFIRM_APPROVED=1.\n")
    man = {"decision": "D-090", "seed": SEED, "targets": need, "achieved_requests": {t: len(by_track[t]) for t in need},
           "items": len(rows), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "k": list(KS),
           "tool_groups_in_registry": dict(collections.Counter(grp.tolist())), "trained_names": len(trained),
           "prior_request_files": per_file, "prior_requests": len(prior), "filters": {"near_dup_jaccard": NEAR_J, "tfidf_max": TFIDF_MAX},
           "build_stats": dict(stats), "sources": dict(collections.Counter(e["provenance"]["source"] for e in rows if e["k"] == 5)),
           "licenses": dict(collections.Counter(e["provenance"]["license"] for e in rows if e["k"] == 5)),
           "flag_ambiguous_by_track": {t: round(np.mean([e["provenance"]["flag_ambiguous"] for its in by_track[t] for e in its]), 4) if by_track[t] else None for t in need},
           "fine_grained_tool_items": round(np.mean([e["provenance"]["fine_grained"] for e in rows if e["label"] == "tool"]), 4) if rows else None}
    (ROOT / "data/manifests/derived/pt_n8.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
