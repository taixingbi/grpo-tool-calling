"""Paper 1 / N9-B (D-092): controlled distractor-density data for semantic tool discrimination (CPU, deterministic).

  .venv-bfcl/bin/python paper1-post-training/data/pt_n9_build.py
Inputs (frozen): data/processed/paper1/{pool,registry}.jsonl, bge-m3 embeddings, the N2 training file train_hn.jsonl
(its 4,000 requests, K values and NO_CALL rows), every earlier request (pt_n8_build.prior_requests) and, for exclusion
only, the pids / normalised texts of the sealed N2-confirm2 set (no label, candidate or prediction is read).

Definitions
  near-duplicate (ND)  a distractor with bge-m3 cosine to the gold in [0.70, 0.88) (the N7-E density threshold 0.70; the
                       N2 ceiling 0.88), a different normalised name, and a rule-detected functional relation
                       (pt_n9_relations): `equivalent` pairs are never used; `unclassified` pairs only below cosine 0.80,
                       and the item is then FLAGGED (possible equivalence; never relabelled)
  random filler        a tool with cosine < 0.60 to the gold
  density level        number of ND distractors at each K:  K      5  10  20  50  100
                                                            low    0   0   0   0    0
                                                            mid    1   2   4   6    8
                                                            high   4   8  12  16   24
  matched triple       the same request, gold, K: high = ND_high + R_base; mid = ND_high[:mid] + R_base + rep[mid:];
                       low = R_base + rep, where rep[i] is a random filler length-matched (characters of
                       "name: description") to ND_high[i]; the sets are nested and differ only in the replaced tools
  loss negatives       per tool item: up to 8 ND distractors with a functional tag, by cosine; filled up with the
                       highest-cosine remaining distractors, never an `unclassified` ND (E2's InfoNCE set; every arm sees the same candidate list)
Splits (gitignored data/processed/pt/n9/)
  train.jsonl  4,000 rows: the 1,713 N2 train_hn NO_CALL rows copied verbatim (identical NO_CALL component in every
               arm, and identical to S-HN's) + 2,287 tool rows from the PT training-region tool requests, assigned to
               (K, density) cells (N2 K marginal x low .25 / mid .35 / high .40) and filled only with requests whose
               gold supports the cell's exact near-duplicate count (capacity-aware; no downgrades); no request that
               near-duplicates a confirm2 request (pid / normalised / template / trigram / TF-IDF, both directions)
  dev.jsonl    100 fresh seen-gold requests x K = 20, 50, 100 x 3 levels (checkpoint selection)
  diag.jsonl   up to 450 (>= 350) fresh seen-gold requests x K = 5, 10, 20, 50, 100 x 3 levels (the pilot's registered test; SEALED
               until the pilot freeze). dev / diag requests: independent of every earlier request and of confirm2
               (pid, normalised text, template skeleton, trigram Jaccard >= 0.5, TF-IDF >= 0.80), <= 4 per gold (cap raised from 2: availability, D-092), not in
               the Paper 2 reserved region; gold and distractors from the N2 training-tool set (seen, not held out)
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-tool-routing/scripts"))
sys.path.insert(0, str(ROOT / "paper1-post-training/data"))
import p1b_build as PB  # noqa: E402
from routing.core import norm_name  # noqa: E402
from scripts.p4g_audit import grams, norm as anorm, skeleton  # noqa: E402
from pt_n8_build import Tfidf, prior_requests  # noqa: E402
from pt_n9_relations import FUNCTIONAL, profile, relation  # noqa: E402

PROC = ROOT / "data/processed/paper1"
PT = ROOT / "data/processed/pt"
OUT = PT / "n9"
SEED = 92001
N2_SEED = 85001
DENS = {5: (0, 1, 4), 10: (0, 2, 8), 20: (0, 4, 12), 50: (0, 6, 16), 100: (0, 8, 24)}
LEVELS = ("low", "mid", "high")
TRAIN_W = {"low": .25, "mid": .35, "high": .40}
ND_LO, ND_HI, UNCL_MAX, RAND_MAX = 0.70, 0.88, 0.80, 0.60
N_LOSS_NEG = 8
N_DEV, N_DIAG, N_DIAG_MIN, GOLD_CAP = 100, 450, 350, 4
DEV_K, DIAG_K = (20, 50, 100), (5, 10, 20, 50, 100)
NEAR_J, TFIDF_MAX = 0.5, 0.80
LICENSE = {"xlam60k": "CC BY 4.0"}


def families(reg, M, grp):
    """the N2 k-means tool families and held-out clusters, recomputed exactly (pt_n2_build, seed 85001)"""
    k = 40
    r0 = np.random.default_rng(N2_SEED)
    C = M[r0.choice(len(M), k, replace=False)]
    for _ in range(25):
        lab = (M @ C.T).argmax(1)
        C = np.stack([M[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
    lab = (M @ C.T).argmax(1)
    sizes = collections.Counter(lab[grp == "seen"].tolist())
    held = sorted(random.Random(N2_SEED).sample(sorted(j for j, n in sizes.items() if 40 <= n <= 200), 4))
    held_names = {norm_name(reg[i]["name"]) for i in range(len(reg)) if lab[i] in set(held)}
    return held, np.array([norm_name(t["name"]) in held_names for t in reg])


def load_registry():
    reg = [json.loads(l) for l in open(PROC / "registry.jsonl")]
    tx = lambda t: f"{t['name']}: {t['description']}"  # noqa: E731
    E = {}
    for f in (PROC / "embeddings.npz", PT / "n2_embeddings.npz"):
        d = np.load(f, allow_pickle=False)
        V = d["vectors"].astype(np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
        E.update(zip(json.loads(str(d["texts"])), V))
    reg = [t for t in reg if t["description"] and tx(t) in E]
    return reg, np.stack([E[tx(t)] for t in reg])


def main() -> int:
    rng = random.Random(SEED)
    reg, M = load_registry()
    NN = [norm_name(t["name"]) for t in reg]
    LEN = np.array([len(f"{t['name']}: {t['description']}") for t in reg])
    P = [profile(t["name"], t["description"]) for t in reg]
    grp = []
    from pt_build import BASELINE_FILES  # noqa: E402
    exposed = set()
    for f in BASELINE_FILES:
        for l in open(f):
            for c in json.loads(l)["candidates"]:
                exposed.add(norm_name(c["name"]))
    for t in reg:
        g = PB.tool_group(t["name"])
        grp.append("seen" if g == "seen" else ("dev_unseen" if g == "unseen" else ("exposed" if norm_name(t["name"]) in exposed else "test_unseen")))
    grp = np.array(grp)
    held, is_held = families(reg, M, grp)
    n2man = json.load(open(ROOT / "data/manifests/derived/pt_n2.json"))
    assert held == n2man["families"]["held_out_clusters"] and int(is_held.sum()) == n2man["families"]["held_out_tools"], "N2 families not reproduced"
    mask = (grp == "seen") & ~is_held
    idx_ok = np.flatnonzero(mask)
    name2idx = {}
    for i, t in enumerate(reg):
        name2idx.setdefault((t["name"], t["description"]), i)
    stats = collections.Counter()
    rel_cache = {}

    def rel(g, j):
        key = (g, j)
        if key not in rel_cache:
            rel_cache[key] = relation({"_p": P[g]}, {"_p": P[j]})[0]
        return rel_cache[key]

    nd_cache = {}

    def nd_pool(g):
        """ND candidates of gold g: [(j, cos, tag)], cosine-descending"""
        if g in nd_cache:
            return nd_cache[g]
        sims = M[idx_ok] @ M[g]
        sel = np.flatnonzero((sims >= ND_LO) & (sims < ND_HI))
        out, seen_names = [], {NN[g]}
        for s in sel[np.argsort(-sims[sel])]:
            j = int(idx_ok[s])
            if NN[j] in seen_names:
                continue
            c = float(sims[s])
            tag = rel(g, j)
            if tag == "equivalent" or (tag == "unclassified" and c >= UNCL_MAX):
                stats["nd_excluded_" + tag] += 1
                continue
            seen_names.add(NN[j])
            out.append((j, c, tag))
        nd_cache[g] = out
        return out

    def randoms(g, n, irng, used, near_len=None):
        """n random fillers (cos < 0.60 to g), distinct names; near_len: length-match each to the given lengths"""
        out = []
        targets = near_len if near_len is not None else [None] * n
        for L in targets:
            best, tries = None, 0
            while tries < 400:
                tries += 1
                j = int(idx_ok[irng.randrange(len(idx_ok))])
                if NN[j] in used or float(M[j] @ M[g]) >= RAND_MAX:
                    continue
                if L is None:
                    best = j
                    break
                if best is None or abs(LEN[j] - L) < abs(LEN[best] - L):
                    best = j
                if tries >= 60 and best is not None:
                    break
            if best is None:
                return None
            used.add(NN[best])
            out.append(best)
        return out

    def triple(g, K, irng, n_mid=None, n_high=None):
        """{level: (distractor indices, n_nd, tags)} with nested ND sets; None if infeasible"""
        _, m0, h0 = DENS[K]
        n_mid = m0 if n_mid is None else n_mid
        n_high = h0 if n_high is None else n_high
        pool = nd_pool(g)
        if len(pool) < n_high:
            return None
        nd = irng.sample(pool, n_high)
        used = {NN[g]} | {NN[j] for j, _, _ in nd}
        base = randoms(g, K - 1 - n_high, irng, used)
        rep = randoms(g, n_high, irng, used, near_len=[LEN[j] for j, _, _ in nd])
        if base is None or rep is None:
            return None
        nd_i = [j for j, _, _ in nd]
        return {"high": (nd_i + base, nd), "mid": (nd_i[:n_mid] + base + rep[n_mid:], nd[:n_mid]), "low": (base + rep, [])}

    def item(base, g, dis, nd, irng):
        cands = [g] + dis
        ids, out = set(), []
        for i in cands:
            while True:
                tid = "t_" + "".join(irng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(5))
                if tid not in ids:
                    ids.add(tid)
                    break
            out.append({"tool_id": tid, "name": reg[i]["name"], "description": reg[i]["description"], "_i": i})
        irng.shuffle(out)
        gid = next(c["tool_id"] for c in out if c["_i"] == g)
        cos = {c["tool_id"]: float(M[c["_i"]] @ M[g]) for c in out if c["_i"] != g}
        ndset = {j: (c_, tag) for j, c_, tag in nd}
        tags = {c["tool_id"]: ndset[c["_i"]][1] for c in out if c["_i"] in ndset}
        flag = any(t == "unclassified" for t in tags.values()) or any(cos[t] >= UNCL_MAX for t in tags)
        func = sorted((t for t, tag in tags.items() if tag in FUNCTIONAL), key=lambda t: -cos[t])
        # never a possibly-equivalent (unclassified) near-duplicate as an explicit loss negative
        rest = sorted((t for t in cos if t not in func and tags.get(t) != "unclassified"), key=lambda t: -cos[t])
        loss_neg = (func + rest)[:N_LOSS_NEG]
        for c in out:
            del c["_i"]
        e = dict(base, candidates=out, gold=[gid], label="tool", gold_name=reg[g]["name"], k=len(out))
        e["provenance"] = dict(e["provenance"], flag_ambiguous=bool(flag))
        e["n9"] = {"n_near_dup": len(nd), "density70": int(sum(v >= ND_LO for v in cos.values())),
                   "relations": tags, "loss_negatives": loss_neg,
                   "n_unclassified_nd": sum(t == "unclassified" for t in tags.values()),
                   "mean_cos_nd": round(float(np.mean([cos[t] for t in tags])), 4) if tags else None,
                   "max_cos": round(max(cos.values()), 4)}
        return e

    out = collections.defaultdict(list)
    # ---- training. NO_CALL: the 1,713 N2 train_hn NO_CALL rows verbatim. Tool: 2,287 training-region requests (the PT
    # train_sft / train_grpo tool rows with a trainable gold) assigned to (K, density) cells with the N2 K marginal x
    # TRAIN_W; a cell is filled only from requests whose gold has enough valid near-duplicates for the cell's
    # specification (exact density, no downgrades); requests near-duplicating a confirm2 request are excluded.
    pool_rows = {}
    for l in open(PROC / "pool.jsonl"):
        r = json.loads(l)
        pool_rows[r["pid"]] = r
    n2_train = [json.loads(l) for l in open(PT / "n2/train_hn.jsonl")]
    for e in n2_train:
        if e["label"] != "tool":
            ne = dict(e, id=e["id"].replace("n2.train_hn.", "n9.train."), split="n9_train")
            ne["n9"] = None
            out["train"].append(ne)
            stats["train_nocall_copied"] += 1
    n_tool = sum(e["label"] == "tool" for e in n2_train)
    conf2 = [json.loads(l) for l in open(PT / "n8/confirm2.jsonl")]      # exclusion only: pid and request text
    c2_pid, c2_txt = {c["provenance"]["pid"] for c in conf2}, [c["request"] for c in conf2]
    del conf2
    c2_norm, c2_sk = {anorm(t) for t in c2_txt}, {skeleton(t) for t in c2_txt}
    c2_gr = [grams(anorm(t)) for t in c2_txt]
    TF2 = Tfidf(c2_txt)

    def near_conf2(t):
        if anorm(t) in c2_norm or skeleton(t) in c2_sk or TF2.best(t) >= TFIDF_MAX:
            return True
        g_ = grams(anorm(t))
        return any(len(g_ & h) / max(1, len(g_ | h)) >= NEAR_J for h in c2_gr if g_ & h)
    cand = []
    for e in (json.loads(l) for s in ("train_sft", "train_grpo") for l in open(PT / f"{s}.jsonl")):
        if e["label"] != "tool":
            continue
        r = pool_rows[e["provenance"]["pid"]]
        g_ = next((t for t in r["offered"] if t["name"] == r["gold_name"]), None)
        g = name2idx.get((g_["name"], g_["description"])) if g_ else None
        if g is None or not mask[g]:
            continue
        if r["pid"] in c2_pid or near_conf2(r["request"]):
            stats["train_reject_near_confirm2"] += 1
            continue
        cand.append((e, r, g))
    # reverse direction: confirm2 requests whose best TF-IDF match is a candidate training request
    TFt = Tfidf([r["request"] for _, r, _ in cand])
    bad = set()
    for t in c2_txt:
        q = TFt._w(TFt._f(t))
        hits = collections.Counter(k for w in q for k in TFt.inv.get(w, ())[:3000])
        for k, _ in hits.most_common(60):
            if sum(x * TFt.vecs[k].get(w, 0.0) for w, x in q.items()) >= TFIDF_MAX:
                bad.add(k)
    stats["train_reject_near_confirm2_reverse"] = len(bad)
    cand = [c for k, c in enumerate(cand) if k not in bad]
    stats["train_tool_candidates"] = len(cand)
    random.Random(f"{SEED}:train:order").shuffle(cand)
    KW = {5: .20, 10: .30, 20: .25, 50: .15, 100: .10}       # the N2 training K marginal
    cells = {(K, l): round(n_tool * KW[K] * TRAIN_W[l]) for K in KW for l in LEVELS}
    diff = n_tool - sum(cells.values())
    cells[(10, "high")] += diff
    used = set()
    for (K, lvl), n in sorted(cells.items(), key=lambda kv: (-DENS[kv[0][0]][LEVELS.index(kv[0][1])], -kv[0][0])):
        need = DENS[K][LEVELS.index(lvl)]
        got = 0
        for k, (e, r, g) in enumerate(cand):
            if got >= n:
                break
            if k in used or len(nd_pool(g)) < need:
                continue
            irng = random.Random(f"{SEED}:train:{r['pid']}")
            t = triple(g, K, irng, n_mid=need, n_high=need)          # exactly `need` near-duplicates (0 for low)
            if t is None:
                continue
            used.add(k)
            got += 1
            dis, nd = t["high"]
            base = {"id": f"n9.train.{e['track']}.{r['pid']}", "request": r["request"], "split": "n9_train", "track": e["track"],
                    "provenance": {"pid": r["pid"], "source": r["source"], "from_split": e["split"]}}
            ne = item(base, g, dis, nd, random.Random(f"{SEED}:train:fin:{r['pid']}"))
            ne["n9"]["density"] = lvl
            out["train"].append(ne)
        assert got == n, f"cell {(K, lvl)}: {got} / {n}"
    stats["train_tool_rows"] = sum(e["label"] == "tool" for e in out["train"])
    stats["train_distinct_tool_golds"] = len({e["gold_name"] for e in out["train"] if e["label"] == "tool"})
    # ---- dev / diag: fresh, independent requests
    prior, prior_pids, per_file = prior_requests()
    conf2 = [json.loads(l) for l in open(PT / "n8/confirm2.jsonl")]      # exclusion only: pid and request text
    prior += [c["request"] for c in conf2]
    prior_pids |= {c["provenance"]["pid"] for c in conf2}
    prior += [e["request"] for e in n2_train]
    del conf2
    prior_norm = {anorm(t) for t in prior}
    prior_sk = {skeleton(t) for t in prior}
    gr = [grams(anorm(t)) for t in prior]
    inv = collections.defaultdict(list)
    for kk, g_ in enumerate(gr):
        for x in g_:
            inv[x].append(kk)
    TF = Tfidf(prior)
    reserved = set(json.load(open(PROC / "bench/paper2_reserved_pids.json"))["pids"])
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
    rows = [r for r in pool_rows.values() if r["category"] == "single_tool" and r["source"] in LICENSE]
    rng.shuffle(rows)
    per_gold = collections.Counter()
    chosen = []
    for r in rows:
        if len(chosen) >= N_DEV + N_DIAG:
            break
        g_ = next((t for t in r["offered"] if t["name"] == r["gold_name"]), None)
        g = name2idx.get((g_["name"], g_["description"])) if g_ else None
        if g is None or not mask[g]:
            stats["reject_gold_not_seen_trainable"] += 1
            continue
        if per_gold[NN[g]] >= GOLD_CAP:
            stats["reject_gold_cap"] += 1
            continue
        if len(nd_pool(g)) < DENS[100][2]:
            stats["reject_gold_too_few_near_duplicates"] += 1
            continue
        if not independent(r):
            continue
        per_gold[NN[g]] += 1
        chosen.append((r, g))
    stats["fresh_requests"] = len(chosen)
    assert len(chosen) >= N_DEV + N_DIAG_MIN, f"only {len(chosen)} independent requests: {dict(stats)}"
    for split, sel, Ks in (("dev", chosen[:N_DEV], DEV_K), ("diag", chosen[N_DEV:], DIAG_K)):
        for r, g in sel:
            for K in Ks:
                irng = random.Random(f"{SEED}:{split}:{r['pid']}:{K}")
                t = triple(g, K, irng)
                if t is None:
                    stats[f"{split}_skip_triple"] += 1
                    continue
                for lvl in LEVELS:
                    dis, nd = t[lvl]
                    base = {"id": f"n9.{split}.seen_tool.{r['pid']}.k{K}.{lvl}", "request": r["request"], "split": f"n9_{split}",
                            "track": "seen_tool", "provenance": {"pid": r["pid"], "source": r["source"], "license": LICENSE[r["source"]]}}
                    e = item(base, g, dis, nd, random.Random(f"{SEED}:{split}:fin:{r['pid']}:{K}:{lvl}"))
                    e["n9"].update(density=lvl, triple=f"{r['pid']}.k{K}")
                    out[split].append(e)
    OUT.mkdir(parents=True, exist_ok=True)
    man = {"decision": "D-092", "seed": SEED, "density_counts": {str(k): dict(zip(LEVELS, v)) for k, v in DENS.items()},
           "train_density_weights": TRAIN_W, "thresholds": {"near_dup_cos": [ND_LO, ND_HI], "unclassified_max_cos": UNCL_MAX,
                                                            "random_max_cos": RAND_MAX, "loss_negatives": N_LOSS_NEG},
           "independence_reference": {"prior_files": per_file, "plus": "N2 train_hn requests; N2-confirm2 pids and request texts (exclusion only)"},
           "families_reproduced": {"held_out_clusters": held, "held_out_tools": int(is_held.sum())},
           "build_stats": dict(stats), "files": {}}
    for split in ("train", "dev", "diag"):
        p = OUT / f"{split}.jsonl"
        with open(p, "w") as f:
            for e in out[split]:
                f.write(json.dumps(e, sort_keys=True) + "\n")
        rs = out[split]
        tool = [e for e in rs if e["label"] == "tool"]
        man["files"][p.name] = {"n": len(rs), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                "requests": len({e["provenance"]["pid"] for e in rs}),
                                "label": dict(collections.Counter(e["label"] for e in rs)),
                                "k": dict(sorted(collections.Counter(e["k"] for e in rs).items())),
                                "density": dict(collections.Counter(e["n9"]["density"] for e in tool)),
                                "flag_ambiguous": sum(e["provenance"]["flag_ambiguous"] for e in rs)}
    (OUT / "SEALED_DIAG_UNTIL_FREEZE.txt").write_text(
        "diag.jsonl is the registered N9 pilot test (D-092). Do not evaluate it before the pilot freeze is written "
        "(results/PT_N9_freeze.json); never use it for training, mining, selection or tuning.\n")
    (ROOT / "data/manifests/derived/pt_n9.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
