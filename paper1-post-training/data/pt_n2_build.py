"""Paper 1 / N2 (D-085): hard-negative training data and a fresh held-out evaluation split (CPU, deterministic).

  python paper1-post-training/data/pt_n2_build.py
Inputs (frozen): data/processed/paper1/{pool,registry}.jsonl, the Paper 1 splits (train_sft, train_grpo, dev, test,
confirm), every Baseline file, bge-m3 tool embeddings (paper1/embeddings.npz + pt/n2_embeddings.npz).

Tool families: k-means (k = 40, seed 85001) over bge-m3 embeddings of all registry tools. 4 "seen"-group clusters are
HELD OUT: none of their tools appears in any N2 training item (gold or distractor) -> unseen-family evaluation track.

Candidate construction (all N2 sets; K drawn from {5:.20, 10:.30, 20:.25, 50:.15, 100:.10} for training):
  semantic  the gold tool's nearest registry tools by bge-m3 cosine (same group pool), cos < 0.88
  lexical   the request's BM25 top tools
  random    random tools of the pool
  hard mix  ~40% semantic + ~20% lexical + rest random of the K-1 distractors; control mix = 100% random
  validity  every distractor: not name-equal, description Jaccard < 0.25 and name Jaccard < 0.34 with the gold (the
            hard-track rule) and cos < 0.88; candidates with 0.80 <= cos < 0.88 are kept but the item is FLAGGED
            (possible ambiguity; never relabelled)
  NO_CALL   dataset-irrelevance rows (plausible tools = request BM25 top + random) and gold-removed rows (the gold's
            semantic neighbours that pass validity, labelled NO_CALL; PROVISIONAL)
  order     fresh random Tool IDs and shuffled order per item (training: per example)
Outputs (gitignored data/processed/pt/n2/): train_hn.jsonl, train_ctrl.jsonl (same requests / labels / K, random
distractors), train_hn_cur.jsonl (train_hn ordered by difficulty), grpo_pool_hn.jsonl, dev.jsonl (K = 5, 20, 100),
eval.jsonl (SEALED; K = 5, 10, 20, 50, 100; the same requests at every K), plus data/manifests/derived/pt_n2.json.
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
from routing.core import norm_name, tokens  # noqa: E402
from scripts.p4g_audit import grams, norm as anorm, skeleton  # noqa: E402
from pt_build import BASELINE_FILES, region  # noqa: E402

PROC = ROOT / "data/processed/paper1"
PT = ROOT / "data/processed/pt"
OUT = PT / "n2"
SEED = 85001
KW = {5: .20, 10: .30, 20: .25, 50: .15, 100: .10}
N_TRAIN, N_POOL = 4000, 1200
N_EVAL, N_DEV = 150, 80              # requests per track
EVAL_K, DEV_K = (5, 10, 20, 50, 100), (5, 20, 100)
COS_MAX, COS_FLAG = 0.88, 0.80


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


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
    # exposure: tool names shown in any Baseline file (as pt_build)
    exposed = set()
    for f in BASELINE_FILES:
        for l in open(f):
            for c in json.loads(l)["candidates"]:
                exposed.add(norm_name(c["name"]))
    grp = []
    for t in reg:
        g = PB.tool_group(t["name"])
        grp.append("seen" if g == "seen" else ("dev_unseen" if g == "unseen" else ("exposed" if norm_name(t["name"]) in exposed else "test_unseen")))
    grp = np.array(grp)
    # ---- k-means families (numpy, deterministic)
    k = 40
    r0 = np.random.default_rng(SEED)
    C = M[r0.choice(len(M), k, replace=False)]
    for _ in range(25):
        lab = (M @ C.T).argmax(1)
        C = np.stack([M[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
    lab = (M @ C.T).argmax(1)
    sizes = collections.Counter(lab[grp == "seen"].tolist())
    cand_clusters = sorted(j for j, n in sizes.items() if 40 <= n <= 200)
    held = sorted(random.Random(SEED).sample(cand_clusters, 4))
    heldset = set(held)
    held_names = {norm_name(reg[i]["name"]) for i in range(len(reg)) if lab[i] in heldset}
    # name-level hold-out: the registry has several entries per name (different descriptions); hold out them all
    is_held = np.array([norm_name(t["name"]) in held_names for t in reg])
    train_ok = (grp == "seen") & ~is_held                   # tools allowed in N2 training
    name2idx = {}
    for i, t in enumerate(reg):
        name2idx.setdefault((t["name"], t["description"]), i)
    BM = PB.BM25([tokens(t["name"] + " " + t["description"]) for t in reg])

    DT = [frozenset(tokens(t["description"])) for t in reg]
    NT = [frozenset(tokens(t["name"])) for t in reg]
    NN = [norm_name(t["name"]) for t in reg]

    def valid(i, j, cos):
        """distractor i vs gold j: the hard-track rule (pt_build) + an embedding ceiling"""
        if NN[i] == NN[j] or cos >= COS_MAX:
            return False
        dj, nj = jac(DT[i], DT[j]), jac(NT[i], NT[j])
        return not (dj >= 0.25 or nj >= 0.34)

    def build(req, gold, K, mask, irng, mode, removed=None):
        """gold: registry index (tool item) or None; removed: index of the removed gold (gold-removed NO_CALL)"""
        anchor = gold if gold is not None else removed
        need = K - (1 if gold is not None else 0)
        pick, names, flag = [], set(), False
        if gold is not None:
            names.add(norm_name(reg[gold]["name"]))

        def take(i, cos):
            nonlocal flag
            t = reg[i]
            if not mask[i] or norm_name(t["name"]) in names or i == anchor:
                return False
            if anchor is not None and not valid(i, anchor, cos):
                return False
            if anchor is not None and cos >= COS_FLAG:
                flag = True
            names.add(norm_name(t["name"]))
            pick.append(i)
            return True
        n_sem = round(0.4 * need) if mode == "hard" else 0
        n_lex = round(0.2 * need) if mode == "hard" else 0
        if anchor is not None and n_sem:
            sims = M @ M[anchor]
            for i in np.argsort(-sims)[:1500]:
                if len(pick) >= n_sem:
                    break
                take(int(i), float(sims[i]))
        if n_lex:
            got = 0
            for i, _ in BM.top(tokens(req), 400):
                if got >= n_lex:
                    break
                c = float(M[i] @ M[anchor]) if anchor is not None else 0.0
                got += take(i, c)
        pool_idx = np.flatnonzero(mask)
        tries = 0
        while len(pick) < need and tries < 50 * need:
            tries += 1
            i = int(pool_idx[irng.randrange(len(pool_idx))])
            c = float(M[i] @ M[anchor]) if anchor is not None else 0.0
            take(i, c)
        if len(pick) < need:
            return None
        cands = ([reg[gold]] if gold is not None else []) + [reg[i] for i in pick]
        return cands, flag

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
    # ---- rows and exclusions
    pool = [json.loads(l) for l in open(PROC / "pool.jsonl")]
    pt_items = [json.loads(l) for s in ("train_sft", "train_grpo", "dev", "test", "confirm") for l in open(PT / f"{s}.jsonl")]
    pt_pid = {e["provenance"]["pid"]: e["split"] for e in pt_items}
    base_pid, base_sk = set(), set()
    for f in BASELINE_FILES:
        for l in open(f):
            e = json.loads(l)
            base_pid.add(e["provenance"]["pid"])
            base_sk.add(skeleton(e["request"]))
    p1b_train = {json.loads(l)["provenance"]["pid"] for l in open(PROC / "bench/train.jsonl")}
    train_sk = {skeleton(e["request"]) for e in pt_items if e["split"] in ("train_sft", "train_grpo")}
    eval_sk = {skeleton(e["request"]) for e in pt_items if e["split"] in ("dev", "test", "confirm")}
    reserved = set(json.load(open(PROC / "bench/paper2_reserved_pids.json"))["pids"])

    def gold_idx(r):
        g = next(t for t in r["offered"] if t["name"] == r["gold_name"])
        return name2idx.get((g["name"], g["description"]))
    rows = collections.defaultdict(list)
    for r in pool:
        if r["category"] not in ("single_tool", "no_call") or r["source"] not in PB.PUBLIC:
            continue
        if r["pid"] in base_pid and r["pid"] not in p1b_train:
            continue
        rg = region(r["request"])
        gi = gold_idx(r) if r["category"] == "single_tool" else None
        if r["category"] == "single_tool" and gi is None:
            continue
        kind = "nc" if gi is None else grp[gi] + ("_held" if is_held[gi] else "")
        if r["pid"] in reserved:
            src = "reserved"
        elif rg == "train":
            src = "train"
        else:
            continue
        rows[(src, kind)].append(r)
    for v in rows.values():
        rng.shuffle(v)
    stats = collections.Counter()
    # ---- N2 training requests: training-region rows already in train_sft / train_grpo (seen, non-held golds) + NO_CALL
    tr_sft = [e for e in pt_items if e["split"] == "train_sft"]
    tr_grpo = [e for e in pt_items if e["split"] == "train_grpo"]
    pid2row = {r["pid"]: r for r in pool}
    train_mask = train_ok
    out = collections.defaultdict(list)

    def make_train(src_items, n, name):
        ex = [e for e in src_items]
        random.Random(f"{SEED}:{name}").shuffle(ex)
        kept = 0
        for e in ex:
            if kept >= n:
                break
            r = pid2row[e["provenance"]["pid"]]
            irng = random.Random(f"{SEED}:{name}:{r['pid']}")
            K = irng.choices(list(KW), weights=list(KW.values()))[0]
            if e["label"] == "tool":
                gi = gold_idx(r)
                if gi is None or not train_mask[gi]:
                    stats[f"{name}_skip_gold_not_trainable"] += 1
                    continue
                hard = build(r["request"], gi, K, train_mask, irng, "hard")
                ctrl = build(r["request"], gi, K, train_mask, random.Random(f"{SEED}:{name}:ctrl:{r['pid']}"), "random")
                gold = reg[gi]
            else:
                rem = gold_idx(r) if r["category"] == "single_tool" else None    # gold-removed NO_CALL rows
                if rem is not None and not train_mask[rem]:
                    continue
                hard = build(r["request"], None, K, train_mask, irng, "hard", removed=rem)
                ctrl = build(r["request"], None, K, train_mask, random.Random(f"{SEED}:{name}:ctrl:{r['pid']}"), "random", removed=rem)
                gold = None
            if not hard or not ctrl:
                stats[f"{name}_skip_build"] += 1
                continue
            base = {"id": f"n2.{name}.{e['track']}.{r['pid']}", "request": r["request"], "split": name, "track": e["track"],
                    "provenance": {"pid": r["pid"], "source": r["source"], "nocall_kind": e["provenance"].get("nocall_kind"),
                                   "provisional": e["provenance"].get("nocall_kind") == "gold_removed_checked", "flag_ambiguous": hard[1]}}
            out[name].append(finalize(base, hard[0], gold, random.Random(f"{SEED}:{name}:fin:{r['pid']}")))
            out[name + "_ctrl"].append(finalize(dict(base, id=base["id"] + ".ctrl", provenance=dict(base["provenance"], flag_ambiguous=ctrl[1])),
                                                ctrl[0], gold, random.Random(f"{SEED}:{name}:finc:{r['pid']}")))
            kept += 1
    make_train(tr_sft, N_TRAIN, "train_hn")
    make_train(tr_grpo, N_POOL, "grpo_pool_hn")
    # ---- eval / dev requests: never-trained rows, skeleton- and near-duplicate-disjoint from every training request
    tr_gr = [grams(anorm(e["request"])) for e in pt_items if e["split"] in ("train_sft", "train_grpo")]
    inv = collections.defaultdict(list)
    for kk, g_ in enumerate(tr_gr):
        for x in g_:
            inv[x].append(kk)

    def near(text):
        g_ = grams(anorm(text))
        cand = collections.Counter(kk for x in g_ for kk in inv.get(x, ())[:4000])
        return any(len(g_ & tr_gr[kk]) / max(1, len(g_ | tr_gr[kk])) >= 0.6 for kk, _ in cand.most_common(40))
    used_sk = set(train_sk) | set(eval_sk) | base_sk
    all_mask = np.ones(len(reg), dtype=bool) & (grp != "exposed")

    def eligible(r):
        sk = skeleton(r["request"])
        if r["pid"] in pt_pid or sk in used_sk or near(r["request"]):
            return False
        used_sk.add(sk)
        return True
    tracks = {"seen_tool": ("train", "seen"), "unseen_tool": ("reserved", "test_unseen"), "unseen_family": ("train", "seen_held"),
              "nocall": ("train", "nc")}
    split_rows = {"eval": {}, "dev": {}}
    for tr, key in tracks.items():
        lst = [r for r in rows[key] if eligible(r)]
        if tr == "unseen_family" and len(lst) < N_EVAL + N_DEV:      # also reserved-region rows whose gold is a held-out tool
            lst += [r for r in rows[("reserved", "seen_held")] if eligible(r)]
        split_rows["eval"][tr] = lst[:N_EVAL]
        split_rows["dev"][tr] = lst[N_EVAL:N_EVAL + N_DEV]
        stats[f"eligible_{tr}"] = len(lst)
    for split, Ks in (("eval", EVAL_K), ("dev", DEV_K)):
        for tr, lst in split_rows[split].items():
            for r in lst:
                gi = gold_idx(r) if r["category"] == "single_tool" else None
                for K in Ks:
                    irng = random.Random(f"{SEED}:{split}:{r['pid']}:{K}")
                    b = build(r["request"], gi, K, all_mask, irng, "hard")
                    if not b:
                        stats[f"{split}_skip_build"] += 1
                        continue
                    base = {"id": f"n2.{split}.{tr}.{r['pid']}.k{K}", "request": r["request"], "split": split, "track": tr,
                            "provenance": {"pid": r["pid"], "source": r["source"], "flag_ambiguous": b[1],
                                           "gold_family_held_out": bool(gi is not None and is_held[gi]),
                                           "gold_group": grp[gi] if gi is not None else None}}
                    out[split].append(finalize(base, b[0], reg[gi] if gi is not None else None, irng))
    # curriculum order: K ascending, then mean gold-distractor cosine ascending
    def diff(e):
        if e["label"] != "tool":
            return (e["k"], 0.0)
        g = next(c for c in e["candidates"] if c["tool_id"] in e["gold"])
        gv = E[tx(g)]
        return (e["k"], float(np.mean([gv @ E[tx(c)] for c in e["candidates"] if c["tool_id"] not in e["gold"]])))
    out["train_hn_cur"] = sorted(out["train_hn"], key=diff)
    OUT.mkdir(parents=True, exist_ok=True)
    man = {"decision": "D-085", "seed": SEED, "k_weights": KW, "cos_max": COS_MAX, "cos_flag": COS_FLAG,
           "families": {"k": k, "held_out_clusters": held, "held_out_tools": int(is_held.sum()), "held_out_seen_tools": int((is_held & (grp == "seen")).sum()),
                        "held_names_sample": [reg[i]["name"] for i in np.flatnonzero(is_held)[:12]]},
           "build_stats": dict(stats), "files": {}}
    names = {"train_hn": "train_hn.jsonl", "train_hn_ctrl": "train_ctrl.jsonl", "train_hn_cur": "train_hn_cur.jsonl",
             "grpo_pool_hn": "grpo_pool_hn.jsonl", "dev": "dev.jsonl", "eval": "eval.jsonl"}
    for key, fn in names.items():
        p = OUT / fn
        with open(p, "w") as f:
            for e in out[key]:
                f.write(json.dumps(e, sort_keys=True) + "\n")
        rs = out[key]
        man["files"][fn] = {"n": len(rs), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                            "by_track_label": dict(sorted(collections.Counter(f"{e['track']}:{e['label']}" for e in rs).items())),
                            "k": dict(sorted(collections.Counter(e["k"] for e in rs).items())),
                            "flag_ambiguous": sum(e["provenance"]["flag_ambiguous"] for e in rs),
                            "requests": len({e["provenance"]["pid"] for e in rs})}
    (ROOT / "data/manifests/derived/pt_n2.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
