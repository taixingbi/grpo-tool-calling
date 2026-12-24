"""Paper 1 / P1-B: build the dedicated routing benchmark from the P1-A pool (CPU, deterministic).

  python paper1-tool-routing/scripts/p1b_build.py
Writes (gitignored) data/processed/paper1/bench/{train,dev,confirm}.jsonl, paper2_reserved.jsonl and
data/manifests/derived/paper1_bench.json (sha256 + counts = freeze record).

Tool groups (by normalised tool NAME hash, so one name never crosses groups):
  seen 70% (may appear in the supervised training split) | unseen 15% (dev/confirm only) | paper2 15% (reserved, never
  written to any Paper 1 file, neither as gold nor as distractor)
Request splits: by entity-normalised request skeleton hash (same template -> same split).
Tracks:
  seen          gold tool in the seen group; NO_CALL items (dataset-irrelevant + gold-removed); K = 10
  unseen_tool   gold tool in the unseen group; distractors from the unseen group; NO_CALL = gold-removed + irrelevant; K = 10
  unseen_family BFCL v4, When2Call test and the synthetic environment (eval-only sources, other request families);
                original candidate sets only (no added distractors)
  hard          gold + the 9 most similar VALIDATED registry tools (BM25 over name+description of the gold tool); K = 10
  scale         one base item, nested candidate sets K = 5 / 10 / 20 / 50 / 100 (half most-similar, half random)
Distractor validation: a registry tool is rejected as a distractor for gold g if its normalised name equals g's, its
description token-Jaccard with g's is >= 0.5, or name-token Jaccard >= 0.5 with description Jaccard >= 0.3 (likely an
equivalent tool). Random fills also exclude the request's top-50 BM25 registry tools (no accidental relevant tool).
Every item gets fresh random Tool IDs ("t_" + 5 base-36 chars) and a shuffled candidate order.
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing.core import BM25, NO_CALL, norm_name, stable_hash, tokens  # noqa: E402
from scripts.p4g_audit import skeleton  # noqa: E402

PROC = ROOT / "data/processed/paper1"
OUT = PROC / "bench"
SEED = 11001
COUNTS = {"seen": (500, 1000), "unseen_tool": (500, 1000), "hard": (300, 600), "scale": (100, 300), "unseen_family": (600, 1500)}
N_TRAIN_TOOL, N_TRAIN_NC = 6000, 2400
SCALE_K = [5, 10, 20, 50, 100]
PUBLIC = ("xlam60k", "xlam_irrelevance", "when2call_train", "glaive_v2")
FAMILY_SOURCES = ("bfcl_", "when2call_test", "env_")


def tool_group(name):
    h = stable_hash(norm_name(name), "toolgroup") % 100
    return "seen" if h < 70 else ("unseen" if h < 85 else "paper2")


TRAIN_SKELETONS: set = set()


def req_split(text, kind):
    """One split per request skeleton (so train / dev / confirm / paper2 never share a template):
    h < 70 -> train region (used only by seen-tool and no-call rows), 70-80 dev, 80-95 confirm, 95-100 paper2.
    Unseen-tool and eval-only-family rows in the train region are used only if their skeleton never occurs in a
    training row; they are then assigned dev / confirm / paper2 by a second hash of the same skeleton."""
    sk = skeleton(text)
    h = stable_hash(sk, "reqsplit") % 100
    if h >= 70:
        return "dev" if h < 80 else ("confirm" if h < 95 else "paper2")
    if kind == "seen":
        return "train"
    if sk in TRAIN_SKELETONS:
        return "excluded_train_template"
    h2 = stable_hash(sk, "reqsplit2") % 100
    return "dev" if h2 < 30 else ("confirm" if h2 < 80 else "paper2")


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def equivalent(t, g):
    if norm_name(t["name"]) == norm_name(g["name"]):
        return True
    dj = jac(tokens(t["description"]), tokens(g["description"]))
    nj = jac(tokens(t["name"]), tokens(g["name"]))
    return dj >= 0.5 or (nj >= 0.5 and dj >= 0.3)


class Builder:
    def __init__(self):
        self.reg = [json.loads(l) for l in open(PROC / "registry.jsonl")]
        self.reg = [t for t in self.reg if tool_group(t["name"]) != "paper2"]
        self.bm = BM25([tokens(t["name"] + " " + t["description"]) for t in self.reg])
        self.by_group = collections.defaultdict(list)
        for i, t in enumerate(self.reg):
            self.by_group[tool_group(t["name"])].append(i)
        self.rng = random.Random(SEED)

    def similar(self, g, k, group=None, exclude=()):
        out = []
        for i, _ in self.bm.top(tokens(g["name"] + " " + g["description"]), 400):
            t = self.reg[i]
            if group and tool_group(t["name"]) != group:
                continue
            if equivalent(t, g) or any(norm_name(t["name"]) == norm_name(x["name"]) for x in exclude + out):
                continue
            out.append(t)
            if len(out) >= k:
                break
        return out

    def random_fill(self, req, k, group, exclude, gold=None, rng=None):
        rng = rng or self.rng
        near = {i for i, _ in self.bm.top(tokens(req), 50)}
        pool = self.by_group[group] if group else range(len(self.reg))
        out, tries = [], 0
        names = {norm_name(x["name"]) for x in exclude}
        while len(out) < k and tries < 50 * k:
            tries += 1
            i = rng.choice(pool)
            t = self.reg[i]
            if i in near or norm_name(t["name"]) in names or (gold and equivalent(t, gold)):
                continue
            names.add(norm_name(t["name"]))
            out.append(t)
        return out

    def finalize(self, base, cands, gold_tool, rng):
        """Random ids, shuffled order. gold_tool None -> NO_CALL."""
        ids = set()
        out = []
        for t in cands:
            while True:
                tid = "t_" + "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(5))
                if tid not in ids:
                    ids.add(tid)
                    break
            out.append({"tool_id": tid, "name": t["name"], "description": t["description"]})
        rng.shuffle(out)
        gold = [c["tool_id"] for c in out if gold_tool is not None and c["name"] == gold_tool["name"] and
                c["description"] == gold_tool["description"]]
        rec = dict(base)
        rec["candidates"] = out
        rec["gold"] = gold if gold_tool is not None else [NO_CALL]
        rec["label"] = "tool" if gold_tool is not None else "no_call"
        rec["gold_name"] = gold_tool["name"] if gold_tool is not None else None
        rec["k"] = len(out)
        assert gold_tool is None or len(gold) == 1, rec
        return rec


def main() -> int:
    pool = [json.loads(l) for l in open(PROC / "pool.jsonl")]
    B = Builder()
    rng = random.Random(SEED + 1)
    # ---- partition the public tool rows and no-call rows
    for r in pool:
        if r["source"] in PUBLIC and r["category"] in ("single_tool", "no_call"):
            g = next((t for t in r["offered"] if t["name"] == r["gold_name"]), None) if r["category"] == "single_tool" else None
            if (g is None or tool_group(g["name"]) == "seen") and stable_hash(skeleton(r["request"]), "reqsplit") % 100 < 70:
                TRAIN_SKELETONS.add(skeleton(r["request"]))
    tool_rows = collections.defaultdict(list)     # (group, split) -> rows
    nc_rows = collections.defaultdict(list)       # split -> rows
    fam_rows = collections.defaultdict(list)      # split -> rows (eval-only sources)
    for r in pool:
        if r["category"] not in ("single_tool", "no_call"):
            continue
        if r["source"] in PUBLIC:
            if r["category"] == "single_tool":
                g = next(t for t in r["offered"] if t["name"] == r["gold_name"])
                grp = tool_group(g["name"])
                if grp == "paper2":
                    tool_rows[("paper2", "paper2")].append(r)
                    continue
                sp = req_split(r["request"], "seen" if grp == "seen" else "unseen")
                tool_rows[(grp, sp)].append(r)
            else:
                nc_rows[req_split(r["request"], "seen")].append(r)
        elif r["source"].startswith(FAMILY_SOURCES):
            fam_rows[req_split(r["request"], "family")].append(r)
    for v in list(tool_rows.values()) + list(nc_rows.values()) + list(fam_rows.values()):
        rng.shuffle(v)
    used, used_text = set(), set()
    from scripts.p4g_audit import grams, norm as anorm
    tr_grams, tr_inv = [], collections.defaultdict(list)
    for k_, v_ in list(tool_rows.items()) + [(("nc", "train"), nc_rows["train"])]:
        if k_[1] != "train":
            continue
        for r in v_:
            g_ = grams(anorm(r["request"]))
            tr_grams.append(g_)
            for x in g_:
                tr_inv[x].append(len(tr_grams) - 1)

    def near_train(text):
        g_ = grams(anorm(text))
        cand = collections.Counter(k for x in g_ for k in tr_inv.get(x, ())[:3000])
        return any(len(g_ & tr_grams[k]) / max(1, len(g_ | tr_grams[k])) >= 0.6 for k, _ in cand.most_common(30))
    stats = collections.Counter()

    def take(lst, n, pred=lambda r: True, eval_split=True):
        out = []
        for r in lst:
            if len(out) >= n:
                break
            t_ = " ".join(r["request"].lower().split())
            if r["pid"] in used or t_ in used_text or not pred(r):
                continue
            if eval_split and near_train(r["request"]):
                stats["dropped_near_duplicate_of_train"] += 1
                continue
            used.add(r["pid"])
            used_text.add(t_)
            out.append(r)
        return out

    def base(r, track, split, **kw):
        return {"id": f"{split}.{track}.{r['pid']}{kw.pop('suffix', '')}", "request": r["request"], "track": track,
                "split": split, "provenance": {"source": r["source"], "source_id": r["source_id"], "pid": r["pid"],
                                               "nocall_kind": kw.pop("nocall_kind", r.get("nocall_kind")),
                                               "used_in_project_sft": r["used_in_project_sft"], **kw}}

    def gold_of(r):
        return next(t for t in r["offered"] if t["name"] == r["gold_name"])

    def offered_ok(r, gold, group=None):
        keep = []
        for t in r["offered"]:
            if gold is not None and t["name"] == gold["name"] and t["description"] == gold["description"]:
                continue
            if not t["description"] or tool_group(t["name"]) == "paper2" or (group and tool_group(t["name"]) != group):
                continue
            if gold is not None and equivalent(t, gold):
                continue
            if any(norm_name(t["name"]) == norm_name(x["name"]) for x in keep):
                continue
            keep.append(t)
        return keep

    def std_item(r, track, split, group, K=10, gold_removed=False):
        irng = random.Random(f"{SEED}:{r['pid']}:{track}:{gold_removed}")
        if r["category"] == "single_tool":
            g = gold_of(r)
            off = offered_ok(r, g, group if track in ("unseen_tool", "seen", "train") else None)[: K - 1]
            if gold_removed:
                c = off + B.random_fill(r["request"], K - len(off), group, off + [g], gold=g, rng=irng)
                return B.finalize(base(r, track, split, nocall_kind="gold_removed", suffix=".gr"), c, None, irng)
            c = [g] + off + B.random_fill(r["request"], K - 1 - len(off), group, off + [g], gold=g, rng=irng)
            return B.finalize(base(r, track, split), c, g, irng)
        off = offered_ok(r, None, group if track in ("unseen_tool", "seen", "train") else None)[:K]
        c = off + B.random_fill(r["request"], K - len(off), group, off, rng=irng)
        return B.finalize(base(r, track, split), c, None, irng)

    bench = collections.defaultdict(list)
    for split, idx in (("dev", 0), ("confirm", 1)):
        # seen track: 70% tool / 30% no-call (2/3 dataset-irrelevant, 1/3 gold-removed)
        n = COUNTS["seen"][idx]
        nt, nc = round(0.7 * n), n - round(0.7 * n)
        for r in take(tool_rows[("seen", split)], nt):
            bench[split].append(std_item(r, "seen", split, "seen"))
        for r in take(nc_rows[split], nc - nc // 3):
            bench[split].append(std_item(r, "seen", split, "seen"))
        for r in take(tool_rows[("seen", split)], nc // 3):
            bench[split].append(std_item(r, "seen", split, "seen", gold_removed=True))
        # unseen-tool track: gold in the unseen group, candidates from the unseen group
        n = COUNTS["unseen_tool"][idx]
        nt, nc = round(0.7 * n), n - round(0.7 * n)
        for r in take(tool_rows[("unseen", split)], nt):
            bench[split].append(std_item(r, "unseen_tool", split, "unseen"))
        for r in take(nc_rows[split], nc - nc // 2):
            bench[split].append(std_item(r, "unseen_tool", split, "unseen"))
        for r in take(tool_rows[("unseen", split)], nc // 2):
            bench[split].append(std_item(r, "unseen_tool", split, "unseen", gold_removed=True))
        # hard track: most-similar validated distractors (half seen-group golds, half unseen-group golds)
        n = COUNTS["hard"][idx]
        for grp, m in (("seen", n // 2), ("unseen", n - n // 2)):
            for r in take(tool_rows[(grp, split)], m):
                g = gold_of(r)
                irng = random.Random(f"{SEED}:{r['pid']}:hard")
                d = B.similar(g, 9, group=None, exclude=[g])
                if len(d) < 9:
                    continue
                bench[split].append(B.finalize(base(r, "hard", split, gold_group=grp), [g] + d, g, irng))
        # scale track: nested candidate sets
        n = COUNTS["scale"][idx]
        nt = round(0.7 * n)
        base_items = [(r, "tool") for grp in ("seen", "unseen") for r in take(tool_rows[(grp, split)], nt // 2 + (grp == "unseen") * (nt % 2))]
        base_items += [(r, "nc") for r in take(nc_rows[split], n - len(base_items))]
        for r, kind in base_items:
            irng = random.Random(f"{SEED}:{r['pid']}:scale")
            g = gold_of(r) if kind == "tool" else None
            off = offered_ok(r, g)[:2]
            sim = B.similar(g, 48, exclude=[g] + off) if g else []
            rnd = B.random_fill(r["request"], 100, None, off + sim + ([g] if g else []), gold=g, rng=irng)
            order = []   # interleave: offered first, then alternate similar / random -> nested prefixes
            for a, b in zip(sim + [None] * 100, rnd):
                if a:
                    order.append(a)
                order.append(b)
            dist = off + order
            for K in SCALE_K:
                cand = ([g] if g else []) + dist[: K - (1 if g else 0)]
                if len(cand) < K:
                    break
                rec = B.finalize(base(r, "scale", split, suffix=f".k{K}", scale_base=r["pid"], scale_k=K), cand, g, random.Random(f"{SEED}:{r['pid']}:{K}"))
                bench[split].append(rec)
        # unseen-family track: eval-only sources, original candidates, stratified by source
        n = COUNTS["unseen_family"][idx]
        bysrc = collections.defaultdict(list)
        for r in fam_rows[split]:
            if any(t["description"] for t in r["offered"]):
                bysrc[r["source"].split("_")[0] if not r["source"].startswith("bfcl") else ("bfcl_live" if "live" in r["source"] else "bfcl")].append(r)
        quota = {"bfcl": 0.3, "bfcl_live": 0.15, "when2call": 0.35, "env": 0.2}
        for s, q in quota.items():
            for r in take(bysrc[s], round(q * n)):
                irng = random.Random(f"{SEED}:{r['pid']}:fam")
                off = [t for t in r["offered"]]
                g = next(t for t in off if t["name"] == r["gold_name"]) if r["category"] == "single_tool" else None
                bench[split].append(B.finalize(base(r, "unseen_family", split, family_group=s), off, g, irng))
    # ---- supervised training split (seen tools only)
    for r in take(tool_rows[("seen", "train")], N_TRAIN_TOOL, eval_split=False):
        bench["train"].append(std_item(r, "train", "train", "seen"))
    for r in take(nc_rows["train"], N_TRAIN_NC - N_TRAIN_NC // 3, eval_split=False):
        bench["train"].append(std_item(r, "train", "train", "seen"))
    for r in take(tool_rows[("seen", "train")], N_TRAIN_NC // 3, eval_split=False):
        bench["train"].append(std_item(r, "train", "train", "seen", gold_removed=True))
    # ---- Paper 2 reservation: ids only (rows are regenerated from the pool by pid); untouched by Paper 1
    reserved = [r["pid"] for k, v in tool_rows.items() if k[1] == "paper2" for r in v] + \
               [r["pid"] for r in nc_rows["paper2"]] + [r["pid"] for r in fam_rows["paper2"]]
    OUT.mkdir(parents=True, exist_ok=True)
    man = {"seed": SEED, "counts_target": COUNTS, "scale_k": SCALE_K, "files": {}, "build_stats": dict(stats),
           "pool_partition": {f"{k[0]}:{k[1]}": len(v) for k, v in tool_rows.items()} | {f"nc:{k}": len(v) for k, v in nc_rows.items()}
           | {f"family:{k}": len(v) for k, v in fam_rows.items()}}
    for split in ("train", "dev", "confirm"):
        p = OUT / f"{split}.jsonl"
        with open(p, "w") as f:
            for r in bench[split]:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        rows = bench[split]
        man["files"][split] = {"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n": len(rows),
                               "by_track": dict(collections.Counter(r["track"] for r in rows)),
                               "by_track_label": dict(collections.Counter(f"{r['track']}:{r['label']}" for r in rows)),
                               "nocall_kind": dict(collections.Counter(f"{r['track']}:{r['provenance']['nocall_kind']}" for r in rows if r["label"] == "no_call")),
                               "by_source": dict(collections.Counter(r["provenance"]["source"] for r in rows)),
                               "k_distribution": dict(collections.Counter(min(r["k"], 100) for r in rows).most_common(12))}
    p = OUT / "paper2_reserved_pids.json"
    p.write_text(json.dumps({"pids": sorted(reserved), "tool_group_rule": "stable_hash(norm_name, 'toolgroup') % 100 >= 85"}) + "\n")
    man["paper2_reserved"] = {"n_pool_rows": len(reserved), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                              "tool_names_reserved": len({norm_name(json.loads(l)["name"]) for l in open(PROC / "registry.jsonl")
                                                         if tool_group(json.loads(l)["name"]) == "paper2"})}
    man["registry_non_reserved"] = {"tools": len(B.reg), "seen": len(B.by_group["seen"]), "unseen": len(B.by_group["unseen"])}
    (ROOT / "data/manifests/derived/paper1_bench.json").write_text(json.dumps(man, indent=2) + "\n")
    for s, v in man["files"].items():
        print(s, v["n"], v["sha256"][:12], v["by_track_label"])
        print("   nocall:", v["nocall_kind"]); print("   src:", v["by_source"]); print("   K:", v["k_distribution"])
    print(man["paper2_reserved"], man["registry_non_reserved"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
