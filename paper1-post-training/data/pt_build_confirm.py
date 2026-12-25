"""Paper 1 / PT-R1 (D-078): fresh, sealed confirmation split `confirm` for the replication session (CPU, deterministic).

  python paper1-post-training/data/pt_build_confirm.py
Re-runs the frozen pt_build.py pipeline unchanged (same seed 41001) in memory, ASSERTS that the rebuilt train_sft,
train_grpo, dev and test files are byte-identical to the frozen sha256 in data/manifests/derived/pt_bench.json (nothing is
rewritten), then draws `confirm` from the request rows that remain unused in the former Paper-2 reservation (the region
the opened test split came from), with the same track definitions, label rules and K = 10, under seed 41002.
Additional confirm-only exclusions: skeleton of any train / dev / TEST item, exact text of any earlier item, word-trigram
near duplicate (Jaccard >= 0.6) of any train, dev or TEST request. Writes (gitignored) data/processed/pt/confirm.jsonl and
data/manifests/derived/pt_confirm.json (sha256, counts, shortfalls, overlap statistics). The confirm split stays sealed:
evaluation rows go to <out>/sealed/ (pt_eval.py) and are analysed only after results/PT_R_freeze.json exists.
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
sys.path.insert(0, str(ROOT / "paper1-tool-routing/scripts"))
import p1b_build as PB  # noqa: E402
from p1e_build import Lex, could_satisfy, jac  # noqa: E402
from routing.core import norm_name, stable_hash, tokens  # noqa: E402
from scripts.p4g_audit import grams, norm as anorm, skeleton  # noqa: E402

PROC = ROOT / "data/processed/paper1"
OUT = ROOT / "data/processed/pt"
SEED = 41001
SEED_CONFIRM = 41002
CONFIRM_COUNTS = {"seen_tool": 400, "unseen_tool": 500, "nocall": 400, "family": 250, "hard": 300}
N_TRAIN_SFT, N_TRAIN_GRPO = 8000, 3000
TRAIN_MIX = {"std": 0.45, "similar": 0.15, "nc_irrelevant": 0.25, "nc_removed": 0.15}
EVAL_COUNTS = {"dev": {"seen_tool": 250, "unseen_tool": 250, "nocall": 250, "family": 150, "hard": 150},
               "test": {"seen_tool": 500, "unseen_tool": 600, "nocall": 500, "family": 400, "hard": 400}}
BASELINE_FILES = [PROC / f"bench/{s}.jsonl" for s in ("train", "dev", "confirm")] + \
                 [PROC / f"bench_e/{s}.jsonl" for s in ("dev", "confirm", "xdomain_dev", "xdomain_confirm")]


def region(text):
    h = stable_hash(skeleton(text), "reqsplit") % 100
    return "train" if h < 70 else ("eval" if h < 95 else "p2")


def main() -> int:
    pool = [json.loads(l) for l in open(PROC / "pool.jsonl")]
    reserved = set(json.load(open(PROC / "bench/paper2_reserved_pids.json"))["pids"])
    exposed, used_pid, used_txt = set(), set(), set()
    p1b_train_pid = set()
    for f in BASELINE_FILES:
        for l in open(f):
            e = json.loads(l)
            used_pid.add(e["provenance"]["pid"])
            used_txt.add(" ".join(e["request"].lower().split()))
            if "bench/train" in str(f):
                p1b_train_pid.add(e["provenance"]["pid"])
            for c in e["candidates"]:
                exposed.add(norm_name(c["name"]))
    B = PB.Builder()                                # registry without nothing removed below
    allreg = [json.loads(l) for l in open(PROC / "registry.jsonl")]
    B.reg = allreg                                   # PT uses the full registry (incl. the reserved group) for test items
    B.bm = PB.BM25([tokens(t["name"] + " " + t["description"]) for t in B.reg])
    B.by_group = collections.defaultdict(list)

    def tgroup(name):
        g = PB.tool_group(name)
        if g == "paper2":
            return "test_unseen" if norm_name(name) not in exposed else "exposed"
        return {"seen": "seen", "unseen": "dev_unseen"}[g]
    for i, t in enumerate(B.reg):
        B.by_group[tgroup(t["name"])].append(i)
    lex = Lex(B.bm)
    stats = collections.Counter()
    rows = collections.defaultdict(list)            # (bucket) -> pool rows
    for r in pool:
        if r["category"] not in ("single_tool", "no_call"):
            continue
        fam = r["source"].startswith(PB.FAMILY_SOURCES)
        if not fam and r["source"] not in PB.PUBLIC:
            continue
        t_ = " ".join(r["request"].lower().split())
        is_res = r["pid"] in reserved
        if r["pid"] in used_pid or t_ in used_txt:
            if r["pid"] in p1b_train_pid and not is_res and not fam:
                pass                                 # P1-B train rows only trained a CPU LR -> usable for LLM training
            else:
                stats["excluded_used_by_baseline_eval"] += 1
                continue
        reg_ = region(r["request"])
        if r["category"] == "single_tool":
            g = next(t for t in r["offered"] if t["name"] == r["gold_name"])
            grp = tgroup(g["name"])
            if grp == "exposed":
                stats["excluded_exposed_reserved_tool"] += 1
                continue
        else:
            grp = "nc"
        if any(tgroup(t["name"]) == "exposed" for t in r["offered"]):
            stats["excluded_offers_exposed_tool"] += 1
            continue
        if is_res:
            split = "test"
        elif fam:
            split = "dev" if reg_ == "eval" else None
        elif reg_ == "train":
            split = "train" if grp in ("seen", "nc") else None
        elif reg_ == "eval":
            split = "dev"
        else:
            split = None
        if split is None:
            stats["excluded_no_split"] += 1
            continue
        kind = "family" if fam else grp
        if split == "train" and kind not in ("seen", "nc"):
            continue
        rows[(split, kind)].append(r)
    rng = random.Random(SEED)
    for v in rows.values():
        rng.shuffle(v)
    avail = {f"{k[0]}:{k[1]}": len(v) for k, v in sorted(rows.items())}
    # ---------------------------------------------------------------- training items (seen tools only)
    used = set()

    def gold_of(r):
        return next(t for t in r["offered"] if t["name"] == r["gold_name"])

    def clean(ts, g, req, group):
        keep = []
        for t in ts:
            if not t["description"] or (group and tgroup(t["name"]) != group):
                continue
            if g is not None and (t["name"] == g["name"] and t["description"] == g["description"]):
                continue
            if g is not None and could_satisfy(t, g, req, lex):
                continue
            if any(norm_name(t["name"]) == norm_name(x["name"]) for x in keep):
                continue
            keep.append(t)
        return keep

    def similar_ok(g, req, k, group, exclude, lexical_filter=True):
        out = []
        for i, _ in B.bm.top(tokens(g["name"] + " " + g["description"]), 800):
            t = B.reg[i]
            if tgroup(t["name"]) != group or (t["name"] == g["name"] and t["description"] == g["description"]):
                continue
            bad = could_satisfy(t, g, req, lex) if lexical_filter else (
                PB.equivalent(t, g) or jac(tokens(t["description"]), tokens(g["description"])) >= 0.25
                or jac(tokens(t["name"]), tokens(g["name"])) >= 0.34)
            if bad or any(norm_name(t["name"]) == norm_name(x["name"]) for x in exclude + out):
                continue
            out.append(t)
            if len(out) >= k:
                break
        return out

    def lexical_competitors(g, req, k, group, exclude):
        """registry tools of `group` closest to the REQUEST that are dissimilar to the gold (hard track)"""
        out = []
        for i, _ in B.bm.top(tokens(req), 600):
            t = B.reg[i]
            if tgroup(t["name"]) != group or (t["name"] == g["name"] and t["description"] == g["description"]):
                continue
            if PB.equivalent(t, g) or jac(tokens(t["description"]), tokens(g["description"])) >= 0.25 or \
                    jac(tokens(t["name"]), tokens(g["name"])) >= 0.34:
                continue
            if any(norm_name(t["name"]) == norm_name(x["name"]) for x in exclude + out):
                continue
            out.append(t)
            if len(out) >= k:
                break
        return out

    def fill(req, cands, K, g, irng, group):
        need = K - len(cands)
        return cands + (B.random_fill(req, need, group, cands + ([g] if g else []), gold=g, rng=irng) if need > 0 else [])

    def rec(r, track, split, **kw):
        return {"id": f"pt.{split}.{track}.{r['pid']}{kw.pop('suffix', '')}", "request": r["request"], "track": track,
                "split": split, "provenance": {"source": r["source"], "source_id": r["source_id"], "pid": r["pid"],
                                               "nocall_kind": kw.pop("nocall_kind", r.get("nocall_kind")),
                                               "used_in_project_sft": r["used_in_project_sft"], **kw}}

    def fin(base, cands, g, irng):
        return B.finalize(base, cands, g, irng)

    def make_item(r, track, split, group, K, irng):
        """returns an item or None"""
        if track in ("std", "seen_tool", "unseen_tool"):
            g = gold_of(r)
            off = clean(r["offered"], g, r["request"], group)[: K - 1]
            return fin(rec(r, track, split, gold_group=group), fill(r["request"], [g] + off, K, g, irng, group), g, irng)
        if track == "similar":
            g = gold_of(r)
            d = similar_ok(g, r["request"], K - 1, group, [g])
            return fin(rec(r, track, split, gold_group=group), [g] + d, g, irng) if len(d) == K - 1 else None
        if track == "nc_irrelevant":
            off = clean(r["offered"], None, r["request"], group)[:K]
            return fin(rec(r, track, split), fill(r["request"], off, K, None, irng, group), None, irng)
        if track == "nc_removed":
            g = gold_of(r)
            c = [t for t in r["offered"] if t is not g and t["description"] and (not group or tgroup(t["name"]) == group)][: K]
            c = fill(r["request"], c, K, g, irng, group)
            if any(could_satisfy(t, g, r["request"], lex) for t in c):
                stats[f"{split}_gold_removed_quarantined_ambiguous"] += 1
                return None
            return fin(rec(r, track, split, nocall_kind="gold_removed_checked", removed_gold_group=group), c, None, irng)
        if track == "hard":
            g = gold_of(r)
            d = lexical_competitors(g, r["request"], K - 1, group, [g])
            if len(d) < K - 1:
                return None
            gs = lex.score(r["request"], g)
            if not any(lex.score(r["request"], t) >= gs for t in d):
                return None                       # keep only items where keyword matching alone is not reliable
            return fin(rec(r, track, split, gold_group=group, provisional=True), [g] + d, g, irng)
        raise ValueError(track)

    out = collections.defaultdict(list)
    tr_gr, tr_inv = [], collections.defaultdict(list)
    tr_sk = set()

    def take_train(lst, n, track, name):
        k = 0
        for r in lst:
            if k >= n:
                break
            if r["pid"] in used:
                continue
            irng = random.Random(f"{SEED}:{r['pid']}:{track}")
            K = irng.choice([5, 10, 10, 15, 20])
            it = make_item(r, track, name, "seen", K, irng)
            if it is None:
                continue
            used.add(r["pid"])
            out[name].append(it)
            tr_sk.add(skeleton(r["request"]))
            g_ = grams(anorm(r["request"]))
            tr_gr.append(g_)
            for x in g_:
                tr_inv[x].append(len(tr_gr) - 1)
            k += 1
    seen_tr, nc_tr = rows[("train", "seen")], rows[("train", "nc")]
    for name, N in (("train_sft", N_TRAIN_SFT), ("train_grpo", N_TRAIN_GRPO)):
        for track, frac in TRAIN_MIX.items():
            take_train(nc_tr if track == "nc_irrelevant" else seen_tr, round(frac * N), track, name)

    def near_train(text):
        g_ = grams(anorm(text))
        cand = collections.Counter(k for x in g_ for k in tr_inv.get(x, ())[:4000])
        return any(len(g_ & tr_gr[k]) / max(1, len(g_ | tr_gr[k])) >= 0.6 for k, _ in cand.most_common(40))
    dev_sk = set()
    test_sk = set()
    ev_gr, ev_inv = [], collections.defaultdict(list)

    def near_eval(text):
        g_ = grams(anorm(text))
        cand = collections.Counter(k for x in g_ for k in ev_inv.get(x, ())[:4000])
        return any(len(g_ & ev_gr[k]) / max(1, len(g_ | ev_gr[k])) >= 0.6 for k, _ in cand.most_common(40))
    eval_txt = set()
    base_sk = set()
    for f in BASELINE_FILES:
        if "bench/train" in str(f):
            continue
        for l in open(f):
            base_sk.add(skeleton(json.loads(l)["request"]))

    def take_eval(lst, n, track, split, group, base_track=None):
        k = 0
        for r in lst:
            if k >= n:
                break
            sk = skeleton(r["request"])
            if r["pid"] in used or sk in tr_sk or (split != "dev" and sk in dev_sk) or (split == "confirm" and sk in test_sk):
                stats[f"{split}_skeleton_or_used"] += 1 if (sk in tr_sk or sk in dev_sk) else 0
                continue
            t_ = " ".join(r["request"].lower().split())
            if t_ in eval_txt or (split != "dev" and sk in base_sk):
                stats[f"{split}_dropped_duplicate_text_or_baseline_template"] += 1
                continue
            if near_train(r["request"]) or (split == "confirm" and near_eval(r["request"])):
                stats[f"{split}_dropped_near_duplicate_of_train"] += 1
                continue
            irng = random.Random(f"{SEED if split != 'confirm' else SEED_CONFIRM}:{r['pid']}:{track}:{split}")
            if track == "family":
                g = gold_of(r) if r["category"] == "single_tool" else None
                it = fin(rec(r, "family", split, family_source=r["source"]), list(r["offered"]), g, irng) if any(t["description"] for t in r["offered"]) else None
            else:
                grp_ = group
                if base_track == "nc_irrelevant":
                    grp_ = "seen" if split == "dev" else "test_unseen"
                elif base_track == "nc_removed":
                    grp_ = tgroup(gold_of(r)["name"])
                it = make_item(r, base_track or track, split, grp_, 10, irng)
                if it is not None:
                    it["track"] = track
                    it["id"] = it["id"].replace(f".{base_track or track}.", f".{track}.")
                    it["subtype"] = base_track or track
            if it is None:
                continue
            used.add(r["pid"])
            eval_txt.add(t_)
            if split == "dev":
                dev_sk.add(sk)
            if split == "test":
                test_sk.add(sk)
            if split in ("dev", "test"):
                eg_ = grams(anorm(r["request"]))
                ev_gr.append(eg_)
                for x in eg_:
                    ev_inv[x].append(len(ev_gr) - 1)
            out[split].append(it)
            k += 1
    for split in ("dev", "test"):
        C = EVAL_COUNTS[split]
        ug = "dev_unseen" if split == "dev" else "test_unseen"
        seen_rows = rows[(split, "seen")]
        uns_rows = rows[(split, ug)]
        take_eval(seen_rows, C["seen_tool"], "seen_tool", split, "seen")
        take_eval(uns_rows, C["unseen_tool"], "unseen_tool", split, ug)
        nnc = C["nocall"]
        take_eval(rows[(split, "nc")], nnc - nnc * 2 // 5, "nocall", split, None, base_track="nc_irrelevant")
        take_eval(uns_rows + seen_rows, nnc * 2 // 5, "nocall", split, None, base_track="nc_removed")
        take_eval(rows[(split, "family")], C["family"], "family", split, None)
        h = C["hard"]
        take_eval(uns_rows, h // 2, "hard", split, ug, base_track="hard")
        take_eval(seen_rows, h - h // 2, "hard", split, "seen", base_track="hard")
    # ---------------------------------------------------------------- confirm (PT-R1): remaining reserved rows only
    Cc = CONFIRM_COUNTS
    rng_c = random.Random(SEED_CONFIRM)
    cb = {k: [r for r in rows[("test", k)] if r["pid"] not in used] for k in ("seen", "test_unseen", "nc", "family")}
    for v in cb.values():
        rng_c.shuffle(v)
    # the reservation has too few unused seen-tool and dataset-irrelevance rows: top up (after the reserved rows) with
    # TRAINING-REGION rows that no model was trained on (not in train_sft / train_grpo; same skeleton / near-duplicate
    # exclusions against train, dev and test as every confirm row)
    sup = {k: [r for r in rows[("train", k)] if r["pid"] not in used] for k in ("seen", "nc")}
    for v in sup.values():
        rng_c.shuffle(v)
    res_pid = {r["pid"] for v in cb.values() for r in v}
    cb["seen"] = cb["seen"] + sup["seen"]
    cb["nc"] = cb["nc"] + sup["nc"]
    take_eval(cb["seen"], Cc["seen_tool"], "seen_tool", "confirm", "seen")
    take_eval(cb["test_unseen"], Cc["unseen_tool"], "unseen_tool", "confirm", "test_unseen")
    nnc = Cc["nocall"]
    take_eval(cb["nc"], nnc - nnc * 2 // 5, "nocall", "confirm", None, base_track="nc_irrelevant")
    n_irr = sum(e["track"] == "nocall" for e in out["confirm"])
    take_eval(cb["test_unseen"] + cb["seen"], nnc - n_irr, "nocall", "confirm", None, base_track="nc_removed")
    take_eval(cb["family"], Cc["family"], "family", "confirm", None)
    h = Cc["hard"]
    take_eval(cb["test_unseen"], h // 2, "hard", "confirm", "test_unseen", base_track="hard")
    take_eval(cb["seen"], h - h // 2, "hard", "confirm", "seen", base_track="hard")
    # ---------------------------------------------------------------- invariants
    train_names = {norm_name(c["name"]) for s in ("train_sft", "train_grpo") for e in out[s] for c in e["candidates"]}
    test_uns_names = {norm_name(c["name"]) for e in out["test"] if e["track"] in ("unseen_tool",) for c in e["candidates"]}
    assert not (train_names & test_uns_names), "unseen-tool test names leaked into training"
    assert all(tgroup(c["name"]) == "seen" for s in ("train_sft", "train_grpo") for e in out[s] for c in e["candidates"])
    # functional-alias tag: an unseen-tool gold whose description has token-Jaccard >= 0.5 with any training tool's
    train_desc = [set(tokens(d)) for d in {c["description"] for s_ in ("train_sft", "train_grpo") for e in out[s_] for c in e["candidates"]}]
    for s_ in ("dev", "test", "confirm"):
        for e in out[s_]:
            if e["label"] == "tool" and e["track"] in ("unseen_tool", "hard", "family"):
                g = next(c for c in e["candidates"] if c["tool_id"] in e["gold"])
                d = set(tokens(g["description"]))
                e["provenance"]["gold_alias_of_train_tool"] = any(jac(d, x) >= 0.5 for x in train_desc)
    sk = {s: {skeleton(e["request"]) for e in out[s]} for s in out}
    assert not (sk["confirm"] & (sk["train_sft"] | sk["train_grpo"] | sk["dev"] | sk["test"]))
    assert not ({e["provenance"]["pid"] for e in out["confirm"]} & {e["provenance"]["pid"] for s_ in ("train_sft", "train_grpo", "dev", "test") for e in out[s_]})
    assert all(not (tgroup(c["name"]) == "seen") for e in out["confirm"] if e["track"] == "unseen_tool" for c in e["candidates"])
    assert not (train_names & {norm_name(c["name"]) for e in out["confirm"] if e["track"] == "unseen_tool" for c in e["candidates"]})
    assert not (sk["test"] & sk["train_sft"]) and not (sk["test"] & sk["train_grpo"]) and not (sk["dev"] & sk["train_sft"]) and not (sk["test"] & sk["dev"])
    frozen = json.loads((ROOT / "data/manifests/derived/pt_bench.json").read_text())["files"]
    for s_ in ("train_sft", "train_grpo", "dev", "test"):
        blob = "".join(json.dumps(r, sort_keys=True) + "\n" for r in out[s_]).encode()
        got = hashlib.sha256(blob).hexdigest()
        assert got == frozen[s_]["sha256"], f"rebuilt {s_} differs from the frozen split ({got[:12]} vs {frozen[s_]['sha256'][:12]})"
        print("verified frozen", s_, got[:12])
    p = OUT / "confirm.jsonl"
    rs = out["confirm"]
    with open(p, "w") as f:
        for r in rs:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    test_gold = {norm_name(c["name"]) for e in out["test"] if e["label"] == "tool" for c in e["candidates"] if c["tool_id"] in e["gold"]}
    conf_gold = [norm_name(c["name"]) for e in rs if e["label"] == "tool" for c in e["candidates"] if c["tool_id"] in e["gold"]]
    got_t = collections.Counter(r["track"] for r in rs)
    man = {"decision": "D-078", "seed": SEED_CONFIRM, "pipeline_seed": SEED, "counts_target": CONFIRM_COUNTS,
           "shortfall": {t: CONFIRM_COUNTS[t] - got_t.get(t, 0) for t in CONFIRM_COUNTS},
           "available_unused_rows": {k: len(v) for k, v in cb.items()},
           "rows_from_reserved_region": sum(r["provenance"]["pid"] in res_pid for r in rs),
           "rows_from_training_region_never_trained": sum(r["provenance"]["pid"] not in res_pid for r in rs),
           "by_track_region": dict(sorted(collections.Counter(f"{r['track']}:{'reserved' if r['provenance']['pid'] in res_pid else 'train_region'}" for r in rs).items())),
           "verified_frozen_splits": {s_: frozen[s_]["sha256"] for s_ in ("train_sft", "train_grpo", "dev", "test")},
           "build_stats_confirm": {k: v for k, v in stats.items() if k.startswith("confirm")},
           "overlap": {"pid_with_any_frozen_split": 0, "skeleton_with_any_frozen_split": 0,
                       "confirm_gold_tool_names_also_gold_in_test": sum(n in test_gold for n in conf_gold), "confirm_tool_items": len(conf_gold)},
           "file": {"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n": len(rs),
                    "by_track_label": dict(sorted(collections.Counter(f"{r['track']}:{r['label']}" for r in rs).items())),
                    "by_subtype": dict(sorted(collections.Counter(f"{r['track']}:{r.get('subtype')}" for r in rs).items())),
                    "by_source": dict(collections.Counter(r["provenance"]["source"] for r in rs)),
                    "k": dict(sorted(collections.Counter(r["k"] for r in rs).items())),
                    "alias_tagged_unseen": sum(bool(r["provenance"].get("gold_alias_of_train_tool")) for r in rs if r["track"] == "unseen_tool"),
                    "provisional": sum(bool(r["provenance"].get("provisional")) for r in rs),
                    "used_in_historical_sft": sum(r["provenance"]["used_in_project_sft"] for r in rs)}}
    (ROOT / "data/manifests/derived/pt_confirm.json").write_text(json.dumps(man, indent=2) + "\n")
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
