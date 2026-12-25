"""Paper 1 / P1-E0: fresh development and confirmation sets (CPU, deterministic), built after the P1-B confirm set was
inspected. The P1-B benchmark becomes a historical benchmark / regression set; nothing in it is changed.

  python paper1-tool-routing/scripts/p1e_build.py
Writes (gitignored) data/processed/paper1/bench_e/{dev,confirm}.jsonl, the human-audit packet
data/processed/paper1/audit/p1e_audit_packet.{jsonl,csv} and the freeze record data/manifests/derived/paper1e_bench.json.

Eligibility of a pool row (all must hold):
  * single_tool or no_call; not one of the 10,327 Paper 2 reserved rows; gold tool not in the Paper 2 tool group
  * its request skeleton lies in the P1-B evaluation region (req_split -> dev / confirm; never train / paper2)
  * not used by any P1-B item (pid, normalised text), its skeleton occurs in NO P1-B item (train, dev or confirm), and it
    is not a near duplicate (word-trigram Jaccard >= 0.6) of any P1-B request
Fresh split: by a NEW hash of the skeleton (salt "p1e_split"): < 34 -> dev, else confirm (one template, one split).

Label-quality rules
  * could_satisfy(c, gold, request): a non-gold candidate is a potential satisfier of the request if it is equivalent to
    the gold tool (P1-B rule), its description token-Jaccard with the gold's is >= 0.25, its name-token Jaccard is
    >= 0.34, or its lexical match to the REQUEST is >= 0.8 x the gold tool's. Such candidates are never used as plain
    distractors.
  * NO_CALL by gold removal is accepted only if no remaining candidate could satisfy the removed gold's request;
    otherwise the item goes to the separately reported `ambiguous` category (acceptable: NO_CALL or a flagged tool).
  * functionally equivalent tools (track `equiv`) are BOTH accepted (multiple gold Tool IDs).
Tracks (K = 10 unless noted)
  std            gold (seen or unseen tool group) + original offered tools + random fills (P1-B construction)
  nc_irrelevant  dataset-labelled irrelevance (xLAM-irrelevance, When2Call, Glaive) + offered + random fills
  nc_removed     gold removed from a tool request, remaining candidates checked (see above)
  nc_near_miss   gold removed and replaced by the most similar registry tools that pass could_satisfy (PROVISIONAL)
  similar        gold + the 9 most similar validated, non-satisfying registry tools (semantically similar competitors)
  lex_low        tool requests sharing <= 1 content token with the gold tool's name+description (low lexical overlap)
  lex_trap       gold + the 9 registry tools lexically closest to the REQUEST that pass could_satisfy (PROVISIONAL)
  equiv          gold + one functionally equivalent registry tool (both gold) + 8 similar competitors (PROVISIONAL)
  family         eval-only request families (BFCL, When2Call test, synthetic environment), original candidate sets
  scale          nested candidate sets K = 5 / 10 / 20 / 50 / 100 (registry-size experiments; hybrid routing)
  ambiguous      gold-removed items that failed the satisfier check (reported separately, never in the primary metric)
PROVISIONAL tracks depend on heuristic labels; they are reported separately and in the human-audit packet.
"""
from __future__ import annotations

import collections
import csv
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
from routing.core import NO_CALL, norm_name, stable_hash, tokens  # noqa: E402
from scripts.p4g_audit import grams, norm as anorm, skeleton  # noqa: E402

PROC = ROOT / "data/processed/paper1"
OUT = PROC / "bench_e"
AUD = PROC / "audit"
SEED = 21001
COUNTS = {"std_seen": (150, 300), "std_unseen": (150, 300), "nc_irrelevant": (100, 200), "nc_removed": (60, 120),
          "nc_near_miss": (60, 120), "similar": (100, 200), "lex_low": (80, 160), "lex_trap": (100, 200), "equiv": (60, 120),
          "family": (150, 300), "scale": (100, 200)}
PROVISIONAL = {"nc_near_miss", "lex_trap", "equiv"}
CORE = ["std", "nc_irrelevant", "nc_removed", "similar", "lex_low", "family"]     # primary composite (non-provisional)
AUDIT_QUOTA = {"ambiguous": 25, "nc_removed": 20, "nc_near_miss": 20, "nc_irrelevant": 15, "equiv": 15, "lex_trap": 15,
               "similar": 15, "lex_low": 10, "family": 10, "std": 5}


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


class Lex:
    """Request-to-tool lexical match (BM25 with registry IDF), used only to build and check labels."""

    def __init__(self, bm):
        self.bm = bm

    def score(self, req, t):
        q, d = tokens(req), tokens(t["name"] + " " + t["description"])
        return sum(self.bm.idf.get(w, 0.0) for w in set(q) & set(d))


def could_satisfy(c, g, req, lex):
    if PB.equivalent(c, g):
        return True
    if jac(tokens(c["description"]), tokens(g["description"])) >= 0.25 or jac(tokens(c["name"]), tokens(g["name"])) >= 0.34:
        return True
    gs = lex.score(req, g)
    return gs > 0 and lex.score(req, c) >= 0.8 * gs


def main() -> int:
    pool = [json.loads(l) for l in open(PROC / "pool.jsonl")]
    reserved = set(json.load(open(PROC / "bench/paper2_reserved_pids.json"))["pids"])
    old = [json.loads(l) for s in ("train", "dev", "confirm") for l in open(PROC / f"bench/{s}.jsonl")]
    old_pid = {e["provenance"]["pid"] for e in old}
    old_txt = {" ".join(e["request"].lower().split()) for e in old}
    old_sk = {skeleton(e["request"]) for e in old}
    og, oinv = [], collections.defaultdict(list)
    for t in sorted(old_txt):
        g_ = grams(anorm(t))
        og.append(g_)
        for x in g_:
            oinv[x].append(len(og) - 1)

    def near_old(text):
        g_ = grams(anorm(text))
        cand = collections.Counter(k for x in g_ for k in oinv.get(x, ())[:4000])
        return any(len(g_ & og[k]) / max(1, len(g_ | og[k])) >= 0.6 for k, _ in cand.most_common(40))

    # reproduce the P1-B skeleton regions (TRAIN_SKELETONS is needed by req_split)
    for r in pool:
        if r["source"] in PB.PUBLIC and r["category"] in ("single_tool", "no_call"):
            g = next((t for t in r["offered"] if t["name"] == r["gold_name"]), None) if r["category"] == "single_tool" else None
            if (g is None or PB.tool_group(g["name"]) == "seen") and stable_hash(skeleton(r["request"]), "reqsplit") % 100 < 70:
                PB.TRAIN_SKELETONS.add(skeleton(r["request"]))
    B = PB.Builder()
    lex = Lex(B.bm)
    stats = collections.Counter()
    rows = collections.defaultdict(list)      # (kind, split) -> rows ; kind in seen / unseen / nc / family
    for r in pool:
        if r["category"] not in ("single_tool", "no_call") or r["pid"] in reserved:
            continue
        if r["source"] in PB.PUBLIC:
            if r["category"] == "single_tool":
                g = next(t for t in r["offered"] if t["name"] == r["gold_name"])
                grp = PB.tool_group(g["name"])
                if grp == "paper2":
                    continue
                kind, region = grp, PB.req_split(r["request"], "seen" if grp == "seen" else "unseen")
            else:
                kind, region = "nc", PB.req_split(r["request"], "seen")
        elif r["source"].startswith(PB.FAMILY_SOURCES):
            kind, region = "family", PB.req_split(r["request"], "family")
        else:
            continue
        if region not in ("dev", "confirm"):
            stats[f"excluded_region_{region}"] += 1
            continue
        t_ = " ".join(r["request"].lower().split())
        sk = skeleton(r["request"])
        if r["pid"] in old_pid or t_ in old_txt:
            stats["excluded_used_in_p1b"] += 1
            continue
        if sk in old_sk:
            stats["excluded_p1b_skeleton"] += 1
            continue
        split = "dev" if stable_hash(sk, "p1e_split") % 100 < 34 else "confirm"
        rows[(kind, split)].append(r)
    rng = random.Random(SEED)
    for v in rows.values():
        rng.shuffle(v)
    avail = {f"{k}:{s}": len(v) for (k, s), v in sorted(rows.items())}
    used, used_txt, used_sk = set(), set(), {}

    def take(lst, n, split, pred=lambda r: True):
        out = []
        for r in lst:
            if len(out) >= n:
                break
            t_ = " ".join(r["request"].lower().split())
            if r["pid"] in used or t_ in used_txt or not pred(r):
                continue
            if near_old(r["request"]):
                stats["dropped_near_duplicate_of_p1b"] += 1
                continue
            used.add(r["pid"])
            used_txt.add(t_)
            used_sk[skeleton(r["request"])] = split
            out.append(r)
        return out

    def gold_of(r):
        return next(t for t in r["offered"] if t["name"] == r["gold_name"])

    def base(r, track, split, **kw):
        return {"id": f"e{split}.{track}.{r['pid']}{kw.pop('suffix', '')}", "request": r["request"], "track": track,
                "split": f"e_{split}", "provisional": track in PROVISIONAL,
                "provenance": {"source": r["source"], "source_id": r["source_id"], "pid": r["pid"],
                               "nocall_kind": kw.pop("nocall_kind", r.get("nocall_kind")),
                               "used_in_project_sft": r["used_in_project_sft"], **kw}}

    def clean(ts, g, req, exclude=()):
        """drop empty descriptions, reserved tools, duplicates by name, the gold itself and potential satisfiers"""
        keep = []
        for t in ts:
            if not t["description"] or PB.tool_group(t["name"]) == "paper2":
                continue
            if g is not None and (t["name"] == g["name"] and t["description"] == g["description"]):
                continue
            if g is not None and could_satisfy(t, g, req, lex):
                stats["distractor_dropped_could_satisfy"] += 1
                continue
            if any(norm_name(t["name"]) == norm_name(x["name"]) for x in list(exclude) + keep):
                continue
            keep.append(t)
        return keep

    def fill(req, cands, K, g, irng, group=None):
        return cands + B.random_fill(req, K - len(cands), group, cands + ([g] if g else []), gold=g, rng=irng)

    def similar_ok(g, req, k, exclude):
        out = []
        for i, _ in B.bm.top(tokens(g["name"] + " " + g["description"]), 600):
            t = B.reg[i]
            if t["name"] == g["name"] and t["description"] == g["description"]:
                continue
            if could_satisfy(t, g, req, lex) or any(norm_name(t["name"]) == norm_name(x["name"]) for x in exclude + out):
                continue
            out.append(t)
            if len(out) >= k:
                break
        return out

    def finalize(rec, cands, gold_tools, irng, ambiguous_ok=()):
        rec = B.finalize(rec, cands, gold_tools[0] if gold_tools else None, irng)
        if len(gold_tools) > 1:
            ids = [c["tool_id"] for c in rec["candidates"] if any(c["name"] == t["name"] and c["description"] == t["description"] for t in gold_tools)]
            assert len(ids) == len(gold_tools), rec
            rec["gold"] = ids
        if ambiguous_ok:
            rec["acceptable"] = [NO_CALL] + [c["tool_id"] for c in rec["candidates"]
                                             if any(c["name"] == t["name"] and c["description"] == t["description"] for t in ambiguous_ok)]
        return rec

    def gold_removed(r, track, split, cands_fn):
        """gold-removed NO_CALL with the satisfier check; failures become `ambiguous`"""
        g = gold_of(r)
        irng = random.Random(f"{SEED}:{r['pid']}:{track}")
        cands = cands_fn(r, g, irng)
        flagged = [c for c in cands if could_satisfy(c, g, r["request"], lex)]
        if flagged:
            stats[f"{track}_to_ambiguous"] += 1
            rec = base(r, "ambiguous", split, nocall_kind="gold_removed_flagged", origin_track=track, suffix=".amb")
            return finalize(rec, cands, [], irng, ambiguous_ok=flagged)
        return finalize(base(r, track, split, nocall_kind="gold_removed_checked", suffix=".gr"), cands, [], irng)

    bench = collections.defaultdict(list)
    for split, idx in (("dev", 0), ("confirm", 1)):
        n = lambda k: COUNTS[k][idx]  # noqa: E731
        for grp in ("seen", "unseen"):
            for r in take(rows[(grp, split)], n(f"std_{grp}"), split):
                g = gold_of(r)
                irng = random.Random(f"{SEED}:{r['pid']}:std")
                off = clean(r["offered"], g, r["request"])[:9]
                rec = base(r, "std", split, gold_group=grp)
                bench[split].append(finalize(rec, fill(r["request"], [g] + off, 10, g, irng, grp), [g], irng))
        for r in take(rows[("nc", split)], n("nc_irrelevant"), split):
            irng = random.Random(f"{SEED}:{r['pid']}:nci")
            off = clean(r["offered"], None, r["request"])[:10]
            bench[split].append(finalize(base(r, "nc_irrelevant", split), fill(r["request"], off, 10, None, irng), [], irng))
        pool_t = rows[("seen", split)] + rows[("unseen", split)]
        random.Random(f"{SEED}:{split}:mix").shuffle(pool_t)
        # gold removed, original offered tools kept (checked) + random fills
        for r in take(pool_t, n("nc_removed"), split):
            bench[split].append(gold_removed(r, "nc_removed", split,
                                             lambda r, g, irng: fill(r["request"], [t for t in r["offered"] if t is not g and t["description"]
                                                                                   and PB.tool_group(t["name"]) != "paper2"][:9], 10, g, irng)))
        # gold removed, replaced by its nearest non-satisfying neighbours (provisional)
        for r in take(pool_t, n("nc_near_miss"), split, pred=lambda r: len(similar_ok(gold_of(r), r["request"], 9, [gold_of(r)])) >= 9):
            bench[split].append(gold_removed(r, "nc_near_miss", split, lambda r, g, irng: similar_ok(g, r["request"], 9, [g]) +
                                             B.random_fill(r["request"], 1, None, [g], gold=g, rng=irng)))
        for r in take(pool_t, n("similar"), split, pred=lambda r: len(similar_ok(gold_of(r), r["request"], 9, [gold_of(r)])) >= 9):
            g = gold_of(r)
            irng = random.Random(f"{SEED}:{r['pid']}:sim")
            bench[split].append(finalize(base(r, "similar", split, gold_group=PB.tool_group(g["name"])), [g] + similar_ok(g, r["request"], 9, [g]), [g], irng))

        def low_overlap(r):
            g = gold_of(r)
            return len(set(tokens(r["request"])) & set(tokens(g["name"] + " " + g["description"]))) <= 1
        for r in take(pool_t, n("lex_low"), split, pred=low_overlap):
            g = gold_of(r)
            irng = random.Random(f"{SEED}:{r['pid']}:lexlow")
            c = [g] + clean(r["offered"], g, r["request"])[:4]
            c += similar_ok(g, r["request"], 5, c)[: 10 - len(c)]
            bench[split].append(finalize(base(r, "lex_low", split, gold_group=PB.tool_group(g["name"])), fill(r["request"], c, 10, g, irng), [g], irng))

        def trap(r, k=9):
            g = gold_of(r)
            out = []
            for i, _ in B.bm.top(tokens(r["request"]), 300):
                t = B.reg[i]
                if (t["name"] == g["name"] and t["description"] == g["description"]) or could_satisfy(t, g, r["request"], lex):
                    continue
                if any(norm_name(t["name"]) == norm_name(x["name"]) for x in [g] + out):
                    continue
                if lex.score(r["request"], t) <= 0:
                    break
                out.append(t)
                if len(out) >= k:
                    break
            return out
        for r in take(pool_t, n("lex_trap"), split, pred=lambda r: len(trap(r)) >= 9):
            g = gold_of(r)
            irng = random.Random(f"{SEED}:{r['pid']}:trap")
            d = trap(r)
            rec = base(r, "lex_trap", split, gold_group=PB.tool_group(g["name"]),
                       n_distractors_outscoring_gold=sum(lex.score(r["request"], t) > lex.score(r["request"], g) for t in d))
            bench[split].append(finalize(rec, [g] + d, [g], irng))

        def equiv_of(g):
            for i, _ in B.bm.top(tokens(g["name"] + " " + g["description"]), 200):
                t = B.reg[i]
                if t["name"] == g["name"] and t["description"] == g["description"]:
                    continue
                dj = jac(tokens(t["description"]), tokens(g["description"]))
                if dj >= 0.5 or (norm_name(t["name"]) == norm_name(g["name"]) and dj >= 0.3):
                    return t
            return None
        for r in take(pool_t, n("equiv"), split, pred=lambda r: equiv_of(gold_of(r)) is not None and
                      len(similar_ok(gold_of(r), r["request"], 8, [gold_of(r), equiv_of(gold_of(r))])) >= 8):
            g = gold_of(r)
            e = equiv_of(g)
            irng = random.Random(f"{SEED}:{r['pid']}:eq")
            d = [x for x in similar_ok(g, r["request"], 12, [g, e]) if not could_satisfy(x, e, r["request"], lex)][:8]
            if len(d) < 8:
                continue
            bench[split].append(finalize(base(r, "equiv", split, gold_group=PB.tool_group(g["name"])), [g, e] + d, [g, e], irng))
        # unseen request families: original candidate sets
        bysrc = collections.defaultdict(list)
        for r in rows[("family", split)]:
            if any(PB.tool_group(t["name"]) == "paper2" for t in r["offered"]):
                stats["family_excluded_paper2_tool"] += 1      # keeps the Paper 2 tool-name reservation intact
                continue
            if any(t["description"] for t in r["offered"]):
                s = r["source"].split("_")[0] if not r["source"].startswith("bfcl") else ("bfcl_live" if "live" in r["source"] else "bfcl")
                bysrc[s].append(r)
        for s, q in {"bfcl": 0.3, "bfcl_live": 0.15, "when2call": 0.35, "env": 0.2}.items():
            for r in take(bysrc[s], round(q * n("family")), split):
                irng = random.Random(f"{SEED}:{r['pid']}:fam")
                g = next(t for t in r["offered"] if t["name"] == r["gold_name"]) if r["category"] == "single_tool" else None
                bench[split].append(finalize(base(r, "family", split, family_group=s), list(r["offered"]), [g] if g else [], irng))
        # scale: nested K = 5..100 (70% tool), half most-similar validated / half random distractors
        nt = round(0.7 * n("scale"))
        bases = [(r, "tool") for r in take(pool_t, nt, split, pred=lambda r: len(similar_ok(gold_of(r), r["request"], 48, [gold_of(r)])) >= 48)]
        bases += [(r, "nc") for r in take(rows[("nc", split)], n("scale") - len(bases), split)]
        for r, kind in bases:
            irng = random.Random(f"{SEED}:{r['pid']}:scale")
            g = gold_of(r) if kind == "tool" else None
            off = clean(r["offered"], g, r["request"])[:2]
            sim = similar_ok(g, r["request"], 48, [g] + off) if g else []
            rnd = B.random_fill(r["request"], 100, None, off + sim + ([g] if g else []), gold=g, rng=irng)
            order = []
            for a, b in zip(sim + [None] * 100, rnd):
                if a:
                    order.append(a)
                order.append(b)
            dist = off + order
            for K in PB.SCALE_K:
                cand = ([g] if g else []) + dist[: K - (1 if g else 0)]
                if len(cand) < K:
                    break
                rec = base(r, "scale", split, suffix=f".k{K}", scale_base=r["pid"], scale_k=K)
                bench[split].append(finalize(rec, cand, [g] if g else [], random.Random(f"{SEED}:{r['pid']}:{K}")))
    # ---- invariants
    for split, items in bench.items():
        for e in items:
            ids = [c["tool_id"] for c in e["candidates"]]
            assert len(set(ids)) == len(ids)
            assert all(PB.tool_group(c["name"]) != "paper2" for c in e["candidates"]), e["id"]
            assert e["label"] == "no_call" or all(x in ids for x in e["gold"])
    dsk = {skeleton(e["request"]) for e in bench["dev"]}
    csk = {skeleton(e["request"]) for e in bench["confirm"]}
    assert not dsk & csk and not (dsk | csk) & old_sk
    OUT.mkdir(parents=True, exist_ok=True)
    man = {"seed": SEED, "counts_target": COUNTS, "provisional_tracks": sorted(PROVISIONAL), "core_tracks": CORE,
           "build_stats": dict(stats), "eligible_rows": avail, "files": {}}
    for split in ("dev", "confirm"):
        p = OUT / f"{split}.jsonl"
        with open(p, "w") as f:
            for r in bench[split]:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        rs = bench[split]
        man["files"][split] = {"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n": len(rs),
                               "by_track_label": dict(sorted(collections.Counter(f"{r['track']}:{r['label']}" for r in rs).items())),
                               "by_source": dict(collections.Counter(r["provenance"]["source"] for r in rs)),
                               "multi_gold": sum(len(r["gold"]) > 1 for r in rs),
                               "k_distribution": dict(sorted(collections.Counter(r["k"] for r in rs).items()))}
    man["independence"] = {"dev_confirm_shared_skeletons": len(dsk & csk), "shared_skeletons_with_p1b": len((dsk | csk) & old_sk),
                           "shared_pids_with_p1b": len(used & old_pid), "paper2_reserved_rows_used": len(used & reserved)}
    # ---- stratified human-audit packet (both splits; the analyst does not label it)
    arng = random.Random(SEED + 7)
    packet = []
    allx = bench["dev"] + bench["confirm"]
    for tr, q in AUDIT_QUOTA.items():
        cand = [e for e in allx if e["track"] == tr]
        arng.shuffle(cand)
        packet += cand[:q]
    AUD.mkdir(parents=True, exist_ok=True)
    with open(AUD / "p1e_audit_packet.jsonl", "w") as f:
        for e in packet:
            f.write(json.dumps({"audit_id": hashlib.sha256(e["id"].encode()).hexdigest()[:10], "item_id": e["id"], "track": e["track"],
                                "request": e["request"], "candidates": e["candidates"], "proposed_label": e["gold"],
                                "acceptable_if_ambiguous": e.get("acceptable"),
                                "annotation": {"label_correct": None, "satisfying_tool_ids": None, "is_ambiguous": None, "notes": None}}) + "\n")
    with open(AUD / "p1e_audit_packet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["audit_id", "track", "request", "candidates (id: name - description)", "proposed_label",
                    "label_correct (y/n)", "satisfying_tool_ids", "is_ambiguous (y/n)", "notes"])
        for e in packet:
            w.writerow([hashlib.sha256(e["id"].encode()).hexdigest()[:10], e["track"], e["request"],
                        "\n".join(f"{c['tool_id']}: {c['name']} - {c['description']}" for c in e["candidates"]), " | ".join(e["gold"]), "", "", "", ""])
    man["audit_packet"] = {"n": len(packet), "by_track": dict(collections.Counter(e["track"] for e in packet)),
                           "item_ids_sha256": hashlib.sha256("\n".join(sorted(e["id"] for e in packet)).encode()).hexdigest(),
                           "path": str((AUD / "p1e_audit_packet.csv").relative_to(ROOT))}
    (ROOT / "data/manifests/derived/paper1e_bench.json").write_text(json.dumps(man, indent=2) + "\n")
    for s, v in man["files"].items():
        print(s, v["n"], v["sha256"][:12], v["by_track_label"], "multi_gold", v["multi_gold"])
    print("stats", dict(stats))
    print("independence", man["independence"], "audit", man["audit_packet"]["by_track"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
