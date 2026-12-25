"""Paper 1 / PT-A: audit of the post-training partition (CPU). Data properties only; no model outputs.

  python paper1-post-training/data/pt_audit.py  -> results/PT_dataset_audit.json
Checks: exact / near duplicates and template (skeleton) overlap between all splits and the Baseline files; Tool-name and
functional-alias leakage of unseen-tool test tools into training; request-family leakage; NO_CALL composition;
lexical shortcut (gold = BM25 top-1, BM25 with registry IDF); gold-position distribution; historical-SFT overlap.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-tool-routing/scripts"))
from routing.baselines import BM25Router  # noqa: E402
from routing.core import norm_name, tokens  # noqa: E402
from scripts.p4g_audit import grams, norm as anorm, skeleton  # noqa: E402

PT = ROOT / "data/processed/pt"
SPLITS = ("train_sft", "train_grpo", "dev", "test")


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def main() -> int:
    D = {s: [json.loads(l) for l in open(PT / f"{s}.jsonl")] for s in SPLITS}
    base_files = [ROOT / f"data/processed/paper1/bench/{s}.jsonl" for s in ("dev", "confirm")] + \
                 [ROOT / f"data/processed/paper1/bench_e/{s}.jsonl" for s in ("dev", "confirm", "xdomain_dev", "xdomain_confirm")]
    base = [json.loads(l) for f in base_files for l in open(f)]
    A = {"sizes": {s: len(v) for s, v in D.items()}}
    # duplicates and templates
    txt = {s: {" ".join(e["request"].lower().split()) for e in v} for s, v in D.items()}
    txt["baseline_eval"] = {" ".join(e["request"].lower().split()) for e in base}
    sk = {s: {skeleton(e["request"]) for e in v} for s, v in D.items()}
    sk["baseline_eval"] = {skeleton(e["request"]) for e in base}
    pairs = [("train_sft", "dev"), ("train_sft", "test"), ("train_grpo", "dev"), ("train_grpo", "test"), ("dev", "test"),
             ("train_sft", "train_grpo"), ("test", "baseline_eval"), ("dev", "baseline_eval"), ("train_sft", "baseline_eval")]
    A["exact_overlap"] = {f"{a}|{b}": len(txt[a] & txt[b]) for a, b in pairs}
    A["skeleton_overlap"] = {f"{a}|{b}": len(sk[a] & sk[b]) for a, b in pairs}
    A["within_split_duplicates"] = {s: len(v) - len({" ".join(e["request"].lower().split()) for e in v}) for s, v in D.items()}
    tr = [grams(anorm(e["request"])) for e in D["train_sft"] + D["train_grpo"]]
    inv = collections.defaultdict(list)
    for i, g in enumerate(tr):
        for x in g:
            inv[x].append(i)

    def near(text):
        g = grams(anorm(text))
        c = collections.Counter(k for x in g for k in inv.get(x, ())[:4000])
        return any(len(g & tr[k]) / max(1, len(g | tr[k])) >= 0.6 for k, _ in c.most_common(40))
    A["near_duplicates_of_train_j60"] = {s: sum(near(e["request"]) for e in D[s]) for s in ("dev", "test")}
    # tool leakage
    train_names = {norm_name(c["name"]) for s in ("train_sft", "train_grpo") for e in D[s] for c in e["candidates"]}
    train_desc = [set(tokens(c["description"])) for c in {(c["name"], c["description"]): c for s in ("train_sft", "train_grpo")
                                                          for e in D[s] for c in e["candidates"]}.values()]
    leak = {}
    for s in ("dev", "test"):
        for tr_ in ("unseen_tool", "hard"):
            items = [e for e in D[s] if e["track"] == tr_ and e["provenance"].get("gold_group", "").endswith("unseen")]
            golds = [next(c for c in e["candidates"] if c["tool_id"] in e["gold"]) for e in items]
            name_leak = sum(norm_name(g["name"]) in train_names for g in golds)
            alias = 0
            for g in golds:
                d = set(tokens(g["description"]))
                if any(jac(d, x) >= 0.5 for x in train_desc):
                    alias += 1
            leak[f"{s}:{tr_}"] = {"n": len(golds), "gold_name_in_train": name_leak, "gold_functional_alias_in_train_desc_j50": alias}
    A["unseen_tool_leakage"] = leak
    fam = [e for e in D["test"] if e["track"] == "family"]
    A["family_test"] = {"n": len(fam), "sources": dict(collections.Counter(e["provenance"]["source"] for e in fam)),
                        "items_with_any_candidate_name_in_train": sum(any(norm_name(c["name"]) in train_names for c in e["candidates"]) for e in fam),
                        "train_sources": dict(collections.Counter(e["provenance"]["source"] for s in ("train_sft", "train_grpo") for e in D[s]))}
    A["nocall_composition"] = {s: dict(collections.Counter(f"{e['track']}:{e['provenance']['nocall_kind']}" for e in D[s] if e["label"] == "no_call"))
                               for s in SPLITS}
    # lexical shortcut and position
    from p1b_build import tool_group  # noqa: F401
    reg = [json.loads(l) for l in open(ROOT / "data/processed/paper1/registry.jsonl")]
    bm = BM25Router([f"{t['name']}: {t['description']}" for t in reg])
    lexs, pos = {}, {}
    for s in SPLITS:
        c = collections.defaultdict(list)
        p = collections.defaultdict(collections.Counter)
        for e in D[s]:
            if e["label"] != "tool":
                continue
            sc = bm.scores(e)
            top = e["candidates"][max(range(len(sc)), key=lambda i: sc[i])]["tool_id"]
            c[e["track"]].append(top in e["gold"])
            gi = next(i for i, x in enumerate(e["candidates"]) if x["tool_id"] in e["gold"])
            p[e["track"]][min(9, int(10 * gi / e["k"]))] += 1
        lexs[s] = {t: round(sum(v) / len(v), 3) for t, v in c.items()}
        pos[s] = {t: dict(sorted(v.items())) for t, v in p.items()}
    A["lexical_shortcut_gold_is_bm25_top1"] = lexs
    A["gold_position_decile"] = pos
    A["historical_sft_overlap_rows"] = {s: sum(e["provenance"]["used_in_project_sft"] for e in v) for s, v in D.items()}
    A["licenses"] = "xLAM-60k CC-BY-4.0, xLAM-irrelevance CC-BY-4.0, When2Call CC-BY-4.0, Glaive v2 Apache-2.0, BFCL v4 Apache-2.0 (P1-A audit); nothing redistributed"
    (ROOT / "results/PT_dataset_audit.json").write_text(json.dumps(A, indent=1) + "\n")
    print(json.dumps({k: A[k] for k in ("exact_overlap", "skeleton_overlap", "near_duplicates_of_train_j60", "unseen_tool_leakage",
                                        "lexical_shortcut_gold_is_bm25_top1", "family_test", "historical_sft_overlap_rows")}, indent=0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
