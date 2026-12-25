"""Paper 1 / PT-R7 (D-078): candidate-set scalability variants of the opened test split (CPU, deterministic; descriptive).

  python paper1-post-training/data/pt_kscale.py   -> data/processed/pt/test_kscale.jsonl (gitignored)
For every test seen_tool, unseen_tool and nocall item (K = 10): variants with K in {2, 5, 10, 20} candidates.
K < 10 keeps the gold (tool items) and the first K-1 (K for NO_CALL) original distractors; K = 20 adds 10 distractors drawn
from the candidate sets of OTHER test items of the same track (distinct normalised names, never the item's gold name).
Candidate order is re-shuffled per variant (seed 71001); Tool IDs unchanged. K = 20 additions are not checked for
ambiguity, so K = 20 accuracy is a lower bound on label-correct accuracy (descriptive only; no gate, no selection).
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PT = ROOT / "data/processed/pt"


def main() -> int:
    items = [json.loads(l) for l in open(PT / "test.jsonl")]
    items = [e for e in items if e["track"] in ("seen_tool", "unseen_tool", "nocall") and e["k"] == 10]
    pool = {}
    for e in items:
        pool.setdefault(e["track"], []).extend(c for c in e["candidates"] if c["tool_id"] not in e["gold"])
    out = []
    for e in items:
        rng = random.Random(f"71001:{e['id']}")
        gold = [c for c in e["candidates"] if c["tool_id"] in e["gold"]]
        dis = [c for c in e["candidates"] if c["tool_id"] not in e["gold"]]
        names = {c["name"].lower() for c in e["candidates"]}
        extra = []
        for c in rng.sample(pool[e["track"]], len(pool[e["track"]])):
            if c["name"].lower() not in names and c["tool_id"] not in {x["tool_id"] for x in e["candidates"] + extra}:
                extra.append(c)
                names.add(c["name"].lower())
            if len(extra) == 10:
                break
        for K in (2, 5, 10, 20):
            if K <= 10:
                cs = gold + dis[: K - len(gold)]
            else:
                cs = gold + dis + extra
            cs = cs[:]
            rng.shuffle(cs)
            v = dict(e, candidates=cs, k=len(cs), id=f"{e['id']}::K{K}", variant=f"K{K}")
            out.append(v)
    with open(PT / "test_kscale.jsonl", "w") as f:
        for v in out:
            f.write(json.dumps(v, sort_keys=True) + "\n")
    print(len(out), {K: sum(v["variant"] == f"K{K}" for v in out) for K in (2, 5, 10, 20)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
