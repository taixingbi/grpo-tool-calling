"""What P2-001 to P2-004 left that can be reused (.venv-p2) -> results/P2_005_audit.json. Counts genuine repairs by Qwen 7B before P2-005 and says why others are excluded."""
import collections
import json

import memory as M
import settings as T

DATA = M.ROOT / "data/processed"
rd = lambda p: [json.loads(x) for x in open(p)] if p.exists() else []  # noqa: E731
OLD = (("p2_003/old", "P2-003, requests of P2-002"), ("p2_004/s2", "P2-004 S2"), ("p2_004/s3", "P2-004 S3"))


def main():
    o, keep = {"first_attempts": {}, "retries": {}, "excluded": collections.Counter()}, {}
    for d in ("p2", "p2_002", "p2_004/s2", "p2_004/s3"):
        it = {i["item_id"]: i for i in rd(DATA / d / "items_public.jsonl")}
        g = [r for r in rd(DATA / d / f"{M.Q}_first_gold.jsonl")]
        o["first_attempts"][d] = {"answered": len(g), "wrong": sum(not r["ok"] for r in g), "in_house": sum(it[r["key"]]["source"] == "toolenv" for r in g), "evaluation_only": sum(it[r["key"]]["source"] != "toolenv" for r in g)}
    for d, name in OLD:
        it = {i["item_id"]: i for i in rd(DATA / d / "items_public.jsonl")}
        first, gold = {r["key"]: r for r in rd(DATA / d / f"{M.Q}_first_obs.jsonl")}, {r["key"]: r["ok"] for r in rd(DATA / d / f"{M.Q}_first_gold.jsonl")}
        ok, c = {r["key"]: r["ok"] for r in rd(DATA / d / f"{M.Q}_retry_gold.jsonl")}, collections.Counter()
        for r in rd(DATA / d / f"{M.Q}_retry_obs.jsonl"):
            k, arm = r["key"].split("|")
            c[arm.split(".")[0], ok[r["key"]]] += 1
            if not ok[r["key"]]:
                continue
            why = "used the true parameter names (R6)" if arm.startswith("R6") else "was given the right call (R7)" if arm.startswith("R7") else "first answer was already right" if gold[k] else "held-out family" if it[k]["family"] in T.HELD else "orders tools, held out" if it[k]["split"] == "orders" else None
            if why:
                o["excluded"][why] += 1
            elif (d, k) in keep:
                o["excluded"]["second repair of the same request"] += 1
            else:
                keep[d, k] = {"arm": arm.split(".")[0], "family": it[k]["family"], "template": it[k]["group"], "tool": (r["call"] or {"name": "no call"})["name"], "kind": M.A.ftype(first[k], it[k], None, "x") if r["call"] is None else M.A.ftype(first[k], it[k], None, r["call"]["name"])}
        o["retries"][name] = {f"{a} {'right' if x else 'wrong'}": n for (a, x), n in sorted(c.items())}
    V = list(keep.values())
    o |= {"reusable_repairs": len(V), "templates": len({v["template"] for v in V}), **{f"by_{f}": dict(collections.Counter(v[f] for v in V).most_common()) for f in ("family", "tool", "arm", "kind")}, "excluded": dict(o["excluded"])}
    (M.HERE.parent / "results/P2_005_audit.json").write_text(json.dumps(o, indent=1) + "\n")
    print(json.dumps(o, indent=1))


if __name__ == "__main__":
    main()
