"""Paper 1 / PT-F2, PT-F3, PT-F4 (D-081): derived evaluation sets (CPU, deterministic, seed 81001). The frozen benchmarks
are never modified; every derived item keeps its source id with a ::variant suffix.

  python paper1-post-training/data/pt_f_items.py   -> data/processed/pt/f_*.jsonl, data/manifests/derived/pt_f_items.json
f_scale.jsonl           the 1,500 Baseline P1-B scale items unchanged (300 requests x K = 5, 10, 20, 50, 100)
f_scale_position.jsonl  scale tool items at K = 20 and K = 100 with the gold moved first / last (others in original order)
f_perturb.jsonl         Paper 1 confirm items under three controlled perturbations (labels unchanged):
                          name_mask  every candidate name replaced by an uninformative name (tool_01 ... tool_K, random
                                     assignment): routing must use the descriptions
                          permute    candidate order re-shuffled (seeded): order sensitivity
                          lexdrop    every description word that also occurs in the request (stop words excepted) is
                                     deleted: removes the lexical overlap shortcut (descriptions keep the rest)
f_latency.jsonl         40 scale items per K (seeded), for single-stream latency and token counts
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing.core import tokens  # noqa: E402

PT = ROOT / "data/processed/pt"
SEED = 81001
STOP = {"a", "an", "the", "of", "to", "for", "in", "on", "and", "or", "is", "are", "with", "by", "from", "at", "as", "be", "it",
        "this", "that", "my", "me", "i", "you", "your", "can", "please", "what", "how", "get"}


def write(name, rows):
    p = PT / name
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    return {"n": len(rows), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def main() -> int:
    man = {"decision": "D-081", "seed": SEED, "files": {}}
    p1b = [json.loads(l) for l in open(ROOT / "data/processed/paper1/bench/confirm.jsonl")]
    scale = [e for e in p1b if e["track"] == "scale"]
    man["files"]["f_scale.jsonl"] = write("f_scale.jsonl", scale)
    pos = []
    for e in scale:
        if e["label"] != "tool" or e["k"] not in (20, 100):
            continue
        g = [c for c in e["candidates"] if c["tool_id"] in e["gold"]]
        r = [c for c in e["candidates"] if c["tool_id"] not in e["gold"]]
        for v, cs in (("gold_first", g + r), ("gold_last", r + g)):
            x = copy.deepcopy(e)
            x.update(candidates=cs, id=f"{e['id']}::{v}", variant=v)
            pos.append(x)
    man["files"]["f_scale_position.jsonl"] = write("f_scale_position.jsonl", pos)
    conf = [json.loads(l) for l in open(PT / "confirm.jsonl")]
    pert = []
    for e in conf:
        rng = random.Random(f"{SEED}:{e['id']}")
        k = len(e["candidates"])
        names = [f"tool_{i + 1:02d}" for i in range(k)]
        rng.shuffle(names)
        x = copy.deepcopy(e)
        for c, n in zip(x["candidates"], names):
            c["name"] = n
        x.update(id=f"{e['id']}::name_mask", variant="name_mask")
        if x["label"] == "tool":
            x["gold_name"] = next(c["name"] for c in x["candidates"] if c["tool_id"] in x["gold"])
        pert.append(x)
        x = copy.deepcopy(e)
        rng.shuffle(x["candidates"])
        x.update(id=f"{e['id']}::permute", variant="permute")
        pert.append(x)
        x = copy.deepcopy(e)
        req = set(tokens(e["request"])) - STOP
        for c in x["candidates"]:
            c["description"] = " ".join(w for w in c["description"].split() if not (set(tokens(w)) & req)) or "(no description)"
        x.update(id=f"{e['id']}::lexdrop", variant="lexdrop")
        pert.append(x)
    man["files"]["f_perturb.jsonl"] = write("f_perturb.jsonl", pert)
    rng = random.Random(SEED)
    lat = []
    for K in (5, 10, 20, 50, 100):
        pool = [e for e in scale if e["k"] == K]
        lat += rng.sample(pool, 40)
    man["files"]["f_latency.jsonl"] = write("f_latency.jsonl", lat)
    man["sources"] = {"p1b_confirm_sha256": hashlib.sha256((ROOT / "data/processed/paper1/bench/confirm.jsonl").read_bytes()).hexdigest(),
                      "pt_confirm_sha256": hashlib.sha256((PT / "confirm.jsonl").read_bytes()).hexdigest()}
    (ROOT / "data/manifests/derived/pt_f_items.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
