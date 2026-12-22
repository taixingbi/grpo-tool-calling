"""Freeze BFCL v4 single-turn evaluation splits (run once; refuses to overwrite).

  dev     : 300 samples, stratified by category (smoke = 50-sample stratified subset of dev).
            Used for smoke/pilot runs, parser/prompt checks and scorer validation on real outputs.
  holdout : the remaining 3,175 samples. Final reported numbers. Never used to tune prompts,
            parsers or decoding.

Writes data/splits/bfcl_v4_p1_splits.json with ids, per-sample sha256 (canonical JSON), raw-file
sha256 and a split hash. BFCL answers are evaluation-only and must never enter training data.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dataset_audit import load_bfcl  # noqa: E402

OUT = ROOT / "data" / "splits" / "bfcl_v4_p1_splits.json"
SEED = 42
DEV, SMOKE = 300, 50


def allocate(counts: dict[str, int], total: int, minimum: int) -> dict[str, int]:
    n = sum(counts.values())
    alloc = {c: max(minimum, round(total * k / n)) for c, k in counts.items()}
    order = sorted(counts, key=lambda c: -counts[c])
    i = 0
    while sum(alloc.values()) != total:  # fix rounding on the largest categories
        c = order[i % len(order)]
        if sum(alloc.values()) > total and alloc[c] > minimum:
            alloc[c] -= 1
        elif sum(alloc.values()) < total:
            alloc[c] += 1
        i += 1
    return alloc


def sample_sha(s: dict) -> str:
    return hashlib.sha256(json.dumps(s, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def main() -> int:
    if OUT.exists() and "--force" not in sys.argv:
        print(f"{OUT.relative_to(ROOT)} is frozen; refusing to overwrite.")
        return 1
    samples, errs, _, _ = load_bfcl()
    assert not errs
    by_cat = defaultdict(list)
    for s in sorted(samples, key=lambda s: s["sample_id"]):
        by_cat[s["metadata"]["category"]].append(s["sample_id"])
    counts = {c: len(v) for c, v in by_cat.items()}
    dev_alloc = allocate(counts, DEV, 5)
    smoke_alloc = allocate(dev_alloc, SMOKE, 2)
    rnd = random.Random(SEED)
    dev, smoke = [], []
    for c in sorted(by_cat):
        ids = by_cat[c][:]
        rnd.shuffle(ids)
        d = sorted(ids[:dev_alloc[c]])
        dev += d
        smoke += sorted(rnd.sample(d, smoke_alloc[c]))
    dev_set = set(dev)
    holdout = sorted(s["sample_id"] for s in samples if s["sample_id"] not in dev_set)
    manifest = json.loads((ROOT / "data/manifests/bfcl_v4.json").read_text())
    shas = {s["sample_id"]: sample_sha(s) for s in samples}
    splits = {"smoke": sorted(smoke), "dev": sorted(dev), "holdout": holdout}
    split_hash = hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest()
    out = {
        "name": "bfcl_v4_p1", "frozen": True, "seed": SEED,
        "source": {"repo": manifest["repo"], "revision": manifest["revision"],
                   "files": {f["source_path"].split("/data/", 1)[-1]: f["sha256"] for f in manifest["files"]}},
        "categories": counts, "dev_allocation": dev_alloc, "smoke_allocation": smoke_alloc,
        "sizes": {k: len(v) for k, v in splits.items()},
        "split_hash": split_hash, "splits": splits, "sample_sha256": shas,
        "policy": ["holdout is never used for prompt/parser/decoding choices",
                   "BFCL answers are evaluation-only; never used as training data",
                   "smoke is a subset of dev"],
    }
    OUT.write_text(json.dumps(out, indent=1, sort_keys=False) + "\n")
    print(f"froze {OUT.relative_to(ROOT)}: {out['sizes']} split_hash={split_hash[:16]}")
    print("dev allocation:", dev_alloc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
