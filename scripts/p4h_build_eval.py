"""Phase 4-H P4H-C: build, gate and FREEZE the P4-H dev (orders domain) and confirm (support domain) task sets.

  python scripts/p4h_build_eval.py
Writes data/processed/p4h/{dev,confirm}_tasks.jsonl and data/manifests/derived/p4h_eval.json (sha256 = freeze
record; the confirm sha is registered in DECISIONS.md D-063 before any training). Quality gates per task (as P4-G):
oracle succeeds; every alternative succeeds; every known-incorrect trajectory fails; the empty answer fails; no
hidden value appears in the prompt. Also: the semantic spec of every tool task is satisfied by its oracle path.
"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.p4g_build_eval import gates  # noqa: E402
from src.environment.p4h_families import FAMILIES, SPLITS, build, tool_list  # noqa: E402
from src.evaluation.p4h_semantic import oracle_semantic_ok  # noqa: E402

OUT = ROOT / "data/processed/p4h"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    man = {"families": list(FAMILIES), "sets": {}}
    for split, name in (("p4h_dev", "dev"), ("p4h_confirm", "confirm")):
        tasks = build(split)
        g = gates(tasks)
        bad_sem = [t["task_id"] for t in tasks if not oracle_semantic_ok(t)]
        if bad_sem:
            g["oracle_semantic_mismatch"] = len(bad_sem)
        path = OUT / f"{name}_tasks.jsonl"
        with open(path, "w") as f:
            for t in tasks:
                f.write(json.dumps(t, sort_keys=True) + "\n")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        man["sets"][name] = {"path": str(path.relative_to(ROOT)), "sha256": sha, "n": len(tasks), "domain": SPLITS[split][0],
                             "tools_shown": tool_list(SPLITS[split][0]), "gen_seed": SPLITS[split][3],
                             "by_category": dict(collections.Counter(t["category"] for t in tasks)),
                             "by_decision": dict(collections.Counter(t["hidden"]["expected_decision"] for t in tasks)),
                             "with_semantic_spec": sum(bool(t["hidden"].get("semantic")) for t in tasks),
                             "gate_failures": g, "templates": sorted({t["template"] for t in tasks})}
        print(name, len(tasks), sha[:12], "gates:", g or "all pass")
    (ROOT / "data/manifests/derived/p4h_eval.json").write_text(json.dumps(man, indent=2) + "\n")
    return 0 if not any(s["gate_failures"] for s in man["sets"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
