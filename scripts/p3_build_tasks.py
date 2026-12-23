"""Build the Phase 3 task datasets (CPU only, deterministic).

Writes
  data/processed/p3/tasks_pilot.jsonl     8 families x 10 (gen seed 3001)
  data/processed/p3/tasks_full.jsonl      31 families, grouped splits (gen seed 3101)
  data/manifests/derived/p3_tasks.json    seeds, sha256, counts per family x split, template map
Usage: python scripts/p3_build_tasks.py [--pilot-only]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.environment import taskgen, timeutil  # noqa: E402
from src.environment.families import FAMILIES, HELD_OUT_TOOLS, PILOT_FAMILIES  # noqa: E402
from src.environment.tools import TOOLS  # noqa: E402

OUT = ROOT / "data/processed/p3"
MAN = ROOT / "data/manifests/derived/p3_tasks.json"


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def describe(tasks):
    by = collections.Counter((t["family"], t["split"]) for t in tasks)
    fams = sorted({t["family"] for t in tasks})
    splits = sorted({t["split"] for t in tasks})
    return {"n": len(tasks), "by_split": dict(collections.Counter(t["split"] for t in tasks)),
            "by_category": dict(collections.Counter(t["category"] for t in tasks)),
            "by_family_split": {f: {s: by[(f, s)] for s in splits if by[(f, s)]} for f in fams},
            "templates_by_split": {s: sorted({t["template"] for t in tasks if t["split"] == s}) for s in splits},
            "n_multi_step": sum(t["hidden"]["multi_step"] for t in tasks),
            "n_with_failure_plan": sum(bool(t["hidden"]["failure_plan"]) for t in tasks),
            "tool_need": dict(collections.Counter(t["hidden"]["tool_need"] for t in tasks)),
            "expected_decision": dict(collections.Counter(t["hidden"]["expected_decision"] for t in tasks))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    man = {"generator": "src/environment/taskgen.py", "tzdata": timeutil.TZDATA_VERSION,
           "clock": {"now_local": timeutil.NOW_LOCAL, "user_tz": timeutil.USER_TZ},
           "tool_definitions_sha256": sha_text(json.dumps([t.definition() for t in TOOLS.values()], sort_keys=True)),
           "held_out_tools": HELD_OUT_TOOLS, "families": {f: {"category": c, "group": g} for f, (_, c, g) in FAMILIES.items()},
           "pilot_families": PILOT_FAMILIES, "files": {}}
    sets = [("tasks_pilot.jsonl", taskgen.pilot(3001), 3001)]
    if not args.pilot_only:
        sets.append(("tasks_full.jsonl", taskgen.full(3101), 3101))
    for name, tasks, seed in sets:
        ids = [t["task_id"] for t in tasks]
        assert len(ids) == len(set(ids)), "duplicate task ids"
        sha = taskgen.write_jsonl(tasks, OUT / name)
        info = describe(tasks)
        prompts = collections.defaultdict(set)
        for t in tasks:
            prompts[t["prompt"]].add(t["split"])
        info.update({"gen_seed": seed, "sha256": sha, "bytes": (OUT / name).stat().st_size,
                     "public_prompts_sha256": sha_text("\n".join(t["task_id"] + "\t" + t["prompt"] for t in tasks)),
                     "distinct_prompts": len(prompts),
                     "prompts_shared_across_splits": sum(len(v) > 1 for v in prompts.values())})
        man["files"][name] = info
        print(name, info["n"], info["by_split"], sha[:12])
    if args.pilot_only and MAN.exists():
        old = json.loads(MAN.read_text())
        old["files"].update(man["files"])
        man = {**old, **{k: v for k, v in man.items() if k != "files"}, "files": old["files"]}
    MAN.parent.mkdir(parents=True, exist_ok=True)
    MAN.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
