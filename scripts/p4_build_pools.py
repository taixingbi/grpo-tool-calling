"""Phase 4 training pools from TRAIN templates only (t0, t1 of the 24 core families), fresh seeds:
  data/processed/p4/grpo_pool.jsonl   20 tasks per family x template (960), gen seed 4101, split 'p4pool'
  data/processed/p4/demo_pool.jsonl   demonstration source tasks, gen seed 4201, split 'p4demo'
Checks: no dev/holdout template, no prompt identical to any dev/holdout prompt. Manifest:
data/manifests/derived/p4_pools.json"""
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.environment.families import FAMILIES  # noqa: E402
from src.environment.taskgen import make_task, write_jsonl  # noqa: E402

DEMO_PER = {"C1_search_then_get": 16, "C2_retrieve_then_calculate": 16, "G1_transient_retry": 16, "G6_timeout_retry": 16,
            "C3_retrieve_then_update": 8, "G2_invalid_arg_recovery": 6, "B3_relative_date_event": 6, "F3_optional_missing": 6}


def main():
    out = ROOT / "data/processed/p4"
    out.mkdir(parents=True, exist_ok=True)
    core = [f for f, (_, _, g) in FAMILIES.items() if g == "core"]
    pool = [make_task(f, t, "p4pool", i, 4101) for f in core for t in (0, 1) for i in range(20)]
    demo = [make_task(f, t, "p4demo", i, 4201) for f in core for t in (0, 1) for i in range(DEMO_PER.get(f, 2) // 2 + 2)]
    frozen = [json.loads(l) for l in open(ROOT / "data/processed/p3/tasks_full.jsonl")]
    banned_t = {t["template"] for t in frozen if t["split"] != "train"}
    banned_p = {t["prompt"] for t in frozen if t["split"] != "train"}
    for name, ts in (("grpo_pool", pool), ("demo_pool", demo)):
        assert not {t["template"] for t in ts} & banned_t, "dev/holdout template in a training pool"
        assert not {t["prompt"] for t in ts} & banned_p, "dev/holdout prompt in a training pool"
    man = {}
    for name, ts in (("grpo_pool", pool), ("demo_pool", demo)):
        sha = write_jsonl(ts, out / f"{name}.jsonl")
        man[name] = {"n": len(ts), "sha256": sha, "by_family": dict(collections.Counter(t["family"] for t in ts)),
                     "templates": sorted({t["template"] for t in ts})}
    man["checks"] = {"dev_holdout_templates": 0, "dev_holdout_prompts_shared": 0,
                     "prompts_shared_with_p3_train": len({t["prompt"] for t in pool + demo} & {t["prompt"] for t in frozen if t["split"] == "train"})}
    (ROOT / "data/manifests/derived/p4_pools.json").write_text(json.dumps(man, indent=2) + "\n")
    print({k: (v["n"], v["sha256"][:12]) for k, v in man.items() if k != "checks"}, man["checks"])


if __name__ == "__main__":
    main()
