"""Phase 4-E confirmatory task set, built and frozen BEFORE any P4-E training (D-050).
Same layout and held-out templates as the Phase 3 holdouts (core families x template t3 x 8; unseen families
x 30; unseen tools x 30 = 402 tasks), with a fresh generation seed (6101), so every task has a new synthetic
world and new values. Task ids carry a 'c4e' tag so they can never collide with the Phase 3 holdouts; the
split field keeps the holdout_* names so the Phase 3 evaluator applies unchanged.
Independence (reported, not hidden): the templates are the Phase 3 holdout templates, which were evaluated
(not trained on) in Phases 3-4; instances, worlds and most prompts are new. Use only after selection.
Writes data/processed/p4e/confirm_tasks.jsonl + data/manifests/derived/p4e_confirm.json"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.environment.families import FAMILIES  # noqa: E402
from src.environment.taskgen import CORE_PLAN, HOLDOUT_PER_FAMILY, make_task, write_jsonl  # noqa: E402

GEN_SEED = 6101


def main() -> int:
    out = []
    for fam, (_, _, group) in FAMILIES.items():
        if group == "core":
            tpls, n = CORE_PLAN["holdout_id"]
            ts = [make_task(fam, t, "holdout_id", i, GEN_SEED) for t in tpls for i in range(n)]
        else:
            split = "holdout_unseen_family" if group == "unseen_family" else "holdout_unseen_tool"
            ts = [make_task(fam, i % 4, split, i, GEN_SEED) for i in range(HOLDOUT_PER_FAMILY)]
        for t in ts:
            t["task_id"] = t["task_id"].replace(f".{t['split']}.", f".c4e_{t['split']}.")
        out += ts
    frozen = [json.loads(l) for l in open(ROOT / "data/processed/p3/tasks_full.jsonl")]
    p3_hold = {t["prompt"] for t in frozen if t["split"].startswith("holdout")}
    p3_train_dev = {t["prompt"] for t in frozen if not t["split"].startswith("holdout")}
    p3_worlds = {t["world_sha256"] for t in frozen}
    train_tpl = {t["template"] for t in frozen if t["split"] in ("train", "dev")}
    assert not {t["template"] for t in out} & train_tpl, "confirmatory set uses a train/dev template"
    assert len({t["task_id"] for t in out}) == len(out)
    dst = ROOT / "data/processed/p4e/confirm_tasks.jsonl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    sha = write_jsonl(out, dst)
    man = {"gen_seed": GEN_SEED, "n": len(out), "sha256": sha,
           "by_split": dict(collections.Counter(t["split"] for t in out)),
           "templates": len({t["template"] for t in out}),
           "independence": {
               "same_templates_as_p3_holdouts": True,
               "train_or_dev_templates": 0,
               "worlds_shared_with_p3": sum(t["world_sha256"] in p3_worlds for t in out),
               "prompts_identical_to_a_p3_holdout_prompt": sum(t["prompt"] in p3_hold for t in out),
               "prompts_identical_to_a_p3_train_or_dev_prompt": sum(t["prompt"] in p3_train_dev for t in out)},
           "frozen_before_training": True}
    (ROOT / "data/manifests/derived/p4e_confirm.json").write_text(json.dumps(man, indent=2) + "\n")
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
