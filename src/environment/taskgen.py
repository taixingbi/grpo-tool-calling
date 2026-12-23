"""Task dataset generation with grouped splits.

Split design (groups = family x template, never random rows):
  core families (24):          templates t0,t1 -> train ; t2 -> dev ; t3 -> holdout_id
  unseen-family holdout (4):   every template -> holdout_unseen_family (family never in train/dev)
  unseen-tool holdout (3):     every template -> holdout_unseen_tool (requires convert_timezone or
                               lookup_reference_data, which no train/dev task requires)
"holdout_id" therefore means seen families with a held-out phrasing/structure template and
fresh worlds. Every task gets its own world seed. The pilot (8 families x 10) uses a separate
seed space and split name.
"""
from __future__ import annotations

import hashlib
import json
import random

from .families import FAMILIES, PILOT_FAMILIES, Ctx
from .world import build_world, world_hash

CORE_PLAN = {"train": ([0, 1], 10), "dev": ([2], 8), "holdout_id": ([3], 8)}
HOLDOUT_PER_FAMILY = 30


def make_task(family: str, template: int, split: str, idx: int, gen_seed: int) -> dict:
    fn, category, group = FAMILIES[family]
    rng = random.Random(f"task:{gen_seed}:{family}:{split}:{template}:{idx}")
    world_seed = rng.randint(0, 2**31 - 1)
    c = Ctx(rng, build_world(world_seed))
    sp = fn(c, template)
    hidden = {"injections": c.inj, **{k: v for k, v in sp.items() if k != "prompt"}}
    return {"task_id": f"{family}.{split}.t{template}.{idx:03d}", "family": family, "category": category,
            "group": group, "template": f"{family}.t{template}", "split": split, "prompt": sp["prompt"],
            "world_seed": world_seed, "world_sha256": world_hash(c.w), "tools": None, "gen_seed": gen_seed,
            "hidden": hidden}


def pilot(gen_seed: int = 3001) -> list[dict]:
    return [make_task(f, i % 4, "pilot", i, gen_seed) for f in PILOT_FAMILIES for i in range(10)]


def full(gen_seed: int = 3101) -> list[dict]:
    out = []
    for fam, (_, _, group) in FAMILIES.items():
        if group == "core":
            for split, (tpls, n) in CORE_PLAN.items():
                for t in tpls:
                    out += [make_task(fam, t, split, i, gen_seed) for i in range(n)]
        else:
            split = "holdout_unseen_family" if group == "unseen_family" else "holdout_unseen_tool"
            out += [make_task(fam, i % 4, split, i, gen_seed) for i in range(HOLDOUT_PER_FAMILY)]
    return out


def write_jsonl(tasks: list[dict], path) -> str:
    with open(path, "w") as f:
        for t in tasks:
            f.write(json.dumps(t, sort_keys=True) + "\n")
    return hashlib.sha256(open(path, "rb").read()).hexdigest()
