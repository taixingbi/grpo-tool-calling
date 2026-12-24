"""Phase 4-F evaluation suites, built and frozen BEFORE any P4-F training (P4F-D, D-058).

1. BFCL v4 multi-turn split by scenario parity (evaluation only, never trained on):
   dev = even scenarios (400 runs: 4 variants x 100), confirm = odd scenarios (400).
2. GSM8K with the environment tools offered AND executed (multi-turn; `calculate` may legitimately be used):
   dev     = 100 GSM8K *train* items (fixed seed; excluded from every P4-F training set),
   confirm = the 250 GSM8K *test* items of the general suite (gsm8k 200 + tools_gsm 50; same indices).
   Each is an environment task (cloned E1 shell world) with the same question + instruction as the general suite.
3. Environment confirmatory set: Phase 3 holdout templates with a fresh generation seed (7101), tagged c4f,
   402 tasks (same layout as P4-E's confirm set, new worlds); evaluated in both prompt formats.
Writes data/processed/p4f/{bfcl_mt_dev_entries,bfcl_mt_confirm_entries,gsm_tools_tasks,confirm_tasks}.jsonl
and data/manifests/derived/p4f_eval.json"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.p3_general_suite import GSM_INSTR  # noqa: E402
from src.environment.families import FAMILIES  # noqa: E402
from src.environment.taskgen import CORE_PLAN, HOLDOUT_PER_FAMILY, make_task, write_jsonl  # noqa: E402

OUT = ROOT / "data/processed/p4f"
CONFIRM_SEED = 7101
GSM_DEV_SEED = 7201
N_GSM_DEV = 100


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gsm_task(base: dict, split: str, i: int, q: str, gold: str, src: str) -> dict:
    t = copy.deepcopy(base)
    t["task_id"] = f"X1_gsm_tools.{split}.t0.{i:04d}"
    t["template"], t["family"], t["category"], t["split"], t["group"] = "X1_gsm_tools.p4f", "X1_gsm_tools", "X_gsm_tools", split, "p4f_eval"
    t["prompt"] = q + GSM_INSTR
    t["hidden"]["checks"] = [{"type": "answer_text", "any_of": [gold], "word": True}]
    t["hidden"]["oracle"] = {"steps": [], "answer": f"#### {gold}"}
    t["source"] = src
    return t


def main() -> int:
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    man = {}
    # 1. BFCL multi-turn halves
    ent = [json.loads(l) for l in open(ROOT / "data/processed/p3/bfcl_mt_entries.jsonl")]
    for name, par in (("dev", 0), ("confirm", 1)):
        p = OUT / f"bfcl_mt_{name}_entries.jsonl"
        with open(p, "w") as f:
            for e in ent:
                if e["scenario"] % 2 == par:
                    f.write(json.dumps(e) + "\n")
        man[f"bfcl_mt_{name}"] = {"n": sum(e["scenario"] % 2 == par for e in ent), "sha256": sha(p),
                                  "by_variant": dict(collections.Counter(e["variant"] for e in ent if e["scenario"] % 2 == par))}
    # 2. GSM8K with tools, executed
    base = make_task("E1_direct_answer", 0, "p4f_eval", 0, CONFIRM_SEED)
    train = pd.read_parquet(ROOT / "data/raw/gsm8k/main/train-00000-of-00001.parquet").to_dict("records")
    test = pd.read_parquet(ROOT / "data/raw/gsm8k/main/test-00000-of-00001.parquet").to_dict("records")
    dev_idx = sorted(random.Random(GSM_DEV_SEED).sample(range(len(train)), N_GSM_DEV))
    gi = random.Random(3201).sample(range(len(test)), 250)  # identical draw to scripts/p3_general_suite.py
    gsm = [gsm_task(base, "p4f_gsm_dev", k, train[i]["question"], train[i]["answer"].split("####")[-1].strip(), f"gsm8k_train:{i}")
           for k, i in enumerate(dev_idx)]
    gsm += [gsm_task(base, "p4f_gsm_confirm", k, test[i]["question"], test[i]["answer"].split("####")[-1].strip(), f"gsm8k_test:{i}")
            for k, i in enumerate(gi)]
    general = {json.loads(l)["id"] for l in open(ROOT / "data/processed/p3/general_prompts.jsonl")}
    assert all(f"gsm8k:{i}" in general for i in gi[:200]) and all(f"tools_gsm:{i}" in general for i in gi[200:])
    p = OUT / "gsm_tools_tasks.jsonl"
    write_jsonl(gsm, p)
    man["gsm_tools"] = {"dev": N_GSM_DEV, "confirm": 250, "sha256": sha(p), "dev_train_indices": dev_idx,
                        "confirm_test_indices": gi, "instruction": GSM_INSTR}
    # 3. environment confirmatory set (fresh seed)
    out = []
    for fam, (_, _, group) in FAMILIES.items():
        if group == "core":
            tpls, n = CORE_PLAN["holdout_id"]
            ts = [make_task(fam, t, "holdout_id", i, CONFIRM_SEED) for t in tpls for i in range(n)]
        else:
            split = "holdout_unseen_family" if group == "unseen_family" else "holdout_unseen_tool"
            ts = [make_task(fam, i % 4, split, i, CONFIRM_SEED) for i in range(HOLDOUT_PER_FAMILY)]
        for t in ts:
            t["task_id"] = t["task_id"].replace(f".{t['split']}.", f".c4f_{t['split']}.")
        out += ts
    frozen = [json.loads(l) for l in open(ROOT / "data/processed/p3/tasks_full.jsonl")]
    p4e = [json.loads(l) for l in open(ROOT / "data/processed/p4e/confirm_tasks.jsonl")]
    train_tpl = {t["template"] for t in frozen if t["split"] in ("train", "dev")}
    assert not {t["template"] for t in out} & train_tpl
    p = OUT / "confirm_tasks.jsonl"
    write_jsonl(out, p)
    worlds = {t["world_sha256"] for t in frozen + p4e}
    man["env_confirm"] = {"gen_seed": CONFIRM_SEED, "n": len(out), "sha256": sha(p),
                          "by_split": dict(collections.Counter(t["split"] for t in out)),
                          "worlds_shared_with_p3_or_p4e": sum(t["world_sha256"] in worlds for t in out),
                          "prompts_identical_to_p3_or_p4e_holdout": sum(t["prompt"] in {x["prompt"] for x in frozen + p4e if x["split"].startswith("holdout")} for t in out),
                          "independence": "same Phase 3 holdout templates (not independently authored): environment results are exploratory"}
    man["frozen_before_training"] = True
    (ROOT / "data/manifests/derived/p4f_eval.json").write_text(json.dumps(man, indent=2) + "\n")
    print(json.dumps({k: {x: y for x, y in v.items() if x not in ("dev_train_indices", "confirm_test_indices")} if isinstance(v, dict) else v
                      for k, v in man.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
