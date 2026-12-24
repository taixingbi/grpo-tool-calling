"""Phase 4-H: previously untouched external subsets (evaluation only; never training data).

  python scripts/p4h_fresh_external.py
  data/processed/p4h/general_fresh_prompts.jsonl   gsm8k 200 (no tools), nq_open 200, ifeval 150 -- items disjoint from
                                                   every earlier general suite (P3 seed-3201 draw: gsm 250, nq 300,
                                                   ifeval 150) and from the P4-F GSM-T confirm items
  data/processed/p4h/gsm_tools_fresh_tasks.jsonl   the same 200 fresh GSM8K test questions as executed environment tasks
                                                   with the 15 tools offered (GSM8K with tools, as P4-F X1)
Same prompt construction and scoring as scripts/p3_general_suite.py / scripts/p4f_build_eval.py.
BFCL single-turn and multi-turn have no untouched subset left (every item was used in P2-P4G): they are
regression checks only. Manifest: data/manifests/derived/p4h_external.json
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.p3_general_suite import GSM_INSTR, NQ_INSTR, h  # noqa: E402
from scripts.p4f_build_eval import gsm_task  # noqa: E402

OUT = ROOT / "data/processed/p4h"
SEED = 9601


def main() -> int:
    import pandas as pd
    from transformers import AutoTokenizer

    from src.environment.taskgen import make_task
    from src.evaluation.ifeval_lite import supported
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    gsm = pd.read_parquet(ROOT / "data/raw/gsm8k/main/test-00000-of-00001.parquet").to_dict("records")
    nq = pd.read_parquet(ROOT / "data/raw/nq_open/nq_open/validation-00000-of-00001.parquet").to_dict("records")
    ife = [json.loads(l) for l in open(ROOT / "data/raw/ifeval/ifeval_input_data.jsonl")]
    ife_ok = [r for r in ife if supported(r)]
    r0 = random.Random(3201)  # reproduce the P3 draw exactly, then exclude it
    used_g, used_n = set(r0.sample(range(len(gsm)), 250)), set(r0.sample(range(len(nq)), 300))
    used_f = set(r0.sample(range(len(ife_ok)), 150))
    old = {json.loads(l)["id"] for l in open(ROOT / "data/processed/p3/general_prompts.jsonl")}
    assert all(f"gsm8k:{i}" in old or f"tools_gsm:{i}" in old for i in used_g)
    used_q = {json.loads(l)["prompt"].split("\n")[0] for l in open(ROOT / "data/processed/p4f/gsm_tools_tasks.jsonl")}
    rng = random.Random(SEED)
    gi = rng.sample([i for i in range(len(gsm)) if i not in used_g and gsm[i]["question"].split("\n")[0] not in used_q], 200)
    ni = rng.sample([i for i in range(len(nq)) if i not in used_n], 200)
    fi = rng.sample([i for i in range(len(ife_ok)) if i not in used_f], 150)
    rows = []

    def add(suite, rid, msgs, gold, max_tokens=1024, extra=None):
        p = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        rows.append({"id": f"{suite}:{rid}", "suite": suite, "prompt": p, "prompt_sha256": h(p), "gold": gold,
                     "max_tokens": max_tokens, **(extra or {})})
    for i in gi:
        add("gsm8k", i, [{"role": "user", "content": gsm[i]["question"] + GSM_INSTR}], gsm[i]["answer"].split("####")[-1].strip())
    for i in ni:
        add("nq_open", i, [{"role": "user", "content": NQ_INSTR.format(q=nq[i]["question"])}], list(nq[i]["answer"]), max_tokens=64)
    for i in fi:
        r = ife_ok[i]
        add("ifeval", r["key"], [{"role": "user", "content": r["prompt"]}], None, max_tokens=1536,
            extra={"instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"], "raw_prompt": r["prompt"]})
    OUT.mkdir(parents=True, exist_ok=True)
    gp = OUT / "general_fresh_prompts.jsonl"
    with open(gp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    base = make_task("E1_direct_answer", 0, "p4h_eval", 0, SEED)
    tasks = [gsm_task(base, "p4h_gsm_fresh", k, gsm[i]["question"], gsm[i]["answer"].split("####")[-1].strip(), f"gsm8k_test:{i}")
             for k, i in enumerate(gi)]
    tp = OUT / "gsm_tools_fresh_tasks.jsonl"
    with open(tp, "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    man = {"seed": SEED, "general_fresh": {"path": str(gp.relative_to(ROOT)), "sha256": hashlib.sha256(gp.read_bytes()).hexdigest(),
                                           "counts": {"gsm8k": len(gi), "nq_open": len(ni), "ifeval": len(fi)}},
           "gsm_tools_fresh": {"path": str(tp.relative_to(ROOT)), "sha256": hashlib.sha256(tp.read_bytes()).hexdigest(), "n": len(tasks)},
           "excluded": {"gsm8k_test_used": len(used_g), "nq_used": len(used_n), "ifeval_used": len(used_f)},
           "regression_only": ["BFCL single-turn (dev/holdout used since P2)", "BFCL multi-turn (both halves used in P4-F/P4-G)",
                               "P4-F GSM-T confirm (250, used in P4-F/P4-G)"]}
    (ROOT / "data/manifests/derived/p4h_external.json").write_text(json.dumps(man, indent=2) + "\n")
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
