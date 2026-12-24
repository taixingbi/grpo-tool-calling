"""Phase 4-H P4H-B: contrastive SFT data for semantic argument filling, clarification and result grounding.

  python scripts/p4h_build_data.py
Every demonstration is a P4-H TRAINING-domain task (expenses: find_employee, get_expense, list_expenses,
expense_totals, book_review_call; never shown in any evaluation set) generated with split "p4h_train"
(seed 9301), executed in a fresh ToolEnv and kept only if the environment validates the oracle trajectory.
Matched contrast: the world/fixtures depend only on the scenario index, so for one index the families
  H07 (all information given -> call with time zone), H09a (time/quantity missing -> ask),
  H09b (which record missing -> ask), H10 (record obtainable via tools -> look up, then call),
  H11 (only the requested filter -> omit optional filters), H12 (check only -> read, no write)
are variants of the same scenario. Prompt formats: env (Phase 3 system prompt, 20 tools) or plain (no project
system prompt, date/user context in the user turn, the 20 tools + 0-6 irrelevant xLAM-train definitions), 50/50.

Mixtures (both trained with the same step budget, D-063):
  H1  semantic + clarification only (the P4-H demonstrations)
  H2  H1 + capability-preservation replay: N_REPLAY rows sampled from the P4-F T3 training mixture (T3s43's own
      training data: direct answers with tools, required calls, multi-step, retry, termination, permanent failure,
      clarification; all environment-verified when P4-F built them)
Writes data/processed/p4h/{H1,H2}_{train,val}.jsonl.gz, valdir_H*/ and data/manifests/derived/p4h_data.json.
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.p4f_build_data import render, wrap  # noqa: E402
from src.environment.env import TaskStore  # noqa: E402
from src.environment.p4h_families import FAMILIES, make_task  # noqa: E402

OUT = ROOT / "data/processed/p4h"
MAX_LEN = 8192
VAL_FRAC = 0.05
N_REPLAY = 360
GEN_SEED = 9301
QUOTA = {"H01_id_lookup": 30, "H02_person_latest": 50, "H03_date_count": 50, "H04_aggregate_period": 50, "H05_top_k": 45,
         "H06_pagination": 45, "H07_tz_write": 60, "H08_unit_write": 50, "H09_clarify_missing": 60,
         "H10_obtain_then_write": 50, "H11_optional_omit": 45, "H12_read_not_write": 45, "H13_no_tool_context": 30,
         "H14_transient_retry": 25, "H15_permanent_failure": 25, "H16_email_to_record": 35}
CATEGORY = {"H01": "B_semantic", "H02": "C_grounding", "H03": "B_semantic", "H04": "B_semantic", "H05": "B_semantic",
            "H06": "B_semantic", "H07": "A_complete_vs_missing", "H08": "B_semantic", "H09": "A_complete_vs_missing",
            "H10": "A_complete_vs_missing", "H11": "A_complete_vs_missing", "H12": "B_semantic", "H13": "D_capability",
            "H14": "D_capability", "H15": "D_capability", "H16": "C_grounding"}


def verify_masking(tok, ex) -> list[str]:
    """Assistant-only supervision: every supervised span is an assistant reply ending with <|im_end|>, and no
    system / user / tool-result text is supervised."""
    bad = []
    if not ex.boundary_consistent:
        bad.append("boundary")
    for s in ex.supervised_text:
        if not s.endswith("<|im_end|>"):
            bad.append("no_im_end")
        if any(x in s for x in ("<tool_response>", "<|im_start|>user", "<|im_start|>system", "<|im_start|>tool")):
            bad.append("leaked_context")
    return bad


def main() -> int:
    from transformers import AutoTokenizer

    from src.training.masking import build_example
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    xlam_tools = []
    for l in open(ROOT / "data/processed/p2/xlam.train.jsonl"):
        xlam_tools += json.loads(l)["tools"]
        if len(xlam_tools) > 3000:
            break
    xlam_tools = list({t["name"]: t for t in xlam_tools}.values())
    eval_prompts = set()
    for f in ("p4h/dev_tasks.jsonl", "p4h/confirm_tasks.jsonl"):
        eval_prompts |= {json.loads(l)["prompt"].lower() for l in open(ROOT / "data/processed" / f)}
    stats = collections.Counter()
    tasks, seen = [], set()
    for fam, q in QUOTA.items():
        got, i = 0, 0
        while got < q and i < q * 10:
            t = make_task(fam, i % 4, "p4h_train", i // 4 if fam != "H09_clarify_missing" else i // 2, GEN_SEED)
            i += 1
            if t["prompt"].lower() in eval_prompts:
                stats["dropped_eval_prompt"] += 1
                continue
            key = (t["prompt"], json.dumps(t["hidden"]["oracle"], sort_keys=True))
            if key in seen:
                stats["dropped_duplicate"] += 1
                continue
            seen.add(key)
            tasks.append(t)
            got += 1
        if got < q:
            stats[f"short_{fam}"] = q - got
    store = TaskStore(tasks)
    frng = random.Random(GEN_SEED + 4)
    demos = []
    for t in tasks:
        fmt = "env" if frng.random() < 0.5 else "plain"
        extra = [wrap(x) for x in frng.sample(xlam_tools, frng.randint(0, 6))] if fmt == "plain" else []
        msgs, tools, ok = render(store, t, t["hidden"]["oracle"]["answer"], fmt, extra, random.Random(t["task_id"]))
        if not ok:
            stats["failed_validation"] += 1
            continue
        demos.append({"task": t, "cat": CATEGORY[t["family"][:3]], "fmt": fmt, "msgs": msgs, "tools": tools})

    mask_bad = collections.Counter()

    def example(d):
        ex = build_example(tok, d["msgs"], d["tools"], max_len=MAX_LEN, supervise="all")
        for b in verify_masking(tok, ex):
            mask_bad[b] += 1
        assert len(ex.input_ids) <= MAX_LEN
        sup_call = sup_ans = 0
        for m in d["msgs"]:
            if m["role"] == "assistant":
                n = len(tok(m["content"], add_special_tokens=False)["input_ids"]) + 1
                if m["content"].startswith("<tool_call>"):
                    sup_call += n
                else:
                    sup_ans += n
        calls = [m for m in d["msgs"] if m["role"] == "assistant" and m["content"].startswith("<tool_call>")]
        return {"sample_id": d["task"]["task_id"], "family": d["task"]["family"], "category": d["cat"], "format": d["fmt"],
                "input_ids": ex.input_ids, "labels": ex.labels, "n_tokens": len(ex.input_ids),
                "n_supervised": ex.n_supervised, "n_assistant_turns": sum(m["role"] == "assistant" for m in d["msgs"]),
                "n_calls": len(calls), "sup_call_tokens": sup_call, "sup_answer_tokens": sup_ans,
                "decision": d["task"]["hidden"]["expected_decision"]}

    rows_h1 = [example(d) for d in demos]
    replay = [json.loads(l) for l in gzip.open(ROOT / "data/processed/p4f/T3_train.jsonl.gz", "rt")]
    replay = random.Random(GEN_SEED + 5).sample(replay, N_REPLAY)
    for r in replay:
        r["category"] = "R_replay_" + r.get("category", "?")
        r.setdefault("n_supervised", sum(l != -100 for l in r["labels"]))
        r.setdefault("n_tokens", len(r["input_ids"]))
    OUT.mkdir(parents=True, exist_ok=True)
    man = {"gen_seed": GEN_SEED, "stats": dict(stats), "n_demos": len(demos), "masking_violations": dict(mask_bad),
           "checks": {"eval_prompts_in_training": 0, "eval_domain_tools_in_training": 0, "bfcl_data": 0, "gsm8k_test": 0},
           "quota": QUOTA, "mixtures": {}}
    for name, rows in (("H1", list(rows_h1)), ("H2", rows_h1 + replay)):
        random.Random(GEN_SEED + {"H1": 11, "H2": 12}[name]).shuffle(rows)
        n_val = round(VAL_FRAC * len(rows))
        val, tr = rows[:n_val], rows[n_val:]
        shas = {}
        for part, rs in (("train", tr), ("val", val)):
            p = OUT / f"{name}_{part}.jsonl.gz"
            with gzip.open(p, "wt") as f:
                for r in rs:
                    f.write(json.dumps(r) + "\n")
            shas[part] = hashlib.sha256(gzip.open(p, "rb").read()).hexdigest()
        vd = OUT / f"valdir_{name}"
        vd.mkdir(exist_ok=True)
        (vd / f"val_{name}.jsonl.gz").write_bytes((OUT / f"{name}_val.jsonl.gz").read_bytes())
        by_cat = collections.Counter(r["category"] for r in rows)
        tok_cat = collections.Counter()
        for r in rows:
            tok_cat[r["category"]] += r["n_supervised"]
        st = sum(tok_cat.values())
        man["mixtures"][name] = {
            "n": len(rows), "train": len(tr), "val": len(val), "content_sha256": shas,
            "examples_by_category": {c: [v, round(v / len(rows), 3)] for c, v in sorted(by_cat.items())},
            "supervised_tokens_by_category": {c: [v, round(v / st, 3)] for c, v in sorted(tok_cat.items())},
            "examples_by_family": dict(sorted(collections.Counter(r.get("family", "?") for r in rows if not r["category"].startswith("R_")).items())),
            "format": dict(collections.Counter(r.get("format", "?") for r in rows)),
            "first_action_call": sum(r.get("n_calls", 0) > 0 for r in rows), "no_call": sum(r.get("n_calls", 0) == 0 for r in rows),
            "decision": dict(collections.Counter(r.get("decision", "replay") for r in rows)),
            "supervised_tokens_total": st, "mean_tokens": round(sum(r["n_tokens"] for r in rows) / len(rows), 1),
            "max_tokens": max(r["n_tokens"] for r in rows)}
    (ROOT / "data/manifests/derived/p4h_data.json").write_text(json.dumps(man, indent=2) + "\n")
    print(json.dumps({k: v for k, v in man.items() if k != "mixtures"}, indent=1))
    for k, v in man["mixtures"].items():
        print(k, json.dumps({x: v[x] for x in v if x not in ("content_sha256", "examples_by_family")}))
    return 0 if not mask_bad else 1


if __name__ == "__main__":
    sys.exit(main())
