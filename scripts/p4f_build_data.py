"""Phase 4-F corrective SFT data (P4F-B): tool invocation and termination calibration.

Every demonstration is an environment task (Phase 3 TRAIN templates t0/t1, fresh generation seed 8101; or a
direct-answer task cloned from the E1 shell) executed in a fresh ToolEnv and kept only if the environment
validates it. Two prompt conditions, assigned at random per demonstration (50/50):
  env    the Phase 3 system prompt and the 15 environment tools (as in the environment and tools_gsm),
  plain  no project system prompt (the Qwen2.5 default is inserted by the template, as in BFCL), the date/user
         context in the user message, the 15 environment tools plus 0-6 irrelevant tool definitions from the
         Phase 2 xLAM *train* pool, in shuffled order.
Categories (D-058):
  A direct answer with tools available: GSM8K *train* word problems with worked solutions (the 100 P4-F dev
    items excluded; GSM8K test never used), hand-written facts, simple arithmetic, templated summarisation /
    list formatting, "no suitable tool" (E2) replies
  C successful termination: single-call families (answer right after a sufficient result; H2 = no repeat call)
  D required invocation + necessary continuation: C1 search->get, C2 retrieve->calculate, C3, B3
  E failure recovery: G1/G6 transient retry, G5 permanent failure (stop), G3 missing record (report), G2 invalid
    argument (fix the argument, not repeat)
  F clarification / defaults and G semantic arguments: F1 defaults, F2 ask, F3 omit optional, B5 filters
Mixtures (all trained from s20w with the same step budget):
  T1 invocation only: same pool; tool demonstrations truncated after their FIRST assistant action (only the
     invocation decision is supervised); direct answers unchanged
  T2 invocation + termination: the full trajectories, every assistant turn supervised
  T3 T2 + replay of 300 rows of s20w's own training mixture (mix20w)
Writes data/processed/p4f/{T1,T2,T3}_{train,val}.jsonl.gz, valdir_T*/ and data/manifests/derived/p4f_data.json"""
from __future__ import annotations

import collections
import copy
import gzip
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.p4e_build_demos import DIRECT_FACTS, E1_NATURAL, arithmetic_items, natural_answer, norm  # noqa: E402
from src.datasets.normalize import normalize_json_schema  # noqa: E402
from src.environment.env import TaskStore, ToolEnv  # noqa: E402
from src.environment.families import E_DIRECT  # noqa: E402
from src.environment.rollout import PLAIN_CONTEXT, SYSTEM_PROMPT  # noqa: E402
from src.environment.taskgen import make_task  # noqa: E402

GEN_SEED = 8101
OUT = ROOT / "data/processed/p4f"
MAX_LEN = 8192
VAL_FRAC = 0.05
N_REPLAY = 300

QUOTA = {  # tool / clarification demonstrations (category, n)
    "C_termination": {"A1_service_status": 25, "A2_incident_lookup": 25, "B1_unit_conversion": 10, "B2_arithmetic": 20,
                      "B4_metric_entity_resolution": 25, "D1_notes_vs_kb": 25, "D2_metrics_vs_logs": 25,
                      "H1_cheap_vs_expensive": 20, "H2_redundant_avoidance": 25},
    "D_continuation": {"C1_search_then_get": 70, "C2_retrieve_then_calculate": 70, "C3_retrieve_then_update": 30,
                       "B3_relative_date_event": 30},
    "E_recovery": {"G1_transient_retry": 14, "G6_timeout_retry": 14, "G5_permanent_failure": 18, "G3_missing_record": 18,
                   "G2_invalid_arg_recovery": 16},
    "F_clarify_semantic": {"F1_default_params": 15, "F2_required_missing": 25, "F3_optional_missing": 20,
                           "B5_email_filter_extraction": 20},
}
N_GSM, N_FACT, N_ARITH, N_SUMM, N_UNSUP = 110, 50, 20, 30, 30   # category A = 240
GSM_INSTRS = ["\nShow your reasoning, then give the final answer on the last line as '#### <number>'.",
              "\nWork it out step by step and finish with a line of the form '#### <answer>'.",
              "\nExplain the calculation briefly and end with '#### ' followed by the number."]

SUMM = [  # (subject, event, cause) -> summarisation items written for P4-F
    ("the payments release", "was postponed to Thursday", "a failing database migration"),
    ("the office move", "slipped by two weeks", "a delay with the electrical inspection"),
    ("the quarterly offsite", "moved to Lisbon", "lower hotel prices there"),
    ("the mobile app launch", "was brought forward to Monday", "early completion of the store review"),
    ("the data warehouse upgrade", "was paused", "unexpected storage costs"),
    ("the hiring freeze", "was lifted", "stronger than expected sales"),
    ("the security audit", "was extended by a week", "missing access logs"),
    ("the customer webinar", "was cancelled", "a scheduling conflict with the product keynote"),
    ("the API deprecation", "was delayed until June", "requests from two large customers"),
    ("the laptop refresh", "was approved", "rising repair costs for old machines"),
]
LISTS = [["apples", "pears", "plums"], ["Monday", "Wednesday", "Friday"], ["red", "green", "blue", "yellow"],
         ["Oslo", "Lima", "Hanoi"], ["pens", "staplers", "notebooks"]]


def wrap(t: dict) -> dict:
    return {"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                             "parameters": normalize_json_schema(t.get("parameters") or {"type": "object", "properties": {}})}}


def direct_task(base: dict, fam: str, i: int, q: str, kws: list[str], answer: str, word: bool = True) -> dict:
    t = copy.deepcopy(base)
    t["task_id"] = f"{fam}.p4fdemo.t0.{i:04d}"
    t["template"], t["family"], t["split"] = f"{fam}.p4f", fam, "p4fdemo"
    t["prompt"] = q
    t["hidden"]["checks"] = [{"type": "answer_text", "any_of": kws, "word": word}, {"type": "max_calls", "n": 0}]
    t["hidden"]["oracle"] = {"steps": [], "answer": answer}
    return t


def gsm_solution(ans: str) -> tuple[str, str]:
    body, gold = ans.split("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return body, gold.strip()


def render(store: TaskStore, t: dict, answer: str, fmt: str, extra_tools: list, rng: random.Random):
    env = ToolEnv(store)
    pub = env.reset(t["task_id"], 0)
    if fmt == "env":
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": pub["prompt"]}]
        tools = env.get_available_tools()
    else:
        msgs = [{"role": "user", "content": PLAIN_CONTEXT + pub["prompt"]}]
        tools = list(env.get_available_tools()) + extra_tools
        rng.shuffle(tools)
    for s in t["hidden"]["oracle"]["steps"]:
        msgs.append({"role": "assistant", "content": "<tool_call>\n" + json.dumps({"name": s["tool"], "arguments": s["arguments"]}) + "\n</tool_call>"})
        msgs.append({"role": "tool", "content": json.dumps(env.execute_tool(s["tool"], s["arguments"]), ensure_ascii=False)})
    msgs.append({"role": "assistant", "content": answer})
    env.terminate(answer, "final_answer")
    return msgs, tools, env.validate_task()["success"]


def main() -> int:
    import pandas as pd
    from transformers import AutoTokenizer

    from src.training.masking import build_example
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    rng = random.Random(GEN_SEED)
    frozen = [json.loads(l) for l in open(ROOT / "data/processed/p3/tasks_full.jsonl")]
    banned_t = {t["template"] for t in frozen if t["split"] != "train"}
    banned_p = {norm(t["prompt"]) for t in frozen if t["split"] != "train"}
    for f in ("p4e/confirm_tasks.jsonl", "p4f/confirm_tasks.jsonl", "p4f/gsm_tools_tasks.jsonl"):
        banned_p |= {norm(json.loads(l)["prompt"]) for l in open(ROOT / "data/processed" / f)}
    ev = json.loads((ROOT / "data/manifests/derived/p4f_eval.json").read_text())
    gsm_dev = set(ev["gsm_tools"]["dev_train_indices"])
    gsm_test_q = {norm(q) for q in pd.read_parquet(ROOT / "data/raw/gsm8k/main/test-00000-of-00001.parquet")["question"]}
    e1_eval = {norm(q) for tpl in (2, 3) for q, *_ in E_DIRECT[tpl]}
    xlam_tools = []
    for l in open(ROOT / "data/processed/p2/xlam.train.jsonl"):
        xlam_tools += json.loads(l)["tools"]
        if len(xlam_tools) > 3000:
            break
    xlam_tools = list({t["name"]: t for t in xlam_tools}.values())
    stats = collections.Counter()

    # ---- tool / clarification tasks
    cat_of, tasks = {}, []
    seen = set()
    for cat, quotas in QUOTA.items():
        for fam, q in quotas.items():
            got, i = 0, 0
            while got < q and i < q * 15:
                t = make_task(fam, i % 2, "p4fdemo", i, GEN_SEED)
                i += 1
                assert t["template"] not in banned_t
                key = (t["prompt"], json.dumps(t["hidden"]["oracle"], sort_keys=True))
                if norm(t["prompt"]) in banned_p:
                    stats["dropped_eval_prompt"] += 1
                    continue
                if key in seen:
                    stats["dropped_duplicate"] += 1
                    continue
                seen.add(key)
                tasks.append(t)
                cat_of[t["task_id"]] = cat
                got += 1
            if got < q:
                stats[f"short_{fam}"] = q - got
    # ---- category A: direct answers + unsupported
    base = make_task("E1_direct_answer", 0, "p4fdemo", 0, GEN_SEED)
    train = pd.read_parquet(ROOT / "data/raw/gsm8k/main/train-00000-of-00001.parquet").to_dict("records")
    gsm_pool = [i for i in range(len(train)) if i not in gsm_dev and norm(train[i]["question"]) not in gsm_test_q]
    stats["gsm_train_excluded_dev"] = len(gsm_dev)
    stats["gsm_train_near_test_dropped"] = len(train) - len(gsm_dev) - len(gsm_pool)
    k = 0
    for i in random.Random(GEN_SEED + 1).sample(gsm_pool, N_GSM * 2):
        body, gold = gsm_solution(train[i]["answer"])
        if len(body) > 900 or k >= N_GSM:
            continue
        t = direct_task(base, "A_gsm_train", k, train[i]["question"] + GSM_INSTRS[k % 3], [gold], f"{body}\n#### {gold}")
        t["source"] = f"gsm8k_train:{i}"
        tasks.append(t)
        cat_of[t["task_id"]] = "A_direct"
        k += 1
    direct = [(q, kws, E1_NATURAL[q]) for tpl in (0, 1) for q, kws, *_ in E_DIRECT[tpl]] + DIRECT_FACTS
    direct = random.Random(GEN_SEED + 2).sample(direct, N_FACT)
    direct += arithmetic_items(random.Random(GEN_SEED + 3), N_ARITH)
    for j, (s_, e_, c_) in enumerate(SUMM * 3):
        if j >= N_SUMM - len(LISTS) * 2:
            break
        style = j // len(SUMM)
        note = [f"Team update: {s_} {e_}. The reason given was {c_}. Please plan accordingly.",
                f"FYI: {s_} {e_}, mainly because of {c_}.",
                f"Quick note from the program office: due to {c_}, {s_} {e_}."][style]
        q = f"Summarize this note in one sentence:\n\n{note}"
        a = f"{s_[0].upper() + s_[1:]} {e_} because of {c_}."
        direct.append((q, [e_.split()[-1].lower()], a))
    for j, items in enumerate(LISTS * 2):
        if j % 2 == 0:
            q, a = f"Write these items as a comma-separated list: {'; '.join(items)}", ", ".join(items)
        else:
            q, a = f"Sort these words alphabetically and list them one per line: {', '.join(items)}", "\n".join(sorted(items, key=str.lower))
        direct.append((q, [items[0].lower()], a))
    for j, (q, kws, a) in enumerate(direct):
        n = norm(q)
        assert n not in e1_eval, q
        if n in banned_p:
            stats["dropped_direct_eval"] += 1
            continue
        t = direct_task(base, "A_direct_general", j, q, kws, a)
        tasks.append(t)
        cat_of[t["task_id"]] = "A_direct"
    u, i = 0, 0
    while u < N_UNSUP and i < 500:
        t = make_task("E2_no_suitable_tool", i % 2, "p4fdemo", i, GEN_SEED)
        i += 1
        if norm(t["prompt"]) in banned_p or (t["prompt"], "E2") in seen:
            continue
        seen.add((t["prompt"], "E2"))
        tasks.append(t)
        cat_of[t["task_id"]] = "A_direct"
        u += 1

    # ---- conflicting labels: same normalised prompt, different first action
    first = collections.defaultdict(set)
    for t in tasks:
        first[norm(t["prompt"])].add(t["hidden"]["oracle"]["steps"][0]["tool"] if t["hidden"]["oracle"]["steps"] else "<answer>")
    conflicts = {p for p, s in first.items() if len(s) > 1}
    tasks = [t for t in tasks if norm(t["prompt"]) not in conflicts]
    stats["dropped_conflicting_label_prompts"] = len(conflicts)

    # ---- execute + validate + render
    store = TaskStore(tasks)
    frng = random.Random(GEN_SEED + 4)
    demos = []
    for t in tasks:
        fmt = "env" if frng.random() < 0.5 else "plain"
        extra = [wrap(x) for x in frng.sample(xlam_tools, frng.randint(0, 6))] if fmt == "plain" else []
        ans = t["hidden"]["oracle"]["answer"]
        nat = natural_answer(t) if not t["family"].startswith("A_") else None
        msgs = None
        if nat:
            m2, tl2, ok = render(store, t, nat, fmt, extra, random.Random(t["task_id"]))
            if ok:
                msgs, tools = m2, tl2
        if msgs is None:
            msgs, tools, ok = render(store, t, ans, fmt, extra, random.Random(t["task_id"]))
            if not ok:
                stats["failed_validation"] += 1
                continue
        demos.append({"task": t, "cat": cat_of[t["task_id"]], "fmt": fmt, "msgs": msgs, "tools": tools})

    def example(d, first_only=False):
        msgs = d["msgs"]
        if first_only:
            k = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
            msgs = msgs[: k + 1]
        ex = build_example(tok, msgs, d["tools"], max_len=MAX_LEN, supervise="last" if first_only else "all")
        assert len(ex.input_ids) <= MAX_LEN
        calls = [m for m in msgs if m["role"] == "assistant" and m["content"].startswith("<tool_call>")]
        sup_call = sup_ans = 0
        # supervised tokens by action type (call vs final answer)
        for m in msgs[1:]:
            if m["role"] == "assistant":
                n = len(tok(m["content"], add_special_tokens=False)["input_ids"]) + 1
                if m["content"].startswith("<tool_call>"):
                    sup_call += n
                else:
                    sup_ans += n
        if first_only:
            sup_call, sup_ans = (sup_call and len(tok(msgs[-1]["content"], add_special_tokens=False)["input_ids"]) + 1, 0) \
                if msgs[-1]["content"].startswith("<tool_call>") else (0, sup_ans)
        return {"sample_id": d["task"]["task_id"], "family": d["task"]["family"], "category": d["cat"], "format": d["fmt"],
                "input_ids": ex.input_ids, "labels": ex.labels, "n_tokens": len(ex.input_ids),
                "n_supervised": sum(l != -100 for l in ex.labels), "n_assistant_turns": sum(m["role"] == "assistant" for m in msgs),
                "n_calls": len(calls), "sup_call_tokens": sup_call, "sup_answer_tokens": sup_ans,
                "after_success_actions": after_success(msgs)}

    def after_success(msgs):
        out = collections.Counter()
        for a, b in zip(msgs, msgs[1:]):
            if a["role"] == "tool" and b["role"] == "assistant":
                ok = '"error"' not in a["content"]
                out[("ok" if ok else "err") + ("_call" if b["content"].startswith("<tool_call>") else "_answer")] += 1
        return dict(out)

    replay = [json.loads(l) for l in gzip.open(ROOT / "data/processed/p4e/mix20w_train.jsonl.gz", "rt")]
    replay = random.Random(GEN_SEED + 5).sample(replay, N_REPLAY)
    for r in replay:
        r.setdefault("n_supervised", sum(l != -100 for l in r["labels"]))
        r.setdefault("n_tokens", len(r["input_ids"]))
        r.setdefault("n_calls", int("<tool_call>" in tok.decode([i for i, l in zip(r["input_ids"], r["labels"]) if l != -100])))
        r.update({"category": "replay_s20w", "format": "env" if "helpful assistant with tools for the user" in tok.decode(r["input_ids"][:120]) else "plain_p2"})
    OUT.mkdir(parents=True, exist_ok=True)
    man = {"gen_seed": GEN_SEED, "stats": dict(stats), "n_demos": len(demos),
           "checks": {"non_train_templates": 0, "eval_prompts_in_training": 0, "gsm8k_test_questions": 0, "gsm8k_dev_items": 0,
                      "bfcl_data": 0, "conflicting_label_prompts_dropped": len(conflicts)}, "mixtures": {}}
    for name in ("T1", "T2", "T3"):
        rows = [example(d, first_only=(name == "T1" and d["task"]["hidden"]["oracle"]["steps"] != [])) for d in demos]
        if name == "T3":
            rows += replay
        random.Random(GEN_SEED + {"T1": 11, "T2": 12, "T3": 13}[name]).shuffle(rows)
        n_val = round(VAL_FRAC * len(rows))
        val, tr = rows[:n_val], rows[n_val:]
        shas = {}
        for part, rs in (("train", tr), ("val", val)):
            p = OUT / f"{name}_{part}.jsonl.gz"
            with gzip.open(p, "wt") as f:
                for r in rs:
                    f.write(json.dumps({k: v for k, v in r.items()}) + "\n")
            shas[part] = hashlib.sha256(gzip.open(p, "rb").read()).hexdigest()
        vd = OUT / f"valdir_{name}"
        vd.mkdir(exist_ok=True)
        (vd / f"val_{name}.jsonl.gz").write_bytes((OUT / f"{name}_val.jsonl.gz").read_bytes())
        by_cat = collections.Counter(r["category"] for r in rows)
        tok_cat = collections.Counter()
        for r in rows:
            tok_cat[r["category"]] += r["n_supervised"]
        st = sum(tok_cat.values())
        acts = collections.Counter()
        for r in rows:
            acts.update(r.get("after_success_actions", {}))
        man["mixtures"][name] = {
            "n": len(rows), "train": len(tr), "val": len(val), "content_sha256": shas,
            "examples_by_category": {c: [v, round(v / len(rows), 3)] for c, v in sorted(by_cat.items())},
            "supervised_tokens_by_category": {c: [v, round(v / st, 3)] for c, v in sorted(tok_cat.items())},
            "format": dict(collections.Counter(r["format"] for r in rows)),
            "first_action_call": sum(r["n_calls"] > 0 for r in rows), "no_call": sum(r["n_calls"] == 0 for r in rows),
            "supervised_call_tokens": sum(r.get("sup_call_tokens", 0) for r in rows),
            "supervised_answer_tokens": sum(r.get("sup_answer_tokens", 0) for r in rows),
            "after_tool_response_actions": dict(acts), "mean_tokens": round(sum(r["n_tokens"] for r in rows) / len(rows), 1),
            "max_tokens": max(r["n_tokens"] for r in rows)}
    (ROOT / "data/manifests/derived/p4f_data.json").write_text(json.dumps(man, indent=2) + "\n")
    print(json.dumps({k: v for k, v in man.items() if k != "mixtures"}, indent=1))
    for k, v in man["mixtures"].items():
        print(k, json.dumps({x: v[x] for x in v if x != "content_sha256"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
