"""General-capability regression suite (evaluation only; never training data).

build : seeded samples -> data/processed/p3/general_prompts.jsonl (+ manifest entry)
          gsm8k      200  arithmetic word problems (MIT)               score: last number == gold
          nq_open    200  short factual QA (CC BY-SA 3.0)               score: normalized alias contained
          ifeval     150  verifiable instructions, 21 types (Apache-2)  score: strict prompt-level
          tools_nq   100  NQ questions WITH the 15 environment tools    score: no tool call AND correct
          tools_gsm   50  GSM8K WITH the tools                          score: correct (tool calls reported)
score : python scripts/p3_general_suite.py score BASE.jsonl E2.jsonl --out results/P3_general_capability.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "data/processed/p3/general_prompts.jsonl"
GSM_INSTR = "\nSolve the problem step by step, then write the final answer as a number on the last line in the form '#### <number>'."
NQ_INSTR = "Answer the question with a short phrase only, no explanation.\nQuestion: {q}?"


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def build() -> int:
    import pandas as pd
    from transformers import AutoTokenizer

    from src.environment.rollout import SYSTEM_PROMPT
    from src.environment.tools import TOOLS
    from src.evaluation.ifeval_lite import supported
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    tools = [t.definition() for t in TOOLS.values()]
    rng = random.Random(3201)
    gsm = pd.read_parquet(ROOT / "data/raw/gsm8k/main/test-00000-of-00001.parquet").to_dict("records")
    nq = pd.read_parquet(ROOT / "data/raw/nq_open/nq_open/validation-00000-of-00001.parquet").to_dict("records")
    ife = [json.loads(l) for l in open(ROOT / "data/raw/ifeval/ifeval_input_data.jsonl")]
    gi = rng.sample(range(len(gsm)), 250)
    ni = rng.sample(range(len(nq)), 300)
    ife_ok = [r for r in ife if supported(r)]
    fi = rng.sample(range(len(ife_ok)), 150)
    rows = []

    def add(suite, rid, msgs, gold, with_tools=False, max_tokens=1024, extra=None):
        p = tok.apply_chat_template(msgs, tools=tools if with_tools else None, add_generation_prompt=True, tokenize=False)
        rows.append({"id": f"{suite}:{rid}", "suite": suite, "prompt": p, "prompt_sha256": h(p), "gold": gold,
                     "max_tokens": max_tokens, **(extra or {})})

    for k, i in enumerate(gi[:200]):
        add("gsm8k", i, [{"role": "user", "content": gsm[i]["question"] + GSM_INSTR}], gsm[i]["answer"].split("####")[-1].strip())
    for k, i in enumerate(gi[200:250]):
        add("tools_gsm", i, [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": gsm[i]["question"] + GSM_INSTR}],
            gsm[i]["answer"].split("####")[-1].strip(), with_tools=True)
    for i in ni[:200]:
        add("nq_open", i, [{"role": "user", "content": NQ_INSTR.format(q=nq[i]["question"])}], list(nq[i]["answer"]), max_tokens=64)
    for i in ni[200:300]:
        add("tools_nq", i, [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": NQ_INSTR.format(q=nq[i]["question"])}],
            list(nq[i]["answer"]), with_tools=True, max_tokens=128)
    for i in fi:
        r = ife_ok[i]
        add("ifeval", r["key"], [{"role": "user", "content": r["prompt"]}], None, max_tokens=1536,
            extra={"instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"], "raw_prompt": r["prompt"]})
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    man_p = ROOT / "data/manifests/derived/p3_general_suite.json"
    man = {"file": str(OUT.relative_to(ROOT)), "sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(), "seed": 3201,
           "counts": {s: sum(r["suite"] == s for r in rows) for s in sorted({r["suite"] for r in rows})},
           "ifeval_supported_prompts": len(ife_ok), "ifeval_total_prompts": len(ife),
           "sources": ["data/manifests/gsm8k.json", "data/manifests/nq_open.json", "data/manifests/ifeval.json"],
           "use": "evaluation only; never training data"}
    man_p.write_text(json.dumps(man, indent=2) + "\n")
    print(man)
    return 0


# ------------------------------------------------------------------ scoring
def _norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _num(s):
    try:
        return float(s.replace(",", "").replace("$", "").rstrip("."))
    except ValueError:
        return None


def score_row(r, completion):
    from src.evaluation.ifeval_lite import score as ife_score
    from src.evaluation.parser import parse_tool_calls
    tc = parse_tool_calls(completion).n_blocks > 0
    s = r["suite"]
    out = {"tool_call": tc}
    if s in ("gsm8k", "tools_gsm"):
        gold = _num(r["gold"])
        nums = re.findall(r"-?\$?\d[\d,]*\.?\d*", completion)
        last = _num(nums[-1]) if nums else None
        strict = re.findall(r"####\s*(-?\$?\d[\d,]*\.?\d*)", completion)
        out["correct"] = (not tc) and last is not None and gold is not None and abs(last - gold) < 1e-6
        out["strict_correct"] = (not tc) and bool(strict) and _num(strict[-1]) is not None and abs(_num(strict[-1]) - gold) < 1e-6
    elif s in ("nq_open", "tools_nq"):
        resp = _norm(completion)
        first = _norm(completion.strip().split("\n")[0]) if completion.strip() else ""
        out["correct"] = (not tc) and any(_norm(a) and _norm(a) in resp for a in r["gold"])
        out["em"] = (not tc) and any(_norm(a) == first for a in r["gold"])
    else:
        sc = ife_score({"instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"], "prompt": r["raw_prompt"]}, completion)
        out["correct"] = sc["prompt_strict"]
        out["instr"] = sc["instructions"]
    return out


def score(paths, out):
    import math

    from scripts.p2_evaluate import mcnemar_exact
    prompts = {r["id"]: r for r in map(json.loads, open(OUT))}
    res = {}
    per = {}
    for name, p in paths.items():
        rows = {r["id"]: r for r in map(json.loads, open(p))}
        assert set(rows) == set(prompts), f"{name}: incomplete outputs"
        per[name] = {i: score_row(prompts[i], rows[i]["completion"]) for i in prompts}
    names = list(paths)
    suites = sorted({r["suite"] for r in prompts.values()})
    for s in suites:
        ids = [i for i, r in prompts.items() if r["suite"] == s]
        res[s] = {"n": len(ids)}
        for m in names:
            acc = sum(per[m][i]["correct"] for i in ids) / len(ids)
            se = math.sqrt(acc * (1 - acc) / len(ids))
            res[s][m] = {"accuracy": round(acc, 4), "ci95": [round(acc - 1.96 * se, 4), round(acc + 1.96 * se, 4)],
                         "tool_call_rate": round(sum(per[m][i]["tool_call"] for i in ids) / len(ids), 4)}
            if s in ("gsm8k", "tools_gsm"):
                res[s][m]["strict_accuracy"] = round(sum(per[m][i]["strict_correct"] for i in ids) / len(ids), 4)
            if s in ("nq_open", "tools_nq"):
                res[s][m]["exact_match"] = round(sum(per[m][i]["em"] for i in ids) / len(ids), 4)
            if s == "ifeval":
                flat = [x for i in ids for x in per[m][i]["instr"]]
                res[s][m]["instruction_level"] = round(sum(flat) / len(flat), 4)
        if len(names) == 2:
            a, b = names
            fixed = sum(not per[a][i]["correct"] and per[b][i]["correct"] for i in ids)
            broken = sum(per[a][i]["correct"] and not per[b][i]["correct"] for i in ids)
            res[s]["paired"] = {"delta_pp": round(100 * (res[s][b]["accuracy"] - res[s][a]["accuracy"]), 2),
                                "fixed": fixed, "broken": broken, "mcnemar_p": mcnemar_exact(fixed, broken)}
    Path(out).write_text(json.dumps({"models": paths, "suites": res}, indent=2) + "\n")
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sc = sub.add_parser("score")
    sc.add_argument("pairs", nargs="+", help="NAME=path.jsonl")
    sc.add_argument("--out", default="results/P3_general_capability.json")
    a = ap.parse_args()
    if a.cmd == "build":
        return build()
    score(dict(p.split("=", 1) for p in a.pairs), a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
