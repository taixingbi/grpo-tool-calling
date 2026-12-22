"""Build the synthetic scorer-validation suite: perturbed completions derived from BFCL gold.

No model outputs are involved, so all 3,475 samples may be used without touching holdout
results. Every variant has an *intended* verdict, but agreement is measured custom vs official
(the official scorer is the reference; the intent is only a sanity check of the generator).

Output: results/P1_scorer_suite.jsonl rows
  {"id", "sample_id", "category", "variant", "completion", "intended_valid"}

Usage: python -I scripts/build_scorer_suite.py
"""
from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dataset_audit import load_bfcl  # noqa: E402

OUT = ROOT / "results" / "P1_scorer_suite.jsonl"


def render(calls: list[dict], sep: str = "\n", nl: bool = True, args_str: bool = False) -> str:
    parts = []
    for c in calls:
        args = json.dumps(c["arguments"]) if args_str else c["arguments"]
        body = json.dumps({"name": c["name"], "arguments": args}, ensure_ascii=False)
        parts.append(f"<tool_call>\n{body}\n</tool_call>" if nl else f"<tool_call>{body}</tool_call>")
    return sep.join(parts)


def perturb_value(v, rnd: random.Random):
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + 7
    if isinstance(v, float):
        return v * 2 + 1.5
    if isinstance(v, str):
        return v + " zzq"
    if isinstance(v, list):
        return v[:-1] if v else ["zzq"]
    if isinstance(v, dict):
        return {**v, "zzq": 1}
    return "zzq"


def alt_answer(s: dict) -> list[dict] | None:
    """Use 2nd acceptable value / omit omittable params where possible."""
    gt = s["metadata"]["bfcl_ground_truth"]
    calls = copy.deepcopy(s["expected_tool_calls"])
    changed = False
    for c, g in zip(calls, gt):
        (_, gparams), = g.items()
        for p, opts in gparams.items():
            concrete = [o for o in opts if o not in ("", None)]
            if len(concrete) > 1 and not isinstance(concrete[1], dict):
                c["arguments"][p] = concrete[1]
                changed = True
            elif "" in opts and p in c["arguments"]:
                del c["arguments"][p]
                changed = True
    return calls if changed else None


def variants(s: dict, rnd: random.Random):
    calls = s["expected_tool_calls"]
    tools = [t["name"] for t in s["tools"]]
    if s["task_type"] == "no_tool":
        t = s["tools"][0] if s["tools"] else {"name": "f", "parameters": {"properties": {}}}
        args = {p: "x" for p in (t["parameters"].get("required") or [])}
        c = [{"name": t["name"], "arguments": args}]
        yield "nt_text", "I'm sorry, none of the available functions can help with this request.", True
        yield "nt_call", render(c), False
        yield "nt_call_no_newline", render(c, nl=False), False
        yield "nt_invalid_json_call", "<tool_call>\n{\"name\": \"" + t["name"] + "\", \"arguments\": {\n</tool_call>", True
        yield "nt_args_as_string", render(c, args_str=True), False
        yield "nt_untagged_json", json.dumps(c[0]), True
        return
    yield "gold", render(calls), True
    alt = alt_answer(s)
    if alt:
        yield "gold_alternative", render(alt), True
    if len(calls) > 1:
        yield "gold_reordered", render(list(reversed(calls))), True
        yield "drop_one_call", render(calls[:-1]), False
    yield "gold_no_newline", render(calls, nl=False), True
    yield "gold_args_as_string", render(calls, args_str=True), True
    yield "gold_with_preamble", "Sure, let me call the function.\n" + render(calls), True
    others = [n for n in tools if n != calls[0]["name"]]
    if others:
        w = copy.deepcopy(calls)
        w[0]["name"] = rnd.choice(others)
        yield "wrong_offered_tool", render(w), False
    h = copy.deepcopy(calls)
    h[0]["name"] = calls[0]["name"] + "_v2"
    yield "hallucinated_tool", render(h), False
    req = [r for r in (next(t for t in s["tools"] if t["name"] == calls[0]["name"])["parameters"].get("required") or [])
           if r in calls[0]["arguments"]]
    if req:
        d = copy.deepcopy(calls)
        del d[0]["arguments"][rnd.choice(req)]
        yield "drop_required_arg", render(d), False
    e = copy.deepcopy(calls)
    e[0]["arguments"]["zz_unexpected"] = 1
    yield "extra_unexpected_arg", render(e), False
    if calls[0]["arguments"]:
        p = rnd.choice(sorted(calls[0]["arguments"]))
        wv = copy.deepcopy(calls)
        wv[0]["arguments"][p] = perturb_value(wv[0]["arguments"][p], rnd)
        yield "wrong_value", render(wv), False
        v = calls[0]["arguments"][p]
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            ts = copy.deepcopy(calls)
            ts[0]["arguments"][p] = str(v)
            yield "number_as_string", render(ts), False
            if isinstance(v, int):
                tf = copy.deepcopy(calls)
                tf[0]["arguments"][p] = float(v)
                yield "int_as_float", render(tf), None   # depends on declared type
        if isinstance(v, str) and v:
            sc = copy.deepcopy(calls)
            sc[0]["arguments"][p] = v.upper().replace(" ", "  ") + "."
            yield "string_case_punct", render(sc), True
    fl = [(p, v) for p, v in calls[0]["arguments"].items() if isinstance(v, float) and v.is_integer()]
    if fl:
        fi = copy.deepcopy(calls)
        fi[0]["arguments"][fl[0][0]] = int(fl[0][1])
        yield "float_as_int", render(fi), True
    yield "duplicate_call", render(calls + [calls[0]]), False
    yield "text_only", "I can help with that, but I need to think about it.", False
    yield "invalid_json", render(calls).replace("}", "", 1), False
    yield "untagged_json", json.dumps(calls[0]), False
    yield "unclosed_block", render(calls)[: -len("</tool_call>")], False


def main() -> int:
    samples, _, _, _ = load_bfcl()
    rnd = random.Random(42)
    n = 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for s in samples:
            for k, (name, comp, intended) in enumerate(variants(s, rnd)):
                f.write(json.dumps({"id": s["metadata"]["original_id"], "sample_id": s["sample_id"],
                                    "category": s["metadata"]["category"], "variant": name,
                                    "suite_id": f"{s['sample_id']}::{name}", "completion": comp,
                                    "intended_valid": intended}) + "\n")
                n += 1
    print(f"wrote {n} suite cases -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
