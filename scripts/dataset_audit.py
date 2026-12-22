"""Phase 0 dataset audit: statistics, label validity, duplicates, contamination.

Reads data/raw/* (see scripts/download_data.py), writes results/P0_dataset_audit_stats.json.
Datasets that are not present locally (e.g. gated xLAM before access is granted) are
reported as `unavailable` rather than skipped silently.

Usage: python -I scripts/dataset_audit.py [--token-sample 2000]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.adapters import (AdapterError, BFCL_TASK_TYPE, bfcl_to_sample,  # noqa: E402
                                   glaive_to_samples, xlam_to_sample)
from src.datasets.schema import validate_sample  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "P0_dataset_audit_stats.json"

CATEGORY_KEYWORDS = {
    "finance": r"stock|price|currency|exchange|loan|mortgage|tax|invest|crypto|bank|interest|payment|discount|tip",
    "weather": r"weather|forecast|temperature|climate",
    "travel_location": r"flight|hotel|airport|travel|map|route|distance|location|geocod|restaurant",
    "media_entertainment": r"movie|music|song|artist|game|sport|video|news|book|podcast|tv",
    "math_science": r"calculat|area|volume|math|prime|factorial|fibonacci|equation|physics|chemistry|statistic|probab",
    "communication": r"email|message|sms|notification|contact|call",
    "productivity": r"calendar|event|meeting|reminder|todo|task|note|schedule|document",
    "health_food": r"bmi|health|calorie|recipe|nutrition|diet|fitness|medic",
    "text_data": r"translate|text|word|string|sentiment|password|qr|encode|random|generate|convert|search",
    "commerce": r"product|order|shop|cart|purchase|invoice|amazon|ecommerce",
    "devops_enterprise": r"log|metric|incident|service|server|database|deploy|api|ticket|status",
}


def norm_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\d+(\.\d+)?", "0", s)
    s = re.sub(r"[^a-z0 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def template_key(s: str) -> str:
    """Coarser key: also blank quoted strings and capitalised tokens (names/entities)."""
    s = re.sub(r"(['\"]).*?\1", " Q ", s)
    s = re.sub(r"\b[A-Z][a-zA-Z]+\b", "E", s)
    return norm_text(s)


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def first_user(sample: dict) -> str:
    return next(m["content"] for m in sample["messages"] if m["role"] == "user") or ""


def ngrams(s: str, n: int = 8) -> set[str]:
    w = norm_text(s).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def dist(xs):
    xs = list(xs)
    if not xs:
        return {}
    return {"mean": round(statistics.mean(xs), 3), "p50": pct(xs, .5), "p95": pct(xs, .95), "max": max(xs)}


def categorize(tool: dict) -> str:
    text = (tool["name"] + " " + tool.get("description", "")).lower().replace("_", " ")
    for cat, pat in CATEGORY_KEYWORDS.items():
        if re.search(pat, text):
            return cat
    return "other"


def arg_complexity(sample: dict) -> dict:
    n_args, nested, enum = [], 0, 0
    tools = {t["name"]: t for t in sample["tools"]}
    for c in sample["expected_tool_calls"]:
        n_args.append(len(c["arguments"]))
        if any(isinstance(v, (dict, list)) for v in c["arguments"].values()):
            nested += 1
        props = (tools.get(c["name"], {}).get("parameters") or {}).get("properties") or {}
        if isinstance(props, dict) and any(isinstance(p, dict) and "enum" in p for p in props.values()):
            enum += 1
    return {"n_args": n_args, "nested": nested, "enum": enum}


def summarize(name: str, samples: list[dict], adapter_errors: collections.Counter, n_raw: int) -> dict:
    tt = collections.Counter(s["task_type"] for s in samples)
    tool_names, tool_defs = collections.Counter(), set()
    cats = collections.Counter()
    tools_per, calls_per, args_per = [], [], []
    nested = enum = 0
    verr, invalid_ids = collections.Counter(), 0
    no_tool_reason = collections.Counter()
    exact, near, tmpl = collections.Counter(), collections.Counter(), collections.Counter()
    for s in samples:
        tools_per.append(len(s["tools"]))
        calls_per.append(len(s["expected_tool_calls"]))
        for t in s["tools"]:
            key = sha([t["name"], t.get("description", ""), t["parameters"]])
            if key not in tool_defs:
                tool_defs.add(key)
                cats[categorize(t)] += 1
            tool_names[t["name"]] += 1
        ac = arg_complexity(s)
        args_per += ac["n_args"]
        nested += ac["nested"]
        enum += ac["enum"]
        errs = validate_sample(s)
        if errs:
            invalid_ids += 1
            for e in errs:
                verr[re.sub(r"'[^']*'|\[[^\]]*\]|\d+", "X", e)[:90]] += 1
        if s["task_type"] == "no_tool":
            no_tool_reason[s["metadata"].get("no_tool_reason") or s["metadata"].get("category", "n/a")] += 1
        exact[sha([s["messages"], s["tools"], s["expected_tool_calls"]])] += 1
        near[norm_text(" ".join(m["content"] or "" for m in s["messages"] if m["role"] == "user"))] += 1
        tmpl[template_key(first_user(s))] += 1
    n = len(samples)
    dup_excess = lambda c: sum(v - 1 for v in c.values() if v > 1)  # noqa: E731
    return {
        "dataset": name, "status": "audited", "raw_records": n_raw, "samples": n,
        "adapter_errors": dict(adapter_errors.most_common()),
        "adapter_error_rate": round(sum(adapter_errors.values()) / max(1, n_raw), 4),
        "task_types": dict(tt),
        "no_tool_reasons": dict(no_tool_reason),
        "unique_tool_names": len(tool_names), "unique_tool_definitions": len(tool_defs),
        "tool_categories_by_definition": dict(cats.most_common()),
        "tools_per_sample": dist(tools_per), "calls_per_sample": dist(calls_per),
        "args_per_call": dist(args_per),
        "calls_with_nested_args_frac": round(nested / max(1, sum(calls_per)), 4),
        "calls_on_tools_with_enum_frac": round(enum / max(1, sum(calls_per)), 4),
        "invalid_label_samples": invalid_ids, "invalid_label_rate": round(invalid_ids / max(1, n), 4),
        "validation_errors": dict(verr.most_common(15)),
        "exact_duplicate_excess": dup_excess(exact),
        "near_duplicate_excess_user_text": dup_excess(near),
        "template_groups": len(tmpl), "largest_template_group": max(tmpl.values()) if tmpl else 0,
    }


def load_glaive(decision_points: str):
    path = RAW / "glaive_v2" / "glaive-function-calling-v2.json"
    if not path.exists():
        return None, None, 0
    recs = json.loads(path.read_text())
    samples, errs = [], collections.Counter()
    for i, r in enumerate(recs):
        try:
            samples.extend(glaive_to_samples(r, i, decision_points))
        except AdapterError as e:
            errs[re.sub(r":.*", "", str(e).split(": ", 1)[1])] += 1
    return samples, errs, len(recs)


def load_xlam():
    path = RAW / "xlam60k" / "xlam_function_calling_60k.json"
    if not path.exists():
        return None, None, 0
    recs = json.loads(path.read_text())
    samples, errs = [], collections.Counter()
    for r in recs:
        try:
            samples.append(xlam_to_sample(r))
        except AdapterError as e:
            errs[str(e).split(": ", 1)[1][:40]] += 1
    return samples, errs, len(recs)


def load_bfcl():
    base = RAW / "bfcl_v4"
    if not base.exists():
        return None, None, 0, {}
    samples, errs, n_raw, per_cat = [], collections.Counter(), 0, {}
    for cat in BFCL_TASK_TYPE:
        f = base / f"BFCL_v4_{cat}.json"
        recs = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        af = base / "possible_answer" / f"BFCL_v4_{cat}.json"
        answers = ({a["id"]: a for a in map(json.loads, af.read_text().splitlines()) if a}
                   if af.exists() else {})
        per_cat[cat] = len(recs)
        n_raw += len(recs)
        for r in recs:
            if BFCL_TASK_TYPE[cat] != "no_tool" and r["id"] not in answers:
                errs["missing ground truth"] += 1
                continue
            try:
                samples.append(bfcl_to_sample(r, answers.get(r["id"]), cat))
            except AdapterError as e:
                errs[str(e).split(": ", 1)[-1][:40]] += 1
    rel = base / "BFCL_v4_live_relevance.json"
    per_cat["live_relevance (not converted: no ground truth)"] = len(rel.read_text().splitlines()) if rel.exists() else 0
    return samples, errs, n_raw, per_cat


def token_lengths(samples: list[dict], k: int, seed: int = 0) -> dict:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(RAW / "qwen25_1p5b_tokenizer"))
    rnd = random.Random(seed)
    pick = rnd.sample(samples, min(k, len(samples)))
    lens = []
    for s in pick:
        msgs = list(s["messages"])
        if s["expected_tool_calls"]:
            msgs = msgs + [{"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": c} for c in s["expected_tool_calls"]]}]
        text = tok.apply_chat_template(
            msgs, tools=[{"type": "function", "function": t} for t in s["tools"]] or None,
            tokenize=False)
        lens.append(len(tok(text, add_special_tokens=False)["input_ids"]))
    d = dist(lens)
    d["n"] = len(lens)
    d["frac_over_2048"] = round(sum(x > 2048 for x in lens) / max(1, len(lens)), 4)
    d["frac_over_4096"] = round(sum(x > 4096 for x in lens) / max(1, len(lens)), 4)
    return d


def contamination(train: list[dict], evals: list[dict]) -> dict:
    train_exact = {norm_text(first_user(s)) for s in train}
    train_tmpl = {template_key(first_user(s)) for s in train}
    grams = set()
    for s in train:
        grams |= ngrams(first_user(s))
    tool_names = {t["name"] for s in train for t in s["tools"]}
    tool_defs = {sha([t["name"], t.get("description", "")]) for s in train for t in s["tools"]}
    hit_exact = hit_tmpl = hit_gram = 0
    eval_tools, eval_tool_defs = set(), set()
    for s in evals:
        q = first_user(s)
        hit_exact += norm_text(q) in train_exact
        hit_tmpl += template_key(q) in train_tmpl
        hit_gram += bool(ngrams(q) & grams)
        for t in s["tools"]:
            eval_tools.add(t["name"])
            eval_tool_defs.add(sha([t["name"], t.get("description", "")]))
    n = max(1, len(evals))
    return {
        "eval_samples": len(evals),
        "exact_query_match_frac": round(hit_exact / n, 4),
        "template_match_frac": round(hit_tmpl / n, 4),
        "any_8gram_overlap_frac": round(hit_gram / n, 4),
        "eval_tool_names_seen_in_train_frac": round(len(eval_tools & tool_names) / max(1, len(eval_tools)), 4),
        "eval_tool_name+desc_seen_in_train_frac": round(len(eval_tool_defs & tool_defs) / max(1, len(eval_tool_defs)), 4),
    }


def chat_template_check() -> dict:
    cfg = json.loads((RAW / "qwen25_1p5b_tokenizer" / "tokenizer_config.json").read_text())
    tpl = cfg.get("chat_template") or ""
    return {
        "has_chat_template": bool(tpl),
        "template_accepts_tools": "tools" in tpl,
        "emits_tool_call_tags": "<tool_call>" in tpl,
        "renders_tool_role": "tool_response" in tpl,
        "has_generation_markers": "{% generation %}" in tpl,
        "eos_token": cfg.get("eos_token"), "pad_token": cfg.get("pad_token"),
        "model_max_length": cfg.get("model_max_length"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--token-sample", type=int, default=2000)
    args = ap.parse_args()
    report: dict = {"datasets": {}, "contamination": {}}

    bfcl, berr, bn, per_cat = load_bfcl()
    if bfcl is not None:
        report["datasets"]["bfcl_v4"] = summarize("bfcl_v4", bfcl, berr, bn)
        report["datasets"]["bfcl_v4"]["per_category_raw"] = per_cat
        report["datasets"]["bfcl_v4"]["tokens"] = token_lengths(bfcl, args.token_sample)

    for label, loader in (("glaive_v2_first_decision", lambda: load_glaive("first")),
                          ("glaive_v2_all_decisions", lambda: load_glaive("all")),
                          ("xlam60k", load_xlam)):
        samples, errs, n_raw = loader()
        if samples is None:
            report["datasets"][label] = {"dataset": label, "status": "unavailable (not downloaded; gated?)"}
            continue
        report["datasets"][label] = summarize(label, samples, errs, n_raw)
        if label != "glaive_v2_all_decisions":
            report["datasets"][label]["tokens"] = token_lengths(samples, args.token_sample)
            if bfcl:
                report["contamination"][f"{label}_vs_bfcl_v4"] = contamination(samples, bfcl)
        print(f"audited {label}: {len(samples)} samples", flush=True)

    report["qwen25_chat_template"] = chat_template_check()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
