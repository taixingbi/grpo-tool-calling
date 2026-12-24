"""Phase 4-G P4G-C: dataset independence audit (CPU).

  python scripts/p4g_audit.py
Compares every earlier training / development / holdout / confirmation set with each other and with the new
P4-G dev and confirm sets on
  * exact prompt overlap (normalised text)
  * near-duplicate prompts (word 3-gram Jaccard >= 0.6 over the normalised text)
  * shared templates (identical "skeletons": numbers, quoted strings, ids, emails, dates and capitalised
    names replaced by placeholders, so two prompts that differ only in entities share a skeleton)
  * tool-schema overlap (tools exercised by oracle steps / supervised tool calls)
and lists shared task-generation patterns that text measures cannot see (reported qualitatively).
Output: results/P4G_independence_audit.json (aggregate counts only; no prompt text).
"""
from __future__ import annotations

import collections
import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

USER_RE = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)
CALL_RE = re.compile(r'<tool_call>\s*\{"name":\s*"([A-Za-z0-9_.]+)"')
PLAIN_PREFIX = "(Context: it is Wednesday, March 11, 2026, 09:00 America/New_York. I am Alex Morgan, alex.morgan@example.com.)\n"


def norm(s: str) -> str:
    s = s.replace(PLAIN_PREFIX, "")
    return re.sub(r"\s+", " ", s.lower()).strip()


MONTHS = r"(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)"
DAYS = r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)"


def skeleton(s: str) -> str:
    s = s.replace(PLAIN_PREFIX, "")
    s = re.sub(r"'[^']{1,80}'|\"[^\"]{1,80}\"", "Q", s)
    s = re.sub(r"\b[\w.+-]+@[\w.-]+\.\w+\b", "E", s)
    s = re.sub(r"\b[A-Za-z]{1,4}-\d{2,6}\b|\b[A-Z0-9]{8,}\b", "ID", s)
    s = re.sub(r"https?://\S+", "URL", s)
    s = re.sub(rf"\b{DAYS}\b", "D", s, flags=re.I)
    s = re.sub(rf"\b{MONTHS}\b", "M", s, flags=re.I)
    s = re.sub(r"\$?\d[\d,]*(\.\d+)?%?", "#", s)
    s = re.sub(r"\b(?:[A-Z][a-z]+)(?:\s+[A-Z][a-z&]+)*\b", "N", s)
    return re.sub(r"\s+", " ", s.lower()).strip()


def grams(s: str, n=3) -> set:
    w = re.findall(r"\w+", s)
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def task_prompts(path, splits=None):
    out = []
    for l in open(path):
        t = json.loads(l)
        if splits and t.get("split") not in splits:
            continue
        out.append({"text": t["prompt"], "tools": {s["tool"] for s in t["hidden"]["oracle"]["steps"]}, "family": t.get("family")})
    return out


def sft_prompts(path, tok):
    out = []
    for l in gzip.open(path, "rt"):
        r = json.loads(l)
        txt = tok.decode(r["input_ids"])
        users = USER_RE.findall(txt)
        if not users:
            continue
        out.append({"text": users[0], "tools": set(CALL_RE.findall(txt)), "family": r.get("family")})
    return out


def p2_prompts(path):
    out = []
    for l in open(path):
        r = json.loads(l)
        u = [m["content"] for m in r["messages"] if m["role"] == "user"]
        if u:
            out.append({"text": u[0], "tools": {c["name"] for c in r.get("expected_tool_calls") or []}, "family": None})
    return out


def bfcl_prompts(path):
    out = []
    for l in open(path):
        r = json.loads(l)
        u = USER_RE.findall(r["prompt"])
        if u:
            out.append({"text": u[0], "tools": set(), "family": r.get("category")})
    return out


def compare(new, old, idx_cache):
    """Counts of new prompts with an exact / skeleton / near-duplicate match in `old`."""
    if id(old) not in idx_cache:
        ex = {norm(o["text"]) for o in old}
        sk = {skeleton(o["text"]) for o in old}
        inv = collections.defaultdict(list)
        gs = []
        for k, o in enumerate(old):
            g = grams(norm(o["text"]))
            gs.append(g)
            for x in g:
                inv[x].append(k)
        idx_cache[id(old)] = (ex, sk, inv, gs)
    ex, sk, inv, gs = idx_cache[id(old)]
    n_ex = n_sk = n_nd = 0
    best = []
    for p in new:
        t = norm(p["text"])
        n_ex += t in ex
        n_sk += skeleton(p["text"]) in sk
        g = grams(t)
        cand = collections.Counter(k for x in g for k in inv.get(x, ())[:5000])
        j = 0.0
        for k, _ in cand.most_common(50):
            j = max(j, len(g & gs[k]) / max(1, len(g | gs[k])))
        best.append(j)
        n_nd += j >= 0.6
    best.sort()
    return {"n": len(new), "exact": n_ex, "skeleton_shared": n_sk, "near_dup_j60": n_nd,
            "max_jaccard_median": round(best[len(best) // 2], 3) if best else None,
            "max_jaccard_p95": round(best[int(len(best) * 0.95) - 1], 3) if best else None}


def main() -> int:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    P3 = ROOT / "data/processed/p3/tasks_full.jsonl"
    corpora = {
        "P2_sft_xlam_train": p2_prompts(ROOT / "data/processed/p2/xlam.train.jsonl"),
        "P2_sft_when2call_train": p2_prompts(ROOT / "data/processed/p2/when2call.train.jsonl"),
        "P2_sft_glaive_notool_train": p2_prompts(ROOT / "data/processed/p2/glaive_notool.train.jsonl"),
        "BFCL_st_prompts": bfcl_prompts(ROOT / "data/processed/p1_prompts_native.jsonl"),
        "P3_train": task_prompts(P3, {"train"}),
        "P3_dev": task_prompts(P3, {"dev"}),
        "P3_holdouts": task_prompts(P3, {"holdout_id", "holdout_unseen_family", "holdout_unseen_tool"}),
        "P4_execsft_train": sft_prompts(ROOT / "data/processed/p4/execsft_train.jsonl.gz", tok),
        "P4E_mix20w_train": sft_prompts(ROOT / "data/processed/p4e/mix20w_train.jsonl.gz", tok),
        "P4E_confirm": task_prompts(ROOT / "data/processed/p4e/confirm_tasks.jsonl"),
        "P4F_T3_train": sft_prompts(ROOT / "data/processed/p4f/T3_train.jsonl.gz", tok),
        "P4F_confirm": task_prompts(ROOT / "data/processed/p4f/confirm_tasks.jsonl"),
        "P4F_gsm_tools": task_prompts(ROOT / "data/processed/p4f/gsm_tools_tasks.jsonl"),
    }
    new = {"P4G_dev": task_prompts(ROOT / "data/processed/p4g/dev_tasks.jsonl"),
           "P4G_confirm": task_prompts(ROOT / "data/processed/p4g/confirm_tasks.jsonl")}
    cache: dict = {}
    out = {"corpus_sizes": {k: len(v) for k, v in {**corpora, **new}.items()}, "new_vs_old": {}, "old_vs_old": {},
           "p4g_dev_vs_confirm": None, "tool_overlap": {}, "shared_generation_patterns": []}
    for nk, nv in new.items():
        out["new_vs_old"][nk] = {ok: compare(nv, ov, cache) for ok, ov in corpora.items()}
    out["p4g_dev_vs_confirm"] = compare(new["P4G_confirm"], new["P4G_dev"], cache)
    # earlier evaluation sets vs earlier training sets (the P4-F caveat, measured the same way)
    train_sets = ["P3_train", "P4_execsft_train", "P4E_mix20w_train", "P4F_T3_train"]
    for ek in ["P3_dev", "P3_holdouts", "P4E_confirm", "P4F_confirm"]:
        out["old_vs_old"][ek] = {tk: compare(corpora[ek], corpora[tk], cache) for tk in train_sets}
    out["old_vs_old"]["P4F_confirm_vs_P3_holdouts"] = compare(corpora["P4F_confirm"], corpora["P3_holdouts"], cache)
    out["old_vs_old"]["P4E_confirm_vs_P3_holdouts"] = compare(corpora["P4E_confirm"], corpora["P3_holdouts"], cache)
    trained_tools = set().union(*[o["tools"] for k in train_sets for o in corpora[k]])
    for nk, nv in new.items():
        used = set().union(*[p["tools"] for p in nv])
        out["tool_overlap"][nk] = {"tools_exercised": sorted(used), "also_in_training": sorted(used & trained_tools),
                                   "never_in_training": sorted(used - trained_tools)}
    out["shared_generation_patterns"] = [
        "Same synthetic world builder (contacts, services, incidents, metrics, logs) and the same 15 original tool schemas as P3-P4F.",
        "P09 conditional_metric uses the 'check status, branch on it' pattern of P3 C3 retrieve_then_update (different wording, metrics instead of a write).",
        "P10 write_then_report reuses update_incident note-writing (as P3 F3 t1) but asks for a value from the write's response.",
        "P11/P12 inject failures with the same mechanism (failure_plan, TEMPORARY_UNAVAILABLE / TIMEOUT / PERMANENT_FAILURE) and the same permanent-failure checks as P3 G1/G5/G6, applied to new tools.",
        "P07 missing_argument uses the same clarify validator (question + slot keyword) as P3 F2.",
        "P05/P06 use the same no-tool validators (answer text / inability regex) as P3 E1/E2.",
        "All P4-G templates were authored in this phase by the same author (the assistant) that authored the earlier families; independence of authorship is therefore not established.",
    ]
    (ROOT / "results/P4G_independence_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    for nk in new:
        print(nk, {k: (v["exact"], v["skeleton_shared"], v["near_dup_j60"], v["max_jaccard_p95"]) for k, v in out["new_vs_old"][nk].items()})
    print("dev_vs_confirm", out["p4g_dev_vs_confirm"])
    for ek, v in out["old_vs_old"].items():
        print(ek, v if "exact" in v else {k: (x["exact"], x["skeleton_shared"], x["near_dup_j60"]) for k, x in v.items()})
    print(out["tool_overlap"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
