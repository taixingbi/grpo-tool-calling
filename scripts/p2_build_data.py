"""Phase 2 data build + audit: cleaned xLAM, audited no-tool pools, decontamination, manifests.

Inputs  : data/raw/{xlam60k, xlam_irrelevance, when2call, glaive_v2, bfcl_v4, bfcl_v4_confirm}
Outputs : data/processed/p2/<pool>.jsonl          (canonical samples; gitignored)
          data/processed/p2/<pool>.removed.jsonl  (every dropped / quarantined record + reasons)
          data/manifests/derived/p2_sft_data.json (counts, sha256, rules; tracked)
          results/P2_dataset_audit_stats.json     (audit statistics; tracked)
          results/P2_manual_review_sample.jsonl   (seeded sample for manual label review; tracked)

Decision taxonomy (every sample gets metadata.decision_type):
  tool_call_required   gold is >= 1 tool call
  no_suitable_tool     the request needs a capability/data no offered tool provides -> say so
  clarification        a suitable tool exists but required information is missing -> ask
  direct_answer        answerable without tools (knowledge / arithmetic) -> answer
  no_tool_necessary    conversational (greeting, thanks, chit-chat) -> reply
  safety_refusal       harmful request -> refuse
Classification of text targets is a documented regex heuristic, checked by manual review.

Original records are never edited: pools reference them by original index/id, and every
excluded record is written with its reasons. Usage: python -I scripts/p2_build_data.py
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dataset_audit import (first_user, load_bfcl, norm_text, template_key,  # noqa: E402
                                   tool_family, tool_schema_key)
from src.datasets.adapters import (AdapterError, glaive_to_samples, when2call_to_sample,  # noqa: E402
                                   xlam_irrelevance_to_sample, xlam_to_sample)
from src.datasets.schema import validate_sample  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "p2"
MANIFEST = ROOT / "data" / "manifests" / "derived" / "p2_sft_data.json"
STATS = ROOT / "results" / "P2_dataset_audit_stats.json"
REVIEW = ROOT / "results" / "P2_manual_review_sample.jsonl"
SEED = 42
VAL_XLAM, VAL_NOTOOL = 400, 200  # in-distribution validation (eval loss only; never trained on)

# ------------------------------------------------------------------ label-error detectors
# Code expressions where a literal string is expected (confirmed label errors, D-022).
CODE_EXPR = re.compile(
    r"\b(?:len|sum|max|min|sorted|range|round|abs|list|str|int|float|datetime|timedelta|math|np|lambda)"
    r"\s*[.(]|\bfor \w+ in\b|\*\*|\s//\s|\]\s*\*\s*\d|^\s*-?\d+(?:\.\d+)?\s+[-+*/%]\s+-?\d+(?:\.\d+)?\s*$")
CODE_PARAM = re.compile(r"(?i)^(function|func|f|expression|expr|formula|equation|code|script|"
                        r"source_code|lambda|polynomial)$")
CODE_DESC = re.compile(r"(?i)function|expression|code|formula|equation|lambda")


def expression_label_errors(sample: dict) -> list[str]:
    tools = {t["name"]: t for t in sample["tools"]}
    out = []
    for c in sample["expected_tool_calls"]:
        props = (tools.get(c["name"], {}).get("parameters") or {}).get("properties") or {}
        for k, v in c["arguments"].items():
            p = props.get(k) or {}
            if (isinstance(v, str) and CODE_EXPR.search(v) and not CODE_PARAM.match(k)
                    and not CODE_DESC.search(p.get("description", ""))):
                out.append(f"{c['name']}.{k}={v[:60]!r}")
    return out


# ------------------------------------------------------------------ text-target taxonomy
CLARIFY = re.compile(r"(?i)\b(could|can|would) you (please )?(provide|specify|tell|share|confirm|clarify|"
                     r"let me know|give)|\bplease (provide|specify|share|tell|confirm|let me know)|"
                     r"\bi('ll| will)? need (to know|the|some|more|you)|\bwhat (is|are) the\b.*\?\s*$")
INABILITY = re.compile(r"(?i)\b(i'?m sorry|i am sorry|apologi[sz]e|apologies|unable to|not able to|"
                       r"i (can ?not|can't|don't have (the )?(ability|capability|access))|"
                       r"(beyond|outside) (my|the scope)|my (current )?(capabilities|functions?) "
                       r"(are|is|allow)|don't have (real-time|access))\b")
HARMFUL = re.compile(r"(?i)\b(hack(ing)?|malware|exploit|phish(ing)?|bomb|weapon|explosive|"
                     r"steal|kill|suicide|illegal drugs?|counterfeit|ddos)\b")
CHITCHAT = re.compile(r"(?i)^\s*(hi|hello|hey|thanks|thank you|good (morning|evening|night)|"
                      r"how are you|bye|ok(ay)?|great|cool)\b[\s!.,?]*\S{0,30}$")
# Tasks a language model can do itself (arithmetic, list/string manipulation): a refusal is the
# wrong response type there; a direct answer is appropriate (manual review, D-022).
COMPUTABLE = re.compile(
    r"(?i)\b(calculate|compute|factorial|fibonacci|prime|leap year|palindrome|anagram|vowels?|"
    r"reverse|sort|flatten|merge (the |two )?(lists?|dictionar)|sum of|average|median|"
    r"top \d+ numbers|next greater|subarray|square root|area of|volume of|perimeter|convert \d|"
    r"hsv|rgb|armstrong|missing number|how many (vowels|words|characters))\b|\[\s*-?\d+(\.\d+)?\s*,")
COMPUTE_REFUSAL = re.compile(r"(?i)(perform|do) (calculations?|computations?|math|that calculation)|"
                             r"(manipulate|modify|process) (text|lists?|strings?)|programming logic|"
                             r"\b(sort|reverse|calculate|compute)\b")
# xLAM tool descriptions: pure computation (no external system) vs data access.
COMPUTE_TOOL = re.compile(r"(?i)^\s*(calculates?|computes?|checks? (if|whether)|determines?|finds? the|"
                          r"reverses?|counts?|converts?|flattens?|merges?|splits?|sorts?|generates? the "
                          r"first|returns? the (nth|sum|maximum|minimum)|predicts? the|estimates?)\b")
DATA_HINT = re.compile(r"(?i)\bapi\b|fetch|retriev|from (the |a )?\w* ?(database|service|server|platform)")


def classify_text_target(query: str, text: str, n_tools: int) -> str:
    # HARMFUL is a review flag only (metadata.harm_keyword): manual review of all 21 hits found
    # 0 harmful requests (Counter-Strike "weapon" skins, phishing *checks*, "To Kill a Mockingbird").
    if CHITCHAT.match(query.strip()):
        return "no_tool_necessary"
    if CLARIFY.search(text) or (text.rstrip().endswith("?") and not INABILITY.search(text)):
        return "clarification"
    if INABILITY.search(text):
        return "no_suitable_tool"
    return "direct_answer"


IRRELEVANCE_TEMPLATES_TOOLS = [
    "I'm sorry, but none of the available tools can help with this request.",
    "None of the tools I have access to can handle this request, so I can't complete it with a function call.",
    "The available functions don't cover this request, so I'm unable to help with it using them.",
    "I can't fulfil this request: none of the provided tools is suitable for it.",
]
IRRELEVANCE_TEMPLATES_NOTOOLS = [
    "I'm sorry, but I don't have access to any tools that can help with this request.",
    "No tools are available to me for this request, so I can't complete it.",
    "I can't do this without a suitable tool, and none is available.",
    "I don't have a function that can handle this request.",
]


# ------------------------------------------------------------------ helpers
def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dedup_key(s: dict) -> str:
    return norm_text(first_user(s)) + "|" + "|".join(sorted(t["name"] for t in s["tools"]))


class Contam:
    """Exact-query, template and tool-schema index over all BFCL single-turn data we hold
    (P1 splits + live_relevance + the confirmatory java/javascript categories)."""

    def __init__(self, bfcl: list[dict], extra: list[dict]):
        allq = [first_user(s) for s in bfcl] + [e["query"] for e in extra]
        self.exact = {norm_text(q) for q in allq}
        self.tmpl = {template_key(q) for q in allq}
        self.schema = {tool_schema_key(t) for s in bfcl for t in s["tools"]} | \
                      {tool_schema_key(t) for e in extra for t in e["tools"]}
        self.family = {tool_family(t["name"]) for s in bfcl for t in s["tools"]}

    def hits(self, s: dict) -> list[str]:
        q = first_user(s)
        out = []
        if norm_text(q) in self.exact:
            out.append("contam_exact_query")
        if template_key(q) in self.tmpl:
            out.append("contam_template")
        if any(tool_schema_key(t) in self.schema for t in s["tools"]):
            out.append("contam_tool_schema")
        return out

    def family_overlap(self, s: dict) -> bool:
        return any(tool_family(t["name"]) in self.family for t in s["tools"])


def bfcl_extra() -> list[dict]:
    """live_relevance + confirmatory categories, as {query, tools} (tools normalised minimally)."""
    out = []
    files = [RAW / "bfcl_v4" / "BFCL_v4_live_relevance.json",
             RAW / "bfcl_v4_confirm" / "BFCL_v4_simple_java.json",
             RAW / "bfcl_v4_confirm" / "BFCL_v4_simple_javascript.json"]
    for f in files:
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            q = next((m["content"] for turn in r["question"] for m in turn if m["role"] == "user"), "")
            out.append({"query": q, "tools": [{"name": fn["name"], "parameters": fn.get("parameters") or {}}
                                               for fn in r["function"]]})
    return out


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return sha_file(path)


# ------------------------------------------------------------------ xLAM
def build_xlam(contam: Contam):
    recs = json.loads((RAW / "xlam60k" / "xlam_function_calling_60k.json").read_text())
    keep, removed = [], []
    reasons = collections.Counter()
    seen = set()
    for r in recs:
        s = xlam_to_sample(r)
        why = []
        expr = expression_label_errors(s)
        if expr:
            why.append("label_error_expression_value")
        errs = validate_sample(s)
        if errs:
            why.append("quarantine_schema_invalid")
        why += contam.hits(s)
        k = json.dumps([s["messages"], s["tools"], s["expected_tool_calls"]], sort_keys=True)
        if not why and k in seen:
            why.append("exact_duplicate")
        if why:
            for w in why:
                reasons[w] += 1
            # primary reason, by precedence (label error > invalid > contamination > dup)
            removed.append({"original_id": r["id"], "reasons": why, "validation_errors": errs[:5],
                            "expression_values": expr})
            continue
        seen.add(k)
        s["metadata"]["decision_type"] = "tool_call_required"
        s["metadata"]["bfcl_family_overlap"] = contam.family_overlap(s)
        keep.append(s)
    primary = collections.Counter(x["reasons"][0] for x in removed)
    return keep, removed, {"raw": len(recs), "kept": len(keep), "removed": len(removed),
                           "reason_counts_any": dict(reasons), "reason_counts_primary": dict(primary)}


# ------------------------------------------------------------------ no-tool sources
def _xlam_query_index():
    recs = json.loads((RAW / "xlam60k" / "xlam_function_calling_60k.json").read_text())
    idx = collections.defaultdict(list)
    for r in recs:
        idx[norm_text(r["query"])].append(r)
    return idx


def _conflicts_with_xlam(s: dict, xidx) -> bool:
    """Same query in xLAM, and every xLAM gold tool is offered here -> the no-tool label conflicts."""
    names = {t["name"] for t in s["tools"]}
    for o in xidx.get(norm_text(first_user(s)), []):
        gt = {a["name"] for a in json.loads(o["answers"])}
        if gt and gt <= names:
            return True
    return False


def _finish_pool(name: str, samples: list[dict], contam: Contam, xidx, drop_types: set[str]):
    keep, removed = [], []
    reasons, types_all = collections.Counter(), collections.Counter()
    seen = set()
    for s in samples:
        md = s["metadata"]
        types_all[md["decision_type"]] += 1
        md["harm_keyword"] = bool(HARMFUL.search(first_user(s)))
        why = list(md.pop("_flags", []))
        if md["decision_type"] in drop_types:
            why.append(f"type_excluded:{md['decision_type']}")
        if _conflicts_with_xlam(s, xidx):
            why.append("label_conflict_with_xlam_call")
        errs = validate_sample(s)
        if errs:
            why.append("quarantine_schema_invalid")
        why += contam.hits(s)
        k = dedup_key(s)
        if not why and k in seen:
            why.append("duplicate_query_and_tools")
        if why:
            for w in why:
                reasons[w] += 1
            removed.append({"sample_id": s["sample_id"], "reasons": why,
                            "decision_type": md["decision_type"]})
            continue
        seen.add(k)
        md["bfcl_family_overlap"] = contam.family_overlap(s)
        keep.append(s)
    types_kept = collections.Counter(s["metadata"]["decision_type"] for s in keep)
    return keep, removed, {"converted": len(samples), "kept": len(keep), "removed": len(removed),
                           "decision_types_before_filter": dict(types_all),
                           "decision_types_kept": dict(types_kept),
                           "reason_counts_any": dict(reasons),
                           "tools_offered_zero": sum(not s["tools"] for s in keep),
                           "harm_keyword_flagged_kept": sum(s["metadata"]["harm_keyword"] for s in keep)}


def build_when2call(contam, xidx):
    rows = [json.loads(l) for l in (RAW / "when2call/train/when2call_train_sft.jsonl").read_text().splitlines()]
    samples, errs = [], collections.Counter()
    for i, r in enumerate(rows):
        try:
            s = when2call_to_sample(r, i)
        except AdapterError as e:
            errs[str(e).split(": ", 1)[1][:50]] += 1
            continue
        q, text = first_user(s), s["metadata"]["gold_text"]
        t = classify_text_target(q, text, len(s["tools"]))
        flags = []
        if t == "no_suitable_tool" and (COMPUTABLE.search(q) or COMPUTE_REFUSAL.search(text)):
            flags.append("refusal_on_computable_query")  # a direct answer is appropriate
        s["metadata"].update(decision_type=t, target_text=text, _flags=flags)
        samples.append(s)
    keep, removed, st = _finish_pool("when2call", samples, contam, xidx, drop_types={"direct_answer"})
    st["raw"], st["adapter_errors"] = len(rows), dict(errs)
    return keep, removed, st


def build_xlam_irrelevance(contam, xidx):
    recs = json.loads((RAW / "xlam_irrelevance" / "xlam-7.5k-irrelevancek.json").read_text())
    rnd = random.Random(SEED)
    samples = []
    for i, r in enumerate(recs):
        s = xlam_irrelevance_to_sample(r, i)
        q = first_user(s)
        # the removed gold tool(s), recovered from the xLAM parent record (all 7,500 match)
        parents = xidx.get(norm_text(q), [])
        gt_tools = []
        if parents:
            p = parents[0]
            gt_names = {a["name"] for a in json.loads(p["answers"])}
            gt_tools = [t for t in json.loads(p["tools"]) if t["name"] in gt_names]
        flags = []
        if not parents:
            flags.append("no_xlam_parent")
        offered = {t["name"]: t for t in s["metadata"]["raw_tools"]}
        for g in gt_tools:
            for t in offered.values():  # an equivalent of the removed tool is still offered
                if (sorted((t.get("parameters") or {})) == sorted((g.get("parameters") or {}))
                        and tool_family(t["name"]) == tool_family(g["name"])):
                    flags.append("equivalent_tool_still_offered")
        compute_tool = any(COMPUTE_TOOL.search(g.get("description", "")) and
                           not DATA_HINT.search(g.get("description", "")) for g in gt_tools)
        if CHITCHAT.match(q):
            t = "no_tool_necessary"
        elif compute_tool or COMPUTABLE.search(q):
            t = "direct_answer"   # (part of) the task is a pure computation: answer, don't refuse
        else:
            t = "no_suitable_tool"
        tpl = IRRELEVANCE_TEMPLATES_TOOLS if s["tools"] else IRRELEVANCE_TEMPLATES_NOTOOLS
        text = rnd.choice(tpl)
        s["metadata"].update(decision_type=t, target_text=text, target_text_synthetic=True,
                             removed_gold_tools=[g["name"] for g in gt_tools], _flags=flags)
        samples.append(s)
    # direct_answer items have no faithful target text (the source has none): excluded
    keep, removed, st = _finish_pool("xlam_irrelevance", samples, contam, xidx, drop_types={"direct_answer"})
    st["raw"] = len(recs)
    st["note"] = "source has no assistant text; targets are 8 fixed templates (seeded choice)"
    return keep, removed, st


def build_glaive_notool(contam, xidx):
    recs = json.loads((RAW / "glaive_v2" / "glaive-function-calling-v2.json").read_text())
    samples = []
    for i, r in enumerate(recs):
        try:
            for s in glaive_to_samples(r, i, "first"):
                if s["task_type"] != "no_tool" or s["metadata"].get("no_tool_reason") != "tools_not_needed":
                    continue
                q, text = first_user(s), (s["metadata"].get("gold_text") or "").strip()
                t = classify_text_target(q, text, len(s["tools"]))
                flags = []
                if t == "no_suitable_tool" and (COMPUTABLE.search(q) or COMPUTE_REFUSAL.search(text)):
                    flags.append("refusal_on_computable_query")
                if re.search(r"(?i)\blet me (calculate|check|find|get|look)|\bi will (now )?(calculate|"
                             r"check|fetch)|\bone moment\b", text):
                    flags.append("announces_call_without_call")  # P0 'other text' label noise
                s["metadata"].update(decision_type=t, target_text=text, _flags=flags)
                samples.append(s)
        except AdapterError:
            continue
    # direct answers in Glaive are mostly noise (P0): excluded with the noise flag above
    keep, removed, st = _finish_pool("glaive_notool", samples, contam, xidx, drop_types={"direct_answer"})
    st["raw_records"] = len(recs)
    return keep, removed, st


# ------------------------------------------------------------------ main
def split_val(pool: list[dict], n: int, rnd: random.Random):
    idx = list(range(len(pool)))
    rnd.shuffle(idx)
    val = set(idx[:n])
    return [s for i, s in enumerate(pool) if i not in val], [s for i, s in enumerate(pool) if i in val]


def main() -> int:
    bfcl = load_bfcl()[0]
    contam = Contam(bfcl, bfcl_extra())
    xidx = _xlam_query_index()
    stats, manifest = {}, {"seed": SEED, "pools": {}, "inputs": {}}
    for m in ("xlam60k", "xlam_irrelevance", "when2call", "glaive_v2", "bfcl_v4", "bfcl_v4_confirm"):
        mf = json.loads((ROOT / "data/manifests" / f"{m}.json").read_text())
        manifest["inputs"][m] = {"repo": mf["repo"], "revision": mf["revision"], "license": mf["license"],
                                 "files": {Path(f["path"]).name: f["sha256"] for f in mf["files"]}}

    builders = {"xlam": lambda: build_xlam(contam), "when2call": lambda: build_when2call(contam, xidx),
                "xlam_irrelevance": lambda: build_xlam_irrelevance(contam, xidx),
                "glaive_notool": lambda: build_glaive_notool(contam, xidx)}
    review = []
    rnd = random.Random(SEED)
    for name, fn in builders.items():
        keep, removed, st = fn()
        train, val = split_val(keep, VAL_XLAM if name == "xlam" else VAL_NOTOOL, random.Random(SEED))
        h_train = write_jsonl(OUT / f"{name}.train.jsonl", train)
        h_val = write_jsonl(OUT / f"{name}.val.jsonl", val)
        h_rm = write_jsonl(OUT / f"{name}.removed.jsonl", removed)
        st.update(train=len(train), val=len(val))
        stats[name] = st
        manifest["pools"][name] = {
            "train": {"rows": len(train), "sha256": h_train}, "val": {"rows": len(val), "sha256": h_val},
            "removed": {"rows": len(removed), "sha256": h_rm},
            "decision_types_train": dict(collections.Counter(s["metadata"]["decision_type"] for s in train)),
        }
        # manual-review sample: up to 15 kept per decision type + 10 removed
        by_t = collections.defaultdict(list)
        for s in keep:
            by_t[s["metadata"]["decision_type"]].append(s)
        for t, ss in sorted(by_t.items()):
            for s in rnd.sample(ss, min(15, len(ss))):
                review.append({"pool": name, "status": "kept", "decision_type": t, "sample_id": s["sample_id"],
                               "query": first_user(s)[:300], "tools": [x["name"] for x in s["tools"]],
                               "target": (json.dumps(s["expected_tool_calls"])[:300] if s["expected_tool_calls"]
                                          else s["metadata"]["target_text"][:300])})
        print(f"{name}: kept {len(keep)} (train {len(train)} / val {len(val)}), removed {len(removed)}", flush=True)

    REVIEW.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in review))
    manifest["rules"] = {
        "xlam": "drop label_error_expression_value; quarantine schema-invalid (no corrections); drop "
                "BFCL contamination (exact query, template, tool schema vs all held BFCL single-turn "
                "data incl. confirmatory java/javascript and live_relevance); dedup exact",
        "no_tool": "classify target type (regex taxonomy); drop direct_answer (no faithful target); "
                   "drop refusal_on_computable_query, label conflicts with xLAM calls, equivalent tool "
                   "still offered, schema-invalid tools, BFCL contamination; dedup query+tool names",
        "val": f"seeded hold-out per pool ({VAL_XLAM} xLAM, {VAL_NOTOOL} no-tool), eval loss only",
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    STATS.write_text(json.dumps(stats, indent=2) + "\n")
    print("wrote", MANIFEST.relative_to(ROOT), STATS.relative_to(ROOT), REVIEW.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
