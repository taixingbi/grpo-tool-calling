"""Phase 4-H P4H-C: evaluation-independence audit (CPU), run BEFORE any P4-H training.

  python scripts/p4h_audit.py
Compares the new P4-H dev (orders domain) and confirm (support domain) sets with every earlier training,
development, holdout and confirmation corpus, with the P4-G sets, and with the P4-H training demonstrations, on
exact prompt overlap, near-duplicates (word 3-gram Jaccard >= 0.6), shared skeletons (entity-normalised
templates), tool-schema overlap and world-fixture overlap (identifiers, emails). Measures from p4g_audit.
Output: results/P4H_independence_audit.json (aggregate counts only).
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.p4g_audit import bfcl_prompts, compare, p2_prompts, sft_prompts, task_prompts  # noqa: E402
from src.environment.p4h_tools import DOMAINS, domain_tool_names  # noqa: E402

IDS = re.compile(r"\b(?:ORD-\d{6}|TCK-\d{5}|EXP-\d{5}|C-\d{5}|U\d{6}|E-\d{4})\b")
EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b")


def fixture_entities(path):
    ids, emails = set(), set()
    for l in open(path):
        t = json.loads(l)
        tab = t["hidden"]["injections"].get("p4h") or {}
        ids |= set(tab.get("records", {})) | set(tab.get("people", {}))
        emails |= {p["email"] for p in tab.get("people", {}).values()}
    return ids, emails


def main() -> int:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    P3 = ROOT / "data/processed/p3/tasks_full.jsonl"
    corpora = {
        "P2_sft_xlam_train": p2_prompts(ROOT / "data/processed/p2/xlam.train.jsonl"),
        "P2_sft_when2call_train": p2_prompts(ROOT / "data/processed/p2/when2call.train.jsonl"),
        "P2_sft_glaive_notool_train": p2_prompts(ROOT / "data/processed/p2/glaive_notool.train.jsonl"),
        "BFCL_st_prompts": bfcl_prompts(ROOT / "data/processed/p1_prompts_native.jsonl"),
        "P3_train": task_prompts(P3, {"train"}), "P3_dev": task_prompts(P3, {"dev"}),
        "P3_holdouts": task_prompts(P3, {"holdout_id", "holdout_unseen_family", "holdout_unseen_tool"}),
        "P4_execsft_train": sft_prompts(ROOT / "data/processed/p4/execsft_train.jsonl.gz", tok),
        "P4E_mix20w_train": sft_prompts(ROOT / "data/processed/p4e/mix20w_train.jsonl.gz", tok),
        "P4E_confirm": task_prompts(ROOT / "data/processed/p4e/confirm_tasks.jsonl"),
        "P4F_T3_train": sft_prompts(ROOT / "data/processed/p4f/T3_train.jsonl.gz", tok),
        "P4F_confirm": task_prompts(ROOT / "data/processed/p4f/confirm_tasks.jsonl"),
        "P4F_gsm_tools": task_prompts(ROOT / "data/processed/p4f/gsm_tools_tasks.jsonl"),
        "P4G_dev": task_prompts(ROOT / "data/processed/p4g/dev_tasks.jsonl"),
        "P4G_confirm": task_prompts(ROOT / "data/processed/p4g/confirm_tasks.jsonl"),
        "P4H_H1_train": sft_prompts(ROOT / "data/processed/p4h/H1_train.jsonl.gz", tok),
        "P4H_H2_train": sft_prompts(ROOT / "data/processed/p4h/H2_train.jsonl.gz", tok),
    }
    new = {"P4H_dev": task_prompts(ROOT / "data/processed/p4h/dev_tasks.jsonl"),
           "P4H_confirm": task_prompts(ROOT / "data/processed/p4h/confirm_tasks.jsonl")}
    cache: dict = {}
    out = {"corpus_sizes": {k: len(v) for k, v in {**corpora, **new}.items()}, "new_vs_old": {}, "dev_vs_confirm": None,
           "tool_overlap": {}, "fixture_overlap": {}, "shared_generation_patterns": [], "independence_verdict": {}}
    for nk, nv in new.items():
        out["new_vs_old"][nk] = {ok: compare(nv, ov, cache) for ok, ov in corpora.items()}
    out["dev_vs_confirm"] = compare(new["P4H_confirm"], new["P4H_dev"], cache)
    # tools: what every earlier training corpus supervised vs what the new sets exercise / show
    train_sets = ["P3_train", "P4_execsft_train", "P4E_mix20w_train", "P4F_T3_train", "P4H_H2_train"]
    trained = set().union(*[o["tools"] for k in train_sets for o in corpora[k]])
    for nk, dom in (("P4H_dev", "orders"), ("P4H_confirm", "support")):
        used = set().union(*[p["tools"] for p in new[nk]])
        out["tool_overlap"][nk] = {"domain": dom, "domain_tools": domain_tool_names(dom), "tools_exercised": sorted(used),
                                   "also_supervised_in_any_training": sorted(used & trained),
                                   "never_supervised": sorted(used - trained),
                                   "domain_tools_supervised_anywhere": sorted(set(domain_tool_names(dom)) & trained)}
    out["tool_overlap"]["P4H_training_domain_tools"] = domain_tool_names("expenses")
    out["tool_overlap"]["argument_names_shared_dev_confirm"] = sorted(
        {v for k, v in DOMAINS["orders"].items() if k.endswith("_arg") or k in ("w_time", "w_tz", "w_qty", "rec_id", "person_id")} &
        {v for k, v in DOMAINS["support"].items() if k.endswith("_arg") or k in ("w_time", "w_tz", "w_qty", "rec_id", "person_id")})
    tr_ids, tr_em = set(), set()
    for l in gzip.open(ROOT / "data/processed/p4h/H1_train.jsonl.gz", "rt"):
        txt = tok.decode(json.loads(l)["input_ids"])
        tr_ids |= set(IDS.findall(txt))
        tr_em |= set(EMAIL.findall(txt))
    dev_ids, dev_em = fixture_entities(ROOT / "data/processed/p4h/dev_tasks.jsonl")
    con_ids, con_em = fixture_entities(ROOT / "data/processed/p4h/confirm_tasks.jsonl")
    out["fixture_overlap"] = {"train_ids_in_dev": len(tr_ids & dev_ids), "train_ids_in_confirm": len(tr_ids & con_ids),
                              "dev_ids_in_confirm": len(dev_ids & con_ids), "train_emails_in_dev": len(tr_em & dev_em),
                              "train_emails_in_confirm": len(tr_em & con_em), "dev_emails_in_confirm": len(dev_em & con_em),
                              "n_dev_ids": len(dev_ids), "n_confirm_ids": len(con_ids), "n_train_ids_seen": len(tr_ids),
                              "note": "person names are drawn from one shared first x last pool (400 combinations) in all three "
                                      "domains; e-mail domains differ, so identical names give distinct e-mails"}
    out["shared_generation_patterns"] = [
        "ONE family logic (src/environment/p4h_families.py, H01-H16) generates training, dev and confirm tasks: the same "
        "decision structures (lookup, dependent lookup + sort, date-range count, period aggregate, top-k, page 2, "
        "time-zone write, unit-converted write, clarification, obtain-then-write, filter omission, read-not-write, "
        "no-tool, transient retry, permanent failure, email-to-record) appear in all three domains. Dev and confirm "
        "test transfer of the TRAINED SKILL TYPES to unseen tools / argument names / units / wordings, not to unseen "
        "skill types.",
        "The three domains share a capability shape (person-by-email, get-by-id, search with filters/sort/page, "
        "aggregate over an inclusive date range, write with local time + time zone + quantity). Names, enums, defaults, "
        "id formats, units (minutes / kg / km) and fixtures differ.",
        "Same author and the same generic validator check types (answer_text, answer_number, evidence, decision, ...) as "
        "every earlier phase; the P4-H write check (p4h_write) and the semantic-argument metric are new code.",
        "Same synthetic base world (contacts, emails, services) and the same 15 original tools are present in every task; "
        "H16 uses search_email/get_email from that world.",
        "Same fixed clock (2026-03-11) and the same 13-zone time-zone list as earlier phases.",
        "P4-G sets were evaluated in Phase 4-G and are not reused as confirmation here.",
    ]
    ex = lambda nk: sum(v["exact"] for v in out["new_vs_old"][nk].values())  # noqa: E731
    nd = lambda nk: sum(v["near_dup_j60"] for v in out["new_vs_old"][nk].values())  # noqa: E731
    sk = lambda nk: sum(v["skeleton_shared"] for v in out["new_vs_old"][nk].values())  # noqa: E731
    out["independence_verdict"] = {
        nk: {"exact_total": ex(nk), "near_dup_total": nd(nk), "skeleton_total": sk(nk),
             "text_level": "independent" if ex(nk) == 0 and nd(nk) == 0 and sk(nk) == 0 else "overlap",
             "task_logic": "shared with training (same family logic, different domain)",
             "environment": "same environment / author / validator types",
             "claim": "unseen tools, arguments, units, wordings and fixtures within the same environment; NOT cross-environment"}
        for nk in new}
    (ROOT / "results/P4H_independence_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    for nk in new:
        print(nk, out["independence_verdict"][nk])
        for ok, v in out["new_vs_old"][nk].items():
            if v["exact"] or v["near_dup_j60"] or v["skeleton_shared"]:
                print("   ", ok, v)
    print("dev_vs_confirm", out["dev_vs_confirm"])
    print("tools", json.dumps(out["tool_overlap"])[:900])
    print("fixtures", out["fixture_overlap"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
