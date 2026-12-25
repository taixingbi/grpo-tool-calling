"""Paper 1 / PT-R1 (D-078): audit of the opened test split and of the first-cycle arms on it (CPU, descriptive).

  python paper1-post-training/eval/pt_r1_audit.py        # -> results/PT_R1_audit.json
The test split was analysed once (D-076); this audit re-reads those sealed outputs (sha256 verified against the freeze)
and breaks accuracy down by the pt_r_subsets.py tags. Nothing here selects anything. The confirm split is described by
its labels only (no model output is read).
  1. class distributions (track x label x NO_CALL provenance x K x source) for test and confirm
  2. unseen-tool accuracy: all / excluding the 184 functional aliases / by functionality tier (alias, near, novel)
  3. NO_CALL accuracy by provenance (dataset irrelevance vs checked gold removal)
  4. lexical shortcut: per-item BM25 router accuracy; arm accuracy where BM25 is right vs wrong (keyword dependence)
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-post-training/eval"))
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
import pt_r_subsets as S  # noqa: E402
from routing import evalx as X  # noqa: E402

W = ROOT / "results/pt_runs/w1/sealed"
S7 = ROOT / "results/pt_runs/shared7b/sealed"
ARMS = {"A_base": W / "base_test.base.R_name.test.jsonl", "B_sft": W / "final_test.sftsel.R_name.test.jsonl",
        "C_grpo": W / "final_test.gC150.R_name.test.jsonl", "D_sft_grpo": W / "final_test.gD050.R_name.test.jsonl",
        "Cx_grpo300": W / "ext_test.gC300.R_name.test.jsonl", "D2_filtered": W / "ext_test.gD2050.R_name.test.jsonl",
        "ref_7b": S7 / "ref7b_test.Qwen2.5-7B-Instruct.R_name.test.jsonl"}


def acc(rows, ids):
    ids = list(ids)
    k = sum(X.correct(X.outcome_x(rows[i]["pred"], ITEMS[i])) for i in ids)
    return {"n": len(ids), "acc": round(k / len(ids), 4) if ids else None, "ci95": X.wilson(k, len(ids)) if ids else None}


def main() -> int:
    global ITEMS
    F = json.loads((ROOT / "results/PT_protocol_freeze.json").read_text())
    for p in ARMS.values():
        reg = F["sealed"] if p.parent == W else F["sealed_7b"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == reg[p.name]["sha256"], p.name
    ITEMS = {e["id"]: e for e in map(json.loads, open(S.PT / "test.jsonl"))}
    T = S.tags_for("test")
    out = {"decision": "D-078", "note": "descriptive audit of the opened test split; no selection", "distributions": {}}
    for sp, tags in (("test", T), ("confirm", S.tags_for("confirm"))):
        out["distributions"][sp] = {
            "track_label": dict(sorted(Counter(f"{t['track']}:{t['label']}" for t in tags.values()).items())),
            "nocall_kind": dict(sorted(Counter(f"{t['track']}:{t['nocall_kind']}" for t in tags.values() if t["label"] == "no_call").items())),
            "unseen_func_tier": dict(Counter(t["func_tier"] for t in tags.values() if t["track"] == "unseen_tool")),
            "unseen_name_similar": sum(bool(t.get("name_similar")) for t in tags.values() if t["track"] == "unseen_tool"),
            "k": dict(sorted(Counter(t["k"] for t in tags.values()).items())),
            "lexical_router_acc_tool_items": {tr: round(sum(t["lex_agrees"] for t in tags.values() if t["track"] == tr and t["label"] == "tool") /
                                                        max(1, sum(t["track"] == tr and t["label"] == "tool" for t in tags.values())), 4)
                                              for tr in ("seen_tool", "unseen_tool", "family", "hard")},
            **({"region": dict(sorted(Counter(f"{t['track']}:{t['region']}" for t in tags.values()).items()))} if sp == "confirm" else {})}
    arms = {}
    for name, p in ARMS.items():
        rows = {r["id"]: r for r in map(json.loads, open(p))}
        ids = lambda f: [i for i in ITEMS if f(T[i])]  # noqa: E731
        d = {"unseen_all": acc(rows, ids(lambda t: t["track"] == "unseen_tool")),
             "unseen_excl_alias": acc(rows, ids(lambda t: t["track"] == "unseen_tool" and t["func_tier"] != "alias")),
             "unseen_alias_only": acc(rows, ids(lambda t: t["track"] == "unseen_tool" and t["func_tier"] == "alias"))}
        for tier in ("alias", "near", "novel"):
            d[f"unseen_tier_{tier}"] = acc(rows, ids(lambda t, tier=tier: t["track"] == "unseen_tool" and t["func_tier"] == tier))
        for k in ("irrelevant", "gold_removed"):
            d[f"nocall_{k}"] = acc(rows, ids(lambda t, k=k: t["track"] == "nocall" and t["nocall_kind"] == k))
        for tr in ("seen_tool", "unseen_tool", "hard"):
            d[f"{tr}_lex_right"] = acc(rows, ids(lambda t, tr=tr: t["track"] == tr and t["label"] == "tool" and t["lex_agrees"]))
            d[f"{tr}_lex_wrong"] = acc(rows, ids(lambda t, tr=tr: t["track"] == tr and t["label"] == "tool" and not t["lex_agrees"]))
        d["tool_items_lex_wrong_all_tracks"] = acc(rows, ids(lambda t: t["label"] == "tool" and t["track"] in ("seen_tool", "unseen_tool", "hard", "family") and not t["lex_agrees"]))
        arms[name] = d
    out["arms_on_test"] = arms
    (ROOT / "results/PT_R1_audit.json").write_text(json.dumps(out, indent=1) + "\n")
    for n, d in arms.items():
        print(f"{n:12s} unseen {d['unseen_all']['acc']} excl-alias {d['unseen_excl_alias']['acc']} novel {d['unseen_tier_novel']['acc']} "
              f"nc-irr {d['nocall_irrelevant']['acc']} nc-rem {d['nocall_gold_removed']['acc']} lexwrong {d['tool_items_lex_wrong_all_tracks']['acc']} (n={d['tool_items_lex_wrong_all_tracks']['n']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
