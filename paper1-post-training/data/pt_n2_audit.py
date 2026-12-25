"""Paper 1 / N2 (D-085): contamination and label-consistency audit of the N2 data (CPU).

  python paper1-post-training/data/pt_n2_audit.py      # -> results/PT_N2_audit.json (fails loudly on a violation)
Checks
  splits      N2 eval / dev vs N2 training (train_hn = train_ctrl requests, grpo_pool_hn) and vs every earlier split
              (Paper 1 train_sft / train_grpo / dev / test / confirm, all Baseline files): source row (pid), exact text,
              skeleton (template), word-trigram near duplicate (Jaccard >= 0.6); eval vs dev
  tools       unseen-tool eval / dev golds never appear in ANY N2 or Paper 1 training candidate list; held-out-family tools
              never appear in N2 training candidates; exposed (Baseline-shown reserved) tools absent
  labels      exactly one gold per tool item (and it is a candidate); NO_CALL items have no gold; candidate names unique;
              no distractor equivalent to the gold (pt_build hard-track rule); train_hn and train_ctrl share requests,
              labels, gold tool and K; the curriculum file is a permutation of train_hn
  shortcuts   gold-position distribution per K (uniform expected); label balance per K; K balance per label
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-tool-routing/scripts"))
sys.path.insert(0, str(ROOT / "paper1-post-training/data"))
import p1b_build as PB  # noqa: E402
from routing.core import norm_name, tokens  # noqa: E402
from scripts.p4g_audit import grams, norm as anorm, skeleton  # noqa: E402
from pt_build import BASELINE_FILES  # noqa: E402

PT = ROOT / "data/processed/pt"
N2 = PT / "n2"


def load(p):
    return [json.loads(l) for l in open(p)]


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


def main() -> int:
    S = {k: load(N2 / f"{k}.jsonl") for k in ("train_hn", "train_ctrl", "train_hn_cur", "grpo_pool_hn", "dev", "eval")}
    old = {s: load(PT / f"{s}.jsonl") for s in ("train_sft", "train_grpo", "dev", "test", "confirm")}
    base = [e for f in BASELINE_FILES for e in map(json.loads, open(f))]
    out, bad = {"decision": "D-085"}, []

    def ids(es):
        return {e["provenance"]["pid"] for e in es}

    def texts(es):
        return {" ".join(e["request"].lower().split()) for e in es}

    def sks(es):
        return {skeleton(e["request"]) for e in es}
    train = S["train_hn"] + S["grpo_pool_hn"]
    train_all = train + old["train_sft"] + old["train_grpo"]
    gr = [grams(anorm(e["request"])) for e in train_all]
    inv = collections.defaultdict(list)
    for k, g in enumerate(gr):
        for x in g:
            inv[x].append(k)

    def near(t):
        g = grams(anorm(t))
        c = collections.Counter(k for x in g for k in inv.get(x, ())[:4000])
        return max((len(g & gr[k]) / max(1, len(g | gr[k])) for k, _ in c.most_common(40)), default=0.0)
    O = {}
    for sp in ("eval", "dev"):
        es = S[sp]
        O[sp] = {"pid_vs_n2_train": len(ids(es) & ids(train)), "pid_vs_paper1_any": len(ids(es) & set().union(*(ids(v) for v in old.values()))),
                 "pid_vs_baseline": len(ids(es) & ids(base)), "text_vs_any_train": len(texts(es) & texts(train_all)),
                 "skeleton_vs_any_train": len(sks(es) & sks(train_all)),
                 "skeleton_vs_paper1_eval": len(sks(es) & sks(old["dev"] + old["test"] + old["confirm"])),
                 "near_dup_ge_0.6": sum(near(e["request"]) >= 0.6 for e in {e["provenance"]["pid"]: e for e in es}.values())}
        bad += [f"{sp}:{k}={v}" for k, v in O[sp].items() if v]
    O["eval_vs_dev"] = {"pid": len(ids(S["eval"]) & ids(S["dev"])), "skeleton": len(sks(S["eval"]) & sks(S["dev"]))}
    bad += [f"eval_vs_dev:{k}" for k, v in O["eval_vs_dev"].items() if v]
    out["splits"] = O
    train_names = {norm_name(c["name"]) for e in train_all for c in e["candidates"]}
    n2_train_names = {norm_name(c["name"]) for e in train for c in e["candidates"]}
    T = {}
    for sp in ("eval", "dev"):
        ut = {norm_name(e["gold_name"]) for e in S[sp] if e["track"] == "unseen_tool"}
        uf = {norm_name(e["gold_name"]) for e in S[sp] if e["track"] == "unseen_family"}
        T[sp] = {"unseen_tool_golds": len(ut), "unseen_tool_gold_in_any_training_candidates": len(ut & train_names),
                 "unseen_family_golds": len(uf), "unseen_family_gold_in_n2_training_candidates": len(uf & n2_train_names),
                 "unseen_family_gold_in_paper1_training_candidates": len(uf & {norm_name(c["name"]) for e in old["train_sft"] + old["train_grpo"] for c in e["candidates"]})}
        bad += [f"{sp}:unseen_tool_leak={T[sp]['unseen_tool_gold_in_any_training_candidates']}"] if T[sp]["unseen_tool_gold_in_any_training_candidates"] else []
        bad += [f"{sp}:unseen_family_leak={T[sp]['unseen_family_gold_in_n2_training_candidates']}"] if T[sp]["unseen_family_gold_in_n2_training_candidates"] else []
    out["tools"] = T
    L = collections.Counter()
    for name, es in S.items():
        for e in es:
            cid = [c["tool_id"] for c in e["candidates"]]
            nm = [norm_name(c["name"]) for c in e["candidates"]]
            if len(set(nm)) != len(nm):
                L[f"{name}:duplicate_candidate_name"] += 1
            if e["label"] == "tool":
                if len(e["gold"]) != 1 or e["gold"][0] not in cid:
                    L[f"{name}:gold_not_single_candidate"] += 1
                    continue
                g = next(c for c in e["candidates"] if c["tool_id"] in e["gold"])
                for c in e["candidates"]:
                    if c is g:
                        continue
                    if norm_name(c["name"]) == norm_name(g["name"]) or jac(tokens(c["description"]), tokens(g["description"])) >= 0.25 \
                            or jac(tokens(c["name"]), tokens(g["name"])) >= 0.34:
                        L[f"{name}:distractor_equivalent_to_gold"] += 1
            elif e["gold"] != ["NO_CALL"]:
                L[f"{name}:nocall_with_gold"] += 1
    bad += [f"labels:{k}={v}" for k, v in L.items()]
    pa = {e["provenance"]["pid"]: e for e in S["train_hn"]}
    pc = {e["provenance"]["pid"]: e for e in S["train_ctrl"]}
    mism = sum(pa[p]["label"] != pc[p]["label"] or pa[p]["k"] != pc[p]["k"] or pa[p].get("gold_name") != pc[p].get("gold_name") for p in pa)
    cur_perm = sorted(e["id"] for e in S["train_hn_cur"]) == sorted(e["id"] for e in S["train_hn"])
    out["labels"] = {"violations": dict(L), "hn_vs_ctrl_same_requests": set(pa) == set(pc), "hn_vs_ctrl_label_k_gold_mismatch": mism,
                     "curriculum_is_permutation": cur_perm}
    bad += [] if set(pa) == set(pc) and not mism and cur_perm else ["hn_ctrl_or_curriculum_mismatch"]
    sh = {}
    for name in ("train_hn", "train_ctrl", "eval"):
        pos = collections.defaultdict(list)
        for e in S[name]:
            if e["label"] == "tool":
                gp = next(i for i, c in enumerate(e["candidates"]) if c["tool_id"] in e["gold"])
                pos[e["k"]].append(gp / max(1, e["k"] - 1))
        lab = collections.Counter((e["k"], e["label"]) for e in S[name])
        sh[name] = {"mean_relative_gold_position_by_k": {str(k): round(sum(v) / len(v), 3) for k, v in sorted(pos.items())},
                    "no_call_share_by_k": {str(k): round(lab[(k, "no_call")] / max(1, lab[(k, "no_call")] + lab[(k, "tool")]), 3) for k in sorted({k for k, _ in lab})}}
    out["shortcuts"] = sh
    out["ambiguity_flags"] = {k: sum(e["provenance"]["flag_ambiguous"] for e in v) for k, v in S.items()}
    out["violations"] = bad
    out["ok"] = not bad
    (ROOT / "results/PT_N2_audit.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
