"""Paper 1 / PT: freeze and analysis (CPU).

  python paper1-post-training/eval/pt_analyze.py --freeze        # writes results/PT_protocol_freeze.json (once)
  python paper1-post-training/eval/pt_analyze.py --split dev     # dev tables (selection data; no test files read)
  python paper1-post-training/eval/pt_analyze.py --split test    # sealed test, only after the freeze; verifies sha256
Outputs results/pt_runs/w1/analysis_<split>.json; `--publish` writes the aggregate results/PT_comparison.json.
Arms: A base, B SFT (selected), C GRPO from base (selected), D GRPO from SFT (selected); references: frozen 7B, base with
constrained decoding / dev-fitted P(call) threshold. Criteria S1-S4 from reports/PT_evaluation_protocol.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing import evalx as X  # noqa: E402
from routing.core import NO_CALL  # noqa: E402

W = ROOT / "results/pt_runs/w1"
S7 = ROOT / "results/pt_runs/shared7b"
FREEZE = ROOT / "results/PT_protocol_freeze.json"
PRIMARY = ("seen_tool", "unseen_tool", "nocall", "family")
TRACKS = ("seen_tool", "unseen_tool", "nocall", "family", "hard")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p):
    return {r["id"]: r for r in map(json.loads, open(p))} if Path(p).exists() else None


def decide(r, method, tau=None):
    if r is None or r.get("outcome") == "skipped":
        return "INVALID"
    if method == "greedy":
        return r["pred"]
    f = r.get("forced")
    f = f if f not in (None, "INVALID") else (r["pred"] if r["pred"] not in (NO_CALL, "INVALID") else None)
    pc, pn = r.get("p_call") or 0.0, r.get("p_nc") or 0.0
    if method == "constrained":
        return f if (f and pc >= pn) else NO_CALL
    return f if (f and pc >= tau) else NO_CALL


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"])
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    sel = {s["stage"]: s for s in json.loads((W / "selections.json").read_text())}
    rep = sel["rep"]["selected"]
    if a.freeze:
        if FREEZE.exists():
            raise SystemExit("freeze exists; never rewritten")
        man = json.loads((ROOT / "data/manifests/derived/pt_bench.json").read_text())
        F = {"decision": "D-074", "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "data": {k: v["sha256"] for k, v in man["files"].items()}, "selections": sel,
             "sealed": json.loads((W / "sealed/SEALED.json").read_text()) if (W / "sealed/SEALED.json").exists() else {},
             "sealed_7b": json.loads((S7 / "sealed/SEALED.json").read_text()) if (S7 / "sealed/SEALED.json").exists() else {},
             "protocol_sha256": sha(ROOT / "reports/PT_evaluation_protocol.md"),
             "code_sha256": {p: sha(ROOT / p) for p in ("paper1-post-training/eval/pt_analyze.py", "paper1-post-training/eval/pt_eval.py",
                                                         "paper1-post-training/eval/pt_select.py", "paper1-post-training/train/grpo_routing.py",
                                                         "paper1-post-training/configs/pt_sft.yaml", "paper1-post-training/configs/pt_grpo.yaml")}}
        FREEZE.write_text(json.dumps(F, indent=1) + "\n")
        print("frozen", F["frozen_utc"], {k: v["selected"] for k, v in sel.items()})
        return 0
    split = a.split
    items = {e["id"]: e for e in map(json.loads, open(ROOT / f"data/processed/pt/{split}.jsonl"))}
    if split == "test":
        F = json.loads(FREEZE.read_text())
        for d, key in ((W, "sealed"), (S7, "sealed_7b")):
            for name, v in F[key].items():
                assert sha(d / "sealed" / name) == v["sha256"], f"sealed file changed: {name}"
        assert {k: v["selected"] for k, v in F["selections"].items()} == {k: v["selected"] for k, v in sel.items()}
    base = lambda d: d / "sealed" if split == "test" else d  # noqa: E731
    tag = "base_test" if split == "test" else "base_dev"
    A = {}
    # dev-fitted P(call) threshold for the frozen base (reference only)
    bdev = rows(W / f"base_dev.base.{rep}.dev.jsonl")
    devitems = {e["id"]: e for e in map(json.loads, open(ROOT / "data/processed/pt/dev.jsonl"))}
    dl = list(devitems.values())
    tau = X.fit_threshold([bdev[e["id"]]["p_call"] for e in dl], lambda v, t, i: decide(bdev[dl[i]["id"]], "thr", t), dl)
    arms = {"A_base": ("greedy", rows(base(W) / f"{tag}.base.{rep}.{split}.jsonl")),
            "A_base_constrained": ("constrained", rows(base(W) / f"{tag}.base.{rep}.{split}.jsonl")),
            "A_base_thr": ("thr", rows(base(W) / f"{tag}.base.{rep}.{split}.jsonl")),
            "A_base_other_rep": ("greedy", rows(base(W) / f"{tag}.base.{'R_name' if rep == 'R_id' else 'R_id'}.{split}.jsonl")),
            "ref_7b": ("greedy", rows(base(S7) / f"ref7b_{split}.Qwen2.5-7B-Instruct.{rep}.{split}.jsonl"))}
    if split == "test":
        arms["B_sft"] = ("greedy", rows(W / "sealed" / f"final_test.sftsel.{rep}.test.jsonl"))
        for k, st in (("C_grpo", "grpoC"), ("D_sft_grpo", "grpoD")):
            if st in sel:
                arms[k] = ("greedy", rows(W / "sealed" / f"final_test.{sel[st]['selected']}.{rep}.test.jsonl"))
        for k, st in (("Cx_grpo_ext", "grpoCx"), ("D2_sft_grpo_filtered", "grpoD2")):      # window 2 (D-075), secondary
            if st in sel:
                arms[k] = ("greedy", rows(W / "sealed" / f"ext_test.{sel[st]['selected']}.{rep}.test.jsonl"))
    else:
        for m in ("sft125", "sft250", "sft375", "sft500"):
            arms[f"B_{m}"] = ("greedy", rows(W / f"sft_dev.{m}.{rep}.dev.jsonl"))
        for m in ("gC050", "gC100", "gC150"):
            arms[f"C_{m}"] = ("greedy", rows(W / f"grpoC_dev.{m}.{rep}.dev.jsonl"))
        for m in ("srvD", "gD050", "gD100", "gD150"):
            arms[f"D_{m}"] = ("greedy", rows(W / f"grpoD_dev.{m}.{rep}.dev.jsonl"))
        for m in ("gC150", "gC200", "gC250", "gC300"):
            arms[f"Cx_{m}"] = ("greedy", rows(W / f"grpoCx_dev.{m}.{rep}.dev.jsonl"))
        for m in ("gD2050", "gD2100", "gD2150"):
            arms[f"D2_{m}"] = ("greedy", rows(W / f"grpoD2_dev.{m}.{rep}.dev.jsonl"))
    ids = sorted(items)
    prim = [i for i in ids if items[i]["track"] in PRIMARY]
    res, corr = {}, {}
    for name, (meth, rr) in arms.items():
        if rr is None or any(i not in rr for i in ids):
            continue
        preds = {i: decide(rr[i], meth, tau) for i in ids}
        outs = {i: X.outcome_x(preds[i], items[i]) for i in ids}
        corr[name] = {i: int(X.correct(outs[i])) for i in ids}
        d = {"primary": X.summarize([outs[i] for i in prim], [items[i]["label"] for i in prim])}
        for t in TRACKS:
            ii = [i for i in ids if items[i]["track"] == t]
            if ii:
                d[t] = X.summarize([outs[i] for i in ii], [items[i]["label"] for i in ii])
        ii = [i for i in ids if items[i]["track"] == "unseen_tool" and not items[i]["provenance"].get("gold_alias_of_train_tool")]
        if ii:
            d["unseen_tool_no_alias"] = X.summarize([outs[i] for i in ii], [items[i]["label"] for i in ii])
        d["all"] = X.summarize([outs[i] for i in ids], [items[i]["label"] for i in ids])
        res[name] = d
    A["representation"] = rep
    A["base_threshold_dev_fit"] = tau
    A["arms"] = res
    # paired comparisons
    def pair(x, y, sub):
        if x not in corr or y not in corr:
            return None
        ii = [i for i in ids if items[i]["track"] in sub]
        cx, cy = [corr[x][i] for i in ii], [corr[y][i] for i in ii]
        return {"a": x, "b": y, "set": "+".join(sub), **X.paired_bootstrap(cx, cy), "mcnemar": X.mcnemar(cx, cy)}
    P = {}
    if split == "test":
        P["S1_B_vs_A"] = pair("B_sft", "A_base", PRIMARY)
        P["S2_C_vs_A"] = pair("C_grpo", "A_base", PRIMARY)
        P["S3_D_vs_B"] = pair("D_sft_grpo", "B_sft", PRIMARY)
        for arm in ("B_sft", "C_grpo", "D_sft_grpo"):
            for t in ("unseen_tool", "family", "hard", "nocall", "seen_tool"):
                P[f"{arm}_vs_A_{t}"] = pair(arm, "A_base", (t,))
            P[f"{arm}_vs_A_thr"] = pair(arm, "A_base_thr", PRIMARY)
            P[f"{arm}_vs_7b"] = pair(arm, "ref_7b", PRIMARY)
        P["D_vs_C"] = pair("D_sft_grpo", "C_grpo", PRIMARY)
        # window 2 (D-075, secondary; not part of the Holm family)
        P["S2b_Cx_vs_A"] = pair("Cx_grpo_ext", "A_base", PRIMARY)
        P["S3b_D2_vs_B"] = pair("D2_sft_grpo_filtered", "B_sft", PRIMARY)
        P["Cx_vs_C"] = pair("Cx_grpo_ext", "C_grpo", PRIMARY)
        P["Cx_vs_B"] = pair("Cx_grpo_ext", "B_sft", PRIMARY)
        for arm in ("Cx_grpo_ext", "D2_sft_grpo_filtered"):
            for t in ("unseen_tool", "family", "hard", "nocall", "seen_tool"):
                P[f"{arm}_vs_A_{t}"] = pair(arm, "A_base", (t,))
            P[f"{arm}_vs_7b"] = pair(arm, "ref_7b", PRIMARY)
        # Holm over S1-S3 (exact McNemar p)
        ps = sorted([(k, P[k]["mcnemar"]["p"]) for k in ("S1_B_vs_A", "S2_C_vs_A", "S3_D_vs_B") if P.get(k)], key=lambda x: x[1])
        holm, m = {}, len(ps)
        run = 0.0
        for j, (k, p) in enumerate(ps):
            run = max(run, min(1.0, (m - j) * p))
            holm[k] = round(run, 6)
        A["holm_adjusted_p"] = holm
        G = {}
        B, Cc, D = res.get("B_sft"), res.get("C_grpo"), res.get("D_sft_grpo")
        if B and P["S1_B_vs_A"]:
            s = P["S1_B_vs_A"]
            G["S1"] = {"delta": s["delta"], "ci95": s["ci95"], "invalid": B["primary"]["invalid_output_rate"], "no_call_acc": B["primary"]["no_call_accuracy"],
                       "correct_tool_acc": B["primary"]["correct_tool_accuracy"],
                       "pass": s["delta"] >= 0.05 and s["ci95"][0] > 0 and B["primary"]["invalid_output_rate"] <= 0.02
                       and B["primary"]["no_call_accuracy"] >= 0.5 and B["primary"]["correct_tool_accuracy"] >= 0.5}
        for key, arm, cmp_ in (("S2", "C_grpo", "S2_C_vs_A"), ("S3", "D_sft_grpo", "S3_D_vs_B")):
            if P.get(cmp_):
                G[key] = {"delta": P[cmp_]["delta"], "ci95": P[cmp_]["ci95"], "pass": P[cmp_]["delta"] > 0 and P[cmp_]["ci95"][0] > 0}
        G["S4"] = {}
        for arm, key in (("B_sft", "S1"), ("C_grpo", "S2"), ("D_sft_grpo", "S3"), ("Cx_grpo_ext", "S2b"), ("D2_sft_grpo_filtered", "S3b")):
            if G.get(key, {}).get("pass"):
                G["S4"][arm] = {t: {"delta": P[f"{arm}_vs_A_{t}"]["delta"], "ci95": P[f"{arm}_vs_A_{t}"]["ci95"],
                                    "pass": P[f"{arm}_vs_A_{t}"]["ci95"][0] > -0.03} for t in ("unseen_tool", "family")}
        for key, cmp_ in (("S2b", "S2b_Cx_vs_A"), ("S3b", "S3b_D2_vs_B")):
            if P.get(cmp_):
                G[key] = {"delta": P[cmp_]["delta"], "ci95": P[cmp_]["ci95"], "pass": P[cmp_]["delta"] > 0 and P[cmp_]["ci95"][0] > 0}
        A["criteria"] = G
    else:
        for name in res:
            if name != "A_base":
                P[f"{name}_vs_A"] = pair(name, "A_base", PRIMARY)
    A["paired"] = P
    out = W / f"analysis_{split}.json"
    out.write_text(json.dumps(A, indent=1) + "\n")
    print("wrote", out)
    if a.publish:
        pub = {"decisions": ["D-073", "D-074"], "freeze": json.loads(FREEZE.read_text()) if FREEZE.exists() else None}
        for s in ("dev", "test"):
            p = W / f"analysis_{s}.json"
            if p.exists():
                pub[s] = json.loads(p.read_text())
        tr = W / "training_summary.json"
        if tr.exists():
            pub["training"] = json.loads(tr.read_text())
        (ROOT / "results/PT_comparison.json").write_text(json.dumps(pub, indent=1) + "\n")
        print("published results/PT_comparison.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
