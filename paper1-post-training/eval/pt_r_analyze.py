"""Paper 1 / PT-R2 to PT-R5, PT-R7 (D-078): freeze and analysis of the replication session (CPU).

  python paper1-post-training/eval/pt_r_analyze.py --freeze r1     # after window R1 selections, before reading outputs
  python paper1-post-training/eval/pt_r_analyze.py --freeze r2     # after window R2 (Granite + C-ext selections)
  python paper1-post-training/eval/pt_r_analyze.py                 # analysis (needs the freeze of every family used)
Freeze r1 covers the Qwen replication (Q1-Q6); freeze r2 covers Granite (G1-G3) and the C-ext selection (PT-R4).
Statistics (protocol section 5): per-item seed-averaged correctness; paired item bootstrap (4,000, seed 0) 95% CI;
paired sign-flip permutation test (20,000, seed 0); Holm over Q1-Q5 (and separately G1-G3); Q6 TOST (90% CI in
[-1, +1] pp). Per-seed paired CIs and seed spread (mean, SD, min, max) are reported separately.
Writes results/pt_runs/r1/analysis_replication.json; --publish -> results/PT_replication_comparison.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-post-training/eval"))
from routing import evalx as X  # noqa: E402
import pt_r_subsets as SUB  # noqa: E402

R = ROOT / "results/pt_runs"
W1, R1, R2, S7 = R / "w1", R / "r1", R / "r2", R / "shared7b"
PRIMARY = ("seen_tool", "unseen_tool", "nocall", "family")
FREEZES = {"r1": ROOT / "results/PT_R_freeze_r1.json", "r2": ROOT / "results/PT_R_freeze_r2.json"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sel(d, stage):
    p = d / f"sel_{stage}.txt"
    return p.read_text().strip() if p.exists() else None


def arm_files(split):
    """arm -> list of (seed, path). Paths are sealed outputs (test / confirm)."""
    s43, s44 = sel(R1, "sft_s43"), sel(R1, "sft_s44")
    g43, g44 = sel(R1, "grpo_s43"), sel(R1, "grpo_s44")
    ext = sel(R2, "qext")
    gs, gg, gd = sel(R2, "g_sft"), sel(R2, "g_grpo"), sel(R2, "g_grpoD")
    if split == "confirm":
        c = lambda d, m: d / "sealed" / f"conf.{m}.R_name.confirm.jsonl"  # noqa: E731
        A = {"A_base": [(None, c(R1, "base"))], "B_sft": [(42, c(R1, "sftsel")), (43, c(R1, s43)), (44, c(R1, s44))],
             "B_sft500": [(42, c(R1, "sftsel")), (43, c(R1, "s43_500")), (44, c(R1, "s44_500"))],
             "C_grpo": [(42, c(R1, "gC150")), (43, c(R1, g43)), (44, c(R1, g44))],
             "C_grpo100": [(42, c(R1, "gC100")), (43, c(R1, "g43_100")), (44, c(R1, "g44_100"))],
             "D_sft_grpo": [(42, c(R1, "gD050"))], "D2_filtered": [(42, c(R1, "gD2050"))], "Cx300": [(42, c(R1, "gC300"))],
             "P1200_sft_exposure": [(42, c(R1, "sP1200"))], "P2400_sft_exposure": [(42, c(R1, "sP2400"))],
             "ref_7b": [(None, S7 / "sealed" / "conf7b.Qwen2.5-7B-Instruct.R_name.confirm.jsonl")],
             "Cx_selected": [(42, c(R2, ext))] if ext else [],
             "M0_granite": [(None, c(R2, "gserve"))], "M1_granite_sft": [(42, c(R2, gs))] if gs else [],
             "M2_granite_grpo": [(42, c(R2, gg))] if gg else [], "M3_granite_sft_grpo": [(42, c(R2, gd))] if gd else []}
    else:
        w = lambda m, tag="final_test": W1 / "sealed" / f"{tag}.{m}.R_name.test.jsonl"  # noqa: E731
        r = lambda m, tag="rep_test": R1 / "sealed" / f"{tag}.{m}.R_name.test.jsonl"  # noqa: E731
        A = {"A_base": [(None, w("base", "base_test"))], "A_base_regress": [(None, r("base", "regress"))],
             "B_sft": [(42, w("sftsel")), (43, r(s43)), (44, r(s44))], "B_sft_regress": [(42, r("sftsel", "regress"))],
             "B_sft500": [(42, w("sftsel")), (43, r("s43_500")), (44, r("s44_500"))],
             "C_grpo": [(42, w("gC150")), (43, r(g43)), (44, r(g44))], "C_grpo_regress": [(42, r("gC150", "regress"))],
             "C_grpo100": [(42, r("gC100", "curve")), (43, r("g43_100")), (44, r("g44_100"))],
             "D_sft_grpo": [(42, w("gD050"))], "D2_filtered": [(42, w("gD2050", "ext_test"))], "Cx300": [(42, w("gC300", "ext_test"))],
             "P1200_sft_exposure": [(42, r("sP1200"))], "P2400_sft_exposure": [(42, r("sP2400"))],
             "ref_7b": [(None, S7 / "sealed" / "ref7b_test.Qwen2.5-7B-Instruct.R_name.test.jsonl")],
             "Cx_selected": [(42, R2 / "sealed" / f"ext_test.{ext}.R_name.test.jsonl")] if ext else [],
             "M0_granite": [(None, R2 / "sealed" / "gbase_test.gserve.R_name.test.jsonl")],
             "M1_granite_sft": [(42, R2 / "sealed" / f"g_test.{gs}.R_name.test.jsonl")] if gs else [],
             "M2_granite_grpo": [(42, R2 / "sealed" / f"g_test.{gg}.R_name.test.jsonl")] if gg else [],
             "M3_granite_sft_grpo": [(42, R2 / "sealed" / f"g_test.{gd}.R_name.test.jsonl")] if gd else []}
        for m in ("sft125", "sft250", "sft375", "gC050", "gC200", "gC250"):
            A[f"curve_{m}"] = [(42, r(m, "curve"))]
    return {k: [(s, p) for s, p in v if p is not None and Path(p).exists()] for k, v in A.items()}


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))}


def boot(d, B=4000, seed=0, level=0.95):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    m = d[idx].mean(1)
    a = (1 - level) / 2
    return [round(float(np.quantile(m, a)), 4), round(float(np.quantile(m, 1 - a)), 4)]


def signflip(d, N=20000, seed=0):
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0
    cnt = 0
    for _ in range(N // 2000):
        s = rng.choice([-1.0, 1.0], size=(2000, len(nz)))
        cnt += int((np.abs((s * nz).sum(1) / len(d)) >= obs - 1e-12).sum())
    return (cnt + 1) / (N + 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", choices=["r1", "r2"])
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    if a.freeze:
        fp = FREEZES[a.freeze]
        if fp.exists():
            raise SystemExit(f"{fp.name} exists; never rewritten")
        d = R1 if a.freeze == "r1" else R2
        F = {"decision": "D-078", "freeze": a.freeze, "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "selections": json.loads((d / "selections.json").read_text()) if (d / "selections.json").exists() else [],
             "sealed": json.loads((d / "sealed/SEALED.json").read_text()),
             "sealed_7b": json.loads((S7 / "sealed/SEALED.json").read_text()) if a.freeze == "r1" else {},
             "confirm_sha256": sha(ROOT / "data/processed/pt/confirm.jsonl"),
             "protocol_sha256": sha(ROOT / "reports/PT_R1_replication_protocol.md"),
             "code_sha256": {p: sha(ROOT / p) for p in ("paper1-post-training/eval/pt_r_analyze.py", "paper1-post-training/eval/pt_eval.py",
                                                        "paper1-post-training/eval/pt_r_select.py", "paper1-post-training/eval/pt_r_subsets.py",
                                                        "paper1-post-training/train/grpo_routing.py", "src/training/sft_train.py")}}
        if a.freeze == "r2" and (d / "ext_rule.json").exists():
            F["ext_rule"] = json.loads((d / "ext_rule.json").read_text())
        fp.write_text(json.dumps(F, indent=1) + "\n")
        print("frozen", fp.name, F["frozen_utc"], [(s["stage"], s["selected"]) for s in F["selections"]])
        return 0
    have = {k: json.loads(v.read_text()) for k, v in FREEZES.items() if v.exists()}
    assert "r1" in have, "freeze r1 missing: analysis refuses to read sealed outputs"
    for k, F in have.items():
        d = R1 if k == "r1" else R2
        for n, v in F["sealed"].items():
            assert sha(d / "sealed" / n) == v["sha256"], f"sealed file changed: {n}"
        for n, v in F["sealed_7b"].items():
            assert sha(S7 / "sealed" / n) == v["sha256"], f"sealed 7B file changed: {n}"
        assert F["confirm_sha256"] == sha(ROOT / "data/processed/pt/confirm.jsonl")
    old = json.loads((ROOT / "results/PT_protocol_freeze.json").read_text())
    for n, v in old["sealed"].items():
        assert sha(W1 / "sealed" / n) == v["sha256"]
    sealed_ok = {n for F in have.values() for n in F["sealed"]} | {n for F in have.values() for n in F["sealed_7b"]} | set(old["sealed"]) | set(old["sealed_7b"])
    OUT = {"decision": "D-078", "freezes": {k: v["frozen_utc"] for k, v in have.items()}, "splits": {}}
    for split in ("confirm", "test"):
        items = {e["id"]: e for e in map(json.loads, open(ROOT / f"data/processed/pt/{split}.jsonl"))}
        T = SUB.tags_for(split)
        ids = sorted(items)
        prim = [i for i in ids if items[i]["track"] in PRIMARY]
        files = arm_files(split)
        corr, res = {}, {}
        for arm, lst in files.items():
            for seed, p in lst:
                assert Path(p).name in sealed_ok, f"{p} is not covered by a freeze"
                rr = load(p)
                if any(i not in rr for i in ids):
                    continue
                outs = {i: X.outcome_x(rr[i]["pred"], items[i]) for i in ids}
                key = f"{arm}@{seed}" if seed is not None else arm
                corr[key] = {i: int(X.correct(outs[i])) for i in ids}
                sub = lambda f: [i for i in ids if f(items[i], T[i])]  # noqa: E731
                d = {"model": Path(p).name.split(".")[1], "seed": seed,
                     "primary": X.summarize([outs[i] for i in prim], [items[i]["label"] for i in prim])}
                for tr in ("seen_tool", "unseen_tool", "nocall", "family", "hard"):
                    ii = sub(lambda e, t, tr=tr: e["track"] == tr)
                    d[tr] = X.summarize([outs[i] for i in ii], [items[i]["label"] for i in ii])
                for name, f in (("unseen_excl_alias", lambda e, t: e["track"] == "unseen_tool" and t["func_tier"] != "alias"),
                                ("unseen_novel", lambda e, t: e["track"] == "unseen_tool" and t["func_tier"] == "novel"),
                                ("unseen_alias", lambda e, t: e["track"] == "unseen_tool" and t["func_tier"] == "alias"),
                                ("nocall_irrelevant", lambda e, t: e["track"] == "nocall" and t["nocall_kind"] == "irrelevant"),
                                ("nocall_gold_removed", lambda e, t: e["track"] == "nocall" and t["nocall_kind"] == "gold_removed"),
                                ("tool_lex_wrong", lambda e, t: e["label"] == "tool" and not t["lex_agrees"]),
                                ("tool_lex_right", lambda e, t: e["label"] == "tool" and t["lex_agrees"])):
                    ii = sub(f)
                    d[name] = {"n": len(ii), "acc": round(sum(corr[key][i] for i in ii) / len(ii), 4) if ii else None}
                if split == "confirm":
                    ii = [i for i in prim if T[i]["region"] == "reserved"]
                    d["primary_reserved_only"] = {"n": len(ii), "acc": round(sum(corr[key][i] for i in ii) / len(ii), 4)}
                res[key] = d
        # seed aggregates
        agg = {}
        for arm, lst in files.items():
            keys = [f"{arm}@{s}" if s is not None else arm for s, _ in lst]
            keys = [k for k in keys if k in res]
            if not keys:
                continue
            v = [res[k]["primary"]["joint_accuracy"] for k in keys]
            agg[arm] = {"seeds": [res[k]["seed"] for k in keys], "per_seed": v, "mean": round(statistics.mean(v), 4),
                        "sd": round(statistics.stdev(v), 4) if len(v) > 1 else None, "min": min(v), "max": max(v),
                        **{f"{m}_mean": round(statistics.mean(res[k][t][f] for k in keys), 4)
                           for m, t, f in (("no_call", "primary", "no_call_accuracy"), ("tool", "primary", "correct_tool_accuracy"),
                                           ("unseen", "unseen_tool", "joint_accuracy"), ("family", "family", "joint_accuracy"),
                                           ("hard", "hard", "joint_accuracy"), ("seen", "seen_tool", "joint_accuracy"),
                                           ("invalid", "primary", "invalid_output_rate"))},
                        "unseen_novel_mean": round(statistics.mean(res[k]["unseen_novel"]["acc"] for k in keys), 4),
                        "unseen_excl_alias_mean": round(statistics.mean(res[k]["unseen_excl_alias"]["acc"] for k in keys), 4)}

        def vec(arm, sub_ids):
            ks = [k for k in corr if k == arm or k.startswith(arm + "@")]
            return np.array([sum(corr[k][i] for k in ks) / len(ks) for i in sub_ids]) if ks else None, len(ks)

        def cmp(x, y, sub_ids=prim, tost=False):
            vx, nx = vec(x, sub_ids)
            vy, ny = vec(y, sub_ids)
            if vx is None or vy is None:
                return None
            d = vx - vy
            o = {"a": x, "b": y, "seeds_a": nx, "seeds_b": ny, "n": len(d), "delta": round(float(d.mean()), 4), "ci95": boot(d), "p_signflip": signflip(d)}
            if tost:
                o["ci90"] = boot(d, level=0.90)
                o["equivalent_within_1pp"] = o["ci90"][0] > -0.01 and o["ci90"][1] < 0.01
            return o

        def per_seed(x, y, pair_by_seed=False):
            out = []
            xs = [k for k in corr if k.startswith(x + "@")]
            for k in xs:
                s = k.split("@")[1]
                yk = f"{y}@{s}" if pair_by_seed else y
                if yk not in corr:
                    continue
                d = np.array([corr[k][i] - corr[yk][i] for i in prim])
                out.append({"seed": int(s), "delta": round(float(d.mean()), 4), "ci95": boot(d)})
            return out
        P = {}
        if split == "confirm":
            P["Q1_sft_vs_base"] = cmp("B_sft", "A_base")
            P["Q2_grpo_vs_base"] = cmp("C_grpo", "A_base")
            P["Q3_sft_vs_grpo"] = cmp("B_sft", "C_grpo")
            P["Q4_compute_matched_sft500_vs_grpo100"] = cmp("B_sft500", "C_grpo100")
            P["Q5_exposure_matched_P1200_vs_grpo150_s42"] = cmp("P1200_sft_exposure", "C_grpo@42") if "C_grpo@42" in corr else None
            P["Q6_equiv_D_vs_sft_s42"] = cmp("D_sft_grpo", "B_sft@42", tost=True)
            ps = sorted([(k, P[k]["p_signflip"]) for k in P if k[:2] in ("Q1", "Q2", "Q3", "Q4", "Q5") and P[k]], key=lambda z: z[1])
            run, holm = 0.0, {}
            for j, (k, p) in enumerate(ps):
                run = max(run, min(1.0, (len(ps) - j) * p))
                holm[k] = round(run, 6)
            for k in holm:
                P[k]["holm_p"] = holm[k]
                P[k]["pass"] = holm[k] < 0.05 and P[k]["ci95"][0] > 0
            P["Q6_equiv_D_vs_sft_s42"]["pass"] = P["Q6_equiv_D_vs_sft_s42"]["equivalent_within_1pp"] if P["Q6_equiv_D_vs_sft_s42"] else None
            G = {"G1_granite_sft_vs_base": cmp("M1_granite_sft", "M0_granite"), "G2_granite_grpo_vs_base": cmp("M2_granite_grpo", "M0_granite"),
                 "G3_granite_sft_vs_grpo": cmp("M1_granite_sft", "M2_granite_grpo"), "M3_vs_M1_descriptive": cmp("M3_granite_sft_grpo", "M1_granite_sft")}
            ps = sorted([(k, G[k]["p_signflip"]) for k in G if k[0] == "G" and G[k]], key=lambda z: z[1])
            run = 0.0
            for j, (k, p) in enumerate(ps):
                run = max(run, min(1.0, (len(ps) - j) * p))
                G[k]["holm_p"] = round(run, 6)
                G[k]["pass"] = run < 0.05 and G[k]["ci95"][0] > 0
            P.update(G)
        else:   # opened test: replication (descriptive; not a confirmatory family)
            P["S1_rep_sft_vs_base"] = cmp("B_sft", "A_base")
            P["S2_rep_grpo_vs_base"] = cmp("C_grpo", "A_base")
            P["sft_vs_grpo"] = cmp("B_sft", "C_grpo")
            P["sft500_vs_grpo100"] = cmp("B_sft500", "C_grpo100")
            P["P1200_vs_grpo150_s42"] = cmp("P1200_sft_exposure", "C_grpo@42") if "C_grpo@42" in corr else None
            P["S3_D_vs_sft_s42"] = cmp("D_sft_grpo", "B_sft@42", tost=True)
            P["granite_sft_vs_base"] = cmp("M1_granite_sft", "M0_granite")
            P["granite_grpo_vs_base"] = cmp("M2_granite_grpo", "M0_granite")
            P["granite_sft_vs_grpo"] = cmp("M1_granite_sft", "M2_granite_grpo")
            # regression: do re-served frozen arms reproduce the sealed first-cycle outputs?
            reg = {}
            for x, y in (("A_base_regress", "A_base"), ("B_sft_regress@42", "B_sft@42"), ("C_grpo_regress@42", "C_grpo@42")):
                if x in corr and y in corr:
                    reg[y] = {"agreement_correctness": round(sum(corr[x][i] == corr[y][i] for i in ids) / len(ids), 4),
                              "joint_regress": res[x]["primary"]["joint_accuracy"], "joint_original": res[y]["primary"]["joint_accuracy"]}
            OUT["regression"] = reg
        for t in ("unseen_tool", "family", "hard", "nocall", "seen_tool"):
            ii = [i for i in ids if items[i]["track"] == t]
            for x, y in (("B_sft", "A_base"), ("C_grpo", "A_base"), ("B_sft", "C_grpo"), ("M1_granite_sft", "M0_granite"), ("M2_granite_grpo", "M0_granite")):
                c_ = cmp(x, y, ii)
                if c_:
                    P[f"{x}_vs_{y}_{t}"] = c_
        ii = [i for i in ids if items[i]["track"] == "unseen_tool" and T[i]["func_tier"] == "novel"]
        for x, y in (("B_sft", "A_base"), ("C_grpo", "A_base"), ("M1_granite_sft", "M0_granite")):
            c_ = cmp(x, y, ii)
            if c_:
                P[f"{x}_vs_{y}_unseen_novel"] = c_
        ii = [i for i in ids if items[i]["label"] == "tool" and not T[i]["lex_agrees"]]
        for x, y in (("B_sft", "A_base"), ("C_grpo", "A_base"), ("M1_granite_sft", "M0_granite")):
            c_ = cmp(x, y, ii)
            if c_:
                P[f"{x}_vs_{y}_tool_lex_wrong"] = c_
        PS = {"sft_vs_base": per_seed("B_sft", "A_base"), "grpo_vs_base": per_seed("C_grpo", "A_base"),
              "sft_vs_grpo_same_seed": per_seed("B_sft", "C_grpo", True), "sft500_vs_grpo100_same_seed": per_seed("B_sft500", "C_grpo100", True)}
        OUT["splits"][split] = {"n_items": len(ids), "n_primary": len(prim), "runs": res, "aggregate": agg, "comparisons": P, "per_seed": PS}
    OUT["position"] = position()
    out = R1 / "analysis_replication.json"
    out.write_text(json.dumps(OUT, indent=1) + "\n")
    print("wrote", out)
    if a.publish:
        pub = dict(OUT)
        for s in pub["splits"].values():                  # aggregates only (no per-item rows exist in this file anyway)
            s.pop("runs_items", None)
        for name in ("training_compute.json", "reward_signal.json"):
            p = R1 / name
            if p.exists():
                pub[name.split(".")[0]] = json.loads(p.read_text())
        pub["freezes_full"] = {k: {kk: vv for kk, vv in v.items() if kk != "sealed"} | {"sealed_files": len(v["sealed"])} for k, v in have.items()}
        (ROOT / "results/PT_replication_comparison.json").write_text(json.dumps(pub, indent=1) + "\n")
        print("published results/PT_replication_comparison.json")
    return 0


def position():
    """gold-first vs gold-last gap (descriptive; test_position items) for every arm evaluated on them"""
    items = {e["id"]: e for e in map(json.loads, open(ROOT / "data/processed/pt/test_position.jsonl"))}
    out = {}
    for d in (R / "w3", R1, R2):
        for p in sorted((d / "sealed").glob("position.*.test.jsonl")):
            rr = load(p)
            m = p.name.split(".")[1]
            res = {}
            for tr in ("seen_tool", "unseen_tool"):
                acc = {}
                for v in ("order_gold_first", "order_gold_last"):
                    ii = [i for i in items if items[i]["track"].split(":")[0] == tr and items[i]["variant"] == v and i in rr]
                    acc[v] = (np.array([int(X.correct(X.outcome_x(rr[i]["pred"], items[i]))) for i in ii]), ii)
                f, l_ = acc["order_gold_first"], acc["order_gold_last"]
                base_ids = [i.split("::")[0] for i in f[1]]
                lmap = dict(zip([i.split("::")[0] for i in l_[1]], l_[0]))
                dd = np.array([fv - lmap[b] for b, fv in zip(base_ids, f[0]) if b in lmap])
                res[tr] = {"first": round(float(f[0].mean()), 4), "last": round(float(l_[0].mean()), 4), "gap": round(float(dd.mean()), 4),
                           "ci95": boot(dd), "n": len(dd)}
            out[f"{d.name}:{m}"] = res
    return out


if __name__ == "__main__":
    sys.exit(main())
