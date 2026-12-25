"""Paper 1 / P1-E figures (SVG, dependency-free) from results/paper1_runs/p1e/analysis_<split>.json.

  python paper1-tool-routing/scripts/p1e_figures.py --split confirm   -> reports/figures/p1e_*.svg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing.svgplot import plot  # noqa: E402

FIG = ROOT / "reports/figures"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="confirm")
    a = ap.parse_args()
    A = json.loads((ROOT / f"results/paper1_runs/p1e/analysis_{a.split}.json").read_text())
    FIG.mkdir(parents=True, exist_ok=True)
    sfx = f" ({a.split}, core composite)"
    # 1. NO_CALL precision-recall trade-off
    S = []
    for k, lab in (("1.5b:R_id:p_call", "1.5B routing P(call)"), ("1.5b:N_name:p_call", "1.5B native P(call)"),
                   ("1.5b:N_name_nc:p_call", "1.5B native+NC P(call)"), ("1.5b:R_name:p_call", "1.5B names P(call)"),
                   ("cpu:bm25:max_score", "BM25 max score"), ("cpu:embedding:max_score", "bge-m3 max cosine")):
        c = A["E1"]["pr_curves"].get(k)
        if c:
            pts = [(p["recall"], p["no_call_acc"]) for p in c if p["recall"] is not None]
            S.append({"label": lab, "x": [x for x, _ in pts], "y": [y for _, y in pts], "mode": "both"})
    M = A["E1"]["methods"]
    pts = [(m, M[m]["core"]) for m in ("1.5b:R_id:greedy", "1.5b:N_name:greedy", "7b:R_id:greedy") if m in M]
    if pts:
        S.append({"label": "greedy routers", "x": [p["tool_call_recall"] for _, p in pts], "y": [p["no_call_accuracy"] for _, p in pts],
                  "mode": "scatter", "text": [m.split(":")[0] + " " + m.split(":")[1] for m, _ in pts], "color": "#111"})
    plot(S, FIG / "p1e_nocall_tradeoff.svg", "NO_CALL trade-off: threshold sweep" + sfx, "tool-call recall (tool-required items)",
         "NO_CALL accuracy", xlim=(0.5, 1.0), ylim=(0.0, 1.0))
    # 2. position sensitivity
    S = []
    for k, lab in (("R_id:greedy", "routing greedy"), ("R_id:constrained", "routing constrained"), ("R_id:thr", "routing P(call) thr"),
                   ("R_id_pn:greedy", "position-neutral prompt"), ("N_name:greedy", "native greedy"), ("N_name:thr", "native P(call) thr")):
        d = A["E3"].get(k)
        if d:
            S.append({"label": lab, "x": list(range(1, 11)), "y": [d["per_position"][str(i)] if str(i) in d["per_position"] else d["per_position"][i] for i in range(10)], "mode": "both"})
    d = A["E3"].get("R_id:greedy", {}).get("vote5")
    if d:
        S.append({"label": "routing greedy, 5-perm vote", "x": list(range(1, 11)), "y": d["tool_per_start"], "mode": "both", "dash": True})
    plot(S, FIG / "p1e_position_sensitivity.svg", f"Position of the correct tool (1.5B, tool items, {a.split})", "position of the gold tool (1 = first of 10)",
         "correct-tool accuracy", ylim=(0.3, 1.0))
    # 3. registry-size scalability
    S = []
    sc = A["E4"].get("scale", {})
    Rs = sorted(int(r) for r in sc)
    for k, lab in (("cpu:bm25:thr", "BM25"), ("full>1.5b:R_id:thr", "1.5B routing thr (all K)"), ("full>1.5b:N_name:thr", "1.5B native thr (all K)"),
                   ("full>7b:R_id:greedy", "7B (all K)"), ("bm255>7b:R_id:greedy", "BM25 top-5 -> 7B"), ("bm255>1.5b:N_name:thr", "BM25 top-5 -> 1.5B native"),
                   ("emb5>1.5b:N_name:thr", "bge-m3 top-5 -> 1.5B native")):
        xs, ys = [], []
        for R in Rs:
            v = sc[str(R)]["fixed"].get(k)
            if v:
                xs.append(R)
                ys.append(v["joint_accuracy"])
        if xs:
            S.append({"label": lab, "x": xs, "y": ys, "mode": "both"})
    xs = [R for R in Rs if "H_acc" in sc[str(R)]["selected_eval"]]
    if xs:
        S.append({"label": "gated hybrid (H_acc)", "x": xs, "y": [sc[str(R)]["selected_eval"]["H_acc"]["joint_accuracy"] for R in xs], "mode": "both", "dash": True})
    plot(S, FIG / "p1e_scalability.svg", f"Registry size (scale track, {a.split})", "candidate tools in the registry (log)", "joint routing accuracy", xlog=True)
    # 4 / 5. accuracy vs latency and cost (core)
    core = A["E4"].get("core", {})
    pts = {k: v for k, v in core.get("fixed", {}).items()} | {f"hybrid {k}": v for k, v in core.get("selected_eval", {}).items()}
    for xk, fname, xl in (("latency_p95_ms", "p1e_accuracy_latency.svg", "P95 latency per request, ms (log)"),
                          ("usd_per_1k_illustrative", "p1e_accuracy_cost.svg", "illustrative $ per 1,000 requests (log)")):
        S = []
        groups = {"CPU only": lambda k: k.startswith("cpu"), "1.5B": lambda k: ">1.5b" in k and not k.startswith("hybrid"),
                  "7B": lambda k: ">7b" in k and not k.startswith("hybrid"), "gated hybrids": lambda k: k.startswith("hybrid")}
        for g, f in groups.items():
            ks = [k for k in pts if f(k) and pts[k].get(xk)]
            if ks:
                S.append({"label": g, "x": [max(pts[k][xk], 1e-6) for k in ks], "y": [pts[k]["joint_accuracy"] for k in ks], "mode": "scatter",
                          "text": [k.replace("hybrid ", "") if g == "gated hybrids" else "" for k in ks]})
        plot(S, FIG / fname, ("Accuracy vs latency" if "lat" in xk else "Accuracy vs cost") + sfx, xl, "joint routing accuracy", xlog=True)
    # 6. fallback rate vs accuracy (dev configuration search)
    S = []
    for k, v in sorted(core.get("dev_fallback_curve", {}).items()):
        xs = sorted(float(x) for x in v)
        S.append({"label": k.replace("gate:", "BM25 gate -> ").replace("3stage:1.5b", "BM25 -> 1.5B -> 7B"), "x": xs,
                  "y": [v[str(x)] if str(x) in v else v[x] for x in xs], "mode": "line"})
    if core.get("dev_7b_reference"):
        S.append({"label": "7B alone (dev)", "x": [0, 1], "y": [core["dev_7b_reference"]] * 2, "mode": "line", "dash": True, "color": "#111"})
    plot(S, FIG / "p1e_fallback_vs_accuracy.svg", "LLM fallback rate vs best dev accuracy (gate grid, dev)", "fraction of requests escalated to an LLM",
         "best joint accuracy at that rate (dev)")
    print("figures written to", FIG)
    return 0


if __name__ == "__main__":
    sys.exit(main())
