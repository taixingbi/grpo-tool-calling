"""Baseline (D-080): frontier-model routing baseline vs the original Baseline routers on the P1-B confirm split (CPU).

  python paper1-tool-routing/scripts/baseline_frontier.py --run <bedrock-runtime>/results/tool_routing/<run_id>
Inputs: the bedrock-runtime run (results.jsonl per item, manifest.json, summary.json; per-item files stay local) and
the stored per-item Baseline outputs results/paper1_runs/{cpu,w1b,shared7b}/*.jsonl (confirm, default variant).
Metrics use p1_compare.summary (the definitions of results/P1_routing_comparison.json). For the frontier model,
end-to-end accuracy counts API failures as wrong (outcome "api_failure" -> invalid_output); conditional accuracy drops
them. Paired comparisons on identical items: cluster bootstrap (4,000; seed 0) with the request (pid) as the cluster,
so the 5 candidate-scale variants of one request are resampled together, and exact McNemar.
Writes results/BASELINE_frontier_comparison.json (aggregates only) and reports/figures/baseline_frontier_*.svg.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-tool-routing/scripts"))
from p1_compare import summary  # noqa: E402
from routing import evalx as X  # noqa: E402
from routing.svgplot import plot  # noqa: E402

BASE = {"Random (uniform)": "cpu/random_uniform.jsonl", "Random (label prior)": "cpu/random_prior.jsonl", "BM25": "cpu/bm25.jsonl",
        "BGE-M3 embedding": "cpu/embedding.jsonl", "Qwen2.5-1.5B zero-shot (routing prompt)": "w1b/base_zero_main.jsonl",
        "Qwen2.5-1.5B native tool format": "w1b/base_native_main.jsonl", "Qwen2.5-7B zero-shot (routing prompt)": "shared7b/q7b_zero_main.jsonl"}
CORE = ("seen", "unseen_tool", "unseen_family", "hard")
FRONTIER = "Kimi K3.1 zero-shot (routing prompt; Bedrock)"


def pid(i):
    return i.split(".")[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    a = ap.parse_args()
    bench = ROOT / "data/processed/paper1/bench/confirm.jsonl"
    want = json.loads((ROOT / "data/manifests/derived/paper1_bench.json").read_text())["files"]["confirm"]["sha256"]
    assert hashlib.sha256(bench.read_bytes()).hexdigest() == want
    items = {e["id"]: e for e in map(json.loads, open(bench))}
    man = json.loads((a.run / "manifest.json").read_text())
    assert man["dataset"]["sha256"] == want and man["split"] == "confirm" and man["limit"] is None
    latest = {}
    for r in map(json.loads, open(a.run / "results.jsonl")):
        if r["ok"] or not latest.get(r["id"], {}).get("ok"):
            latest[r["id"]] = r
    assert set(latest) <= set(items)
    fr_e2e, fr_cond = [], []
    for i, e in items.items():
        r = latest.get(i)
        if r is None or not r["ok"]:
            fr_e2e.append({"id": i, "track": e["track"], "label": e["label"], "k": e["k"], "outcome": "invalid_output", "api_failure": True})
        else:
            row = {"id": i, "track": e["track"], "label": e["label"], "k": e["k"], "outcome": r["outcome"], "truncated": r.get("truncated")}
            fr_e2e.append(row)
            fr_cond.append(row)
    runs = {}
    for name, f in BASE.items():
        rows = [r for r in map(json.loads, open(ROOT / "results/paper1_runs" / f)) if r["split"] == "confirm" and r.get("variant", "default") == "default"]
        assert {r["id"] for r in rows} == set(items), name
        runs[name] = rows
    runs[FRONTIER] = fr_e2e

    def block(rows):
        d = {"all_5600": summary(rows), "core_4100": summary([r for r in rows if r["track"] != "scale"])}
        for t in CORE + ("scale",):
            d[t] = summary([r for r in rows if r["track"] == t])
        d["scale_by_k"] = {str(k): summary([r for r in rows if r["track"] == "scale" and r["k"] == k]) for k in (5, 10, 20, 50, 100)}
        d["core_no_call_items"] = summary([r for r in rows if r["track"] != "scale" and r["label"] == "no_call"])
        nk = collections.defaultdict(list)
        for r in rows:
            if r["label"] == "no_call" and r["track"] != "scale":
                nk[items[r["id"]]["provenance"]["nocall_kind"]].append(r)
        d["core_no_call_by_kind"] = {k: summary(v) for k, v in sorted(nk.items())}
        fam = collections.defaultdict(list)
        for r in rows:
            if r["track"] == "unseen_family":
                fam[items[r["id"]]["provenance"]["source"].split("_")[0]].append(r)
        d["unseen_family_by_source"] = {k: summary(v) for k, v in sorted(fam.items())}
        return d
    OUT = {"decision": "D-080", "benchmark": {"path": str(bench.relative_to(ROOT)), "sha256": want, "n": len(items)},
           "classification": "additional descriptive baseline comparison on the already-inspected P1-B confirm split",
           "frontier_run": {k: man[k] for k in ("run_id", "created_utc", "dataset", "prompt", "research_repo", "bedrock_runtime_repo", "sdk")} |
                           {"model": man["config"]["model"], "region": man["config"]["region"], "max_tokens": man["config"]["max_tokens"],
                            "temperature": man["config"]["temperature"], "top_p": man["config"]["top_p"], "concurrency": man["config"]["concurrency"],
                            "requests_per_minute": man["config"]["requests_per_minute"], "max_attempts": man["config"]["max_attempts"],
                            "budget_usd": man["config"]["budget_usd"], "price_usd_per_mtok": man["config"]["price_usd_per_mtok"]},
           "methods": {k: block(v) for k, v in runs.items()}}
    OUT["frontier_conditional"] = block(fr_cond) if len(fr_cond) < len(items) else "identical to end-to-end (no API failures)"
    OUT["frontier_api_failures"] = sum(r.get("api_failure", False) for r in fr_e2e)
    OUT["frontier_truncated"] = sum(bool(r.get("truncated")) for r in fr_e2e)
    # paired comparisons (frontier - router), clusters = request pid
    corr = {k: {r["id"]: int(r["outcome"] in ("correct_tool", "correct_no_call")) for r in v} for k, v in runs.items()}
    P = {}
    for other in BASE:
        for sub, f in (("core_4100", lambda e: e["track"] != "scale"), ("scale_1500", lambda e: e["track"] == "scale"),
                       *((t, (lambda t: lambda e: e["track"] == t)(t)) for t in CORE),
                       ("core_no_call", lambda e: e["track"] != "scale" and e["label"] == "no_call"),
                       ("scale_k100", lambda e: e["track"] == "scale" and e["k"] == 100)):
            ids = sorted(i for i, e in items.items() if f(e))
            x, y = [corr[FRONTIER][i] for i in ids], [corr[other][i] for i in ids]
            P[f"{other} | {sub}"] = {**X.paired_bootstrap(x, y, clusters=[pid(i) for i in ids]), "mcnemar": X.mcnemar(x, y)}
    OUT["paired_frontier_minus_router"] = P
    # failure modes of the frontier model (core + scale)
    fm = collections.Counter()
    for r in fr_e2e:
        if r["outcome"] not in ("correct_tool", "correct_no_call"):
            kind = items[r["id"]]["provenance"].get("nocall_kind") if r["label"] == "no_call" else None
            fm[f"{r['track']}|{r['outcome']}{'|' + kind if kind else ''}"] += 1
    OUT["frontier_failure_modes"] = dict(fm.most_common())
    # agreement with the 7B on errors (are errors shared?)
    q7 = corr["Qwen2.5-7B zero-shot (routing prompt)"]
    core_ids = [i for i, e in items.items() if e["track"] != "scale"]
    fe = [i for i in core_ids if not corr[FRONTIER][i]]
    OUT["frontier_core_errors"] = {"n": len(fe), "also_wrong_for_7b": sum(not q7[i] for i in fe), "also_wrong_for_bm25": sum(not corr["BM25"][i] for i in fe)}
    (ROOT / "results/BASELINE_frontier_comparison.json").write_text(json.dumps(OUT, indent=1) + "\n")
    # figures
    fig = ROOT / "reports/figures"
    names = list(runs)
    S = [{"label": n, "x": [5, 10, 20, 50, 100], "y": [OUT["methods"][n]["scale_by_k"][str(k)]["joint_accuracy"] for k in (5, 10, 20, 50, 100)],
          "mode": "both"} for n in names if not n.startswith("Random")]
    plot(S, fig / "baseline_frontier_scale.svg", "P1-B confirm: joint accuracy vs candidate-set size K (300 requests per K)", "K (candidates)",
         "joint accuracy", xlog=True, ylim=(0.2, 1.0))
    tr = list(CORE) + ["core_no_call_items"]
    S = [{"label": n, "x": list(range(len(tr))), "y": [OUT["methods"][n][t]["joint_accuracy"] for t in tr], "mode": "both"}
         for n in names if not n.startswith("Random")]
    plot(S, fig / "baseline_frontier_tracks.svg", "P1-B confirm by track (0 seen, 1 unseen tools, 2 unseen families, 3 hard, 4 core NO_CALL items)",
         "track", "accuracy", xlim=(-0.3, len(tr) - 0.7), ylim=(0.3, 1.0))
    for n in names:
        m = OUT["methods"][n]
        print(f"{n:45s} core {m['core_4100']['joint_accuracy']:.4f} all {m['all_5600']['joint_accuracy']:.4f} NC {m['core_no_call_items']['joint_accuracy']:.4f} "
              f"seen {m['seen']['joint_accuracy']:.3f} uns {m['unseen_tool']['joint_accuracy']:.3f} fam {m['unseen_family']['joint_accuracy']:.3f} "
              f"hard {m['hard']['joint_accuracy']:.3f} K100 {m['scale_by_k']['100']['joint_accuracy']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
