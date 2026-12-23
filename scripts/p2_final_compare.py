"""Phase 2 pre-registered final comparison (D-028 / D-030): base (E0) vs the selected SFT model (E2).

Inputs : results/p2_runs/w4/p2_final_{E0,E2}_{holdout,confirm,latency}.jsonl (+ .meta.json)
         results/p1_runs/p1d_full_holdout_native.jsonl (P1 base-model holdout run, secondary reference)
Outputs: results/P2_comparison.json, results/P2_failure_transitions_holdout.csv
         (also appended, with split=holdout, to results/P2_failure_transitions.csv)

Holdout: all brief-§7 metrics, paired statistics, transitions, per-category CIs, and the D-018
sensitivity analyses (without the 84 schema-invalid-gold samples and the 15 gold answers the official
checker rejects; split by xLAM tool-family overlap). Confirmatory set: official checker only.
"""
from __future__ import annotations

import csv
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dataset_audit import load_bfcl, tool_family  # noqa: E402
from scripts.p2_evaluate import (B, SEED, boot, mcnemar_exact, metrics, paired_boot_diff,  # noqa: E402
                                 score_run, transitions)
from src.datasets.schema import validate_sample  # noqa: E402

RUNS = ROOT / "results" / "p2_runs" / "w4"
RES = ROOT / "results"


def paired(ref: dict, new: dict, ids: list[str], rnd) -> dict:
    a = [float(ref[i]["official_valid"]) for i in ids]
    b = [float(new[i]["official_valid"]) for i in ids]
    n01 = sum(x == 0 and y == 1 for x, y in zip(a, b))
    n10 = sum(x == 1 and y == 0 for x, y in zip(a, b))
    return {"n": len(ids), "ref_accuracy": sum(a) / len(a), "new_accuracy": sum(b) / len(b),
            "delta": (sum(b) - sum(a)) / len(a), "delta_ci95": paired_boot_diff(a, b, rnd),
            "fixed": n01, "broken": n10, "mcnemar_exact_p": mcnemar_exact(n01, n10)}


def gold_failing_ids() -> set[str]:
    """Holdout/dev BFCL ids whose canonical gold answer the official checker rejects (P1 suite)."""
    suite = RES / "P1_scorer_suite.jsonl"
    off = RES / "P1_scorer_suite.official.jsonl"
    rows = [json.loads(l) for l in suite.read_text().splitlines()]
    offs = [json.loads(l) for l in off.read_text().splitlines()]
    assert len(rows) == len(offs)
    return {r["sample_id"] for r, o in zip(rows, offs) if r["variant"] == "gold" and not o["valid"]}


def official_confirm(path: Path) -> list[dict]:
    out = path.with_suffix(".official.jsonl")
    if not out.exists():
        subprocess.run([str(ROOT / ".venv-bfcl/bin/python"), "-I", str(ROOT / "scripts/official_bfcl_score.py"),
                        str(path), str(out), "--verify-data"], check=True)
    return [json.loads(l) for l in out.read_text().splitlines()]


def main() -> int:
    rnd = random.Random(SEED)
    samples = {s["sample_id"]: s for s in load_bfcl()[0]}
    splits = json.loads((ROOT / "data/splits/bfcl_v4_p1_splits.json").read_text())
    hold = set(splits["splits"]["holdout"])
    runs = {"E0": RUNS / "p2_final_E0_holdout.jsonl", "E2": RUNS / "p2_final_E2_holdout.jsonl",
            "E0_P1": ROOT / "results/p1_runs/p1d_full_holdout_native.jsonl"}
    scored, res = {}, {"primary": "official BFCL accuracy on the frozen holdout, E2 vs same-window E0",
                       "split_hash": splits["split_hash"], "runs": {}, "paired": {}, "transitions": {}}
    for name, p in runs.items():
        rows, meta = score_run(p, samples, "holdout")
        assert {r["sample_id"] for r in rows} == hold, name
        scored[name] = {r["sample_id"]: r for r in rows}
        m = metrics(rows, meta, rnd)
        for c in m["per_category"]:
            acc = [float(r["official_valid"]) for r in rows if r["category"] == c]
            m["per_category"][c]["official_accuracy_ci95"] = boot(acc, rnd)
        res["runs"][name] = {"file": str(p.relative_to(ROOT)), "model": meta.get("model"),
                             "weights_sha256": meta.get("weights_sha256"), **m}
    ids = sorted(hold)
    E0, E2, P1 = scored["E0"], scored["E2"], scored["E0_P1"]
    res["paired"]["E2_vs_E0"] = paired(E0, E2, ids, rnd)
    res["paired"]["E2_vs_E0_P1"] = paired(P1, E2, ids, rnd)
    res["paired"]["E0_vs_E0_P1 (decoding noise)"] = paired(P1, E0, ids, rnd)
    for lab, keep in (("tool_required", lambda i: E0[i]["needs_call"]), ("no_tool", lambda i: not E0[i]["needs_call"])):
        res["paired"][f"E2_vs_E0[{lab}]"] = paired(E0, E2, [i for i in ids if keep(i)], rnd)
    cats = sorted({E0[i]["category"] for i in ids})
    res["paired_by_category"] = {c: paired(E0, E2, [i for i in ids if E0[i]["category"] == c], rnd) for c in cats}
    res["transitions"]["E2_vs_E0"] = transitions(list(E0.values()), list(E2.values()))

    # ---- sensitivity (D-018) and contamination-proxy splits
    bad_schema = {i for i in ids if samples[i]["expected_tool_calls"] and validate_sample(samples[i])}
    gold_fail = gold_failing_ids() & hold
    xlam_fam = {tool_family(t["name"]) for l in (ROOT / "data/processed/p2/xlam.train.jsonl").read_text().splitlines()
                for t in json.loads(l)["tools"]}
    fam_overlap = {i for i in ids if any(tool_family(t["name"]) in xlam_fam for t in samples[i]["tools"])}
    res["sensitivity"] = {
        "excluded_schema_invalid_gold": len(bad_schema), "excluded_gold_rejected_by_official": len(gold_fail),
        "without_both": paired(E0, E2, [i for i in ids if i not in bad_schema | gold_fail], rnd),
        "only_schema_invalid_gold": paired(E0, E2, sorted(bad_schema), rnd),
        "xlam_tool_family_overlap": paired(E0, E2, sorted(fam_overlap), rnd),
        "no_xlam_tool_family_overlap": paired(E0, E2, [i for i in ids if i not in fam_overlap], rnd),
    }

    # ---- success criteria (brief §10, D-028)
    r0, r2 = res["runs"]["E0"], res["runs"]["E2"]
    pe = res["paired"]["E2_vs_E0"]
    res["success_criteria"] = {
        "overall_gain_ge_3pp": {"value_pp": round(100 * pe["delta"], 2), "ci95_pp": [round(100 * x, 2) for x in pe["delta_ci95"]],
                                "met": pe["delta"] >= 0.03},
        "unnecessary_call_rate_reduced": {"E0": r0["unnecessary_tool_call_rate"], "E2": r2["unnecessary_tool_call_rate"],
                                          "met": r2["unnecessary_tool_call_rate"] < r0["unnecessary_tool_call_rate"]},
        "tool_required_no_material_regression(>=-2pp)": {
            "delta_pp": round(100 * res["paired"]["E2_vs_E0[tool_required]"]["delta"], 2),
            "met": res["paired"]["E2_vs_E0[tool_required]"]["delta"] >= -0.02},
        "argument_value_accuracy_improved": {"E0": r0["argument_value_accuracy"], "E2": r2["argument_value_accuracy"],
                                             "met": r2["argument_value_accuracy"] > r0["argument_value_accuracy"]},
        "json_validity_ge_99": {"E2": r2["json_validity"], "met": r2["json_validity"] >= 0.99},
    }

    # ---- confirmatory set (official only)
    conf = {}
    for name in ("E0", "E2"):
        conf[name] = {r["id"]: r for r in official_confirm(RUNS / f"p2_final_{name}_confirm.jsonl")}
    cids = sorted(conf["E0"])
    cres = {"n": len(cids)}
    for grp, sel in (("all", lambda c: True), ("simple_java", lambda c: c == "simple_java"),
                     ("simple_javascript", lambda c: c == "simple_javascript"),
                     ("live_relevance", lambda c: c == "live_relevance")):
        ii = [i for i in cids if sel(conf["E0"][i]["category"])]
        a = [float(conf["E0"][i]["valid"]) for i in ii]
        b = [float(conf["E2"][i]["valid"]) for i in ii]
        n01 = sum(x == 0 and y == 1 for x, y in zip(a, b))
        n10 = sum(x == 1 and y == 0 for x, y in zip(a, b))
        cres[grp] = {"n": len(ii), "E0": sum(a) / len(a), "E2": sum(b) / len(b), "E0_ci95": boot(a, rnd),
                     "E2_ci95": boot(b, rnd), "delta_ci95": paired_boot_diff(a, b, rnd),
                     "fixed": n01, "broken": n10, "mcnemar_exact_p": mcnemar_exact(n01, n10)}
    res["confirmatory"] = cres

    # ---- single-stream latency (50 smoke prompts, sequential)
    res["latency_sequential_smoke50"] = {
        n: json.loads((RUNS / f"p2_final_{n}_latency.jsonl.meta.json").read_text()).get("latency_s") for n in ("E0", "E2")}
    res["run_meta"] = {p.name: {k: v for k, v in json.loads(p.read_text()).items()
                                if k in ("model", "weights_sha256", "n", "generation_wall_s", "output_tokens",
                                         "truncated", "output_tokens_per_s", "model_load_s", "finished_at")}
                       for p in sorted(RUNS.glob("p2_final_*.meta.json"))}
    res["bootstrap_resamples"] = B
    (RES / "P2_comparison.json").write_text(json.dumps(res, indent=2) + "\n")

    # transitions CSV (holdout) + append to the main transitions file
    t = res["transitions"]["E2_vs_E0"]
    lines = []
    for k, v in t["overall"].items():
        lines.append(["holdout", "E0", "E2", "ALL", k, v])
    for g, d in t["by_group"].items():
        for k, v in d.items():
            lines.append(["holdout", "E0", "E2", g, k, v])
    for k, v in t["decision"].items():
        lines.append(["holdout", "E0", "E2", "invoke_decision", k, v])
    for k in ("n_both_invoked_tool_required", "fixed", "broken"):
        lines.append(["holdout", "E0", "E2", "execution_given_both_invoked", k, t["execution_given_both_invoked"][k]])
    with (RES / "P2_failure_transitions_holdout.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "reference", "experiment", "group", "measure", "count"])
        w.writerows(lines)
    main_csv = RES / "P2_failure_transitions.csv"
    kept = [r for r in csv.reader(main_csv.read_text().splitlines()) if r and r[0] != "holdout"]
    with main_csv.open("w", newline="") as f:
        csv.writer(f).writerows(kept + lines)

    print(json.dumps({"paired": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                                 for k, v in res["paired"].items()},
                      "success": {k: v["met"] for k, v in res["success_criteria"].items()},
                      "confirm_all": res["confirmatory"]["all"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
