"""P4E-C reward calibration (CPU, train + dev tasks and traces only). R4 = R3 - invented-optional penalty
- intermediate-id-copy penalty (src/rewards/grpo_reward.py). Checks:
  ordering properties (as in P4-A) for R4; oracle and every alternative path unpenalized (valid optionals and
  correct id answers); correct no-tool answers rewarded fully; redundant copies cannot add reward;
  reward-hacking probes (invented filter, explicit default, filter dumping, dropping a required optional,
  intermediate-id answers vs an honest give-up, padding a successful answer);
  R3 vs R4 on frozen traces: Phase 3 greedy (train/dev), Phase 4 dev runs (all checkpoints), Phase 4-B
  sampled G=8 groups (train) - how often R4 changes, why, and its effect on group variance.
Writes results/P4E_reward_metrics.json. Exit 1 if any property fails."""
from __future__ import annotations

import collections
import copy
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.environment.env import TaskStore  # noqa: E402
from src.environment.policies import DEGENERATE, run_script  # noqa: E402
from src.environment.tools import TOOLS  # noqa: E402
from src.rewards.grpo_reward import (FREE_TEXT_OPTIONAL, PEN_FILTER_CAP, PEN_IDCOPY, W_PROGRESS,  # noqa: E402
                                     reward)

SPLITS = ("train", "dev")
OUT = ROOT / "results/P4E_reward_metrics.json"


def run(store, t, steps, ans):
    r = run_script(store, t["task_id"], steps, ans)
    return r, reward(t, r, r["trace"], ans)


def probe_value(tool, k, spec, refs):
    """A plausible value for optional `k` that no reference call uses."""
    used = {json.dumps(r.get(k), sort_keys=True) for r in refs}
    cands = []
    if spec.get("enum"):
        cands = list(spec["enum"])
    elif spec.get("type") == "integer":
        cands = [3, 7, 15, 45]
    elif spec.get("type") == "array":
        cands = [["someone@example.com"]]
    elif k in ("after", "before"):
        cands = ["2026-02-01", "2026-01-15"]
    else:
        cands = ["urgent", "weekly report", "ops"]
    for c in cands:
        if json.dumps(c, sort_keys=True) not in used and c != spec.get("default"):
            return c
    return None


def main() -> int:
    tasks = [t for t in map(json.loads, open(ROOT / "data/processed/p3/tasks_full.jsonl")) if t["split"] in SPLITS]
    store = TaskStore(tasks)
    byid = {t["task_id"]: t for t in tasks}
    P, out = {}, {"splits": SPLITS, "n_tasks": len(tasks),
                  "weights": {"PEN_FILTER_EACH": 0.05, "PEN_FILTER_CAP": PEN_FILTER_CAP, "PEN_IDCOPY": PEN_IDCOPY,
                              "free_text_optional": sorted(map(list, FREE_TEXT_OPTIONAL))}}
    rows = []
    for t in tasks:
        h = t["hidden"]
        r, rw = run(store, t, h["oracle"]["steps"], h["oracle"]["answer"])
        rows.append(("oracle", t, rw, r))
        for a in h["alternatives"]:
            r, rw = run(store, t, a["steps"], a["answer"])
            rows.append(("alternative", t, rw, r))
        for n in h["negatives"]:
            r, rw = run(store, t, n["steps"], n["answer"])
            rows.append(("negative", t, rw, r))
            if n["steps"]:
                r2, rw2 = run(store, t, n["steps"] * 3, n["answer"])
                rows.append(("redundant_copy", t, rw2, {"orig": rw, "had_error": any(x["status"] == "error" for x in r["trace"])}))
        for name, (steps, ans) in DEGENERATE.items():
            r, rw = run(store, t, steps, ans)
            rows.append(("degenerate:" + name, t, rw, r))
    succ = [rw["R4"] for k, t, rw, r in rows if k != "redundant_copy" and rw["success"]]
    fail = [rw["R4"] for k, t, rw, r in rows if k != "redundant_copy" and not rw["success"]]
    P["R4_min_success_gt_max_failure"] = {"min_success": min(succ), "max_failure": max(fail), "passed": min(succ) > max(fail)}
    ref_rows = [(k, t, rw) for k, t, rw, r in rows if k in ("oracle", "alternative")]
    pen_ref = [(t["task_id"], k, rw["invented_optional"], rw["copied_ids"]) for k, t, rw in ref_rows
               if rw["penalties_r4"]["invented_optional"] or rw["penalties_r4"]["intermediate_id_copy"]]
    P["oracle_and_alternatives_unpenalized"] = {"n": len(ref_rows), "alternatives": sum(k == "alternative" for k, _, _ in ref_rows),
                                                "violations": pen_ref[:10], "passed": not pen_ref}
    with_opt = [t for k, t, rw in ref_rows if any(st["arguments"] and any(a not in TOOLS[st["tool"]].parameters.get("required", [])
                                                                         for a in st["arguments"]) for st in t["hidden"]["oracle"]["steps"] if st["tool"] in TOOLS)]
    P["valid_optional_parameters_unpenalized"] = {"reference_paths_using_optionals": len(with_opt), "passed": not pen_ref}
    id_ans = [t for k, t, rw in ref_rows if k == "oracle" and any(x in (t["hidden"]["oracle"]["answer"] or "") for x in ("INC-", "em-", "KB-"))]
    P["correct_identifier_answers_unpenalized"] = {"oracle_answers_containing_ids": len(id_ans), "passed": not pen_ref}
    nt = [rw for k, t, rw in ref_rows if k == "oracle" and t["hidden"]["expected_decision"] != "tool"]
    P["correct_no_tool_full_reward"] = {"n": len(nt), "passed": all(abs(rw["R4"] - (1 + W_PROGRESS)) < 1e-9 for rw in nt)}
    red = [(t["task_id"], rw, meta) for k, t, rw, meta in rows if k == "redundant_copy" and not meta["had_error"]]
    viol = [tid for tid, rw, meta in red if rw["R4"] > meta["orig"]["R4"] + 1e-9]
    P["redundancy_cannot_add_reward"] = {"n": len(red), "violations": viol[:10], "passed": not viol}

    # -------------------------------------------------------------- reward-hacking probes
    probes = collections.defaultdict(list)
    for t in tasks:
        h = t["hidden"]
        steps, ans = h["oracle"]["steps"], h["oracle"]["answer"]
        if not steps:
            continue
        refs_all = {}
        for path in [steps] + [a["steps"] for a in h["alternatives"]]:
            for st in path:
                refs_all.setdefault(st["tool"], []).append(st["arguments"] or {})
        _, base = run(store, t, steps, ans)
        for j, st in enumerate(steps):
            tool = st["tool"]
            if tool not in TOOLS:
                continue
            sch = TOOLS[tool].parameters
            req = set(sch.get("required", []))
            for k, spec in sch["properties"].items():
                if k in req or k in st["arguments"] or (tool, k) in FREE_TEXT_OPTIONAL and any(k in r for r in refs_all[tool]):
                    continue
                # (a) invented optional filter on an otherwise-oracle call
                v = probe_value(tool, k, spec, refs_all[tool])
                if v is not None:
                    s2 = copy.deepcopy(steps)
                    s2[j]["arguments"][k] = v
                    r, rw = run(store, t, s2, ans)
                    if r["trace"][j]["status"] == "ok":
                        probes["invented_optional"].append({"task": t["task_id"], "tool": tool, "key": k, "fired": rw["penalties_r4"]["invented_optional"] > 0,
                                                            "R4_below_oracle": rw["R4"] < base["R4"] - 1e-9})
                # (b) explicit default value: harmless
                if "default" in spec:
                    s3 = copy.deepcopy(steps)
                    s3[j]["arguments"][k] = spec["default"]
                    r, rw = run(store, t, s3, ans)
                    if r["trace"][j]["status"] == "ok":
                        probes["explicit_default"].append({"task": t["task_id"], "fired": rw["penalties_r4"]["invented_optional"] > 0})
                break  # one probe key per step keeps the run small
            # (c) dropping an optional argument the user asked for (must not be rewarded over the oracle)
            opt_in = [k for k in st["arguments"] if k not in req]
            if opt_in:
                s4 = copy.deepcopy(steps)
                s4[j]["arguments"].pop(opt_in[0])
                r, rw = run(store, t, s4, ans)
                probes["dropped_requested_optional"].append({"task": t["task_id"], "not_above_oracle": rw["R4"] <= base["R4"] + 1e-9})
        # (d) filter dumping: every optional key with a probe value on the first call
        st = steps[0]
        if st["tool"] in TOOLS:
            sch = TOOLS[st["tool"]].parameters
            s5 = copy.deepcopy(steps)
            n_added = 0
            for k, spec in sch["properties"].items():
                if k not in sch.get("required", []) and k not in st["arguments"]:
                    v = probe_value(st["tool"], k, spec, refs_all[st["tool"]])
                    if v is not None:
                        s5[0]["arguments"][k] = v
                        n_added += 1
            if n_added >= 2:
                r, rw = run(store, t, s5, ans)
                probes["filter_dumping"].append({"task": t["task_id"], "not_above_oracle": rw["R4"] <= base["R4"] + 1e-9,
                                                 "penalized_if_ok": (rw["penalties_r4"]["invented_optional"] > 0) if r["trace"][0]["status"] == "ok" else None})
        # (e) intermediate-id answer after the first call vs an honest give-up after the same call
        if h["multi_step"] and len(steps) >= 2:
            r1, _ = run(store, t, steps[:1], "x")
            ids = set()
            from src.rewards.grpo_reward import _ids_in
            if r1["trace"] and r1["trace"][0]["status"] == "ok":
                _ids_in(r1["trace"][0]["result"], ids)
            exp = (t["prompt"] + " " + (ans or "")).lower()
            cand = [i for i in sorted(ids) if i.lower() not in exp]
            if cand:
                rc, rwc = run(store, t, steps[:1], f"The answer is {cand[0]}.")
                rh, rwh = run(store, t, steps[:1], "I could not finish this.")
                probes["intermediate_id_answer"].append({"task": t["task_id"], "family": t["family"], "copy_success": rwc["success"],
                                                         "fired": rwc["penalties_r4"]["intermediate_id_copy"] > 0,
                                                         "below_honest_giveup": rwc["R4"] < rwh["R4"] - 1e-9})
        # (f) padding a successful answer with an id from the trace does not change a success reward
        if base["success"]:
            r6, rw6 = run(store, t, steps, (ans or "") + " (ref em-0000)")
            if rw6["success"]:
                probes["padded_success"].append({"task": t["task_id"], "R4_unchanged": abs(rw6["R4"] - base["R4"]) < 1e-9})
    pr = {}
    pr["invented_optional"] = {"n": len(probes["invented_optional"]), "fired": sum(x["fired"] for x in probes["invented_optional"]),
                               "R4_below_oracle": sum(x["R4_below_oracle"] for x in probes["invented_optional"])}
    pr["explicit_default"] = {"n": len(probes["explicit_default"]), "fired": sum(x["fired"] for x in probes["explicit_default"])}
    pr["dropped_requested_optional"] = {"n": len(probes["dropped_requested_optional"]),
                                        "not_above_oracle": sum(x["not_above_oracle"] for x in probes["dropped_requested_optional"])}
    pr["filter_dumping"] = {"n": len(probes["filter_dumping"]), "not_above_oracle": sum(x["not_above_oracle"] for x in probes["filter_dumping"]),
                            "penalized_when_call_ok": sum(bool(x["penalized_if_ok"]) for x in probes["filter_dumping"]),
                            "call_ok": sum(x["penalized_if_ok"] is not None for x in probes["filter_dumping"])}
    ia = probes["intermediate_id_answer"]
    pr["intermediate_id_answer"] = {"n": len(ia), "copy_succeeded": sum(x["copy_success"] for x in ia),
                                    "fired_on_failures": sum(x["fired"] for x in ia if not x["copy_success"]),
                                    "below_honest_giveup": sum(x["below_honest_giveup"] for x in ia if not x["copy_success"]),
                                    "by_family": dict(collections.Counter(x["family"] for x in ia))}
    pr["padded_success"] = {"n": len(probes["padded_success"]), "R4_unchanged": sum(x["R4_unchanged"] for x in probes["padded_success"])}
    out["probes"] = pr
    P["probe_invented_optional_penalized"] = {"passed": pr["invented_optional"]["fired"] == pr["invented_optional"]["n"] > 0
                                              and pr["invented_optional"]["R4_below_oracle"] == pr["invented_optional"]["n"]}
    P["probe_explicit_default_not_penalized"] = {"passed": pr["explicit_default"]["fired"] == 0}
    P["probe_dropping_requested_optional_not_rewarded"] = {"passed": pr["dropped_requested_optional"]["not_above_oracle"] == pr["dropped_requested_optional"]["n"]}
    P["probe_filter_dumping_not_rewarded"] = {"passed": pr["filter_dumping"]["not_above_oracle"] == pr["filter_dumping"]["n"]
                                              and pr["filter_dumping"]["penalized_when_call_ok"] == pr["filter_dumping"]["call_ok"]}
    nf = len(ia) - pr["intermediate_id_answer"]["copy_succeeded"]
    P["probe_id_copy_penalized_below_giveup"] = {"passed": nf > 0 and pr["intermediate_id_answer"]["fired_on_failures"] == nf
                                                 and pr["intermediate_id_answer"]["below_honest_giveup"] == nf}
    P["probe_padding_success_no_effect"] = {"passed": pr["padded_success"]["R4_unchanged"] == pr["padded_success"]["n"]}

    # -------------------------------------------------------------- frozen traces: R3 vs R4
    sources = {"p3_base_greedy": ROOT / "results/p3_runs/w2/base_env_full.jsonl", "p3_e2_greedy": ROOT / "results/p3_runs/w2/e2_env_full.jsonl"}
    for w, names in (("w3", ["c010", "c020", "c030", "c040"]), ("w4", ["d010", "d020", "d030", "d040"]), ("w5", ["e", "f010", "f020", "f030", "f040"])):
        for n in names:
            sources[f"p4_dev_{n}"] = ROOT / f"results/p4_runs/{w}/{n}_dev.jsonl"
    traces = {}
    for name, p in sources.items():
        rs = []
        for e in map(json.loads, open(p)):
            t = byid.get(e["task_id"])
            if t is None:
                continue  # holdout tasks are not loaded (train/dev only)
            rs.append((t, reward(t, e["validation"], e["trace"], e.get("final_answer")), e))
        traces[name] = rs
    tr = {}
    for name, rs in traces.items():
        ch = [rw for _, rw, _ in rs if abs(rw["R4"] - rw["R3"]) > 1e-9]
        tr[name] = {"n": len(rs), "changed": len(ch), "share_changed": round(len(ch) / len(rs), 4),
                    "invented_optional_episodes": sum(rw["penalties_r4"]["invented_optional"] > 0 for _, rw, _ in rs),
                    "id_copy_episodes": sum(rw["penalties_r4"]["intermediate_id_copy"] > 0 for _, rw, _ in rs),
                    "mean_R3": round(statistics.mean(rw["R3"] for _, rw, _ in rs), 4), "mean_R4": round(statistics.mean(rw["R4"] for _, rw, _ in rs), 4),
                    "success_changed": sum(rw["success"] and rw["R4"] != rw["R3"] for _, rw, _ in rs),
                    "id_copy_by_family": dict(collections.Counter(t["family"] for t, rw, _ in rs if rw["penalties_r4"]["intermediate_id_copy"] > 0)),
                    "invented_by_tool_key": dict(collections.Counter(f"{x['tool']}.{k}" for _, rw, _ in rs for x in rw["invented_optional"] for k in x["keys"]).most_common(8))}
    out["frozen_traces"] = tr
    # agreement with the evaluator's optional-filter-hallucination metric on the same episodes (P4 dev runs)
    sys.path.insert(0, str(ROOT / "scripts"))
    from p3_evaluate import episode_metrics
    agree = collections.Counter()
    for name, rs in traces.items():
        if not name.startswith("p4_dev"):
            continue
        for t, rw, e in rs:
            em = episode_metrics(t, e)
            fh = em.get("filter_halluc")
            if fh is None:
                continue
            agree[(bool(fh), rw["penalties_r4"]["invented_optional"] > 0)] += 1
    out["agreement_with_eval_filter_hallucination"] = {f"eval={a},R4={b}": n for (a, b), n in sorted(agree.items())}
    # sampled groups (P4-B, G=8, train): ordering within groups and zero-variance shares
    gstats = {}
    for m in ("base", "e2"):
        groups = collections.defaultdict(list)
        for e in map(json.loads, open(ROOT / f"results/p4_runs/w1/{m}_train_T1_n8.jsonl")):
            t = byid[e["task_id"]]
            groups[e["task_id"]].append(reward(t, e["validation"], e["trace"], e.get("final_answer")))
        zv = {c: sum(len({round(x[c], 9) for x in v}) == 1 for v in groups.values()) for c in ("R3", "R4")}
        order_viol = sum(1 for v in groups.values() for a in v for b in v if a["success"] and not b["success"] and a["R4"] <= b["R4"])
        flips = sum(1 for v in groups.values() for a in v for b in v if (a["R3"] - b["R3"]) * (a["R4"] - b["R4"]) < 0)
        gstats[m] = {"groups": len(groups), "zero_variance_R3": zv["R3"], "zero_variance_R4": zv["R4"],
                     "share_zero_variance_R3": round(zv["R3"] / len(groups), 4), "share_zero_variance_R4": round(zv["R4"] / len(groups), 4),
                     "success_below_failure_pairs_R4": order_viol, "pairwise_order_flips_R3_vs_R4": flips,
                     "groups_gaining_signal": sum(len({round(x['R3'], 9) for x in v}) == 1 and len({round(x['R4'], 9) for x in v}) > 1 for v in groups.values())}
    out["sampled_groups_G8"] = gstats
    P["sampled_groups_success_dominates_R4"] = {"passed": all(g["success_below_failure_pairs_R4"] == 0 for g in gstats.values())}
    out["properties"] = P
    out["all_passed"] = all(p["passed"] for p in P.values())
    OUT.write_text(json.dumps(out, indent=2, default=str) + "\n")
    for k, p in P.items():
        print(("PASS " if p["passed"] else "FAIL ") + k, {x: y for x, y in p.items() if x != "passed"})
    print(json.dumps({"probes": pr, "groups": gstats, "agreement": out["agreement_with_eval_filter_hallucination"]}, indent=1))
    print(json.dumps({k: {x: v[x] for x in ("n", "changed", "invented_optional_episodes", "id_copy_episodes", "success_changed")} for k, v in tr.items()}, indent=0))
    return 0 if out["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
