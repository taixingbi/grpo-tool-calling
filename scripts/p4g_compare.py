"""Phase 4-G analysis of the live window (pre-registered in D-061 before any live run).

  python scripts/p4g_compare.py [--run-dir results/p4g_runs/w1] [--out results/P4G_comparison.json]
Conditions: s20w x {c0, c1, c2, c3, c4} and t3s43 x c0, on the same tasks and budgets:
  dev        P4-G dev (192)               diagnostics only
  confirm    P4-G confirm (288)           gates (D-061)
  p4fconfirm P4-F confirm, env format (402)  secondary / exploratory (used in P4-F)
  gsmconfirm GSM8K with tools offered, executed (250)
  bfcl_mt    BFCL multi-turn odd scenarios (400): s20w c0/c1, t3s43 c0
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.p3_evaluate import aggregate, episode_metrics  # noqa: E402
from scripts.p4_final_compare import paired  # noqa: E402
from scripts.p4f_metrics import bfcl_mt, env_termination, gsm_tools, rate  # noqa: E402
from scripts.p4g_root_cause import decisions, turn_steps  # noqa: E402
from src.controller.sufficiency import canon, oracle_acceptable  # noqa: E402
from src.environment.tools import EXTRA_TOOLS  # noqa: E402

SETS = {"dev": "data/processed/p4g/dev_tasks.jsonl", "confirm": "data/processed/p4g/confirm_tasks.jsonl",
        "p4fconfirm": "data/processed/p4f/confirm_tasks.jsonl", "confirmplain": "data/processed/p4g/confirm_tasks.jsonl"}
GSM = "data/processed/p4f/gsm_tools_tasks.jsonl"
MT_ENTRIES = "data/processed/p4f/bfcl_mt_confirm_entries.jsonl"
CONDS = [("s20w", "c0"), ("s20w", "c1"), ("s20w", "c2"), ("s20w", "c3"), ("s20w", "c4"), ("t3s43", "c0")]
STOP = {"ANSWER", "CLARIFY", "TERMINATE_FAILURE"}
POLLING = {"get_report_status"}
GATES = {"success_pp": -3.0, "unseen_tool_pp": -5.0, "multi_step_pp": -5.0, "recovery_pp": -5.0, "repeat_reduction": 0.5,
         "premature_pp": 3.0, "bfcl_mt_pp": -2.0, "gsm_tools_pp": -3.0}


def load(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else None


def attempts_of(tr):
    return [s for s in tr if not (s["status"] == "error" and s["error"]["code"] == "EPISODE_TERMINATED")]


def repeats(ep):
    """Executed identical repeats of an earlier successful call (polling tool excluded)."""
    seen, n = set(), 0
    for s in attempts_of(ep["trace"]):
        if s["tool"] in POLLING:
            continue
        k = (s["tool"], canon(s["arguments"]))
        if s["status"] == "ok":
            n += k in seen
            seen.add(k)
    return n


def unseen_tool_task(t):
    return any(s["tool"] in EXTRA_TOOLS for s in t["hidden"]["oracle"]["steps"]) or t["family"] in ("P11_transient_new_tool", "P12_permanent_new_tool")


def judge_accuracy(rows, tasks):
    """Controller decisions (C2/C3/C4 consults) vs the oracle-acceptable decisions at the same state."""
    conf = collections.Counter()
    exact = binary = n = obj_ok = obj = missed = 0
    for ep in rows:
        t = tasks[ep["task_id"]]
        att = attempts_of(ep["trace"])
        for c in ep["controller"]["consults"]:
            prop = {"type": c["proposal"], "calls": [{"name": x} for x in c.get("proposal_tools", [])]}
            acc = oracle_acceptable(t, att[: c["n_history"]], prop)
            d = c["decision"] or "UNPARSED"
            n += 1
            exact += d in acc
            binary += (d in STOP) == (acc[0] in STOP) or ((d in STOP) and any(a in STOP for a in acc)) or \
                ((d not in STOP and d != "UNPARSED") and any(a not in STOP for a in acc))
            conf[f"{acc[0]}->{d}"] += 1
            prop_ok = any((a in STOP) == (c["proposal"] == "answer") for a in acc)
            if c["objected"]:
                obj += 1
                obj_ok += not prop_ok
            elif not prop_ok:
                missed += 1
    return {"consults": n, "exact_accuracy": rate(exact, n), "stop_continue_accuracy": rate(binary, n),
            "objections": obj, "objection_precision": rate(obj_ok, obj),
            "incompatible_proposals_not_objected": missed, "confusion_oracle_to_decision": dict(conf.most_common())}


def policy_decision_accuracy(rows, tasks):
    """The policy's own stop/continue decision vs the oracle-acceptable decision at every decision point (C0 runs)."""
    n = ok = 0
    by = collections.Counter()
    for ep in rows:
        t = tasks[ep["task_id"]]
        per = turn_steps(ep)
        prefix = []
        for k, x in enumerate(ep["turns"]):
            stop = x["n_blocks"] == 0
            acc = oracle_acceptable(t, prefix, {"type": "answer" if stop else "call", "calls": []})
            good = any((a in STOP) == stop for a in acc)
            n += 1
            ok += good
            by[f"{'stop' if acc[0] in STOP else 'continue'}|{'stop' if stop else 'continue'}"] += 1
            prefix = prefix + attempts_of(per[k])
    return {"decision_points": n, "stop_continue_accuracy": rate(ok, n), "oracle|policy": dict(by)}


def summarize(rows, tasks):
    em = [episode_metrics(tasks[r["task_id"]], r) | {"task_id": r["task_id"]} for r in rows]
    ag = aggregate(em)
    term = env_termination(rows, tasks)
    unseen = [r for r in rows if unseen_tool_task(tasks[r["task_id"]])]
    notool = [r for r in rows if tasks[r["task_id"]]["hidden"]["tool_need"] == "none"]
    clar = [r for r in rows if tasks[r["task_id"]]["hidden"]["expected_decision"] == "clarify"]
    ctl = [r.get("controller") or {} for r in rows]
    proposed_dup = sum(sum(1 for b in c.get("blocks", []) if b["rule"] == "duplicate_success") for c in ctl)
    exec_rep = sum(repeats(r) for r in rows)
    return {
        "n": len(rows), "task_success": ag["task_success"], "invocation": ag["invocation"],
        "unseen_tool_success": rate(sum(r["validation"]["success"] for r in unseen), len(unseen)),
        "multi_step_completion": ag["multi_step_completion"], "failure_recovery_rate": ag["failure_recovery_rate"],
        "permanent_failure_correctly_stopped": ag["permanent_failure_correctly_stopped"],
        "unnecessary_tool_call_rate": rate(sum(bool(attempts_of(r["trace"])) for r in notool), len(notool)),
        "clarification_accuracy": rate(sum(r["validation"]["success"] for r in clar), len(clar)),
        "incorrect_refusal_rate": ag["incorrect_refusal_rate"], "semantic_argument_accuracy": ag["semantic_argument_accuracy"],
        "correct_termination": term["correct_termination"], "premature_termination": term["premature_termination"],
        "force_termination": term["force_termination"],
        "repeated_identical_executed_per_100": round(100 * exec_rep / max(1, len(rows)), 2),
        "repeated_identical_proposed_per_100": round(100 * (exec_rep + proposed_dup) / max(1, len(rows)), 2),
        "episodes_with_executed_repeat": rate(sum(repeats(r) > 0 for r in rows), len(rows)),
        "calls_per_episode": term["calls_per_episode"],
        "by_family": {f: rate(sum(r["validation"]["success"] for r in rows if r["family"] == f), sum(r["family"] == f for r in rows))
                      for f in sorted({r["family"] for r in rows})},
        "overhead": {"policy_generations_per_episode": round(sum(len(r["turns"]) for r in rows) / len(rows), 3),
                     "policy_prompt_tokens_per_episode": round(sum(r["n_prompt_tokens"] for r in rows) / len(rows), 1),
                     "policy_output_tokens_per_episode": round(sum(r["n_output_tokens"] for r in rows) / len(rows), 1),
                     "policy_latency_s_per_episode": round(sum(r["inference_latency_s"] for r in rows) / len(rows), 3),
                     "judge_calls_per_episode": round(sum(len(c.get("consults", [])) for c in ctl if c.get("controller") in ("c2", "c3")) / len(rows), 3),
                     "judge_prompt_tokens_per_episode": round(sum(c.get("judge_prompt_tokens", 0) for c in ctl) / len(rows), 1),
                     "judge_output_tokens_per_episode": round(sum(c.get("judge_output_tokens", 0) for c in ctl) / len(rows), 1),
                     "judge_latency_s_per_episode": round(sum(c.get("judge_latency_s", 0.0) for c in ctl) / len(rows), 3),
                     "blocks_per_episode": round(sum(len(c.get("blocks", [])) for c in ctl) / len(rows), 3),
                     "objections_per_episode": round(sum(len(c.get("objections", [])) for c in ctl) / len(rows), 3),
                     "extra_generations_per_episode": round(sum(c.get("extra_generations", 0) for c in ctl) / len(rows), 3),
                     "block_rules": dict(collections.Counter(b["rule"] for c in ctl for b in c.get("blocks", [])))},
    }


def succ(rows):
    return {r["task_id"]: bool(r["validation"]["success"]) for r in rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="results/p4g_runs/w1")
    ap.add_argument("--out", default="results/P4G_comparison.json")
    a = ap.parse_args()
    rd = ROOT / a.run_dir
    out = {"run_dir": a.run_dir, "gates_D061": GATES, "sets": {}, "pairs": {}, "decision_accuracy": {}, "gsm_tools": {}, "bfcl_mt": {},
           "gates": {}}
    for sk, sp in SETS.items():
        tasks = {(t := json.loads(l))["task_id"]: t for l in open(ROOT / sp)}
        clus = {tid: t["template"] for tid, t in tasks.items()}
        res = {}
        for m, c in CONDS:
            rows = load(rd / f"{m}_{c}_{sk}.jsonl")
            if rows is None:
                continue
            res[f"{m}:{c}"] = rows
            out["sets"].setdefault(sk, {})[f"{m}:{c}"] = summarize(rows, tasks)
            if c in ("c2", "c3", "c4"):
                out["decision_accuracy"].setdefault(sk, {})[f"{m}:{c}"] = judge_accuracy(rows, tasks)
            if c == "c0":
                out["decision_accuracy"].setdefault(sk, {})[f"{m}:policy"] = policy_decision_accuracy(rows, tasks)
        ref = res.get("s20w:c0")
        if ref:
            for k, rows in res.items():
                if k == "s20w:c0":
                    continue
                A, B = succ(ref), succ(rows)
                ids = sorted(set(A) & set(B))
                p = {"success": paired({i: A[i] for i in ids}, {i: B[i] for i in ids}, cluster_of=clus.get)}
                un = [i for i in ids if unseen_tool_task(tasks[i])]
                if un:
                    p["unseen_tool_success"] = paired({i: A[i] for i in un}, {i: B[i] for i in un}, cluster_of=clus.get)
                out["pairs"].setdefault(sk, {})[f"s20w:c0->{k}"] = p
    # GSM8K with tools offered (executed)
    gt = {(t := json.loads(l))["task_id"]: t for l in open(ROOT / GSM)}
    gref = None
    for m, c in CONDS:
        rows = load(rd / f"{m}_{c}_gsmconfirm.jsonl")
        if rows is None:
            continue
        out["gsm_tools"][f"{m}:{c}"] = gsm_tools(rows, gt)
        from scripts.p4f_metrics import gsm_correct
        sc = {r["task_id"]: r["termination_reason"] == "final_answer" and gsm_correct(r["final_answer"], gt[r["task_id"]]["hidden"]["checks"][0]["any_of"][0])
              for r in rows}
        if (m, c) == ("s20w", "c0"):
            gref = sc
        elif gref:
            out["gsm_tools"][f"{m}:{c}"]["paired_vs_s20w_c0"] = paired(gref, sc)
    # BFCL multi-turn (official scorer in the bfcl venv)
    mref = None
    for m, c in [("s20w", "c0"), ("s20w", "c1"), ("t3s43", "c0")]:
        p = rd / f"{m}_{c}_bfcl_mt_confirm.jsonl"
        if not p.exists():
            continue
        dst = rd / f"{m}_{c}_bfcl_mt_confirm.scored.jsonl"
        if not dst.exists():
            subprocess.run([str(ROOT / ".venv-bfcl/bin/python"), "scripts/bfcl_mt/score.py", "score", MT_ENTRIES, str(p), str(dst)],
                           cwd=ROOT, check=True)
        ro, scd = load(p), load(dst)
        out["bfcl_mt"][f"{m}:{c}"] = bfcl_mt(ro, {r["id"]: r for r in scd}) | {"guard_blocks": sum(r.get("guard_blocks", 0) for r in ro),
                                                         "generations_per_entry": round(sum(r["n_generations"] for r in ro) / len(ro), 2)}
        valid = {r["id"]: bool(r["valid"]) for r in scd}
        scen = {r["id"]: r["scenario"] for r in ro}
        if (m, c) == ("s20w", "c0"):
            mref = valid
        elif mref:
            out["bfcl_mt"][f"{m}:{c}"]["paired_vs_s20w_c0"] = paired(mref, valid, cluster_of=scen.get)
    # D-061 gates on the P4-G confirm set (s20w + controller vs s20w c0)
    S = out["sets"].get("confirm", {})
    ref = S.get("s20w:c0")
    if ref:
        for c in ("c1", "c2", "c3", "c4"):
            x = S.get(f"s20w:{c}")
            if not x:
                continue
            g = {}
            d = lambda k: round(100 * (x[k]["rate"] - ref[k]["rate"]), 6)  # noqa: E731  (rounded: avoids float artefacts at the threshold)
            g["1_success_within_3pp"] = d("task_success") >= GATES["success_pp"]
            g["2_unseen_tool_within_5pp"] = d("unseen_tool_success") >= GATES["unseen_tool_pp"]
            g["3_multi_step_within_5pp"] = d("multi_step_completion") >= GATES["multi_step_pp"]
            g["4_recovery_within_5pp"] = d("failure_recovery_rate") >= GATES["recovery_pp"]
            g["5_repeats_reduced_50pct"] = x["repeated_identical_executed_per_100"] <= (1 - GATES["repeat_reduction"]) * ref["repeated_identical_executed_per_100"]
            ur, u0 = x["unnecessary_tool_call_rate"]["rate"], ref["unnecessary_tool_call_rate"]["rate"]
            g["6_unnecessary_calls_reduced"] = ur < u0 or (u0 == 0 and ur == 0)
            g["7_premature_not_up_3pp"] = d("premature_termination") <= GATES["premature_pp"]
            ext = []
            mt = out["bfcl_mt"].get(f"s20w:{c}")
            if mt and "paired_vs_s20w_c0" in mt:
                ext.append(mt["paired_vs_s20w_c0"]["delta_pp"] >= GATES["bfcl_mt_pp"])
            gs = out["gsm_tools"].get(f"s20w:{c}", {}).get("paired_vs_s20w_c0")
            if gs:
                ext.append(not (gs["delta_pp"] <= GATES["gsm_tools_pp"] and gs["mcnemar_p"] < 0.05))
            g["8_no_material_external_regression"] = all(ext) if ext else None
            g["n_passed"] = sum(v is True for v in g.values())
            out["gates"][f"s20w:{c}"] = g
    (ROOT / a.out).write_text(json.dumps(out, indent=2) + "\n")
    for sk, S in out["sets"].items():
        for k, v in S.items():
            print(sk, k, "succ", v["task_success"]["rate"], "unseen", v["unseen_tool_success"]["rate"], "multi", v["multi_step_completion"]["rate"],
                  "rec", v["failure_recovery_rate"]["rate"], "unnec", v["unnecessary_tool_call_rate"]["rate"], "prem", v["premature_termination"]["rate"],
                  "rep/100", v["repeated_identical_executed_per_100"], "judge/ep", v["overhead"]["judge_calls_per_episode"])
    print(json.dumps(out["gates"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
