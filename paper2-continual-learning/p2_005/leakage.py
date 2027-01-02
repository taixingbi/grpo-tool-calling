"""Leakage checks (.venv-p2) -> results/P2_005_leakage.json. Reads labels, but only to check; nothing here feeds a prompt."""
import collections
import hashlib
import json
import sqlite3

import numpy as np

import scores as S  # first: older modules bring another `scores`
import memory as M
import settings as T

J = lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False)  # noqa: E731
text = lambda i: i["messages"][-1]["content"].strip().lower()  # noqa: E731
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731


def jac(a, b):
    a, b = T.words(a), T.words(b)
    return len(a & b) / len(a | b)


def strings(call):
    return {str(v) for v in ((call or {}).get("arguments") or {}).values() if isinstance(v, (str, int, float)) and not isinstance(v, bool) and len(str(v)) > 3}


def main():
    R, B, arms = S.load("ev")
    pr, base = S.G.by("ev", "prompts"), S.POP
    c, dv = S.G.rd("c", "items_public"), S.G.rd("dev", "items_public")
    froz = json.loads((S.RES / "P2_005_freeze.json").read_text())
    refs = lambda d: {J(r) for h in S.G.rd(d, "items_hidden") if (r := S.reference(h)) and r["arguments"]}  # noqa: E731
    o = {"arms_checked": arms, "frozen_bank_unchanged": sha(M.D / "bank.json") == froz["bank"] == sha(M.D / "bank_frozen.json"), "frozen_prompts_unchanged": sha(M.D / "ev/prompts.jsonl") == froz["evaluation_prompts"],
         "same_text_in_collection": len({text(r["item"]) for r in R} & {text(i) for i in c}), "same_text_in_development": len({text(r["item"]) for r in R} & {text(i) for i in dv}), "same_reference_call_in_collection": len(refs("ev") & refs("c")), "same_reference_call_in_development": len(refs("ev") & refs("dev")),
         "bank_from_held_out_families": sum(e["family"] in T.HELD for e in B), "bank_from_orders": sum(".orders." in e["template"] for e in B), "bank_repairs_by_oracle_arms": sum(e["arm"][:2] in ("R6", "R7") for e in B)}
    out = {(r["key"].split("|")[0], r["key"].split("|")[1]): r["call"] for r in S.G.rd("c", f"{S.Q}_retry_obs")}
    o["bank_corrections_not_written_by_the_agent"] = sum(J(out[e["item"], e["arm"]]) != J(e["right"]) for e in B)
    near, masked = {}, {M.mask(e["request"]).lower() for e in B}
    for r in R:
        q = r["item"]["messages"][-1]["content"]
        r["near"], r["twin"] = max(jac(q, e["request"]) for e in B), M.mask(q).lower() in masked
    for n, f in base.items():
        x = [r for r in R if f(r)]
        near[n] = {"requests": len(x), "median_word_overlap": round(float(np.median([r["near"] for r in x])), 2), "max_word_overlap": round(max(r["near"] for r in x), 2), "same_sentence_other_values": sum(r["twin"] for r in x)}
    o["closest_experience"] = near
    d = lambda f, a="M2": S.diff(R, lambda r: r["arms"][a]["ok"], lambda r: r["arms"]["M0"]["ok"], f)  # noqa: E731
    v = lambda f, a: S.level(R, lambda r: r["arms"][a]["ok"], f)  # noqa: E731
    bands = {"same sentence, other values": lambda r: r["twin"], "overlap 0.6 or more, not the same sentence": lambda r: not r["twin"] and r["near"] >= .6, "overlap 0.4 to 0.6": lambda r: not r["twin"] and .4 <= r["near"] < .6, "overlap below 0.4": lambda r: not r["twin"] and r["near"] < .4}
    o["by_closeness"] = {n: {"M0": v(f, "M0"), "M2": v(f, "M2"), "difference": d(f)} for n, f in bands.items()}
    o["shown_answers"] = {}
    for a in [a for a in arms if a not in ("M0", "M4")]:
        full, val, calls = 0, collections.Counter(), 0
        for r in R:
            if r["ref"] is None:
                continue
            calls += 1
            shown = [B[n]["right"] for n in r["arms"][a]["used"]]
            full += any(e and e["name"] == r["ref"]["name"] and S.A.norm(e["arguments"]) == S.A.norm(r["ref"]["arguments"]) for e in shown)
            new = {x for x in strings(r["ref"]) if x.lower() not in r["item"]["messages"][-1]["content"].lower()}
            hit = {x for x in new if x in pr[f"{r['id']}|{a}"]["text"]}
            val["requests"] += bool(hit)
            r.setdefault("hit", {})[a] = bool(hit)
        o["shown_answers"][a] = {"requests_needing_a_call": calls, "whole_right_call_shown": full, "a_needed_value_shown_that_is_not_in_the_request": val["requests"]}
    if "M2" in arms:
        need = lambda b: (lambda r: r["ref"] is not None and r["hit"]["M2"] is b)  # noqa: E731
        o["by_value_shown"] = {n: {"M0": v(need(b), "M0"), "M2": v(need(b), "M2"), "difference": d(need(b))} for n, b in (("a needed value was visible in the memory", True), ("no needed value was visible", False))}
        o["by_value_shown"] |= {"related, no needed value visible, call needed": {"difference": d(lambda r: need(False)(r) and base["related"](r))}, "no call needed": {"difference": d(lambda r: r["ref"] is None)}}
    if "M2x" in arms:
        o["own_family_shown_by_M2x"] = sum(B[n]["family"] == r["family"] for r in R for n in r["arms"]["M2x"]["used"])
    db = sqlite3.connect(f"file:{M.D / 'experience.sqlite'}?mode=ro", uri=True)
    o["feedback_rows_by_simulated_flag"] = {str(k): n for k, n in db.execute("SELECT simulated, COUNT(*) FROM feedback GROUP BY simulated")}
    p = M.D / "on/steps.jsonl"
    if p.exists():
        seen, late = set(), 0
        for s in S.G.rd("on", "steps"):
            late += sum(u not in seen for a in s["answers"] for u in a["used"])
            seen |= {e["item"] for e in s["new"]}
        o["sequential_run_uses_of_later_repairs"] = late
    (S.RES / "P2_005_leakage.json").write_text(json.dumps(o, indent=1, default=float) + "\n")
    print(json.dumps(o, indent=1, default=float))


if __name__ == "__main__":
    main()
