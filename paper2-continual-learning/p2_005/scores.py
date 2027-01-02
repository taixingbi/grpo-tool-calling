"""P2-005 numbers (.venv-p2) -> results/P2_005_<part>.json        scores.py collection | dev | memory | online
Rules are fixed in reports/P2_005_analysis_plan.md. Differences are paired; every interval resamples templates."""
import collections
import importlib.util
import json
import sys

import numpy as np

import memory as M

sys.path.insert(0, str(M.HERE.parent / "p2_004"))
import settings as T5  # noqa: E402

_s = importlib.util.spec_from_file_location("p2_004_scores", M.HERE.parent / "p2_004/scores.py")          # same file name as this one
Z = importlib.util.module_from_spec(_s)
_s.loader.exec_module(Z)
G, A, Q, D, RES = M.G, M.A, M.Q, M.D, M.HERE.parent / "results"
ALL = lambda r: True  # noqa: E731
RELATED, OTHER = ("seen template", "unseen template"), ("control", "unseen family", "unseen tools")
POP = {"all": ALL, "related": lambda r: r["setting"] in RELATED, "unrelated": lambda r: r["setting"] in OTHER, "cross-family": lambda r: r["setting"] in ("unseen family", "unseen tools"),
       **{s: (lambda r, s=s: r["setting"] == s) for s in RELATED + OTHER}}


def save(n, o):
    (RES / f"P2_005_{n}.json").write_text(json.dumps(o, indent=1, default=float) + "\n")


def level(R, v, f=ALL):
    """Share in percent of value v(r) over requests f, templates resampled."""
    g = collections.defaultdict(lambda: [0.0, 0])
    for r in R:
        if f(r):
            g[r["group"]][0] += float(v(r))
            g[r["group"]][1] += 1
    if not g:
        return None
    a = np.array(list(g.values()))
    return {"k": round(float(a[:, 0].sum()), 2), "n": int(a[:, 1].sum()), "templates": len(a), "pct": round(float(100 * a[:, 0].sum() / a[:, 1].sum()), 1), "ci": Z.boot(a, lambda s: 100 * s[0] / s[1])}


def diff(R, v, w, f=ALL, conf=95):
    """Paired mean of v(r) - w(r) in points."""
    g = collections.defaultdict(lambda: [0.0, 0])
    for r in R:
        if f(r):
            g[r["group"]][0] += float(v(r)) - float(w(r))
            g[r["group"]][1] += 1
    if not g:
        return None
    a = np.array(list(g.values()))
    return {"n": int(a[:, 1].sum()), "templates": len(a), "diff": round(float(100 * a[:, 0].sum() / a[:, 1].sum()), 1), "ci": Z.boot(a, lambda s: 100 * s[0] / s[1], conf), "level": conf}


def gain(d, need=5):
    """Registered rule for H1 and the generalization settings."""
    if not d:
        return "NOT RUN"
    lo, hi = d["ci"]
    return "GO" if d["diff"] >= need and lo > 0 else "NO-GO" if hi < need else "CONDITIONAL GO" if lo > 0 else "INCONCLUSIVE"


def better(d):
    lo, hi = d["ci"]
    return "GO" if lo > 0 else "NO-GO" if hi < 0 or (d["diff"] <= 0 and hi < 5) else "INCONCLUSIVE"


def fewer(d):
    lo, hi = d["ci"]
    return "GO" if hi < 0 else "NO-GO" if lo > -2 else "INCONCLUSIVE"


def harm(d):
    lo, hi = d["ci"]
    return "NO-GO" if hi < -2 else "GO" if d["diff"] >= -2 and lo > -5 else "CONDITIONAL GO" if d["diff"] >= -2 else "INCONCLUSIVE"


def reference(h):
    s = h["task"]["hidden"]["oracle"]["steps"]
    return {"name": s[-1]["tool"], "arguments": s[-1]["arguments"]} if s else None


def copied(item, call, B, used):
    """Argument values of a call that stand in a shown experience but not in the request."""
    if not call or not isinstance(call.get("arguments"), dict):
        return []
    text, shown = item["messages"][-1]["content"].lower(), set()
    for n in used:
        for c in (B[n]["right"], B[n]["wrong"]):
            shown |= {str(v).lower() for v in ((c or {}).get("arguments") or {}).values() if isinstance(v, str) and len(v) > 3}
        shown |= {w for w in T5.words(B[n]["request"]) if len(w) > 5}
    return [v for v in call["arguments"].values() if isinstance(v, str) and len(v) > 3 and v.lower() in shown and v.lower() not in text]


def load(d, arms=None):
    """Requests with every arm that finished for all of them."""
    it, hid, pr = {i["item_id"]: i for i in G.rd(d, "items_public")}, {h["item_id"]: h for h in G.rd(d, "items_hidden")}, G.by(d, "prompts")
    ob, gd, cl = G.by(d, f"{Q}_mem_obs"), G.by(d, f"{Q}_mem_gold"), G.by(d, f"{Q}_mem_clean_gold")
    B = json.loads((D / "bank.json").read_text())
    known = {tuple(s) for e in B for s in e["signature"]}
    n = collections.Counter(k.split("|")[1] for k in gd)
    arms = [a for a in (arms or sorted(n)) if n[a] == len(it)]
    R = []
    for k, i in it.items():
        ref = reference(hid[k])
        x = {"id": k, "item": i, "group": i["group"], "family": i["family"], "setting": T5.setting(i["family"], i["group"], i["split"]), "gt": gd[f"{k}|{arms[0]}"]["gold_tool"], "ref": ref, "arms": {}}
        for a in arms:
            o, ok, used = ob[f"{k}|{a}"], gd[f"{k}|{a}"]["ok"], pr[f"{k}|{a}"]["used"]
            sig = [] if ok else [tuple(s) for s in M.signature(i, o["call"], ref)]
            x["arms"][a] = {"ok": ok, "call": o["call"], "error": o["obs"]["status"] == "error", "sig": sig, "repeat": any(s in known for s in sig), "tokens": o["n_prompt"] + o["n_out"], "s": o["s"], "used": used, "sim": pr[f"{k}|{a}"]["sim"], "copied": [] if ok else copied(i, o["call"], B, used), "clean": cl.get(f"{k}|{a}", {}).get("ok")}
        R.append(x)
    return R, B, arms


def arm(R, B, a, base="M0"):
    y, z = (lambda r: r["arms"][a]), (lambda r: r["arms"][base])
    name = lambda c: (c or {}).get("name")  # noqa: E731
    tool = lambda r: name(y(r)["call"]) == r["gt"]  # noqa: E731
    call, fam = (lambda r: r["gt"] is not None), {e["family"] for e in B}
    o = {"accuracy": {n: level(R, lambda r: y(r)["ok"], f) for n, f in POP.items()}, "by_family": {f: [sum(y(r)["ok"] for r in R if r["family"] == f), sum(r["family"] == f for r in R)] for f in sorted({r["family"] for r in R})},
         "right_tool": level(R, tool, call), "right_parameters_given_right_tool": level(R, lambda r: y(r)["ok"], lambda r: call(r) and tool(r)), "call_or_no_call": level(R, lambda r: (y(r)["call"] is None) == (r["gt"] is None)), "ran_without_error": level(R, lambda r: not y(r)["error"]),
         "repeated_failures": {n: level(R, lambda r: y(r)["repeat"], f) for n, f in POP.items()}, "tokens": round(float(np.mean([y(r)["tokens"] for r in R]))), "seconds": round(float(np.mean([y(r)["s"] for r in R])), 2)}
    if all(y(r)["clean"] is not None for r in R):
        o["accuracy_after_cleaning"] = {n: level(R, lambda r: y(r)["clean"], POP[n]) for n in ("all", "related", "unrelated")}
    used = [(r, B[n]) for r in R for n in y(r)["used"]] if not a.startswith("M4") else []
    if used:
        o["retrieval"] = {"with_memory": sum(bool(y(r)["used"]) for r in R), "same_family_pct": round(100 * float(np.mean([r["family"] == e["family"] for r, e in used])), 1), "same_template_pct": round(100 * float(np.mean([r["group"] == e["template"] for r, e in used])), 1),
                          "needed_tool_pct": round(100 * float(np.mean([r["gt"] == name(e["right"]) for r, e in used])), 1), "mean_similarity": round(float(np.mean([s for r in R for s in y(r)["sim"] or []])), 3),
                          "same_mistake_as_without_memory_pct": level([r for r in R if not z(r)["ok"]], lambda r: any(tuple(s) in z(r)["sig"] for n in y(r)["used"] for s in B[n]["signature"]))}
    if a != base:
        same = lambda r: not y(r)["ok"] and A.norm((y(r)["call"] or {}).get("arguments")) == A.norm((z(r)["call"] or {}).get("arguments")) and name(y(r)["call"]) == name(z(r)["call"])  # noqa: E731
        o |= {"difference": {n: diff(R, lambda r: y(r)["ok"], lambda r: z(r)["ok"], f) for n, f in POP.items()}, "fixed": {n: sum(y(r)["ok"] and not z(r)["ok"] for r in R if f(r)) for n, f in POP.items()}, "broken": {n: sum(z(r)["ok"] and not y(r)["ok"] for r in R if f(r)) for n, f in POP.items()},
              "right_without_memory": {n: sum(z(r)["ok"] for r in R if f(r)) for n, f in POP.items()}, "same_wrong_call_pct": level([r for r in R if not z(r)["ok"]], same), "wrong_with_a_copied_value": sum(bool(y(r)["copied"]) for r in R),
              "repeated_failures_difference": {n: diff(R, lambda r: y(r)["repeat"], lambda r: z(r)["repeat"], f) for n, f in POP.items()}, "family_resampled": {n: Z.cluster([(r, int(y(r)["ok"]) - int(z(r)["ok"])) for r in R if POP[n](r)], "family") for n in ("related", "all")},
              "added_tokens": round(float(np.mean([y(r)["tokens"] - z(r)["tokens"] for r in R])))}
        d = o["difference"]["all"]["diff"]
        o["points_per_100_added_tokens"] = round(100 * d / o["added_tokens"], 2) if o["added_tokens"] > 0 else None
        if "accuracy_after_cleaning" in o and all(z(r)["clean"] is not None for r in R):
            o["difference_after_cleaning"] = {n: diff(R, lambda r: y(r)["clean"], lambda r: z(r)["clean"], POP[n]) for n in ("all", "related", "unrelated")}
    return o | {"families_in_bank": len(fam)}


def slope(R, sizes, f):
    """Points of accuracy per doubling of the bank (least squares on log2 size), templates resampled."""
    x = np.log2([s for s, _ in sizes])
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    g = collections.defaultdict(lambda: [0.0, 0])
    for r in R:
        if f(r):
            g[r["group"]][0] += sum(c * r["arms"][a]["ok"] for c, (_, a) in zip(w, sizes))
            g[r["group"]][1] += 1
    a = np.array(list(g.values()))
    return {"points_per_doubling": round(float(100 * a[:, 0].sum() / a[:, 1].sum()), 2), "ci": Z.boot(a, lambda s: 100 * s[0] / s[1])}


def memory():
    R, B, arms = load("ev")
    o = {"requests": len(R), "templates": len({r["group"] for r in R}), "bank": len(B), "settings": dict(collections.Counter(r["setting"] for r in R)), "arms": {a: arm(R, B, a) for a in arms}, "decisions": {}}
    y = lambda a: (lambda r: r["arms"][a]["ok"])  # noqa: E731
    if {"M0", "M1", "M2"} <= set(arms):
        h1, h2 = diff(R, y("M2"), y("M0"), POP["related"], 97.5), diff(R, y("M2"), y("M1"), POP["related"], 97.5)
        h3, h4 = (diff(R, lambda r: r["arms"]["M2"]["repeat"], lambda r: r["arms"]["M0"]["repeat"], POP["related"]), diff(R, y("M2"), y("M0"), POP["unrelated"]))
        o["decisions"] = {"H1 M2-M0 related": {**h1, "decision": gain(h1)}, "H2 M2-M1 related": {**h2, "decision": better(h2)}, "H3 repeated failures related": {**h3, "decision": fewer(h3)}, "H4 M2-M0 unrelated": {**h4, "decision": harm(h4)}}
        for n in ("cross-family", "seen template", "unseen template", "unseen family", "unseen tools", "control"):
            d = diff(R, y("M2"), y("M0"), POP[n])
            o["decisions"][f"M2-M0 {n}"] = {**d, "decision": harm(d) if n == "control" else gain(d)}
        o["against_random"] = {a: {n: diff(R, y(a), y("M1"), POP[n]) for n in ("all", "related", "unrelated", "cross-family")} for a in arms if a not in ("M0", "M1")}
        o["against_similar"] = {a: {n: diff(R, y(a), y("M2"), POP[n]) for n in ("all", "related", "unrelated", "cross-family")} for a in arms if a in ("M3", "M4", "M2x")}
    sizes = sorted((int(a.split("@")[1]), a) for a in arms if a.startswith("M2@")) + ([(len(B), "M2")] if "M2" in arms else [])
    if len(sizes) > 2:
        o["curve"] = {"points": [{"experiences": s, "templates": len({e["template"] for e in B[:s]}), "families": len({e["family"] for e in B[:s]}), **{n: o["arms"][a]["accuracy"][n] for n in ("all", "related", "unrelated", "cross-family")}, "repeated_failures": o["arms"][a]["repeated_failures"]["related"], "broken": o["arms"][a]["broken"]["all"], "fixed": o["arms"][a]["fixed"]["all"]} for s, a in sizes], "slope": {n: slope(R, sizes, POP[n]) for n in ("all", "related", "unrelated")}}
        s, last, ten = o["curve"]["slope"]["all"], o["arms"]["M2"]["difference"]["all"], diff(R, y("M2"), y(sizes[0][1]))
        o["curve"] |= {"last_minus_first": ten, "decision": "GO" if s["ci"][0] > 0 and last["diff"] > 0 else "NO-GO" if ten["diff"] <= 0 and s["ci"][1] < 1 else "INCONCLUSIVE"}
    save("memory", o)
    print(len(R), "requests", len(B), "experiences", arms)
    for a in arms:
        v = o["arms"][a]
        print(f"{a:7}", {n: (x["pct"], x["n"]) for n, x in v["accuracy"].items()}, "tok", v["tokens"], "s", v["seconds"], "repeat", v["repeated_failures"]["related"]["pct"], "tool", v["right_tool"]["pct"], "param", v["right_parameters_given_right_tool"]["pct"], "call", v["call_or_no_call"]["pct"])
        if a != "M0":
            print("        ", {n: (x["diff"], x["ci"]) for n, x in v["difference"].items()}, "fixed/broken", v["fixed"]["all"], v["broken"]["all"], "copied", v["wrong_with_a_copied_value"], "clean", {n: (x["diff"], x["ci"]) for n, x in v.get("difference_after_cleaning", {}).items()}, v.get("retrieval"))
    print(json.dumps(o["decisions"], indent=0), json.dumps(o.get("curve"), indent=0)[:3500])


def dev():
    R, B, arms = load("dev")
    o = {"requests": len(R), "bank": len(B), "arms": {a: {"accuracy": level(R, lambda r: r["arms"][a]["ok"]), "difference": diff(R, lambda r: r["arms"][a]["ok"], lambda r: r["arms"]["M0"]["ok"]), "tokens": round(float(np.mean([r["arms"][a]["tokens"] for r in R]))), "by_family": {f: sum(r["arms"][a]["ok"] for r in R if r["family"] == f) for f in sorted({r["family"] for r in R})}} for a in arms}}
    save("dev", o)
    for a, v in o["arms"].items():
        print(a, v)


def collection():
    it, first, gold, tr = {i["item_id"]: i for i in G.rd("c", "items_public")}, G.by("c", f"{Q}_first_obs"), G.by("c", f"{Q}_first_gold"), M.attempts()
    B = json.loads((D / "bank.json").read_text())
    bad = [k for k in first if not gold[k]["ok"]]
    src = lambda k: k.split("/toolenv")[0]  # noqa: E731
    kind = lambda k: A.ftype(first[k], it[k], None, gold[k]["gold_tool"])  # noqa: E731
    rep = {k: next((n + 1 for n, (_, ok) in enumerate(tr.get(k, [])) if ok), None) for k in bad}
    T = [x for k in bad for x, _ in tr.get(k, [])]
    c = lambda f, ks: dict(collections.Counter(f(k) for k in ks))  # noqa: E731
    got = [k for k in bad if rep[k]]
    o = {"requests": len(first), "rejected_first_answers": len(bad), "attempted": sum(bool(tr.get(k)) for k in bad), "attempts": len(T), "repaired": len(got), "experiences": len(B), "repairs_per_100_requests": round(100 * len(got) / len(first), 1), "experiences_per_100_requests": round(100 * len(B) / len(first), 1),
         "repaired_at_attempt": dict(sorted(collections.Counter(rep[k] for k in got).items())), "by_arm": dict(collections.Counter(e["arm"] for e in B)), "reused_from_before": sum(e["arm"] in ("R1.0", "R4.0") and e["item"] in {r["key"].split("|")[0] for r in G.rd("c", "imported_ids")} for e in B) if (D / "c/imported_ids.jsonl").exists() else None,
         "templates": len({e["template"] for e in B}), "families": len({e["family"] for e in B}), "mistake_kinds": len({M.J(e["signature"]) for e in B}), "by_source": {s: {"requests": n, "rejected": c(src, bad).get(s, 0), "repaired": c(src, got).get(s, 0)} for s, n in c(src, first).items()},
         "by_family": {f: {"requests": n, "rejected": sum(it[k]["family"] == f for k in bad), "repaired": sum(it[k]["family"] == f for k in got), "experiences": sum(e["family"] == f for e in B)} for f, n in sorted(c(lambda k: it[k]["family"], first).items())},
         "by_failure": {f: {"rejected": n, "repaired": c(kind, got).get(f, 0)} for f, n in c(kind, bad).items()}, "by_tool": dict(collections.Counter((e["right"] or {"name": "no call"})["name"] for e in B).most_common()), "signatures": dict(collections.Counter(M.J(e["signature"]) for e in B).most_common(25)),
         "tokens_per_attempt": round(float(np.mean([x["n_prompt"] + x["n_out"] for x in T]))), "tokens_per_experience": round(sum(x["n_prompt"] + x["n_out"] for x in T) / max(1, len(B))), "seconds_per_attempt": round(float(np.mean([x["s"] for x in T])), 2), "seconds_per_experience": round(sum(x["s"] for x in T) / max(1, len(B)), 1)}
    save("collection", o)
    print(json.dumps(o, indent=1))


def online():
    it, base = {i["item_id"]: i for i in G.rd("c", "items_public")}, G.by("c", f"{Q}_first_gold")
    first, hid, steps = G.by("c", f"{Q}_first_obs"), {h["item_id"]: h for h in G.rd("c", "items_hidden")}, G.rd("on", "steps")
    R, known = [], set()
    for st in steps:
        for a in st["answers"]:
            i, ref = it[a["key"]], reference(hid[a["key"]])
            s1, s0 = ([] if ok else [tuple(s) for s in M.signature(i, c, ref)] for ok, c in ((a["ok"], a["call"]), (base[a["key"]]["ok"], first[a["key"]]["call"])))
            R.append({"id": a["key"], "group": i["group"], "family": i["family"], "ok": a["ok"], "ok0": base[a["key"]]["ok"], "bank": st["bank_before"], "repeat": any(s in known for s in s1), "repeat0": any(s in known for s in s0), "pos": len(R)})
        known |= {tuple(s) for e in st["new"] for s in e["signature"]}
    n, bank = len(R), sum(len(s["new"]) for s in steps)
    part = lambda q: (lambda r: q * n // 4 <= r["pos"] < (q + 1) * n // 4)  # noqa: E731
    row = lambda f: {"with_memory": level(R, lambda r: r["ok"], f), "without": level(R, lambda r: r["ok0"], f), "difference": diff(R, lambda r: r["ok"], lambda r: r["ok0"], f), "repeated_with": level(R, lambda r: r["repeat"], f), "repeated_without": level(R, lambda r: r["repeat0"], f), "repeated_difference": diff(R, lambda r: r["repeat"], lambda r: r["repeat0"], f)}  # noqa: E731
    o = {"requests": n, "experiences_at_end": bank, "all": row(ALL), "quarters": [{"bank_at_start": next(r["bank"] for r in R if part(q)(r)), **row(part(q))} for q in range(4)], "fixed": sum(r["ok"] and not r["ok0"] for r in R), "broken": sum(r["ok0"] and not r["ok"] for r in R),
         "after_first_quarter": row(lambda r: r["pos"] >= n // 4), "cumulative": [[r["pos"] + 1, sum(x["ok"] for x in R[:r["pos"] + 1]), sum(x["ok0"] for x in R[:r["pos"] + 1]), r["bank"]] for r in R if (r["pos"] + 1) % 20 == 0 or r["pos"] + 1 == n]}
    save("online", o)
    print(json.dumps({k: v for k, v in o.items() if k != "cumulative"}, indent=0))


if __name__ == "__main__":
    {"memory": memory, "dev": dev, "collection": collection, "online": online}[sys.argv[1]]()
