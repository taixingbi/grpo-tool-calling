"""Model stages of P2-005 (.venv-p2): Qwen 7B only, resumable, hard stop, P2-004's safety guard.      run.py STOP(HHMM) TASK...
  repair:S            one more attempt (sample S) for every rejected first answer of the collection set that has no approved repair yet
  first:SET:ARM,...   greedy first attempts with the memory text prepared by memory.py; requests share their tool list, arms follow one another
  online:N            sequential run over the collection requests: answer with memory so far -> review -> repair -> store; the memory changes every N requests"""
import json
import os
import subprocess
import sys
import time

import memory as M

G, Q, D = M.G, M.Q, M.D
ROUNDS = 2                     # repair attempts per rejected answer in the sequential run


def observe(d, *stems):
    """Execute and label calls in the other environment (CPU)."""
    subprocess.run(["sh", str(M.HERE.parent / "p2_004/observe.sh"), d, *stems], check=True, stdout=subprocess.DEVNULL, env={**os.environ, "P2_004": str(D)})


def job(item, att, other, arm, s, source):
    """A repair attempt with P2-004's R4 text. other: another answer, from which only parameter names and the kind of mistake are read."""
    m, t = M.C.prompt(item, att, "R4", other)
    return {"key": f"{item['item_id']}|{arm}.{s}", "messages": m, "tools": item["tools"], "l": item["list_id"], "hint": t, "note": {"kind": M.C.practical(item, att, other)[0], "evidence_from": source}}


def fix(rows):
    """Unpack the note field written by gpu.stage."""
    return [{**{k: v for k, v in r.items() if k != "note"}, **(r["note"] if isinstance(r.get("note"), dict) else {})} for r in rows]


def own_answers(e, g, d, items, name):
    """A second answer by Qwen 7B itself (temperature 0.7), for requests without a stored Mistral answer."""
    js = [{"key": i["item_id"], "messages": G.P.base(i), "tools": i["tools"], "l": i["list_id"]} for i in items]
    return G.stage(D / d / f"{name}.jsonl", sorted(js, key=lambda j: j["l"]), lambda x: G.R.act(e, x, G.TEMP, 77), g, 32)


def repair(e, g, s):
    s = int(s)
    it, first, gold, big = {i["item_id"]: i for i in G.rd("c", "items_public")}, G.by("c", f"{Q}_first_obs"), G.by("c", f"{Q}_first_gold"), G.by("c", f"{G.BIG}_first_obs")
    done = {k.split("|")[0] for k, r in G.by("c", f"{Q}_retry_gold").items() if r["ok"]}
    ids = [k for k in first if not gold[k]["ok"] and k not in done]
    if not own_answers(e, g, "c", [it[k] for k in first if not gold[k]["ok"] and k not in big], f"{Q}_second"):
        return False
    own = G.by("c", f"{Q}_second")
    js = [job(it[k], first[k], big[k]["call"], "R4", s, G.BIG) if k in big else job(it[k], first[k], own[k]["call"], "R4s", s, Q) for k in ids]
    print("rejected and not repaired:", len(ids), flush=True)
    done = G.stage(D / "c" / f"{Q}_retry.jsonl", sorted(js, key=lambda j: j["l"]), lambda x: G.act(e, x, G.TEMP, 101 + s), g, 32)
    R = fix(G.rd("c", f"{Q}_retry"))
    (D / "c" / f"{Q}_retry.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in R))
    observe("c", f"{Q}_retry")
    ok = [r["key"] for r in G.rd("c", f"{Q}_retry_gold") if r["ok"]]
    print("approved repairs so far:", len({k.split('|')[0] for k in ok}), flush=True)
    return done


def first(e, g, d, arms):
    it, pr = {i["item_id"]: i for i in G.rd(d, "items_public")}, G.by(d, "prompts")
    for a in arms.split(","):
        js = [{"key": f"{k}|{a}", "messages": M.messages(i, pr[f"{k}|{a}"]["text"], pr[f"{k}|{a}"]["place"]), "tools": i["tools"], "l": i["list_id"]} for k, i in it.items()]
        if not G.stage(D / d / f"{Q}_mem.jsonl", sorted(js, key=lambda j: (j["l"], j["key"])), lambda x: G.R.act(e, x), g, 32):
            return False
    return True


def online(e, g, step):
    """Genuinely sequential: a request is answered before its own repair exists, and only repairs of earlier steps are in memory."""
    step, d = int(step), "on"
    (D / d).mkdir(exist_ok=True)
    for n in ("items_public", "items_hidden"):
        if not (D / d / f"{n}.jsonl").exists():
            (D / d / f"{n}.jsonl").write_text((D / "c" / f"{n}.jsonl").read_text())
    it = {i["item_id"]: i for i in G.rd("c", "items_public")}
    order, big, own = [r["key"] for r in G.rd("c", f"{Q}_first")], G.by("c", f"{G.BIG}_first_obs"), G.by("c", f"{Q}_second")
    stream = json.loads((D / "on/stream.json").read_text())
    assert [k for k in order if k in set(stream)] == stream
    log = D / "on/steps.jsonl"
    rows = [json.loads(x) for x in open(log)] if log.exists() else []
    B = [b for r in rows for b in r["new"]]
    for n in range(len(rows) * step, len(stream), step):
        if not g.ok():
            return False
        ks, t0 = stream[n:n + step], time.time()
        S = M.similarity([it[k]["messages"][-1]["content"] for k in ks], B) if B else [[] for _ in ks]
        notes = {k: M.note("M2", it[k], B, s) for k, s in zip(ks, S)}
        R = G.R.act(e, [{"messages": M.messages(it[k], notes[k][0]), "tools": it[k]["tools"]} for k in ks])
        stem = lambda x, rs: (D / d / f"{x}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs))  # noqa: E731
        stem("step", [{"key": k, **r} for k, r in zip(ks, R)])
        observe(d, "step")
        obs, ok = G.by(d, "step_obs"), {k: r["ok"] for k, r in G.by(d, "step_gold").items()}
        bad, tries, new = [k for k in ks if not ok[k]], {k: [] for k in ks}, []
        for s in range(ROUNDS):
            if not bad:
                break
            new_own = [k for k in bad if k not in big and k not in own]                          # right without memory, wrong with it: no second answer stored yet
            if new_own:
                own |= dict(zip(new_own, G.R.act(e, [{"messages": G.P.base(it[k]), "tools": it[k]["tools"]} for k in new_own], G.TEMP, 77)))
            js = [job(it[k], obs[k], big[k]["call"], "R4", s, G.BIG) if k in big else job(it[k], obs[k], own[k]["call"], "R4s", s, Q) for k in bad]
            stem("fix", [{"key": j["key"], "hint": j["hint"], **r} for j, r in zip(js, G.act(e, js, G.TEMP, 201 + s))])
            observe(d, "fix")
            gd = G.by(d, "fix_gold")
            for r in G.rd(d, "fix_obs"):
                k = r["key"].split("|")[0]
                tries[k].append(r)
                if gd[r["key"]]["ok"]:
                    new.append(M.record(it[k], obs[k], tries[k], n + ks.index(k)))
                    bad.remove(k)
        row = {"n": n, "bank_before": len(B), "answers": [{"key": k, "ok": ok[k], "call": obs[k]["call"], "used": [B[j]["item"] for j in notes[k][1]], "n_prompt": obs[k]["n_prompt"], "tries": len(tries[k])} for k in ks], "new": new, "s": round(time.time() - t0, 1)}
        with open(log, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        B += new
        print(f"online {n + len(ks)}/{len(stream)} right {sum(ok.values())}/{len(ks)} memory {len(B)} {row['s']} s", flush=True)
    return True


if __name__ == "__main__":
    g = G.Guard(sys.argv[1])
    if g.ok():
        e = G.engine(Q)
        for t in sys.argv[2:]:
            n, *a = t.split(":", 2)
            print("==", time.strftime("%H:%M:%S"), t, flush=True)
            if not {"repair": repair, "first": first, "online": online}[n](e, g, *a):
                break
            print("TASK DONE", t, time.strftime("%H:%M:%S"), flush=True)
