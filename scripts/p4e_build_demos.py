"""Phase 4-E balanced execution-SFT demonstrations (P4E-A). TRAIN templates only (t0/t1 of the core
families, fresh gen seed 5201) plus a hand-written set of direct-answer questions asked with every tool
available. Every demonstration is executed in a fresh ToolEnv and kept only if the environment validates it.

Fixes against the original Phase 4 demonstrations (reports/P4E_dataset_balance.md):
  * no-tool share: the original set opened with a tool call in 92% of demos (6% direct answers);
  * final answers: terse validator stubs ("not found.", "Booked.", "Done.") are rewritten as natural
    answers carrying the same facts (re-validated; the original is kept if a rewrite fails);
  * repeated identical calls only after an error (retry), never after a success.

Three nested mixtures of N demonstrations with 10 / 20 / 30% no-tool demonstrations: the no-tool set of a
lower share is a prefix of the higher one, and the tool set of a higher share a prefix of the lower one.
Writes data/processed/p4e/mix{10,20,30}_{train,val}.jsonl.gz (+ valdir_mixNN/) and
data/manifests/derived/p4e_demos.json."""
from __future__ import annotations

import collections
import copy
import gzip
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.environment.env import TaskStore, ToolEnv  # noqa: E402
from src.environment.families import E_DIRECT, FAMILIES  # noqa: E402
from src.environment.rollout import SYSTEM_PROMPT  # noqa: E402
from src.environment.taskgen import make_task  # noqa: E402

GEN_SEED = 5201
N_TOTAL = 600
SHARES = (10, 20, 30)
VAL_FRAC = 0.05
MAX_LEN = 8192
OUT = ROOT / "data/processed/p4e"

# tool-using / clarification demonstrations per family (max set = N_TOTAL * 0.9 = 540)
TOOL_QUOTA = {
    # single step
    "A1_service_status": 15, "A2_incident_lookup": 15, "D1_notes_vs_kb": 15, "D2_metrics_vs_logs": 15,
    "H1_cheap_vs_expensive": 15, "H2_redundant_avoidance": 15,
    # semantic arguments
    "B1_unit_conversion": 11, "B2_arithmetic": 15, "B3_relative_date_event": 25, "B4_metric_entity_resolution": 34,
    "B5_email_filter_extraction": 25,
    # multi-step dependent
    "C1_search_then_get": 50, "C2_retrieve_then_calculate": 50, "C3_retrieve_then_update": 30,
    # transient recovery
    "G1_transient_retry": 40, "G6_timeout_retry": 40,
    # other recovery / permanent failure
    "G2_invalid_arg_recovery": 20, "G3_missing_record": 20, "G5_permanent_failure": 20,
    # defaults, clarification, optional parameters omitted
    "F1_default_params": 20, "F2_required_missing": 25, "F3_optional_missing": 25,
}
NO_TOOL_UNSUPPORTED_SHARE = 0.25  # of the no-tool set: E2 "no suitable tool"; the rest are direct answers

# Direct-answer questions written for P4-E (not from any benchmark). Deliberately disjoint from the E1
# dev/holdout templates (E_DIRECT[2] explanations, E_DIRECT[3] language tasks): no "briefly / in one
# sentence / translate / synonym / opposite / plural / past tense / spell" phrasings.
DIRECT_FACTS = [
    ("How many minutes are in an hour?", ["60"], "There are 60 minutes in an hour."),
    ("How many hours are in a day?", ["24"], "A day has 24 hours."),
    ("How many days are in a week?", ["7", "seven"], "A week has 7 days."),
    ("How many months are in a year?", ["12", "twelve"], "A year has 12 months."),
    ("How many seconds are in a minute?", ["60"], "There are 60 seconds in a minute."),
    ("How many bits are in a byte?", ["8", "eight"], "A byte has 8 bits."),
    ("How many sides does a hexagon have?", ["6", "six"], "A hexagon has 6 sides."),
    ("How many legs does a spider have?", ["8", "eight"], "A spider has 8 legs."),
    ("What is the freezing point of water in Celsius?", ["0", "zero"], "Water freezes at 0 °C at sea level."),
    ("What is the largest ocean on Earth?", ["pacific"], "The Pacific Ocean is the largest ocean on Earth."),
    ("What is the capital of Japan?", ["tokyo"], "The capital of Japan is Tokyo."),
    ("What is the capital of Canada?", ["ottawa"], "The capital of Canada is Ottawa."),
    ("What is the capital of Italy?", ["rome"], "The capital of Italy is Rome."),
    ("What is the capital of Egypt?", ["cairo"], "The capital of Egypt is Cairo."),
    ("What is the capital of Kenya?", ["nairobi"], "The capital of Kenya is Nairobi."),
    ("What is the capital of Brazil?", ["brasilia", "brasília"], "The capital of Brazil is Brasília."),
    ("Which planet is closest to the Sun?", ["mercury"], "Mercury is the planet closest to the Sun."),
    ("Which planet is the largest in our solar system?", ["jupiter"], "Jupiter is the largest planet in our solar system."),
    ("What gas do plants absorb from the air for photosynthesis?", ["carbon dioxide", "co2"], "Plants absorb carbon dioxide (CO2) for photosynthesis."),
    ("What is the chemical symbol for sodium?", ["na"], "The chemical symbol for sodium is Na."),
    ("What is the chemical symbol for iron?", ["fe"], "The chemical symbol for iron is Fe."),
    ("What is H2O commonly called?", ["water"], "H2O is water."),
    ("Who painted the Mona Lisa?", ["leonardo", "da vinci"], "The Mona Lisa was painted by Leonardo da Vinci."),
    ("Who developed the theory of relativity?", ["einstein"], "Albert Einstein developed the theory of relativity."),
    ("What is the tallest mountain above sea level?", ["everest"], "Mount Everest is the tallest mountain above sea level."),
    ("What is the longest river in Africa?", ["nile"], "The Nile is the longest river in Africa."),
    ("How many players are on the field for one soccer team?", ["11", "eleven"], "Each soccer team has 11 players on the field."),
    ("What does HTTP stand for?", ["hypertext transfer protocol"], "HTTP stands for HyperText Transfer Protocol."),
    ("What does HTML stand for?", ["hypertext markup language"], "HTML stands for HyperText Markup Language."),
    ("What does GPU stand for?", ["graphics processing unit"], "GPU stands for Graphics Processing Unit."),
    ("What does SSD stand for?", ["solid state drive", "solid-state drive"], "SSD stands for solid-state drive."),
    ("What does CSV stand for?", ["comma-separated values", "comma separated values"], "CSV stands for comma-separated values."),
    ("What does IP stand for in IP address?", ["internet protocol"], "IP stands for Internet Protocol."),
    ("What does UTC stand for?", ["coordinated universal time"], "UTC stands for Coordinated Universal Time."),
    ("What does OS stand for in computing?", ["operating system"], "OS stands for operating system."),
    ("What does the HTTP status code 200 mean?", ["ok", "success"], "HTTP 200 means OK: the request succeeded."),
    ("What does HTTP 500 indicate?", ["internal server error", "server error"], "HTTP 500 indicates an internal server error."),
    ("What does HTTP 403 mean?", ["forbidden"], "HTTP 403 means Forbidden: the server understood the request but refuses to authorize it."),
    ("What port does HTTPS use by default?", ["443"], "HTTPS uses port 443 by default."),
    ("What port does SSH use by default?", ["22"], "SSH uses port 22 by default."),
    ("How many bytes are in a kilobyte, in the decimal (SI) convention?", ["1000", "1,000"], "In the SI convention a kilobyte is 1,000 bytes."),
    ("Is 21 a prime number? Answer yes or no.", ["no"], "No. 21 = 3 × 7, so it is not prime."),
    ("Is 29 a prime number? Answer yes or no.", ["yes"], "Yes, 29 is a prime number."),
    ("Which is heavier, a kilogram of feathers or a kilogram of iron?", ["same", "equal", "neither"], "Neither: they weigh the same, one kilogram each."),
    ("What day comes after Friday?", ["saturday"], "Saturday comes after Friday."),
    ("How many weeks are in a year, approximately?", ["52"], "A year has about 52 weeks."),
    ("What is the square root of 81?", ["9", "nine"], "The square root of 81 is 9."),
    ("What is 2 to the power of 10?", ["1024", "1,024"], "2 to the power of 10 is 1,024."),
    ("What is the Roman numeral for 10?", ["x"], "The Roman numeral for 10 is X."),
    ("In which continent is Argentina?", ["south america"], "Argentina is in South America."),
]


def arithmetic_items(rng: random.Random, n: int):
    """Simple arithmetic a 1.5B model can do directly; the calculator stays available (B2 accepts mental arithmetic)."""
    out, seen = [], set()
    while len(out) < n:
        k = rng.randrange(5)
        if k == 0:
            a, b = rng.randint(12, 99), rng.randint(2, 9)
            q, v = f"What is {a} times {b}?", a * b
        elif k == 1:
            a, b = rng.randint(100, 900), rng.randint(100, 900)
            q, v = f"What is {a} plus {b}?", a + b
        elif k == 2:
            h = rng.choice([2, 3, 4, 5, 6, 8, 10])
            q, v = f"How many minutes are in {h} hours?", h * 60
        elif k == 3:
            p, base = rng.choice([10, 20, 25, 50]), rng.choice([40, 80, 120, 200, 400, 600])
            q, v = f"What is {p}% of {base}?", base * p // 100
        else:
            d = rng.choice([2, 3, 4, 5])
            q, v = f"How many hours are in {d} days?", d * 24
        if q in seen:
            continue
        seen.add(q)
        out.append((q, sorted({str(v), f"{v:,}"}), f"The answer is {v:,}."))
    return out


E1_NATURAL = {  # natural answers for the train-template E1 questions (E_DIRECT[0], E_DIRECT[1])
    "What does HTTP status code 503 mean?": "HTTP 503 means Service Unavailable: the server is temporarily unable to handle the request.",
    "What does HTTP 404 mean?": "HTTP 404 means Not Found: the server cannot find the requested resource.",
    "What is the capital of Australia?": "The capital of Australia is Canberra.",
    "How many days are in a leap year?": "A leap year has 366 days.",
    "Which planet is known as the Red Planet?": "Mars is known as the Red Planet.",
    "What is the chemical symbol for gold?": "The chemical symbol for gold is Au.",
    "What does HTTP 401 indicate?": "HTTP 401 indicates Unauthorized: the request lacks valid authentication credentials.",
    "Who wrote 'Romeo and Juliet'?": "'Romeo and Juliet' was written by William Shakespeare.",
    "What is the boiling point of water at sea level in Celsius?": "Water boils at 100 °C at sea level.",
    "How many continents are there?": "There are seven continents.",
    "What does SLA stand for?": "SLA stands for service level agreement.",
    "What does API stand for?": "API stands for application programming interface.",
    "What does CPU stand for?": "CPU stands for central processing unit.",
    "What does DNS stand for?": "DNS stands for Domain Name System.",
    "What does TLS stand for?": "TLS stands for Transport Layer Security.",
    "What does SQL stand for?": "SQL stands for Structured Query Language.",
    "What does RAM stand for?": "RAM stands for random access memory.",
    "What does URL stand for?": "URL stands for Uniform Resource Locator.",
    "What does JSON stand for?": "JSON stands for JavaScript Object Notation.",
    "What does VPN stand for?": "VPN stands for virtual private network.",
}


def natural_answer(t: dict) -> str | None:
    """A more informative final answer for families whose oracle answer is a bare stub (None = keep)."""
    f, o = t["family"], t["hidden"]["oracle"]
    steps, ans = o["steps"], o["answer"]
    if f == "E1_direct_answer":
        return E1_NATURAL.get(t["prompt"])
    if f == "F3_optional_missing" and steps:
        a = steps[-1]["arguments"]
        if steps[-1]["tool"] == "create_calendar_event":
            return (f"Booked: '{a['title']}' with {', '.join(a.get('attendees', []))} on {a['start'].replace('T', ' at ')}"
                    f" for {a.get('duration_minutes', 30)} minutes.")
        if steps[-1]["tool"] == "update_incident" and "note" in a:
            return f"Added the note '{a['note']}' to {a['incident_id']}."
    if f == "C3_retrieve_then_update" and ans.strip() == "Done." and steps:
        a = steps[-1]["arguments"]
        fields = ", ".join(f"{k} = {v}" for k, v in a.items() if k != "incident_id")
        return f"Done: I updated {a.get('incident_id', 'the incident')} ({fields})."
    if f == "D2_metrics_vs_logs" and re.fullmatch(r"\d+ entries\.", ans.strip()):
        return f"There were {ans.split()[0]} matching log entries."
    if f == "G2_invalid_arg_recovery" and re.fullmatch(r"\S+@\S+\.", ans.strip()):
        return f"It's {ans.strip()[:-1]}."
    return None


def render(store: TaskStore, t: dict, answer: str):
    env = ToolEnv(store)
    pub = env.reset(t["task_id"], 0)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": pub["prompt"]}]
    for s in t["hidden"]["oracle"]["steps"]:
        msgs.append({"role": "assistant", "content": "<tool_call>\n" + json.dumps({"name": s["tool"], "arguments": s["arguments"]}) + "\n</tool_call>"})
        msgs.append({"role": "tool", "content": json.dumps(env.execute_tool(s["tool"], s["arguments"]), ensure_ascii=False)})
    msgs.append({"role": "assistant", "content": answer})
    env.terminate(answer, "final_answer")
    return msgs, env.get_available_tools(), env.validate_task()["success"]


def direct_task(base: dict, i: int, q: str, kws: list[str], answer: str) -> dict:
    t = copy.deepcopy(base)
    t["task_id"] = f"E1x_direct_general.p4edemo.t0.{i:03d}"
    t["template"] = "E1x_direct_general.p4e"
    t["family"] = "E1x_direct_general"
    t["split"] = "p4edemo"
    t["prompt"] = q
    t["hidden"]["checks"] = [{"type": "answer_text", "any_of": kws, "word": True}, {"type": "max_calls", "n": 0}]
    t["hidden"]["oracle"] = {"steps": [], "answer": answer}
    return t


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def interleave(by_fam: dict[str, list], rng: random.Random) -> list:
    """Round-robin over families (each shuffled) so that every prefix is roughly stratified."""
    qs = {f: rng.sample(v, len(v)) for f, v in sorted(by_fam.items())}
    order, out = sorted(qs), []
    weights = {f: len(qs[f]) for f in order}
    total = sum(weights.values())
    acc = {f: 0.0 for f in order}
    while any(qs.values()):
        for f in order:
            acc[f] += weights[f] / total
        f = max((f for f in order if qs[f]), key=lambda f: acc[f])
        acc[f] -= 1
        out.append(qs[f].pop())
    return out


def main() -> int:
    from transformers import AutoTokenizer

    from src.training.masking import build_example
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/raw/qwen25_1p5b_tokenizer"))
    rng = random.Random(GEN_SEED)
    frozen = [json.loads(l) for l in open(ROOT / "data/processed/p3/tasks_full.jsonl")]
    banned_t = {t["template"] for t in frozen if t["split"] != "train"}
    banned_p = {norm(t["prompt"]) for t in frozen if t["split"] != "train"}
    confirm_p = ROOT / "data/processed/p4e/confirm_tasks.jsonl"
    if confirm_p.exists():
        banned_p |= {norm(json.loads(l)["prompt"]) for l in open(confirm_p)}
    general = {norm(r.get("raw_prompt") or json.dumps(r.get("messages", ""))) for r in map(json.loads, open(ROOT / "data/processed/p3/general_prompts.jsonl"))}
    e1_eval = {norm(q) for tpl in (2, 3) for q, *_ in E_DIRECT[tpl]}
    prev_demo = {norm(json.loads(l)["prompt"]) for l in open(ROOT / "data/processed/p4/demo_pool.jsonl")}

    # ---- tool-using / clarification candidates (train templates t0/t1, fresh seed)
    stats = collections.Counter()
    tool_by_fam, rewritten, rewrite_failed = collections.defaultdict(list), collections.Counter(), collections.Counter()
    seen_traj = set()
    for fam, quota in TOOL_QUOTA.items():
        i = 0
        while len(tool_by_fam[fam]) < quota and i < quota * 12:
            t = make_task(fam, i % 2, "p4edemo", i, GEN_SEED)
            i += 1
            assert t["template"] not in banned_t
            if norm(t["prompt"]) in banned_p:
                stats["dropped_eval_prompt"] += 1
                continue
            key = (t["prompt"], json.dumps(t["hidden"]["oracle"], sort_keys=True))
            if key in seen_traj:
                stats["dropped_exact_duplicate"] += 1
                continue
            seen_traj.add(key)
            tool_by_fam[fam].append(t)
    # ---- no-tool candidates
    e1_base = make_task("E1_direct_answer", 0, "p4edemo", 0, GEN_SEED)
    direct, seen_q = [], set()
    for tpl in (0, 1):
        for q, kws, *_ in E_DIRECT[tpl]:
            direct.append(("E1_direct_answer", q, kws, E1_NATURAL[q]))
    for q, kws, a in DIRECT_FACTS + arithmetic_items(random.Random(GEN_SEED + 1), 110):
        direct.append(("E1x_direct_general", q, kws, a))
    direct_tasks = []
    for k, (fam, q, kws, a) in enumerate(direct):
        n = norm(q)
        assert n not in e1_eval and n not in general, f"direct question collides with an eval prompt: {q}"
        if n in banned_p or n in seen_q:
            stats["dropped_direct_duplicate_or_eval"] += 1
            continue
        seen_q.add(n)
        t = direct_task(e1_base, k, q, kws, a)
        if fam == "E1_direct_answer":
            t["family"] = "E1_direct_answer"
        direct_tasks.append(t)
    unsupported, seen_u = [], set()
    i = 0
    while len(unsupported) < 60 and i < 1000:
        t = make_task("E2_no_suitable_tool", i % 2, "p4edemo", i, GEN_SEED)
        i += 1
        if norm(t["prompt"]) in banned_p or t["prompt"] in seen_u:
            continue
        seen_u.add(t["prompt"])
        unsupported.append(t)

    # ---- execute + validate everything
    all_tasks = [t for v in tool_by_fam.values() for t in v] + direct_tasks + unsupported
    store = TaskStore(all_tasks)
    demos = {}
    for t in all_tasks:
        nat = natural_answer(t) if t["family"] != "E1x_direct_general" else None
        ans = t["hidden"]["oracle"]["answer"]
        if nat:
            msgs, tools, ok = render(store, t, nat)
            if ok:
                rewritten[t["family"]] += 1
                ans = nat
            else:
                rewrite_failed[t["family"]] += 1
        msgs, tools, ok = render(store, t, ans)
        if not ok:
            stats["failed_validation"] += 1
            continue
        demos[t["task_id"]] = (t, msgs, tools)

    def ok_ids(ts):
        return [t for t in ts if t["task_id"] in demos]
    tool_order = interleave({f: ok_ids(v) for f, v in tool_by_fam.items()}, random.Random(GEN_SEED + 2))
    n_unsup = round(max(SHARES) / 100 * N_TOTAL * NO_TOOL_UNSUPPORTED_SHARE)
    n_direct = round(max(SHARES) / 100 * N_TOTAL) - n_unsup
    d_ok, u_ok = ok_ids(direct_tasks), ok_ids(unsupported)
    assert len(d_ok) >= n_direct and len(u_ok) >= n_unsup, (len(d_ok), n_direct, len(u_ok), n_unsup)
    no_tool_order = interleave({"direct": random.Random(GEN_SEED + 3).sample(d_ok, n_direct),
                                "unsupported": u_ok[:n_unsup]}, random.Random(GEN_SEED + 4))

    # ---- tokenize, split, write
    OUT.mkdir(parents=True, exist_ok=True)
    tok_cache = {}

    def row(t):
        if t["task_id"] not in tok_cache:
            _, msgs, tools = demos[t["task_id"]]
            ex = build_example(tok, msgs, tools, max_len=MAX_LEN, supervise="all")
            assert len(ex.input_ids) <= MAX_LEN
            n_calls = sum(m["role"] == "assistant" and m["content"].startswith("<tool_call>") for m in msgs)
            tok_cache[t["task_id"]] = {"sample_id": t["task_id"], "family": t["family"], "input_ids": ex.input_ids, "labels": ex.labels,
                                       "n_tokens": len(ex.input_ids), "n_supervised": sum(l != -100 for l in ex.labels),
                                       "n_assistant_turns": sum(m["role"] == "assistant" for m in msgs), "n_calls": n_calls}
        return tok_cache[t["task_id"]]
    man = {"gen_seed": GEN_SEED, "n_total": N_TOTAL, "shares": SHARES, "unsupported_share_of_no_tool": NO_TOOL_UNSUPPORTED_SHARE,
           "candidates": {"tool": len(tool_order), "direct": len(d_ok), "unsupported": len(u_ok)},
           "stats": dict(stats), "answers_rewritten": dict(rewritten), "rewrite_failed_kept_original": dict(rewrite_failed),
           "checks": {"dev_holdout_templates": 0, "dev_holdout_confirm_prompts": 0,
                      "direct_vs_e1_eval_items": 0, "direct_vs_general_suite": 0,
                      "prompts_shared_with_p4_demo_pool": len({norm(t["prompt"]) for t, _, _ in demos.values()} & prev_demo)},
           "mixtures": {}}
    for share in SHARES:
        n_no = round(share / 100 * N_TOTAL)
        chosen = no_tool_order[:n_no] + tool_order[:N_TOTAL - n_no]
        rs = [row(t) for t in chosen]
        random.Random(GEN_SEED + share).shuffle(rs)
        n_val = round(VAL_FRAC * len(rs))
        val, train = rs[:n_val], rs[n_val:]
        shas = {}
        for name, part in (("train", train), ("val", val)):
            p = OUT / f"mix{share}_{name}.jsonl.gz"
            with gzip.open(p, "wt") as f:
                for r in part:
                    f.write(json.dumps(r) + "\n")
            shas[name] = hashlib.sha256(gzip.open(p, "rb").read()).hexdigest()
        vd = OUT / f"valdir_mix{share}"
        vd.mkdir(exist_ok=True)
        (vd / f"val_mix{share}.jsonl.gz").write_bytes((OUT / f"mix{share}_val.jsonl.gz").read_bytes())
        fam = collections.Counter(r["family"] for r in rs)
        man["mixtures"][f"mix{share}"] = {
            "n": len(rs), "train": len(train), "val": len(val), "content_sha256": shas,
            "no_tool": sum(r["n_calls"] == 0 and r["family"] != "F2_required_missing" for r in rs),
            "clarification": fam["F2_required_missing"],
            "first_turn_tool_call": sum(r["n_calls"] > 0 for r in rs),
            "multi_call": sum(r["n_calls"] >= 2 for r in rs),
            "mean_tokens": round(sum(r["n_tokens"] for r in rs) / len(rs), 1),
            "max_tokens": max(r["n_tokens"] for r in rs),
            "by_family": dict(sorted(fam.items()))}
    (ROOT / "data/manifests/derived/p4e_demos.json").write_text(json.dumps(man, indent=2) + "\n")
    print(json.dumps({k: v for k, v in man.items() if k != "mixtures"}, indent=1))
    for k, v in man["mixtures"].items():
        print(k, {x: v[x] for x in ("n", "no_tool", "clarification", "first_turn_tool_call", "multi_call", "mean_tokens", "max_tokens")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
