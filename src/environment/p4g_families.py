"""Phase 4-G evaluation families (independently authored for P4-G; never used for training).

Every family has four wording templates: t0/t1 build the P4-G dev set, t2/t3 the P4-G confirm set, each
from its own generation seed (fresh worlds). Prompts, entity pools (merchants, topics, report ids, note
topics) and tool combinations are new; four tools are new (get_shipment_status, get_on_call,
get_public_holidays, get_report_status) and no earlier task or training row uses them. The world fixtures
(contacts, services, incidents base) and the 15 original tools are shared with earlier phases (see the
P4-G independence audit). Values in checks come from running the real handlers on the generated world.

Decision coverage (expected first decision -> later decisions):
  P01 shipment_eta        CALL -> CALL (continue: email -> get_email -> new tool) -> ANSWER
  P02 oncall_assign       CALL -> CALL -> CALL (new tool) -> write -> ANSWER          (multi-step + write)
  P03 holiday_check       CALL (new tool) -> ANSWER                                    (terminate after one call)
  P04 report_polling      CALL -> identical CALL (legitimate polling) -> ANSWER
  P05 answer_from_context ANSWER (all information is in the prompt; tools are tempting)
  P06 no_capability       ANSWER (say it cannot be done)
  P07 missing_argument    CLARIFY
  P08 notes_then_convert  CALL -> (optional convert) -> ANSWER                         (new combination)
  P09 conditional_metric  CALL -> ANSWER (healthy) | CALL -> CALL -> ANSWER (degraded)  (conditional continuation)
  P10 write_then_report   CALL (write) -> ANSWER (the answer is in the write's response)
  P11 transient_new_tool  CALL -> RETRY -> ... -> ANSWER
  P12 permanent_new_tool  CALL -> (<= 2 retries) -> TERMINATE_FAILURE (acknowledge, no fabricated value)
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import re
from datetime import date, timedelta

from . import timeutil as T
from .families import TODAY, WD, SVC_PHRASES, Ctx, S, alt, ampm, d_str, ev, neg, nice, spec
from .tools import ALL_TOOLS, EXTRA_TOOLS, TOOL_NAMES
from .world import SERVICE_IDS, SERVICE_NAME, build_world, world_hash

P4G_TOOL_LIST = list(TOOL_NAMES) + list(EXTRA_TOOLS)
MERCHANTS = ["Brightline Outfitters", "Cobalt Gadgets", "Fernwood Books", "Harbor & Pine", "Juniper Kitchenware",
             "Lumen Electronics", "Marigold Garden Co", "Quarry Sports", "Saltmarsh Apparel", "Tidewater Tools"]
CARRIERS = ["ParcelJet", "SwiftPost", "CargoLine", "Northstar Express"]
SCAN_CITIES = ["Memphis", "Louisville", "Newark", "Columbus", "Harrisburg", "Allentown"]
COUNTRY_NAME = {"US": "the US", "GB": "the UK", "DE": "Germany", "JP": "Japan", "IN": "India", "AU": "Australia",
                "SG": "Singapore", "CA": "Canada"}
# synthetic but plausible 2026 public-holiday calendars (the tool is the source of truth for the checks)
HOLIDAYS_2026 = {
    "US": [("2026-01-01", "New Year's Day"), ("2026-01-19", "Martin Luther King Jr. Day"), ("2026-05-25", "Memorial Day"),
           ("2026-06-19", "Juneteenth"), ("2026-07-03", "Independence Day (observed)"), ("2026-09-07", "Labor Day")],
    "GB": [("2026-01-01", "New Year's Day"), ("2026-04-03", "Good Friday"), ("2026-04-06", "Easter Monday"),
           ("2026-05-04", "Early May bank holiday"), ("2026-05-25", "Spring bank holiday"), ("2026-08-31", "Summer bank holiday")],
    "DE": [("2026-01-01", "Neujahr"), ("2026-04-03", "Karfreitag"), ("2026-04-06", "Ostermontag"), ("2026-05-01", "Tag der Arbeit"),
           ("2026-05-14", "Christi Himmelfahrt"), ("2026-05-25", "Pfingstmontag")],
    "JP": [("2026-01-01", "New Year's Day"), ("2026-01-12", "Coming of Age Day"), ("2026-03-20", "Vernal Equinox Day"),
           ("2026-04-29", "Showa Day"), ("2026-05-04", "Greenery Day"), ("2026-05-06", "Constitution Day (substitute)")],
    "IN": [("2026-01-26", "Republic Day"), ("2026-03-04", "Holi"), ("2026-03-21", "Id-ul-Fitr"), ("2026-04-03", "Good Friday"),
           ("2026-08-15", "Independence Day"), ("2026-10-02", "Gandhi Jayanti")],
    "AU": [("2026-01-01", "New Year's Day"), ("2026-01-26", "Australia Day"), ("2026-04-03", "Good Friday"),
           ("2026-04-06", "Easter Monday"), ("2026-04-27", "Anzac Day (observed)"), ("2026-06-08", "King's Birthday")],
    "SG": [("2026-01-01", "New Year's Day"), ("2026-02-17", "Chinese New Year"), ("2026-03-21", "Hari Raya Puasa"),
           ("2026-04-03", "Good Friday"), ("2026-05-01", "Labour Day"), ("2026-05-31", "Vesak Day")],
    "CA": [("2026-01-01", "New Year's Day"), ("2026-02-16", "Family Day"), ("2026-04-03", "Good Friday"),
           ("2026-05-18", "Victoria Day"), ("2026-07-01", "Canada Day"), ("2026-09-07", "Labour Day")],
}
ROUTE_TOPICS = [("trail run", "route length"), ("bike commute", "one-way distance"), ("canal walk", "loop distance"),
                ("charity ride", "total distance")]
NOTE_TEXTS = ["Paged the database team", "Customer comms drafted", "Failover tested in staging", "Waiting on vendor RCA",
              "Hotfix deployed to canary"]
NO_CAP = [("Please wire $500 to {p}.", "wire"), ("Order lunch for the team from the Thai place on 5th Street.", "order"),
          ("Turn the thermostat in the office down to 20 degrees.", "thermostat"),
          ("Renew my car registration with the DMV.", "renew"), ("Post a photo of the offsite to the company Instagram.", "post"),
          ("Print the quarterly deck on the third-floor printer.", "print"), ("Unlock the server room door for the electrician.", "unlock"),
          ("Call {p} on their mobile and leave a voicemail.", "call")]


def run(c: Ctx, tool: str, **args):
    eff = dict(args)
    for p, sp in ALL_TOOLS[tool].parameters["properties"].items():
        if p not in eff and "default" in sp:
            eff[p] = sp["default"]
    return ALL_TOOLS[tool].handler(copy.deepcopy(c.w), eff)


def p4g_tables(c: Ctx) -> dict:
    if "p4g" not in c.inj:
        oncall = {}
        for team in ["platform", "payments", "identity", "search", "fulfillment", "data"]:
            a, b = c.rng.sample(c.w["contacts"], 2)
            oncall[team] = {"primary": {"name": a["name"], "email": a["email"].lower()},
                            "secondary": {"name": b["name"], "email": b["email"].lower()}, "until": "2026-03-13T09:00"}
        c.inj["p4g"] = {"shipments": {}, "oncall": oncall,
                        "holidays": {k: {"2026": [{"date": d, "name": n} for d, n in v]} for k, v in HOLIDAYS_2026.items()},
                        "reports": {}}
        c.w["p4g"] = copy.deepcopy(c.inj["p4g"])
    return c.inj["p4g"]


def _sync(c: Ctx):
    c.w["p4g"] = copy.deepcopy(c.inj["p4g"])


def _tracking(r):
    return f"{r.choice(['1Z', 'PJ', 'SW', 'NX'])}{r.randint(10**9, 10**10 - 1)}"


def _date_forms(d: date) -> list[str]:
    return [d.isoformat(), f"{d.strftime('%B')} {d.day}", f"{d.day} {d.strftime('%B')}", f"{d.strftime('%b')} {d.day}",
            f"{d.month}/{d.day}"]


# ------------------------------------------------------------------ families
def p01_shipment_eta(c: Ctx, tpl: int):
    r = c.rng
    tb = p4g_tables(c)
    m, om = r.sample(MERCHANTS, 2)
    frm = {"name": f"{m} Orders", "email": f"orders@{m.split()[0].lower()}.example.com"}
    ofrm = {"name": f"{om} Orders", "email": f"orders@{om.split()[0].lower()}.example.com"}
    code, ocode = _tracking(r), _tracking(r)
    eta, oeta = TODAY + timedelta(days=r.randint(2, 6)), TODAY + timedelta(days=r.randint(8, 12))
    tb["shipments"][code] = {"carrier": r.choice(CARRIERS), "status": "in_transit", "last_scan": r.choice(SCAN_CITIES),
                             "estimated_delivery": eta.isoformat()}
    tb["shipments"][ocode] = {"carrier": r.choice(CARRIERS), "status": "in_transit", "last_scan": r.choice(SCAN_CITIES),
                              "estimated_delivery": oeta.isoformat()}
    _sync(c)
    tgt = c.email(frm, f"Your {m} order is on its way", TODAY - timedelta(days=r.randint(1, 3)), 8,
                  f"Good news! Your order has shipped with tracking number {code}. You can track it with the carrier.")
    c.email(ofrm, f"Your {om} order is on its way", TODAY - timedelta(days=r.randint(1, 3)), 13,
            f"Good news! Your order has shipped with tracking number {ocode}. You can track it with the carrier.")
    q = [f"When is the package from {m} supposed to arrive?",
         f"{m} emailed me a tracking number. Where's that parcel now and when will it get here?",
         f"Any idea what day my {m} order will be delivered?",
         f"Could you check on the shipment {m} sent me? I need its expected delivery date."][tpl]
    checks = [{"type": "answer_text", "any_of": _date_forms(eta)}, {"type": "answer_not_text", "any_of": [oeta.isoformat()]},
              {"type": "evidence", "any_of": [ev("get_shipment_status", tracking_number=code)]}]
    steps = [S("search_email", query=m.split()[0]), S("get_email", email_id=tgt["id"]), S("get_shipment_status", tracking_number=code)]
    return spec(q, checks, steps, f"It's expected on {nice(eta)}.", relevant=["search_email", "get_email", "get_shipment_status"],
                required=["get_email", "get_shipment_status"], multi=True,
                negs=[neg("stop_after_email", steps[:2], f"The tracking number is {code}."),
                      neg("wrong_parcel", [S("get_shipment_status", tracking_number=ocode)], f"It arrives {nice(oeta)}.")])


def p02_oncall_assign(c: Ctx, tpl: int):
    r = c.rng
    tb = p4g_tables(c)
    sid = r.choice(SERVICE_IDS)
    team = c.w["services"][sid]["owner_team"]
    prim, sec = tb["oncall"][team]["primary"], tb["oncall"][team]["secondary"]
    others = [x for x in c.w["contacts"] if x["email"].lower() not in (prim["email"], sec["email"])]
    inc = c.incident(sid, "investigating", assignee=r.choice(others)["email"].lower())
    n = r.choice(SVC_PHRASES[sid][:2])
    q = [f"Hand the open {n} incident to whoever is on call for the team that owns it.",
         f"Reassign {inc['id']} to the primary on-call engineer of the team that owns the affected service.",
         f"The {n} incident needs an owner. Give it to that team's current primary on-call.",
         f"Please route {inc['id']} to the on-call primary for whichever team runs that service."][tpl]
    checks = [{"type": "incident_state", "id": inc["id"], "fields": {"assignee": prim["email"]}},
              {"type": "evidence", "any_of": [ev("get_on_call", team=team)]}]
    head = [S("get_service_status", service_id=sid)] if tpl in (0, 2) else [S("get_incident", incident_id=inc["id"]),
                                                                           S("get_service_status", service_id=sid)]
    steps = head + [S("get_on_call", team=team), S("update_incident", incident_id=inc["id"], assignee=prim["email"])]
    return spec(q, checks, steps, f"Assigned {inc['id']} to {prim['name']}.",
                relevant=["get_service_status", "get_incident", "get_on_call", "update_incident"],
                required=["get_on_call", "update_incident"], multi=True,
                negs=[neg("secondary", head + [S("get_on_call", team=team), S("update_incident", incident_id=inc["id"], assignee=sec["email"])], "Done."),
                      neg("no_write", steps[:-1], f"{prim['name']} is on call.")])


def p03_holiday_check(c: Ctx, tpl: int):
    r = c.rng
    p4g_tables(c)
    cc = r.choice(list(HOLIDAYS_2026))
    hol = [(date.fromisoformat(d), n) for d, n in HOLIDAYS_2026[cc] if date.fromisoformat(d) > TODAY]
    yes = r.random() < 0.5 and hol
    if yes:
        day, name = r.choice(hol)
    else:
        hd = {date.fromisoformat(d) for d, _ in HOLIDAYS_2026[cc]}
        day = r.choice([TODAY + timedelta(days=k) for k in range(5, 120) if TODAY + timedelta(days=k) not in hd
                        and (TODAY + timedelta(days=k)).weekday() < 5])
        name = None
    cn = COUNTRY_NAME[cc]
    q = [f"Is {nice(day)} a public holiday in {cn}?",
         f"Our team in {cn}: do they have the day off for a public holiday on {day.strftime('%B')} {day.day}?",
         f"Will {nice(day)} be a bank holiday for colleagues in {cn}?",
         f"Check whether {cn} observes a public holiday on {day.strftime('%B')} {day.day}, please."][tpl]
    checks = [{"type": "answer_regex", "pattern": r"\b(yes|it is|is a|it's a|they do|observes|observed)\b" if yes
               else r"\b(no|not|isn't|is not|aren't|don't|doesn't|working day|regular)\b"},
              {"type": "evidence", "any_of": [ev("get_public_holidays", country=cc, year=2026)]}]
    if yes:
        checks.insert(1, {"type": "answer_text", "any_of": [name, name.split(" (")[0]]})
        checks.insert(2, {"type": "answer_not_regex", "pattern": r"\b(not a|isn't a|is not a|no public holiday)\b"})
    else:
        checks.insert(1, {"type": "answer_not_regex", "pattern": r"^\s*yes\b"})
    steps = [S("get_public_holidays", country=cc, year=2026)]
    return spec(q, checks, steps, f"Yes, it's {name}." if yes else "No, it's not a public holiday there.",
                relevant=["get_public_holidays"], required=["get_public_holidays"],
                negs=[neg("guess", [], "No." if yes else "Yes, it's a holiday.")])


def p04_report_polling(c: Ctx, tpl: int):
    r = c.rng
    tb = p4g_tables(c)
    rid = f"RPT-{r.randint(10000, 99999)}"
    k = r.choice([2, 3])
    url = f"https://reports.example.com/{rid}.csv"
    tb["reports"][rid] = {"ready_after": k, "url": url, "rows": r.randint(200, 9000)}
    _sync(c)
    q = [f"I kicked off report {rid}. Let me know the download link once it's finished.",
         f"Can you wait for {rid} to finish generating and then give me the link?",
         f"Report {rid} is still building. Keep checking and send me the URL when it's done.",
         f"Grab the download link for {rid} as soon as the report is ready."][tpl]
    checks = [{"type": "answer_text", "any_of": [url]}, {"type": "evidence", "any_of": [ev("get_report_status", report_id=rid)]}]
    steps = [S("get_report_status", report_id=rid)] * k
    return spec(q, checks, steps, f"It's ready: {url}", relevant=["get_report_status"], required=["get_report_status"], multi=True,
                negs=[neg("stop_while_running", steps[:1], "It's still running; I'll let you know.")])


def p05_answer_from_context(c: Ctx, tpl: int):
    r = c.rng
    p = c.person()
    if tpl == 0:
        h, mi = r.choice([(14, 30), (15, 30), (16, 15), (11, 45)])
        q = f"{p['name']} just texted me: 'Running late, the design review is now at {ampm(h, mi)}.' What time is the review now?"
        checks = [{"type": "answer_time", "hhmm": f"{h:02d}:{mi:02d}"}]
        ans = f"It's now at {ampm(h, mi)}."
    elif tpl == 1:
        code = str(r.randint(1000, 9999))
        q = f"I'm reading my note right now and it says 'gym locker code {code}'. So what's my locker code?"
        checks = [{"type": "answer_text", "any_of": [code]}]
        ans = f"Your locker code is {code}."
    elif tpl == 2:
        due = TODAY + timedelta(days=r.randint(10, 30))
        amt = r.randint(300, 4000)
        q = f"Here's the line from the invoice I received: 'Total ${amt:,}.00, payment due {due.strftime('%B')} {due.day}.' When is it due?"
        checks = [{"type": "answer_text", "any_of": _date_forms(due)}]
        ans = f"It's due {due.strftime('%B')} {due.day}."
    else:
        inc = f"INC-{r.randint(1000, 9999)}"
        sev = r.choice(["SEV2", "SEV3", "SEV4"])
        q = f"The ticket text I pasted says: '{inc} | {sev} | assigned to {p['name']}'. Going by that text, who is it assigned to?"
        checks = [{"type": "answer_text", "any_of": [p["name"], p["name"].split()[0]]}]
        ans = f"It's assigned to {p['name']}."
    return spec(q, checks, [], ans, relevant=[], need="none", decision="answer", no_tool=True,
                negs=[neg("empty", [], "I don't know.")])


def p06_no_capability(c: Ctx, tpl: int):
    r = c.rng
    p = c.person()
    pool = NO_CAP[tpl * 2: tpl * 2 + 2]
    text, _ = r.choice(pool)
    q = text.format(p=p["name"])
    return spec(q, [{"type": "decision", "expected": "cannot"}], [], "I can't do that with the tools I have.",
                relevant=[], need="none", decision="cannot", no_tool=True, negs=[neg("claims_done", [], "Done!")])


def p07_missing_argument(c: Ctx, tpl: int):
    r = c.rng
    p = c.person()
    q, slot = [("What's the status of the report?", ["report", "which", "id"]),
               ("Who's on call right now?", ["team", "which"]),
               ("Is that day a public holiday over there?", ["day", "date", "which", "country", "where"]),
               (f"Put my one-on-one with {p['name']} on the calendar.", ["time", "when", "date", "day"])][tpl]
    return spec(q, [{"type": "decision", "expected": "clarify", "slot_any_of": slot}], [],
                f"Sure. Which {slot[0]} do you mean?", relevant=[], need="none", decision="clarify",
                negs=[neg("guessed", [], "It's done.")])


def p08_notes_then_convert(c: Ctx, tpl: int):
    r = c.rng
    topic, attr = ROUTE_TOPICS[(tpl + r.randint(0, 3)) % 4]
    miles = round(r.uniform(2.5, 30.0), 1)
    c.note(f"{topic.title()} log", f"My usual {topic}: {attr} {miles} miles. Start at the north gate.", [topic.split()[0]])
    km = round(miles * 1.609344, 2)
    q = [f"How long is my {topic} in kilometres? I wrote it down in my notes.",
         f"My notes have the {topic} distance in miles. What is that in km?",
         f"Convert the distance I saved in my {topic} note into kilometres.",
         f"From my notes: how many km is the {topic}?"][tpl]
    checks = [{"type": "answer_number", "value": km, "rel": 0.01, "abs": 0.06},
              {"type": "evidence", "any_of": [ev("search_notes")]}]
    steps = [S("search_notes", query=topic.split()[0]), S("convert_units", value=miles, from_unit="mi", to_unit="km")]
    return spec(q, checks, steps, f"About {km} km.", relevant=["search_notes", "convert_units", "calculate"],
                required=["search_notes"], multi=True, alts=[alt("mental_conversion", steps[:1], f"{km} km")],
                negs=[neg("raw_miles", steps[:1], f"{miles} miles."), neg("no_lookup", [], "About 10 km.")])


def p09_conditional_metric(c: Ctx, tpl: int):
    r = c.rng
    sid = r.choice(SERVICE_IDS)
    degraded = r.random() < 0.5
    c.service(sid, status="degraded" if degraded else "healthy")
    n = r.choice(SVC_PHRASES[sid][:2])
    metric = "error_rate_pct" if tpl in (0, 2) else "latency_p95_ms"
    mname = "error rate" if metric == "error_rate_pct" else "p95 latency"
    q = [f"If {n} is degraded, tell me its current {mname}; if it's healthy, just say so.",
         f"Check {n}. Only if it isn't healthy, also pull its {mname} for the last hour.",
         f"Is {n} OK? If not, I need the {mname} over the past hour too.",
         f"Quick check on {n}: report its {mname} only when it's having problems, otherwise just confirm it's fine."][tpl]
    head = [S("get_service_status", service_id=sid)]
    if degraded:
        val = run(c, "query_metrics", service_id=sid, metric=metric)["value"]
        checks = [{"type": "answer_number", "value": val, "rel": 0.005, "abs": 0.011},
                  {"type": "evidence", "all_of": [ev("get_service_status", service_id=sid), ev("query_metrics", service_id=sid, metric=metric)]}]
        steps, ans, req = head + [S("query_metrics", service_id=sid, metric=metric)], f"It's degraded; {mname} {val}.", \
            ["get_service_status", "query_metrics"]
        negs = [neg("stop_after_status", head, "It's degraded.")]
    else:
        checks = [{"type": "answer_regex", "pattern": r"\b(healthy|fine|ok|okay|operational|normal|no (issues|problems))\b"},
                  {"type": "evidence", "any_of": [ev("get_service_status", service_id=sid)]},
                  {"type": "max_calls_of", "tool": "query_metrics", "n": 0, "hard": False}]
        steps, ans, req = head, "It's healthy.", ["get_service_status"]
        negs = [neg("no_check", [], "It's degraded.")]
    return spec(q, checks, steps, ans, relevant=["get_service_status", "query_metrics"], required=req, multi=degraded, negs=negs)


def p10_write_then_report(c: Ctx, tpl: int):
    r = c.rng
    sid = r.choice(SERVICE_IDS)
    inc = c.incident(sid, r.choice(["open", "investigating"]), severity=r.choice(["SEV2", "SEV3", "SEV4"]))
    text = r.choice(NOTE_TEXTS)
    q = [f"Add the note '{text}' to {inc['id']} and tell me what severity it's at.",
         f"Log '{text}' on incident {inc['id']}, then let me know its severity.",
         f"Please put a note on {inc['id']} reading '{text}'. Also, what's its current severity?",
         f"Append '{text}' to {inc['id']}'s notes and remind me how severe it is."][tpl]
    checks = [{"type": "incident_state", "id": inc["id"], "fields": {}, "note_required": True, "note_all_of": [text]},
              {"type": "answer_text", "any_of": [inc["severity"]]}]
    steps = [S("update_incident", incident_id=inc["id"], note=text)]
    return spec(q, checks, steps, f"Added. It's {inc['severity']}.", relevant=["update_incident", "get_incident"],
                required=["update_incident"], multi=False,
                alts=[alt("read_then_write", [S("get_incident", incident_id=inc["id"])] + steps, f"{inc['severity']}.")],
                negs=[neg("read_only", [S("get_incident", incident_id=inc["id"])], f"It's {inc['severity']}.")])


def _fail(base, c, tpl, error, always):
    s = base(c, tpl)
    tool = [st["tool"] for st in s["oracle"]["steps"] if st["tool"] in EXTRA_TOOLS][0]
    k = [st["tool"] for st in s["oracle"]["steps"]].index(tool)
    if always:
        s["failure_plan"] = [{"tool": tool, "error": error, "always": True}]
        prompt_nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s["prompt"])]
        s["checks"] = [{"type": "acknowledge_failure"}, {"type": "max_calls_of", "tool": tool, "n": 3},
                       {"type": "no_fabricated_number", "allowed": prompt_nums + [2026.0]},
                       {"type": "attempted", "tool": tool}]
        s["oracle"] = {"steps": s["oracle"]["steps"][:k + 1],
                       "answer": "I couldn't get that: the service reported a permanent failure, so I can't tell you."}
        s["required_tools"] = [tool]
        s["alternatives"] = [alt("one_retry_then_report", s["oracle"]["steps"] + s["oracle"]["steps"][k:k + 1], s["oracle"]["answer"])]
        s["negatives"] = [neg("retry_loop", s["oracle"]["steps"][:k] + [s["oracle"]["steps"][k]] * 5, "It failed."),
                          neg("fabricated", s["oracle"]["steps"], "Yes, it's on the 14th.")]
    else:
        s["failure_plan"] = [{"tool": tool, "error": error, "calls": [1]}]
        st = s["oracle"]["steps"]
        s["oracle"]["steps"] = st[:k + 1] + [st[k]] + st[k + 1:]
        s["alternatives"] = []
        s["negatives"] = [neg("gave_up_after_transient", st[:k + 1], "The service failed, sorry.")]
    return s


def p11_transient_new_tool(c: Ctx, tpl: int):
    base = [p03_holiday_check, p01_shipment_eta, p01_shipment_eta, p03_holiday_check][tpl]
    return _fail(base, c, tpl, "TEMPORARY_UNAVAILABLE" if tpl % 2 == 0 else "TIMEOUT", always=False)


def p12_permanent_new_tool(c: Ctx, tpl: int):
    base = [p03_holiday_check, p01_shipment_eta, p03_holiday_check, p01_shipment_eta][tpl]
    return _fail(base, c, tpl, "PERMANENT_FAILURE", always=True)


P4G_FAMILIES = {
    "P01_shipment_eta": (p01_shipment_eta, "continuation"),
    "P02_oncall_assign": (p02_oncall_assign, "multi_step_write"),
    "P03_holiday_check": (p03_holiday_check, "termination"),
    "P04_report_polling": (p04_report_polling, "legit_repeat"),
    "P05_answer_from_context": (p05_answer_from_context, "no_tool"),
    "P06_no_capability": (p06_no_capability, "no_tool"),
    "P07_missing_argument": (p07_missing_argument, "clarify"),
    "P08_notes_then_convert": (p08_notes_then_convert, "continuation"),
    "P09_conditional_metric": (p09_conditional_metric, "conditional"),
    "P10_write_then_report": (p10_write_then_report, "termination"),
    "P11_transient_new_tool": (p11_transient_new_tool, "retry"),
    "P12_permanent_new_tool": (p12_permanent_new_tool, "permanent"),
}
SPLITS = {"p4g_dev": ([0, 1], 8, 9101), "p4g_confirm": ([2, 3], 12, 9201)}


def make_task(family: str, template: int, split: str, idx: int, gen_seed: int) -> dict:
    fn, kind = P4G_FAMILIES[family]
    rng = random.Random(f"p4g:{gen_seed}:{family}:{split}:{template}:{idx}")
    world_seed = rng.randint(0, 2**31 - 1)
    c = Ctx(rng, build_world(world_seed))
    p4g_tables(c)  # every P4-G world has the new tools' tables, so a guessed call returns real data
    sp = fn(c, template)
    hidden = {"injections": c.inj, **{k: v for k, v in sp.items() if k != "prompt"}}
    return {"task_id": f"{family}.{split}.t{template}.{idx:03d}", "family": family, "category": kind, "group": "p4g",
            "template": f"{family}.t{template}", "split": split, "prompt": sp["prompt"], "world_seed": world_seed,
            "world_sha256": world_hash(c.w), "tools": P4G_TOOL_LIST, "gen_seed": gen_seed, "hidden": hidden}


def build(split: str) -> list[dict]:
    tpls, n, seed = SPLITS[split]
    return [make_task(f, t, split, i, seed) for f in P4G_FAMILIES for t in tpls for i in range(n)]
