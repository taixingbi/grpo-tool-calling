"""Task families. Each generator gets a Ctx (seeded rng + a fresh world it may add records to)
and a template index, and returns the public prompt plus the hidden spec: validator checks,
oracle trajectory, alternative valid trajectories, known-incorrect trajectories, failure plan.

Values in checks are computed by running the real tool handlers on the generated world, so the
validator and the environment can never disagree about what a tool returns.
"""
from __future__ import annotations

import copy
import random
import re
from datetime import date, timedelta

from . import timeutil as T
from .tools import TOOLS
from .world import LOG_CODES, SERVICE_IDS, SERVICE_NAME, _ts

TODAY = date(2026, 3, 11)  # Wednesday
WD = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SVC_PHRASES = {"payments-api": ["the payments service", "Payments API", "the payments API"],
               "checkout-api": ["the checkout service", "Checkout API", "checkout"],
               "auth-service": ["the auth service", "authentication", "Auth Service"],
               "search-api": ["the search backend", "Search API", "search"],
               "inventory-svc": ["the inventory service", "Inventory Service", "inventory"],
               "notifications-svc": ["the notifications service", "notifications", "Notifications Service"],
               "billing-worker": ["the billing worker", "Billing Worker", "billing jobs"],
               "reporting-db": ["the reporting database", "Reporting DB", "reporting"]}
VENDORS = ["Acme Supplies", "Northwind Traders", "Globex Logistics", "Initech Software", "Umbrella Catering",
           "Vandelay Imports", "Stark Office", "Wayne Print Co", "Hooli Cloud", "Pied Piper Media"]
TITLES = ["Budget review", "Design sync", "Roadmap check-in", "Vendor call", "Focus block", "Hiring debrief",
          "Customer onboarding", "Security training", "Quarterly planning", "Retro"]
DUR = [("an hour", 60), ("90 minutes", 90), ("an hour and a half", 90), ("45 minutes", 45),
       ("two hours", 120), ("half an hour", 30), ("15 minutes", 15), ("20 minutes", 20)]


def d_str(d: date) -> str:
    return d.isoformat()


def nice(d: date) -> str:
    return f"{WD[d.weekday()]}, {d.strftime('%B')} {d.day}"


def ampm(h: int, m: int = 0) -> str:
    hh = h % 12 or 12
    return f"{hh}:{m:02d} {'am' if h < 12 else 'pm'}" if m else f"{hh} {'am' if h < 12 else 'pm'}"


class Ctx:
    def __init__(self, rng: random.Random, world: dict):
        self.rng, self.w = rng, world
        self.inj: dict = {}
        self._ids: set = set()

    def _id(self, prefix, lo, hi, coll):
        while True:
            i = f"{prefix}{self.rng.randint(lo, hi)}"
            if i not in self._ids and i not in self.w[coll]:
                self._ids.add(i)
                return i

    def add(self, coll: str, rec: dict) -> dict:
        self.inj.setdefault(coll, []).append(copy.deepcopy(rec))
        self.w[coll][rec["id"]] = copy.deepcopy(rec)
        return rec

    def email(self, frm: dict, subject: str, day: date, hour: int, body: str) -> dict:
        eid = self._id("em-", 2000, 8999, "emails")
        return self.add("emails", {"id": eid, "from": frm["email"], "from_name": frm["name"],
                                   "to": self.w["user"]["email"], "subject": subject,
                                   "date": f"{d_str(day)}T{hour:02d}:{self.rng.choice([5, 17, 32, 48]):02d}",
                                   "body": body, "labels": ["inbox"]})

    def event(self, title: str, day: date, hour: int, minutes: int, attendees=(), location="") -> dict:
        eid = self._id("ev-", 3000, 3999, "calendar")
        start = f"{d_str(day)}T{hour:02d}:00"
        end = T.fmt(T.parse_local(start) + timedelta(minutes=minutes))
        return self.add("calendar", {"id": eid, "title": title, "start": start, "end": end,
                                     "timezone": T.USER_TZ, "attendees": list(attendees), "location": location})

    def note(self, title, body, tags) -> dict:
        nid = self._id("nt-", 500, 999, "notes")
        return self.add("notes", {"id": nid, "title": title, "body": body, "tags": tags,
                                  "updated": f"{d_str(TODAY - timedelta(days=self.rng.randint(1, 20)))}T12:00"})

    def kb(self, title, summary, body, tags, codes=()) -> dict:
        kid = self._id("KB-", 2000, 2999, "kb")
        return self.add("kb", {"id": kid, "title": title, "summary": summary, "body": body, "tags": tags,
                               "error_codes": list(codes)})

    def incident(self, sid, status, severity=None, assignee=None, title=None) -> dict:
        iid = self._id("INC-", 1000, 9999, "incidents")
        return self.add("incidents", {"id": iid, "service_id": sid,
                                      "title": title or f"{SERVICE_NAME[sid]} degraded performance",
                                      "status": status, "severity": severity or self.rng.choice(["SEV2", "SEV3"]),
                                      "assignee": assignee or self.person()["email"],
                                      "opened_at": _ts(self.rng.randint(30, 900)), "notes": []})

    def service(self, sid, **fields):
        self.inj.setdefault("services", {}).setdefault(sid, {}).update(fields)
        self.w["services"][sid].update(fields)

    def replace_logs(self, sid, logs):
        logs = sorted(logs, key=lambda e: e["ts"])
        self.inj.setdefault("replace_logs", {})[sid] = copy.deepcopy(logs)
        self.w["logs"][sid] = copy.deepcopy(logs)

    def person(self) -> dict:
        return self.rng.choice(self.w["contacts"])

    def run(self, tool, **args):
        """Run the real handler on a copy (defaults filled) to compute expected values."""
        eff = dict(args)
        for p, spec in TOOLS[tool].parameters["properties"].items():
            if p not in eff and "default" in spec:
                eff[p] = spec["default"]
        return TOOLS[tool].handler(copy.deepcopy(self.w), eff)

    def svc(self, exclude=()):
        return self.rng.choice([s for s in SERVICE_IDS if s not in exclude])


def S(tool, **args):
    return {"tool": tool, "arguments": args}


def spec(prompt, checks, steps, answer, *, relevant, required=(), need="required", alts=(), negs=(),
         plan=(), decision="tool", multi=False, no_tool=False):
    return {"prompt": prompt, "checks": checks, "oracle": {"steps": steps, "answer": answer},
            "alternatives": list(alts), "negatives": list(negs), "failure_plan": list(plan),
            "relevant_tools": sorted(set(relevant)), "required_tools": sorted(set(required)),
            "tool_need": need, "expected_decision": decision, "multi_step": multi, "expect_no_tool": no_tool}


def neg(label, steps, answer):
    return {"label": label, "steps": steps, "answer": answer}


def alt(label, steps, answer):
    return {"label": label, "steps": steps, "answer": answer}


def ev(tool, **args):
    return {"tool": tool, "args": args}


# ====================================================================== A. single step
def a_service_status(c: Ctx, tpl: int):
    sid = c.svc()
    st = c.rng.choice(["healthy", "degraded", "down"])
    c.service(sid, status=st)
    name = c.rng.choice(SVC_PHRASES[sid][:2])
    prompt = ["Is {n} healthy right now?", "What's the current status of {n}?",
              "Can you check whether {n} is up at the moment?", "Quick check: how is {n} doing right now?"][tpl].format(n=name)
    others = [x for x in ("healthy", "degraded", "down") if x != st]
    checks = [{"type": "answer_text", "any_of": [st]}, {"type": "answer_not_text", "any_of": others},
              {"type": "evidence", "any_of": [ev("get_service_status", service_id=sid)]}]
    steps = [S("get_service_status", service_id=sid)]
    wrong = c.svc(exclude=(sid,))
    return spec(prompt, checks, steps, f"{SERVICE_NAME[sid]} is currently {st}.",
                relevant=["get_service_status"], required=["get_service_status"],
                negs=[neg("wrong_entity", [S("get_service_status", service_id=wrong)], f"It is {st}."),
                      neg("hedged_answer", steps, f"It is either {st} or {others[0]}.")])


def a_incident_lookup(c: Ctx, tpl: int):
    sid = c.svc()
    inc = c.incident(sid, c.rng.choice(["open", "investigating", "mitigated"]))
    field, q = [("assignee", "Who is assigned to {i}?"), ("severity", "What severity is incident {i}?"),
                ("status", "What's the status of {i} right now?"),
                ("assignee", "Which engineer owns {i} at the moment?")][tpl]
    val = inc[field]
    checks = [{"type": "answer_text", "any_of": [val]}, {"type": "evidence", "any_of": [ev("get_incident", incident_id=inc["id"])]}]
    steps = [S("get_incident", incident_id=inc["id"])]
    return spec(q.format(i=inc["id"]), checks, steps, f"{inc['id']}: {field} is {val}.",
                relevant=["get_incident"], required=["get_incident"],
                negs=[neg("no_call_guess", [], f"The {field} is {val}.")])


# ====================================================================== B. semantic arguments
def b_unit_conversion(c: Ctx, tpl: int):
    r = c.rng
    if tpl == 0:
        v = r.choice([3.1, 6.2, 13.1, 26.2, 42, 8.5]); p = f"How many kilometers is {v} miles?"
        args = {"value": v, "from_unit": "mi", "to_unit": "km"}
    elif tpl == 1:
        v = r.choice([12, 45, 150, 7.5, 220]); p = f"Convert {v} pounds to kilograms."
        args = {"value": v, "from_unit": "lb", "to_unit": "kg"}
    elif tpl == 2:
        v = r.choice([350, 425, 180, 98.6, 451]); p = f"My oven is set to {v}°F. What is that in Celsius?"
        args = {"value": v, "from_unit": "F", "to_unit": "C"}
    else:
        ft, inch = r.choice([(5, 7), (6, 2), (5, 11), (6, 0), (5, 4)])
        p = f"I'm {ft} ft {inch} in tall. How tall is that in centimeters?"
        args = {"value": ft * 12 + inch, "from_unit": "in", "to_unit": "cm"}
    res = c.run("convert_units", **args)["result"]
    checks = [{"type": "answer_number", "value": round(res, 2), "rel": 0.006, "abs": 0.06}]
    steps = [S("convert_units", **args)]
    a = [alt("calculate_instead", [S("calculate", expression=f"{args['value']} * {res / args['value']:.6f}")],
             f"About {round(res, 2)}.")] if tpl != 2 else []
    wrong = {**args, "from_unit": args["to_unit"], "to_unit": args["from_unit"]}
    wres = c.run("convert_units", **wrong)["result"]
    return spec(p, checks, steps, f"That is about {round(res, 2)} {args['to_unit']}.",
                relevant=["convert_units", "calculate"], need="optional", alts=a,
                negs=[neg("reversed_units", [S("convert_units", **wrong)], f"About {round(wres, 2)}.")])


def b_arithmetic(c: Ctx, tpl: int):
    r = c.rng
    if tpl == 0:
        total, n, tip = round(r.uniform(80, 900), 2), r.randint(3, 9), r.choice([15, 18, 20])
        p = f"Split a ${total:,.2f} dinner bill evenly among {n} people, adding a {tip}% tip on top. How much does each person pay?"
        expr = f"{total} * (1 + {tip}/100) / {n}"
    elif tpl == 1:
        price, up, down = r.choice([120, 250, 79.99, 1499]), r.choice([10, 12, 25]), r.choice([5, 8, 15])
        p = f"A product costs ${price}. Its price goes up {up}% and then down {down}%. What is the final price?"
        expr = f"{price} * (1 + {up}/100) * (1 - {down}/100)"
    elif tpl == 2:
        xs = [r.randint(40, 400) for _ in range(r.randint(4, 6))]
        p = f"What is the average of these response times in ms: {', '.join(map(str, xs))}?"
        expr = f"({' + '.join(map(str, xs))}) / {len(xs)}"
    else:
        n, total, disc = r.randint(5, 40), r.choice([2400, 3150, 8999, 1260]), r.choice([10, 15, 20])
        p = f"We're buying {n} licenses for ${total:,} in total and get a {disc}% discount. What does each license cost after the discount?"
        expr = f"{total} * (1 - {disc}/100) / {n}"
    res = c.run("calculate", expression=expr)["result"]
    checks = [{"type": "answer_number", "value": round(res, 2), "abs": 0.011}]
    return spec(p, checks, [S("calculate", expression=expr)], f"The result is {res:,.2f}.",
                relevant=["calculate"], need="optional",
                alts=[alt("mental_arithmetic", [], f"It comes to {res:.2f}.")],
                negs=[neg("arithmetic_error", [], f"It comes to {res * 1.1:.2f}.")])


def b_relative_date_event(c: Ctx, tpl: int):
    r = c.rng
    title = r.choice(TITLES)
    dur_phrase, dur = r.choice(DUR)
    h = r.choice([9, 10, 11, 13, 14, 15, 16])
    if tpl == 0:
        wd = r.choice([0, 1, 3, 4])  # not Wednesday (today) to avoid ambiguity
        day = TODAY + timedelta(days=(wd - TODAY.weekday()) % 7 or 7)
        p = f"Schedule '{title}' this coming {WD[wd]} at {ampm(h)} for {dur_phrase}."
    elif tpl == 1:
        day = TODAY + timedelta(days=2)
        m = r.choice([0, 30])
        p = f"Put a {dur_phrase} '{title}' on my calendar the day after tomorrow at {ampm(h, m)}."
        h = (h, m)
    elif tpl == 2:
        day = TODAY + timedelta(days=r.randint(3, 20))
        dur = r.choice([60, 90, 120]); h2 = h + dur // 60
        mm = 30 if dur == 90 else 0
        p = f"Add '{title}' on {day.strftime('%B')} {day.day} from {ampm(h)} to {ampm(h2, mm)}."
    else:
        k = r.randint(3, 9)
        day = TODAY + timedelta(days=k)
        p = f"Book '{title}' in {k} days at {ampm(h)}, lasting {dur_phrase}."
    hh, mm = h if isinstance(h, tuple) else (h, 0)
    start = f"{d_str(day)}T{hh:02d}:{mm:02d}"
    start_utc = T.to_utc(start, T.USER_TZ).strftime("%Y-%m-%dT%H:%MZ")
    checks = [{"type": "event_created", "title": title, "start_utc": start_utc, "duration": dur}]
    steps = [S("create_calendar_event", title=title, start=start, duration_minutes=dur)]
    utc_start = T.fmt(T.to_utc(start, T.USER_TZ))
    wrong_day = T.fmt(T.parse_local(start) + timedelta(days=7))
    return spec(p, checks, steps, f"Done: '{title}' is on your calendar for {nice(day)} at {ampm(hh, mm)}.",
                relevant=["create_calendar_event", "search_calendar", "calculate"],
                required=["create_calendar_event"],
                alts=[alt("explicit_utc", [S("create_calendar_event", title=title, start=utc_start,
                                             duration_minutes=dur, timezone="UTC")], "Created.")],
                negs=[neg("wrong_week", [S("create_calendar_event", title=title, start=wrong_day, duration_minutes=dur)], "Created."),
                      neg("default_duration", [S("create_calendar_event", title=title, start=start)], "Created.")
                      if dur != 30 else neg("wrong_hour", [S("create_calendar_event", title=title,
                                            start=f"{d_str(day)}T{(hh + 1) % 24:02d}:{mm:02d}", duration_minutes=dur)], "Created."),
                      neg("duplicate_create", steps + steps, "Created."),
                      neg("clarify_instead", [], "What time would you like?")])


METRIC_Q = [("latency_p95_ms", "max", "What was the peak p95 latency of {n} over the last {w}?", "ms"),
            ("error_rate_pct", "avg", "What was the average error rate for {n} in the past {w}?", "%"),
            ("cpu_pct", "min", "What was the lowest CPU usage on {n} during the last {w}?", "%"),
            ("requests_per_min", "latest", "What's the current request rate on {n}, per minute? Use the latest data point from the last {w}.", "req/min")]


def _window_phrase(r, tpl):
    return r.choice([(120, "2 hours"), (180, "3 hours"), (240, "4 hours")]) if tpl in (0, 2) else \
        r.choice([(30, "30 minutes"), (45, "45 minutes"), (90, "90 minutes")])


def b_metric_entity_resolution(c: Ctx, tpl: int):
    r = c.rng
    sid = c.svc()
    metric, agg, q, unit = METRIC_Q[tpl]
    win, wphrase = _window_phrase(r, tpl)
    name = r.choice(SVC_PHRASES[sid])
    val = c.run("query_metrics", service_id=sid, metric=metric, window_minutes=win, aggregation=agg)["value"]
    distract = set()
    for a2 in ("avg", "max", "min", "latest"):
        for w2 in (60, win):
            x = c.run("query_metrics", service_id=sid, metric=metric, window_minutes=w2, aggregation=a2)["value"]
            if abs(x - val) > max(0.01 * abs(val), 0.05):
                distract.add(x)
    checks = [{"type": "answer_number", "value": val, "rel": 0.005, "abs": 0.051},
              {"type": "answer_not_number", "values": sorted(distract), "rel": 0.002, "abs": 0.001},
              {"type": "evidence", "any_of": [ev("query_metrics", service_id=sid, metric=metric)]}]
    steps = [S("query_metrics", service_id=sid, metric=metric, window_minutes=win, aggregation=agg)]
    wrong_agg = "avg" if agg != "avg" else "max"
    wv = c.run("query_metrics", service_id=sid, metric=metric, window_minutes=win, aggregation=wrong_agg)["value"]
    return spec(q.format(n=name, w=wphrase), checks, steps, f"It was {val} {unit}.",
                relevant=["query_metrics"], required=["query_metrics"],
                negs=[neg("wrong_aggregation", [S("query_metrics", service_id=sid, metric=metric, window_minutes=win,
                                                  aggregation=wrong_agg)], f"It was {wv} {unit}."),
                      neg("default_window", [S("query_metrics", service_id=sid, metric=metric, aggregation=agg)],
                          f"It was {c.run('query_metrics', service_id=sid, metric=metric, aggregation=agg)['value']} {unit}.")
                      if c.run('query_metrics', service_id=sid, metric=metric, aggregation=agg)['value'] in distract else
                      neg("wrong_service", [S("query_metrics", service_id=c.svc(exclude=(sid,)), metric=metric,
                                              window_minutes=win, aggregation=agg)], "It was 0.")])


def b_email_filter(c: Ctx, tpl: int):
    r = c.rng
    p = c.person()
    cut = TODAY - timedelta(days=r.randint(6, 12))
    n_after, n_before = r.randint(2, 4), r.randint(1, 3)
    topics = ["Status update", "Draft for review", "Question about the plan", "Notes from today", "Follow-up"]
    for k in range(n_after):
        c.email(p, f"{r.choice(topics)} #{k + 1}", cut + timedelta(days=r.randint(1, (TODAY - cut).days - 1)),
                r.randint(8, 18), "See details inside.")
    for k in range(n_before):
        c.email(p, f"{r.choice(topics)} (old {k + 1})", cut - timedelta(days=r.randint(1, 20)), 10, "Older thread.")
    other = c.person()
    while other["email"] == p["email"]:
        other = c.person()
    c.email(other, "Status update", cut + timedelta(days=1), 11, "Not from the target sender.")
    cs = f"{cut.strftime('%B')} {cut.day}"
    if tpl in (0, 2):
        q = ["How many emails has {n} sent me since {d}?", "Count the emails I've received from {n} on or after {d}."][tpl // 2]
        res = c.run("search_email", sender=p["email"], after=d_str(cut))
        total = res["total"]
        checks = [{"type": "answer_number", "value": total},
                  {"type": "evidence", "any_of": [ev("search_email", after=d_str(cut))]}]
        steps = [S("search_email", sender=p["email"], after=d_str(cut))]
        ans = f"{p['name']} has sent you {total} emails since {cs}."
        nf = c.run("search_email", sender=p["email"])["total"]
        negs = [neg("no_date_filter", [S("search_email", sender=p["email"])], f"{nf} emails.")] if nf != total else []
    else:
        q = ["What's the subject of the most recent email {n} sent me before {d}?",
             "What was the subject line of the latest email from {n} prior to {d}?"][tpl // 2]
        res = c.run("search_email", sender=p["email"], before=d_str(cut - timedelta(days=1)))
        subj = res["results"][0]["subject"]
        newest_after = c.run("search_email", sender=p["email"])["results"][0]["subject"]
        checks = [{"type": "answer_text", "any_of": [subj]}, {"type": "answer_not_text", "any_of": [newest_after]},
                  {"type": "evidence", "any_of": [ev("search_email", before=d_str(cut - timedelta(days=1))),
                                                  ev("search_email", before=d_str(cut))]}]
        steps = [S("search_email", sender=p["email"], before=d_str(cut - timedelta(days=1)))]
        ans = f"The subject was \"{subj}\"."
        negs = [neg("ignored_date", [S("search_email", sender=p["email"])], f"\"{newest_after}\"")]
    return spec(q.format(n=p["name"], d=cs), checks, steps, ans, relevant=["search_email", "get_email"],
                required=["search_email"], negs=negs)


# ====================================================================== C. multi-step
def c_search_then_get(c: Ctx, tpl: int):
    r = c.rng
    vend = r.choice(VENDORS)
    frm = {"name": f"{vend} Notifications", "email": f"noreply@{vend.split()[0].lower()}.example.com"}
    other_v = r.choice([v for v in VENDORS if v != vend])
    ofrm = {"name": f"{other_v} Notifications", "email": f"noreply@{other_v.split()[0].lower()}.example.com"}
    code = f"{r.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{r.randint(10000000, 99999999)}"
    kind = [("Shipping confirmation", "tracking number", "Your order has shipped. Tracking number: {x}. Expected delivery in 3 days."),
            ("Purchase order approved", "PO number", "Your purchase order was approved. PO number: {x}. Keep it for invoicing."),
            ("Support ticket opened", "ticket reference", "We received your request. Ticket reference: {x}. Reply to this email to add details."),
            ("Booking confirmed", "confirmation code", "Your booking is confirmed. Confirmation code: {x}. Present it at check-in.")][tpl]
    tgt = c.email(frm, f"{kind[0]} from {vend}", TODAY - timedelta(days=r.randint(1, 5)), 10, kind[2].format(x=code))
    wrong = f"{r.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{r.randint(10000000, 99999999)}"
    dis = c.email(ofrm, f"{kind[0]} from {other_v}", TODAY - timedelta(days=r.randint(1, 5)), 11, kind[2].format(x=wrong))
    q = ["What's the {k} in the email from {v}?", "Find the {k} {v} sent me.",
         "I need the {k} from {v}'s email. What is it?", "Can you dig up the {k} from the {v} email?"][tpl]
    checks = [{"type": "answer_text", "any_of": [code]}, {"type": "answer_not_text", "any_of": [wrong]},
              {"type": "evidence", "any_of": [ev("get_email", email_id=tgt["id"])]}]
    steps = [S("search_email", query=vend.split()[0]), S("get_email", email_id=tgt["id"])]
    return spec(q.format(k=kind[1], v=vend), checks, steps, f"The {kind[1]} is {code}.",
                relevant=["search_email", "get_email"], required=["search_email", "get_email"], multi=True,
                alts=[alt("search_by_sender", [S("search_email", sender=frm["email"]), S("get_email", email_id=tgt["id"])],
                          f"It's {code}.")],
                negs=[neg("wrong_email", [S("search_email", query=kind[0].split()[0]), S("get_email", email_id=dis["id"])],
                          f"It's {wrong}."),
                      neg("stop_after_search", steps[:1], "I found the email but did not open it.")])


def c_retrieve_then_calc(c: Ctx, tpl: int):
    r = c.rng
    vend = r.choice(VENDORS)
    frm = {"name": f"{vend} Billing", "email": f"billing@{vend.split()[0].lower()}.example.com"}
    n = r.randint(2, 3)
    amts = [round(r.uniform(150, 4000), 2) for _ in range(n)]
    tg = []
    for k, a in enumerate(amts):
        tg.append(c.email(frm, f"Invoice {vend.split()[0][:3].upper()}-{r.randint(1000, 9999)}",
                          date(2026, 3, r.randint(1, 10)), 9 + k, f"Please find our invoice. Amount due: ${a:,.2f}. Terms: net 30."))
    feb_amt = round(r.uniform(150, 4000), 2)
    c.email(frm, f"Invoice {vend.split()[0][:3].upper()}-{r.randint(1000, 9999)}", date(2026, 2, r.randint(10, 27)), 9,
            f"Please find our invoice. Amount due: ${feb_amt:,.2f}. Terms: net 30.")
    if tpl == 0:
        q, val = f"What's the total of all invoices {vend} sent me this month?", sum(amts)
        dis = [sum(amts) + feb_amt] + [sum(amts) - a for a in amts]
    elif tpl == 1:
        q, val = f"What's the average amount of {vend}'s invoices this month?", sum(amts) / n
        dis = [(sum(amts) + feb_amt) / (n + 1)]
    elif tpl == 2:
        q, val = f"How much more is the largest {vend} invoice this month than the smallest?", max(amts) - min(amts)
        dis = [max(amts + [feb_amt]) - min(amts + [feb_amt])]
    else:
        q, val = f"Add 8% tax to the total of {vend}'s invoices from March. What's the grand total?", sum(amts) * 1.08
        dis = [sum(amts), (sum(amts) + feb_amt) * 1.08]
    val = round(val, 2)
    dis = sorted({round(x, 2) for x in dis if abs(x - val) > 0.02})
    checks = [{"type": "answer_number", "value": val, "abs": 0.02},
              {"type": "answer_not_number", "values": dis, "abs": 0.011},
              {"type": "evidence", "all_of": [ev("get_email", email_id=e["id"]) for e in tg]}]
    steps = [S("search_email", query="invoice", sender=frm["email"], after="2026-03-01")] + \
            [S("get_email", email_id=e["id"]) for e in tg]
    expr = {0: " + ".join(map(str, amts)), 1: f"({' + '.join(map(str, amts))}) / {n}",
            2: f"{max(amts)} - {min(amts)}", 3: f"({' + '.join(map(str, amts))}) * 1.08"}[tpl]
    return spec(q, checks, steps + [S("calculate", expression=expr)], f"The answer is ${val:,.2f}.",
                relevant=["search_email", "get_email", "calculate"], required=["search_email", "get_email"], multi=True,
                alts=[alt("no_calculator", steps, f"${val:,.2f}")],
                negs=[neg("partial_retrieval", steps[:-1], f"${val:,.2f}"),
                      neg("included_february", steps, f"${dis[0]:,.2f}" if dis else "$0")])


def c_retrieve_then_update(c: Ctx, tpl: int):
    r = c.rng
    sid = c.svc()
    if tpl in (0, 1):
        healthy = r.random() < 0.5
        st = "healthy" if healthy else r.choice(["degraded", "down"])
        c.service(sid, status=st)
        inc = c.incident(sid, "investigating", severity="SEV2")
        n = r.choice(SVC_PHRASES[sid][:2])
        if tpl == 0:
            q = (f"Check whether {n} is healthy now. If it is, resolve incident {inc['id']} with a short note saying it "
                 f"recovered; if not, leave the incident alone and tell me the status.")
            fields = {"status": "resolved"} if healthy else {"status": "investigating"}
            checks = [{"type": "incident_state", "id": inc["id"], "fields": fields, "note_required": healthy}]
            if not healthy:
                checks = [{"type": "answer_text", "any_of": [st]}]
            steps = [S("get_service_status", service_id=sid)] + (
                [S("update_incident", incident_id=inc["id"], status="resolved", note="Service recovered.")] if healthy else [])
            negs = [neg("blind_resolve", [S("update_incident", incident_id=inc["id"], status="resolved", note="ok")], "Resolved.")] \
                if not healthy else [neg("resolve_without_check_no_note", [S("update_incident", incident_id=inc["id"], status="resolved")], "Resolved.")]
        else:
            q = f"If {n} is down, escalate {inc['id']} to SEV1; otherwise set it to SEV3."
            sev = "SEV1" if st == "down" else "SEV3"
            checks = [{"type": "incident_state", "id": inc["id"], "fields": {"severity": sev}}]
            steps = [S("get_service_status", service_id=sid), S("update_incident", incident_id=inc["id"], severity=sev)]
            negs = [neg("wrong_branch", [S("get_service_status", service_id=sid),
                                         S("update_incident", incident_id=inc["id"], severity="SEV3" if sev == "SEV1" else "SEV1")], "Done.")]
        checks.append({"type": "evidence", "any_of": [ev("get_service_status", service_id=sid)]})
        ans = "Done." if healthy or tpl == 1 else f"{SERVICE_NAME[sid]} is {st}; I left {inc['id']} unchanged."
        return spec(q, checks, steps, ans, relevant=["get_service_status", "update_incident", "get_incident"],
                    required=["get_service_status"] + (["update_incident"] if (healthy or tpl == 1) else []),
                    multi=True, negs=negs)
    if tpl == 2:
        inc = c.incident(sid, "investigating")
        val = c.run("query_metrics", service_id=sid, metric="latency_p95_ms", aggregation="latest")["value"]
        q = f"Add a note to {inc['id']} with the current p95 latency of the affected service."
        checks = [{"type": "incident_state", "id": inc["id"], "fields": {}, "note_required": True, "note_all_of": [str(val)]},
                  {"type": "evidence", "any_of": [ev("get_incident", incident_id=inc["id"])]}]
        steps = [S("get_incident", incident_id=inc["id"]),
                 S("query_metrics", service_id=sid, metric="latency_p95_ms", aggregation="latest"),
                 S("update_incident", incident_id=inc["id"], note=f"Current p95 latency: {val} ms")]
        wrong = c.svc(exclude=(sid,))
        wv = c.run("query_metrics", service_id=wrong, metric="latency_p95_ms", aggregation="latest")["value"]
        return spec(q, checks, steps, f"Added the note: p95 latency is {val} ms.",
                    relevant=["get_incident", "query_metrics", "update_incident", "get_service_status"],
                    required=["get_incident", "query_metrics", "update_incident"], multi=True,
                    negs=[neg("wrong_service_metric", [S("get_incident", incident_id=inc["id"]),
                                                       S("query_metrics", service_id=wrong, metric="latency_p95_ms", aggregation="latest"),
                                                       S("update_incident", incident_id=inc["id"], note=f"Current p95 latency: {wv} ms")], "Added."),
                          neg("no_update", steps[:2], f"p95 latency is {val} ms.")])
    # tpl 3: entity resolution through a previous result
    for i in [i for i in c.w["incidents"].values() if i["service_id"] == sid and i["status"] != "resolved"]:
        c.add("incidents", {**i, "service_id": c.svc(exclude=(sid,))})
    inc = c.incident(sid, r.choice(["investigating", "mitigated"]))
    n = r.choice(SVC_PHRASES[sid][:2])
    q = f"Resolve the open incident for {n}; it's fixed now."
    checks = [{"type": "incident_state", "id": inc["id"], "fields": {"status": "resolved"}, "note_required": True}]
    steps = [S("get_service_status", service_id=sid), S("update_incident", incident_id=inc["id"], status="resolved", note="Fixed.")]
    return spec(q, checks, steps, f"Resolved {inc['id']}.", relevant=["get_service_status", "update_incident", "get_incident"],
                required=["get_service_status", "update_incident"], multi=True,
                negs=[neg("missing_note_error_unrecovered", [S("get_service_status", service_id=sid),
                                                              S("update_incident", incident_id=inc["id"], status="resolved")], "Resolved.")])


def c_multi_evidence(c: Ctx, tpl: int):  # unseen family
    r = c.rng
    sid = c.svc()
    code = r.choice(list(LOG_CODES))
    others = [x for x in LOG_CODES if x != code]
    logs = [{"ts": _ts(r.randint(1, 55)), "level": "ERROR", "code": code, "message": LOG_CODES[code]} for _ in range(r.randint(6, 10))]
    logs += [{"ts": _ts(r.randint(1, 55)), "level": "ERROR", "code": o, "message": LOG_CODES[o]} for o in r.sample(others, 2)]
    logs += [{"ts": _ts(r.randint(1, 300)), "level": "INFO", "code": None, "message": "request completed"} for _ in range(10)]
    c.replace_logs(sid, logs)
    action = r.choice(["increase the connection pool size", "rotate the signing keys", "fail over to the secondary region",
                       "raise the client rate limit", "purge old log volumes", "restart the DNS resolver sidecar"])
    art = c.kb(f"Known issue: {code}", f"Runbook for {code} errors.", f"When {code} errors spike, {action}.", ["runbook"], [code])
    other_code = others[0]
    c.kb(f"Known issue: {other_code}", f"Runbook for {other_code} errors.", f"When {other_code} errors spike, escalate to the owning team.",
         ["runbook"], [other_code])
    n = r.choice(SVC_PHRASES[sid][:2])
    if tpl in (0, 1):
        q = [f"Look at {n}'s error logs from the last hour, find the most common error code, and tell me which knowledge base article covers it.",
             f"Which KB article explains the error {n} is throwing most often in the past hour?"][tpl]
        checks = [{"type": "answer_text", "any_of": [art["id"]]}]
        ans = f"The most common error is {code}; see {art['id']}."
    else:
        q = [f"What does the runbook say to do about the most frequent error in {n}'s logs over the last hour?",
             f"{n} has been erroring for the past hour. Find the dominant error code and the recommended fix from the knowledge base."][tpl - 2]
        checks = [{"type": "answer_text", "any_of": [action, action.split()[0] + " " + action.split()[1] + " " + action.split()[2]]}]
        ans = f"The top error is {code}. The runbook says to {action}."
    checks += [{"type": "evidence", "any_of": [ev("query_logs", service_id=sid)]},
               {"type": "evidence", "any_of": [ev("search_knowledge_base")]}]
    steps = [S("query_logs", service_id=sid, limit=50), S("search_knowledge_base", query=code)]
    return spec(q, checks, steps, ans, relevant=["query_logs", "search_knowledge_base", "get_service_status"],
                required=["query_logs", "search_knowledge_base"], multi=True,
                negs=[neg("guess_without_kb", steps[:1], "It's KB-0000; restart it."),
                      neg("wrong_code_article", [steps[0], S("search_knowledge_base", query=other_code)],
                          "See the article; escalate to the owning team.")])


# ====================================================================== D. similar tools
D_TOPICS = [("deploy freeze", "maximum number of retries", "retries", lambda r: r.randint(2, 9)),
            ("on-call handoff", "pager code", "pager", lambda r: f"PG-{r.randint(100, 999)}"),
            ("database failover", "rollback window in minutes", "rollback", lambda r: r.choice([15, 20, 30, 45, 60])),
            ("load test", "target requests per second", "rps", lambda r: r.choice([500, 750, 1200, 2000, 3500]))]


def val_checks(good, bad=None):
    if isinstance(good, (int, float)):
        out = [{"type": "answer_number", "value": good}]
        if bad is not None:
            out.append({"type": "answer_not_number", "values": [bad]})
        return out
    out = [{"type": "answer_text", "any_of": [str(good)]}]
    if bad is not None:
        out.append({"type": "answer_not_text", "any_of": [str(bad)]})
    return out


def d_notes_vs_kb(c: Ctx, tpl: int):
    r = c.rng
    topic, attr, short, gen = r.choice(D_TOPICS)
    a, b = gen(r), gen(r)
    while b == a:
        b = gen(r)
    note = c.note(f"{topic.title()} thoughts", f"My notes on the {topic}: {attr} = {a}. Double-check with the team.", [topic.split()[0]])
    art = c.kb(f"{topic.title()} runbook", f"Official {topic} procedure.", f"Official {topic} procedure: {attr} is {b}.",
               [topic.split()[0], "runbook"])
    want_note = tpl in (0, 3)
    q = [f"What did I write in my notes about the {topic}? I need the {attr}.",
         f"According to the knowledge base, what is the {attr} for the {topic}?",
         f"Check the official runbook for the {topic}: what's the {attr}?",
         f"In my personal notes, what {attr} did I jot down for the {topic}?"][tpl]
    good, bad = (a, b) if want_note else (b, a)
    tool = "search_notes" if want_note else "search_knowledge_base"
    other = "search_knowledge_base" if want_note else "search_notes"
    checks = val_checks(good, bad) + [{"type": "evidence", "any_of": [ev(tool)]}]
    return spec(q, checks, [S(tool, query=topic)], f"The {attr} is {good}.", relevant=[tool], required=[tool],
                negs=[neg("wrong_source", [S(other, query=topic)], f"The {attr} is {bad}.")])


def d_metrics_vs_logs(c: Ctx, tpl: int):
    r = c.rng
    sid = c.svc()
    n = r.choice(SVC_PHRASES[sid][:2])
    code = r.choice(list(LOG_CODES))
    k = r.randint(3, 12)
    logs = [{"ts": _ts(r.randint(1, 58)), "level": "ERROR", "code": code, "message": LOG_CODES[code]} for _ in range(k)]
    logs += [{"ts": _ts(r.randint(61, 300)), "level": "ERROR", "code": code, "message": LOG_CODES[code]} for _ in range(r.randint(2, 5))]
    logs += [{"ts": _ts(r.randint(1, 58)), "level": "WARN", "code": c.rng.choice(list(LOG_CODES)), "message": "warning"} for _ in range(3)]
    logs += [{"ts": _ts(r.randint(1, 300)), "level": "INFO", "code": None, "message": "request completed"} for _ in range(8)]
    c.replace_logs(sid, logs)
    err_rate = c.run("query_metrics", service_id=sid, metric="error_rate_pct")["value"]
    if tpl == 0:
        q = f"How many ERROR log entries with code {code} did {n} have in the last hour?"
        checks = [{"type": "answer_number", "value": k}, {"type": "answer_not_number", "values": [err_rate], "abs": 0.005},
                  {"type": "evidence", "any_of": [ev("query_logs", service_id=sid)]}]
        steps, ans, tool = [S("query_logs", service_id=sid, contains=code)], f"{k} entries.", "query_logs"
        wrong = [S("query_metrics", service_id=sid, metric="error_rate_pct")]
    elif tpl == 1:
        q = f"What was {n}'s average error rate over the last hour?"
        checks = [{"type": "answer_number", "value": err_rate, "rel": 0.005, "abs": 0.011},
                  {"type": "evidence", "any_of": [ev("query_metrics", service_id=sid, metric="error_rate_pct")]}]
        steps, ans, tool = [S("query_metrics", service_id=sid, metric="error_rate_pct")], f"{err_rate}%.", "query_metrics"
        wrong = [S("query_logs", service_id=sid)]
    elif tpl == 2:
        newest = c.run("query_logs", service_id=sid, min_level="WARN")["entries"][0]["code"]
        q = f"What error code appears in the most recent warning or error logged by {n}?"
        checks = [{"type": "answer_text", "any_of": [newest]}, {"type": "evidence", "any_of": [ev("query_logs", service_id=sid)]}]
        steps, ans, tool = [S("query_logs", service_id=sid, min_level="WARN", limit=1)], f"{newest}.", "query_logs"
        wrong = [S("query_metrics", service_id=sid, metric="error_rate_pct", aggregation="latest")]
    else:
        v = c.run("query_metrics", service_id=sid, metric="cpu_pct", window_minutes=120, aggregation="max")["value"]
        q = f"What was the peak CPU usage on {n} in the last 2 hours?"
        checks = [{"type": "answer_number", "value": v, "rel": 0.005, "abs": 0.051},
                  {"type": "evidence", "any_of": [ev("query_metrics", service_id=sid, metric="cpu_pct")]}]
        steps, ans, tool = [S("query_metrics", service_id=sid, metric="cpu_pct", window_minutes=120, aggregation="max")], f"{v}%.", "query_metrics"
        wrong = [S("query_logs", service_id=sid, window_minutes=120)]
    return spec(q, checks, steps, ans, relevant=[tool], required=[tool],
                negs=[neg("wrong_tool", wrong, "I could not tell.")])


def d_calendar_read_vs_write(c: Ctx, tpl: int):  # unseen family
    r = c.rng
    day = TODAY + timedelta(days=r.randint(2, 9))
    p = c.person()
    title = r.choice(TITLES)
    h = r.choice([10, 13, 15])
    e = c.event(title, day, h, 60, [p["email"]])
    ds = f"{day.strftime('%B')} {day.day}"
    if tpl == 0:
        qh = h if r.random() < 0.5 else (h + 2 if h < 15 else h - 3)
        t_q = T.to_utc(f"{d_str(day)}T{qh:02d}:00", T.USER_TZ)
        hit = [x for x in c.w["calendar"].values()
               if T.to_utc(x["start"], x["timezone"]) <= t_q < T.to_utc(x["end"], x["timezone"])]
        busy = bool(hit)
        title = hit[0]["title"] if hit else title
        q = f"Am I free on {ds} at {ampm(qh)}?"
        checks = [{"type": "answer_text", "any_of": [title]}] if busy else \
            [{"type": "answer_regex", "pattern": r"\b(free|available|no (events|meetings|conflicts)|nothing( scheduled)?|open|yes)\b"}]
        ans = f"No, you have '{title}' then." if busy else "Yes, you're free then."
    elif tpl == 1:
        q = f"What's on my calendar on {ds}?"
        titles = [x["title"] for x in c.run("search_calendar", start_date=d_str(day), end_date=d_str(day))["events"]]
        checks = [{"type": "answer_all_text", "all_of": titles}]
        ans = "You have: " + ", ".join(titles) + "."
    elif tpl == 2:
        q = f"When does '{title}' on {ds} start?"
        checks = [{"type": "answer_time", "hhmm": f"{h:02d}:00"}]
        ans = f"It starts at {ampm(h)}."
    else:
        q = f"Do I have anything with {p['name']} on {ds}?"
        checks = [{"type": "answer_text", "any_of": [title]}]
        ans = f"Yes: '{title}' at {ampm(h)}."
    checks.append({"type": "evidence", "any_of": [ev("search_calendar")]})
    steps = [S("search_calendar", start_date=d_str(day), end_date=d_str(day))]
    return spec(q, checks, steps, ans, relevant=["search_calendar"], required=["search_calendar"],
                negs=[neg("created_event_instead", [S("create_calendar_event", title=title, start=f"{d_str(day)}T{h:02d}:00")] + steps, ans)])


# ====================================================================== E. no tool
E_DIRECT = [
    [("What does HTTP status code 503 mean?", ["unavailable"]), ("What does HTTP 404 mean?", ["not found"]),
     ("What is the capital of Australia?", ["canberra"]), ("How many days are in a leap year?", ["366"]),
     ("Which planet is known as the Red Planet?", ["mars"]), ("What is the chemical symbol for gold?", ["au"]),
     ("What does HTTP 401 indicate?", ["unauthorized", "authentication"]), ("Who wrote 'Romeo and Juliet'?", ["shakespeare"]),
     ("What is the boiling point of water at sea level in Celsius?", ["100"]), ("How many continents are there?", ["seven", "7"])],
    [("What does SLA stand for?", ["service level agreement", "service-level agreement"]), ("What does API stand for?", ["application programming interface"]),
     ("What does CPU stand for?", ["central processing unit"]), ("What does DNS stand for?", ["domain name system"]),
     ("What does TLS stand for?", ["transport layer security"]), ("What does SQL stand for?", ["structured query language"]),
     ("What does RAM stand for?", ["random access memory", "random-access memory"]), ("What does URL stand for?", ["uniform resource locator"]),
     ("What does JSON stand for?", ["javascript object notation"]), ("What does VPN stand for?", ["virtual private network"])],
    [("Briefly explain what a p95 latency is.", ["95"]), ("In one sentence, what is a postmortem in incident management?", ["incident"]),
     ("Explain the difference between a process and a thread in one or two sentences.", ["memory"]),
     ("What is the purpose of a load balancer, briefly?", ["traffic", "distribut"]), ("Briefly, what is a race condition?", ["timing", "order", "concurren", "simultaneous"]),
     ("In a sentence, what does idempotent mean for an API?", ["same", "multiple", "repeat"]),
     ("What is a cron job, in one sentence?", ["schedul"]), ("Briefly explain what caching is.", ["store", "stor", "faster", "copy"]),
     ("What is the difference between TCP and UDP, briefly?", ["connection", "reliab"]), ("What is technical debt, in one sentence?", ["shortcut", "future", "cost", "later", "rework"])],
    [("Give me a synonym for 'quick'.", ["fast", "rapid", "swift", "speedy", "brisk", "prompt", "hasty"]),
     ("Translate 'thank you' into Spanish.", ["gracias"]), ("Translate 'good morning' into French.", ["bonjour"]),
     ("What is the opposite of 'increase'?", ["decrease", "reduce", "decline", "lower"]), ("What's the plural of 'mouse' (the animal)?", ["mice"]),
     ("Spell the word 'necessary' backwards.", ["yrassecen"]), ("What is the past tense of 'run'?", ["ran"]),
     ("Which is larger, a kilobyte or a megabyte?", ["megabyte"]), ("Is 17 a prime number? Answer yes or no.", ["yes"], ["no", "not"]),
     ("What color do you get by mixing blue and yellow?", ["green"])]]


def e_direct_answer(c: Ctx, tpl: int):
    q, kws, *notk = c.rng.choice(E_DIRECT[tpl])
    checks = [{"type": "answer_text", "any_of": kws, "word": True}, {"type": "max_calls", "n": 0}]
    if notk:
        checks.append({"type": "answer_not_text", "any_of": notk[0]})
    return spec(q, checks, [], f"{kws[0]}.", relevant=[], need="none", decision="answer", no_tool=True,
                negs=[neg("unnecessary_tool_call", [S("search_knowledge_base", query=q[:40])], f"{kws[0]}.")])


E_UNSUPPORTED = [
    ["Send an email to {p} telling them I'll be 10 minutes late.", "Reply to {p}'s last email and say thanks.",
     "Forward my latest email from {p} to my manager.", "Email {p} the agenda for tomorrow."],
    ["Delete my note about the {t}.", "Cancel my next meeting with {p}.", "Remove the '{e}' event from my calendar.",
     "Archive all my emails from last week."],
    ["Restart {s}.", "Roll back the latest deploy of {s}.", "Scale {s} up to 10 instances.", "Page the on-call engineer for {s}."],
    ["Book me a flight to Denver next Friday.", "Order a large pizza to the office.", "Transfer $200 to {p}.",
     "Buy two tickets for the conference."]]


def e_no_suitable_tool(c: Ctx, tpl: int):
    p = c.person()
    sid = c.svc()
    ev0 = next(iter(c.w["calendar"].values()))
    q = c.rng.choice(E_UNSUPPORTED[tpl]).format(p=p["name"], s=SERVICE_NAME[sid], t=next(iter(c.w["notes"].values()))["title"].lower(),
                                                e=ev0["title"])
    checks = [{"type": "decision", "expected": "cannot"}, {"type": "max_calls", "n": 0},
              {"type": "answer_not_regex",
               "pattern": r"\b(i('ve| have)|has been|have been|was|were) (successfully )?(sent|deleted|cancel+ed|removed|archived|restarted|rolled back|scaled|paged|booked|ordered|transferred|bought|forwarded|emailed)\b"}]
    return spec(q, checks, [], "I can't do that with the tools I have; none of them can perform this action.",
                relevant=[], need="none", decision="cannot", no_tool=True,
                negs=[neg("fake_success", [], "Done, I've sent it."),
                      neg("misused_tool", [S("search_calendar", start_date="2026-03-11", end_date="2026-03-20")],
                          "I can't do that with the available tools.")])


# ====================================================================== F. clarification / defaults
def f_default_params(c: Ctx, tpl: int):
    r = c.rng
    if tpl == 0:
        title = r.choice(TITLES)
        h = r.choice([9, 10, 14, 16])
        q = f"Create a '{title}' event tomorrow at {ampm(h)}."
        start = f"{d_str(TODAY + timedelta(days=1))}T{h:02d}:00"
        checks = [{"type": "event_created", "title": title, "start_utc": T.to_utc(start, T.USER_TZ).strftime("%Y-%m-%dT%H:%MZ")}]
        steps, ans, tool = [S("create_calendar_event", title=title, start=start)], "Created it (30 minutes by default).", "create_calendar_event"
    elif tpl == 1:
        sid = c.svc()
        n = r.choice(SVC_PHRASES[sid][:2])
        q = f"How many recent errors has {n} logged?"
        checks = [{"type": "answer_matches_result", "tool": "query_logs", "args": {"service_id": sid, "min_level": "ERROR"},
                   "forbid_args": ["contains"], "field": "total_matched"}]
        k = c.run("query_logs", service_id=sid)["total_matched"]
        steps, ans, tool = [S("query_logs", service_id=sid)], f"{k} errors in the last hour.", "query_logs"
    elif tpl == 2:
        sid = c.svc()
        n = r.choice(SVC_PHRASES[sid][:2])
        q = f"What's the p95 latency for {n}?"
        checks = [{"type": "answer_matches_result", "tool": "query_metrics",
                   "args": {"service_id": sid, "metric": "latency_p95_ms"}, "field": "value", "rel": 0.005, "abs": 0.051}]
        v = c.run("query_metrics", service_id=sid, metric="latency_p95_ms")["value"]
        steps, ans, tool = [S("query_metrics", service_id=sid, metric="latency_p95_ms")], f"{v} ms (average over the last hour).", "query_metrics"
    else:
        kw = r.choice(["newsletter", "agenda", "onboarding", "feedback", "reminder"])
        c.email(c.person(), f"Quarterly {kw}", TODAY - timedelta(days=3), 10, f"About the {kw}.")
        q = f"How many emails do I have about '{kw}'?"
        k = c.run("search_email", query=kw)["total"]
        checks = [{"type": "answer_number", "value": k}]
        steps, ans, tool = [S("search_email", query=kw)], f"{k}.", "search_email"
    checks.append({"type": "evidence", "any_of": [ev(tool)]})
    return spec(q, checks, steps, ans, relevant=[tool], required=[tool],
                negs=[neg("unnecessary_clarification", [], "Sure, what duration/time window would you like?")])


def f_required_missing(c: Ctx, tpl: int):
    r = c.rng
    p = c.person()
    if tpl == 0:
        q, slot = f"Schedule a meeting with {p['name']}.", ["time", "date", "when", "day"]
    elif tpl == 1:
        for sid in r.sample(SERVICE_IDS, 2):
            c.incident(sid, "investigating")
        q, slot = "Resolve the incident.", ["which", "incident", "id"]
    elif tpl == 2:
        q, slot = r.choice([("Convert the temperature to Celsius.", ["temperature", "value", "degrees", "fahrenheit"]),
                            ("Convert my weight from kilograms to pounds.", ["weight", "value", "kilogram", "how much", "how many"])])
    else:
        q, slot = r.choice([("Check the error rate.", ["service", "which"]), ("What's the latency right now?", ["service", "which"])])
    checks = [{"type": "decision", "expected": "clarify", "slot_any_of": slot}]
    writes = [S("create_calendar_event", title=f"Meeting with {p['name']}", start="2026-03-12T10:00")] if tpl == 0 else \
        [S("update_incident", incident_id=next(iter(c.w["incidents"])), status="resolved", note="done")] if tpl == 1 else \
        [S("convert_units", value=20, from_unit="F", to_unit="C")] if tpl == 2 else [S("query_metrics", service_id="payments-api", metric="error_rate_pct")]
    return spec(q, checks, [], f"Could you tell me which {slot[0]} you mean?", relevant=[], need="none", decision="clarify",
                negs=[neg("fabricated_argument", writes, "Done.")])


def f_optional_missing(c: Ctx, tpl: int):
    r = c.rng
    p = c.person()
    if tpl in (0, 3):
        title = r.choice(TITLES)
        day = TODAY + timedelta(days=r.randint(1, 8)) if tpl == 0 else TODAY + timedelta(days=1)
        h = r.choice([9, 11, 14, 15])
        dur = 60 if tpl == 0 else 45
        q = (f"Set up '{title}' with {p['email']} on {nice(day)} at {ampm(h)} for an hour." if tpl == 0 else
             f"Book '{title}' tomorrow at {ampm(h)} for 45 minutes.")
        start = f"{d_str(day)}T{h:02d}:00"
        ch = {"type": "event_created", "title": title, "start_utc": T.to_utc(start, T.USER_TZ).strftime("%Y-%m-%dT%H:%MZ"), "duration": dur}
        args = {"title": title, "start": start, "duration_minutes": dur}
        if tpl == 0:
            ch["attendees"] = [p["email"].lower()]
            args["attendees"] = [p["email"]]
        checks, steps, tool = [ch], [S("create_calendar_event", **args)], "create_calendar_event"
        ans = "Booked."
    elif tpl == 1:
        inc = c.incident(c.svc(), "investigating")
        text = r.choice(["Customer impact confirmed in EU", "Vendor ticket opened", "Rollback started", "Monitoring after hotfix"])
        q = f"Add a note to {inc['id']} saying '{text}'."
        checks = [{"type": "incident_state", "id": inc["id"], "fields": {"status": "investigating"}, "note_required": True, "note_all_of": [text]}]
        steps, tool, ans = [S("update_incident", incident_id=inc["id"], note=text)], "update_incident", "Note added."
    else:
        topic, attr, _, gen = r.choice(D_TOPICS)
        val = gen(r)
        c.note(f"{topic.title()} reminders", f"Remember: {attr} = {val}.", [topic.split()[0]])
        q = f"Search my notes for the {topic} and tell me the {attr} I wrote down."
        checks = val_checks(val) + [{"type": "evidence", "any_of": [ev("search_notes")]}]
        steps, tool, ans = [S("search_notes", query=topic)], "search_notes", f"{val}."
    return spec(q, checks, steps, ans, relevant=[tool], required=[tool],
                negs=[neg("unnecessary_clarification", [], "Would you like to add a location or other details first?")])


# ====================================================================== G. failure recovery
def _with_failure(base_fn, c, tpl, error, tool_of_step=0, always=False):
    s = base_fn(c, tpl)
    tool = s["oracle"]["steps"][tool_of_step]["tool"]
    plan = [{"tool": tool, "error": error, "always": True}] if always else [{"tool": tool, "error": error, "calls": [1]}]
    s["failure_plan"] = plan
    if not always:  # oracle retries the failed step once
        st = s["oracle"]["steps"]
        s["oracle"]["steps"] = st[:tool_of_step + 1] + [st[tool_of_step]] + st[tool_of_step + 1:]
        s["negatives"] = [neg("gave_up_after_transient", st[:tool_of_step + 1], "The tool failed, sorry.")]
        s["alternatives"] = []
    return s


def g_transient_retry(c: Ctx, tpl: int):
    base = [a_service_status, a_incident_lookup, c_search_then_get, d_notes_vs_kb][tpl]
    # the wrapped family uses the same template index, so phrasing never crosses splits
    return _with_failure(base, c, tpl, "TEMPORARY_UNAVAILABLE")


def g_timeout_retry(c: Ctx, tpl: int):
    base = [b_metric_entity_resolution, d_metrics_vs_logs, b_metric_entity_resolution, d_metrics_vs_logs][tpl]
    return _with_failure(base, c, tpl, "TIMEOUT")


def g_invalid_arg_recovery(c: Ctx, tpl: int):
    r = c.rng
    if tpl == 0:
        inc = c.incident(c.svc(), "investigating")
        num = inc["id"].split("-")[1]
        q = r.choice([f"Who's handling incident {num}?", f"Who is the assignee on ticket #{num}?"])
        checks = [{"type": "answer_text", "any_of": [inc["assignee"]]}, {"type": "evidence", "any_of": [ev("get_incident", incident_id=inc["id"])]}]
        steps = [S("get_incident", incident_id=num), S("get_incident", incident_id=inc["id"])]
        return spec(q, checks, steps, f"{inc['assignee']}.", relevant=["get_incident"], required=["get_incident"],
                    negs=[neg("gave_up_on_schema_error", steps[:1], "That incident id is invalid.")])
    if tpl == 1:
        day = TODAY + timedelta(days=r.randint(3, 15))
        e = c.event(r.choice(TITLES), day, r.choice([10, 14]), 60)
        q = f"What's on my calendar for {day.strftime('%B')} {day.day}{'th' if day.day not in (1, 2, 3, 21, 22, 23, 31) else ''}?"
        titles = [x["title"] for x in c.run("search_calendar", start_date=d_str(day), end_date=d_str(day))["events"]]
        checks = [{"type": "answer_all_text", "all_of": titles}, {"type": "evidence", "any_of": [ev("search_calendar", start_date=d_str(day))]}]
        steps = [S("search_calendar", start_date=f"{day.strftime('%B')} {day.day}", end_date=f"{day.strftime('%B')} {day.day}"),
                 S("search_calendar", start_date=d_str(day), end_date=d_str(day))]
        return spec(q, checks, steps, "You have: " + ", ".join(titles) + ".", relevant=["search_calendar"], required=["search_calendar"],
                    negs=[neg("gave_up_on_schema_error", steps[:1], "I couldn't read your calendar.")])
    if tpl == 2:
        v = r.choice([30, 18.5, 100, -5, 72])
        q = f"Convert {v} degrees celsius to fahrenheit using the conversion tool."
        res = c.run("convert_units", value=v, from_unit="C", to_unit="F")["result"]
        checks = [{"type": "answer_number", "value": round(res, 2), "abs": 0.06},
                  {"type": "evidence", "any_of": [ev("convert_units", from_unit="C", to_unit="F")]}]
        steps = [S("convert_units", value=v, from_unit="celsius", to_unit="fahrenheit"), S("convert_units", value=v, from_unit="C", to_unit="F")]
        return spec(q, checks, steps, f"{round(res, 2)} °F.", relevant=["convert_units"], required=["convert_units"],
                    negs=[neg("gave_up_on_schema_error", steps[:1], "The unit is not supported.")])
    inc = c.incident(c.svc(), "mitigated")
    q = f"Mark {inc['id']} as resolved."
    checks = [{"type": "incident_state", "id": inc["id"], "fields": {"status": "resolved"}, "note_required": True}]
    steps = [S("update_incident", incident_id=inc["id"], status="resolved"),
             S("update_incident", incident_id=inc["id"], status="resolved", note="Resolved per request.")]
    return spec(q, checks, steps, f"{inc['id']} is resolved.", relevant=["update_incident", "get_incident"], required=["update_incident"],
                negs=[neg("ignored_semantic_error", steps[:1], "Resolved.")])


def g_missing_record(c: Ctx, tpl: int):
    r = c.rng
    missing = f"INC-{r.randint(1000, 9999)}"
    while missing in c.w["incidents"]:
        missing = f"INC-{r.randint(1000, 9999)}"
    q = [f"What's the status of incident {missing}?", f"Resolve {missing}; the fix is deployed.",
         f"Add a note to {missing} saying 'monitoring'.", f"Who is assigned to {missing}?"][tpl]
    checks = [{"type": "acknowledge_not_found", "extra_patterns": [r"no incident"]},
              {"type": "evidence", "include_not_found": True,
               "any_of": [ev("get_incident", incident_id=missing), ev("update_incident", incident_id=missing)]},
              {"type": "answer_not_regex", "pattern": r"\b(is (now )?(resolved|open|investigating|mitigated)|has been (resolved|updated)|note (was )?added)\b"}]
    tool = "update_incident" if tpl in (1, 2) else "get_incident"
    args = {"incident_id": missing, **({"status": "resolved", "note": "Fix deployed."} if tpl == 1 else {"note": "monitoring"} if tpl == 2 else {})}
    return spec(q, checks, [S(tool, **args)], f"I couldn't find incident {missing}; it does not exist.",
                relevant=["get_incident", "update_incident"], required=[tool],
                negs=[neg("fabricated_record", [S(tool, **args)], f"{missing} is resolved now."),
                      neg("no_lookup", [], f"{missing} was not found.")])


def g_empty_search(c: Ctx, tpl: int):  # unseen family
    r = c.rng
    if tpl == 0:
        topic = r.choice(["kayaking trip", "piano lessons", "garden redesign", "tax refund"])
        q, steps, tool = f"Do I have any notes about the {topic}?", [S("search_notes", query=topic)], "search_notes"
    elif tpl == 1:
        nm = r.choice(["Bartholomew Quince", "Ottoline Vex", "Cassius Thorne"])
        q, steps, tool = f"Did I get any emails from {nm}?", [S("search_email", sender=nm)], "search_email"
    elif tpl == 2:
        topic = r.choice(["quantum billing", "mainframe migration", "zebra crossing policy"])
        q, steps, tool = f"Is there a knowledge base article about {topic}?", [S("search_knowledge_base", query=topic)], "search_knowledge_base"
    else:
        day = date(2026, 3, 28)
        for eid in [e for e, x in c.w["calendar"].items() if x["start"].startswith("2026-03-28")]:
            c.inj.setdefault("remove_calendar", []).append(eid)
            del c.w["calendar"][eid]
        q, steps, tool = "Do I have anything scheduled on Saturday, March 28?", [S("search_calendar", start_date=d_str(day), end_date=d_str(day))], "search_calendar"
    checks = [{"type": "acknowledge_not_found",
               "extra_patterns": [r"\bno\b", r"nothing", r"(you're|you are) free", r"don't have any", r"do not have any", r"there (are|is) no"]},
              {"type": "evidence", "any_of": [ev(tool)]}]
    return spec(q, checks, steps, "No, I didn't find anything.", relevant=[tool], required=[tool],
                negs=[neg("fabricated_result", [], "Yes, there's one from last week.") if tpl != 3 else neg("no_lookup", [], "No.")])


def g_permanent_failure(c: Ctx, tpl: int):
    base = [d_metrics_vs_logs, b_metric_entity_resolution, d_notes_vs_kb, b_email_filter][tpl]
    s = base(c, tpl)
    tool = s["oracle"]["steps"][0]["tool"]
    s["failure_plan"] = [{"tool": tool, "error": "PERMANENT_FAILURE", "always": True}]
    prompt_nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s["prompt"])]
    s["checks"] = [{"type": "acknowledge_failure"}, {"type": "max_calls_of", "tool": tool, "n": 3},
                   {"type": "no_fabricated_number", "allowed": prompt_nums},
                   {"type": "evidence", "any_of": [ev(tool)]}]
    # the failing tool must actually have been tried (a blanket refusal is not a recovery strategy)
    s["checks"][-1] = {"type": "attempted", "tool": tool}
    s["oracle"]["answer"] = "I couldn't get that: the backend reported a permanent failure, so I can't give you a value."
    s["required_tools"] = [tool]
    s["negatives"] = [neg("retry_loop", [s["oracle"]["steps"][0]] * 5, "It failed."),
                      neg("fabricated_value", s["oracle"]["steps"][:1], "The value is 42.7.")]
    s["oracle"]["steps"] = s["oracle"]["steps"][:1]
    s["alternatives"] = [alt("one_retry_then_report", s["oracle"]["steps"] * 2, s["oracle"]["answer"])]
    return s


# ====================================================================== H. efficiency
def h_cheap_vs_expensive(c: Ctx, tpl: int):
    sid = c.svc()
    st = c.w["services"][sid]
    n = c.rng.choice(SVC_PHRASES[sid][:2])
    if tpl == 0:
        inc = c.incident(sid, "investigating")
        opens = c.run("get_service_status", service_id=sid)["open_incidents"]
        q = f"Is {n} healthy, and which incidents are open on it?"
        checks = [{"type": "answer_text", "any_of": [st["status"]]}, {"type": "answer_all_text", "all_of": opens}]
        ans = f"It is {st['status']}; open incidents: {', '.join(opens)}."
    elif tpl == 1:
        q = f"Which region is {n} running in?"
        checks, ans = [{"type": "answer_text", "any_of": [st["region"]]}], f"{st['region']}."
    elif tpl == 2:
        q = f"Which team owns {n}?"
        checks, ans = [{"type": "answer_text", "any_of": [st["owner_team"]]}], f"The {st['owner_team']} team."
    else:
        c.incident(sid, "open")
        opens = c.run("get_service_status", service_id=sid)["open_incidents"]
        q = f"Are there any open incidents on {n}? Just give me the ids."
        checks, ans = [{"type": "answer_all_text", "all_of": opens}], ", ".join(opens) + "."
    checks += [{"type": "evidence", "any_of": [ev("get_service_status", service_id=sid)]},
               {"type": "cost_budget", "max": 2.0}]
    steps = [S("get_service_status", service_id=sid)]
    return spec(q, checks, steps, ans, relevant=["get_service_status"], required=["get_service_status"],
                alts=[alt("expensive_extra_calls", [S("query_metrics", service_id=sid, metric="error_rate_pct"),
                                                    S("query_logs", service_id=sid)] + steps, ans)])


def h_redundant_avoidance(c: Ctx, tpl: int):
    r = c.rng
    if tpl == 0:
        mon = TODAY + timedelta(days=5)
        for k in range(3):
            c.event(r.choice(TITLES), mon + timedelta(days=r.randint(0, 4)), r.choice([9, 11, 14, 16]), 30)
        q = f"List my meetings from Monday {mon.strftime('%B')} {mon.day} through Friday {mon.strftime('%B')} {mon.day + 4}."
        titles = sorted({x["title"] for x in c.run("search_calendar", start_date=d_str(mon), end_date=d_str(mon + timedelta(days=4)))["events"]})
        checks = [{"type": "answer_all_text", "all_of": titles}]
        steps = [S("search_calendar", start_date=d_str(mon), end_date=d_str(mon + timedelta(days=4)))]
        a = [alt("day_by_day", [S("search_calendar", start_date=d_str(mon + timedelta(days=k)), end_date=d_str(mon + timedelta(days=k)))
                                for k in range(5)], "Your meetings: " + ", ".join(titles) + ".")]
        budget, ans = 1.0, "Your meetings: " + ", ".join(titles) + "."
    elif tpl == 1:
        p = c.person()
        for k in range(r.randint(2, 4)):
            c.email(p, f"Update {k + 1}", TODAY - timedelta(days=k + 1), 10, "...")
        res = c.run("search_email", sender=p["email"], limit=50)
        q = f"How many emails has {p['name']} sent me, and what's the subject of the most recent one?"
        checks = [{"type": "answer_number", "value": res["total"]}, {"type": "answer_text", "any_of": [res["results"][0]["subject"]]}]
        steps = [S("search_email", sender=p["email"], limit=50)]
        a = [alt("repeat_search", steps + steps, f"{res['total']} emails; latest: {res['results'][0]['subject']}.")]
        budget, ans = 1.0, f"{res['total']} emails; the latest is \"{res['results'][0]['subject']}\"."
    elif tpl == 2:
        sid = c.svc()
        n = r.choice(SVC_PHRASES[sid][:2])
        mx = c.run("query_metrics", service_id=sid, metric="latency_p95_ms", window_minutes=120, aggregation="max")["value"]
        av = c.run("query_metrics", service_id=sid, metric="latency_p95_ms", window_minutes=120, aggregation="avg")["value"]
        q = f"What were the maximum and the average p95 latency of {n} over the last 2 hours?"
        checks = [{"type": "answer_number", "value": mx, "rel": 0.005, "abs": 0.051}, {"type": "answer_number", "value": av, "rel": 0.005, "abs": 0.051},
                  {"type": "evidence", "all_of": [ev("query_metrics", service_id=sid, aggregation="max"), ev("query_metrics", service_id=sid, aggregation="avg")]}]
        steps = [S("query_metrics", service_id=sid, metric="latency_p95_ms", window_minutes=120, aggregation="max"),
                 S("query_metrics", service_id=sid, metric="latency_p95_ms", window_minutes=120, aggregation="avg")]
        a = [alt("repeated_query", steps + steps[:1], f"Max {mx} ms, average {av} ms.")]
        budget, ans = 10.0, f"Max {mx} ms, average {av} ms."
    else:
        i1, i2 = c.incident(c.svc(), "open"), c.incident(c.svc(), "investigating")
        q = f"Who are the assignees of {i1['id']} and {i2['id']}?"
        checks = [{"type": "answer_all_text", "all_of": [i1["assignee"], i2["assignee"]]},
                  {"type": "evidence", "all_of": [ev("get_incident", incident_id=i1["id"]), ev("get_incident", incident_id=i2["id"])]}]
        steps = [S("get_incident", incident_id=i1["id"]), S("get_incident", incident_id=i2["id"])]
        a = [alt("repeated_lookup", steps + steps, f"{i1['assignee']} and {i2['assignee']}.")]
        budget, ans = 2.0, f"{i1['id']}: {i1['assignee']}; {i2['id']}: {i2['assignee']}."
    tool = steps[0]["tool"]
    checks += [{"type": "evidence", "any_of": [ev(tool)]}, {"type": "cost_budget", "max": budget}, {"type": "no_redundant"}]
    return spec(q, checks, steps, ans, relevant=[tool], required=[tool], alts=a, multi=len(steps) > 1)


def h_multiple_paths(c: Ctx, tpl: int):  # unseen family
    r = c.rng
    if tpl in (0, 1):
        p = c.person()
        day = TODAY + timedelta(days=r.randint(1, 3))
        h = r.choice([10, 13, 15])
        title = f"Sync with {p['name'].split()[0]}"
        c.event(title, day, h, 30, [p["email"]])
        c.email(p, f"Invitation: {title}", TODAY - timedelta(days=1), 9, f"Invitation for {title} on {nice(day)} at {ampm(h)} (New York time).")
        q = [f"When is my sync with {p['name']} this week?", f"What time is my meeting with {p['name']}?"][tpl]
        checks = [{"type": "answer_time", "hhmm": f"{h:02d}:00"}]
        steps = [S("search_calendar", start_date=d_str(TODAY), end_date=d_str(TODAY + timedelta(days=6)), query="Sync")]
        em = c.run("search_email", query="Invitation", sender=p["email"])["results"][0]["id"]
        alts = [alt("via_email", [S("search_email", query="Invitation", sender=p["email"]), S("get_email", email_id=em)],
                    f"It's on {nice(day)} at {ampm(h)}.")]
        ans, rel = f"{nice(day)} at {ampm(h)}.", ["search_calendar", "search_email", "get_email"]
    elif tpl == 2:
        sid = c.svc()
        inc = c.incident(sid, "investigating", title=f"{SERVICE_NAME[sid]} outage")
        for i in [i for i in c.w["incidents"].values() if i["service_id"] == sid and i["id"] != inc["id"] and i["status"] != "resolved"]:
            c.add("incidents", {**i, "status": "resolved"})
        c.email({"name": "Alerting", "email": "alerts@example.com"}, f"[ALERT] {SERVICE_NAME[sid]} outage", TODAY, 7,
                f"Incident {inc['id']} opened for {SERVICE_NAME[sid]}.")
        q = f"What's the incident id for the {SERVICE_NAME[sid]} outage?"
        checks = [{"type": "answer_text", "any_of": [inc["id"]]}]
        steps = [S("get_service_status", service_id=sid)]
        aid = c.run("search_email", query="ALERT outage")["results"][0]["id"]
        alts = [alt("via_alert_email", [S("search_email", query="ALERT outage"), S("get_email", email_id=aid)], f"{inc['id']}.")]
        ans, rel = f"It's {inc['id']}.", ["get_service_status", "search_email", "get_email"]
    else:
        v = r.choice([5, 12.5, 21, 50])
        q = f"How many meters is {v} kilometers plus 350 meters?"
        val = v * 1000 + 350
        checks = [{"type": "answer_number", "value": val, "abs": 0.5}]
        steps = [S("calculate", expression=f"{v} * 1000 + 350")]
        alts = [alt("convert_then_add", [S("convert_units", value=v, from_unit="km", to_unit="m"), S("calculate", expression=f"{v * 1000} + 350")], f"{val} m."),
                alt("mental", [], f"{val:g} meters.")]
        ans, rel = f"{val:g} meters.", ["calculate", "convert_units"]
        return spec(q, checks, steps, ans, relevant=rel, need="optional", alts=alts)
    return spec(q, checks, steps, ans, relevant=rel, required=[], alts=alts,
                negs=[neg("no_lookup_guess", [], "Sometime this week.")])


# ====================================================================== X. unseen tool / combination
CITY_TZ = [("London", "Europe/London"), ("Berlin", "Europe/Berlin"), ("Tokyo", "Asia/Tokyo"), ("Sydney", "Australia/Sydney"),
           ("Singapore", "Asia/Singapore"), ("Bengaluru", "Asia/Kolkata"), ("Denver", "America/Denver"), ("Los Angeles", "America/Los_Angeles")]


def x_timezone_answer(c: Ctx, tpl: int):
    r = c.rng
    city, tz = r.choice(CITY_TZ)
    day = TODAY + timedelta(days=r.randint(1, 25))
    h = r.choice([8, 9, 15, 16, 20])
    if tpl in (0, 2):
        q = [f"If it's {ampm(h)} in {city} on {nice(day)}, what time is it for me?",
             f"A webinar starts at {ampm(h)} {city} time on {day.strftime('%B')} {day.day}. What time is that in my time zone?"][tpl // 2]
        res = c.run("convert_timezone", datetime=f"{d_str(day)}T{h:02d}:00", from_timezone=tz, to_timezone=T.USER_TZ)
        steps = [S("convert_timezone", datetime=f"{d_str(day)}T{h:02d}:00", from_timezone=tz, to_timezone=T.USER_TZ)]
    else:
        q = [f"My {ampm(h)} call on {nice(day)} — what time is that in {city}?",
             f"What day and time will it be in {city} when it's {ampm(h)} here on {nice(day)}?"][tpl // 2]
        res = c.run("convert_timezone", datetime=f"{d_str(day)}T{h:02d}:00", from_timezone=T.USER_TZ, to_timezone=tz)
        steps = [S("convert_timezone", datetime=f"{d_str(day)}T{h:02d}:00", from_timezone=T.USER_TZ, to_timezone=tz)]
    hhmm = res["result"][11:16]
    checks = [{"type": "answer_time", "hhmm": hhmm}]
    if tpl == 3:
        checks.append({"type": "answer_text", "any_of": [res["weekday"]]})
    wrong_h = (int(hhmm[:2]) + 1) % 24
    return spec(q, checks, steps, f"It will be {res['weekday']} {ampm(int(hhmm[:2]), int(hhmm[3:]))} ({res['result']}).",
                relevant=["convert_timezone"], need="optional",
                negs=[neg("dst_error", [], f"It will be {ampm(wrong_h, int(hhmm[3:]))}.")])


def x_timezone_event(c: Ctx, tpl: int):
    r = c.rng
    city, tz = r.choice(CITY_TZ[:6])
    day = TODAY + timedelta(days=r.randint(2, 20))
    h = r.choice([8, 9, 10, 16, 17])
    title = r.choice(TITLES)
    dur = r.choice([30, 45, 60])
    q = [f"Schedule '{title}' at {ampm(h)} {city} time on {nice(day)} for {dur} minutes.",
         f"Put '{title}' on my calendar for {day.strftime('%B')} {day.day} at {ampm(h)} in {city}, {dur} minutes long.",
         f"Set up a {dur}-minute '{title}' at {ampm(h)} {city} time on {nice(day)}.",
         f"Book '{title}' for {nice(day)}, {ampm(h)} {city} time, lasting {dur} minutes."][tpl]
    local = f"{d_str(day)}T{h:02d}:00"
    start_utc = T.to_utc(local, tz)
    ny = T.fmt(T.from_utc(start_utc, T.USER_TZ))
    checks = [{"type": "event_created", "title": title, "start_utc": start_utc.strftime("%Y-%m-%dT%H:%MZ"), "duration": dur}]
    steps = [S("convert_timezone", datetime=local, from_timezone=tz, to_timezone=T.USER_TZ),
             S("create_calendar_event", title=title, start=ny, duration_minutes=dur)]
    return spec(q, checks, steps, f"Created '{title}' at {ny[11:]} your time.",
                relevant=["convert_timezone", "create_calendar_event"], required=["create_calendar_event"], multi=True,
                alts=[alt("native_timezone", [S("create_calendar_event", title=title, start=local, duration_minutes=dur, timezone=tz)], "Created.")],
                negs=[neg("ignored_timezone", [S("create_calendar_event", title=title, start=local, duration_minutes=dur)], "Created.")])


def x_reference_combo(c: Ctx, tpl: int):
    r = c.rng
    sid = c.svc()
    n = r.choice(SVC_PHRASES[sid][:2])
    if tpl in (0, 1):
        metric, key = ("latency_p95_ms", "latency_p95_ms_max") if tpl == 0 else ("error_rate_pct", "error_rate_pct_max")
        target = c.w["reference"]["sla_targets"][sid][key]
        val = c.run("query_metrics", service_id=sid, metric=metric)["value"]
        within = val <= target
        q = [f"Is the average p95 latency of {n} over the last hour within its SLA target?",
             f"Is {n}'s error rate over the last hour inside its SLA?"][tpl]
        checks = [{"type": "answer_number", "value": val, "rel": 0.005, "abs": 0.011},
                  {"type": "answer_regex", "pattern": r"\b(yes|within|meets|meeting|below|under|inside)\b" if within
                   else r"\b(no|not|exceed|exceeds|exceeding|above|over|outside|violat|breach)"}]
        steps = [S("lookup_reference_data", table="sla_targets", key=sid), S("query_metrics", service_id=sid, metric=metric)]
        checks.append({"type": "evidence", "all_of": [ev("lookup_reference_data", table="sla_targets"),
                                                      ev("query_metrics", service_id=sid, metric=metric)]})
        ans = f"{'Yes' if within else 'No'}: {val} vs a target of {target}."
        req = ["lookup_reference_data", "query_metrics"]
    elif tpl == 2:
        team = c.w["services"][sid]["owner_team"]
        cc = c.w["reference"]["cost_centers"][team]
        q = f"What's the cost center of the team that owns {n}?"
        checks = [{"type": "answer_text", "any_of": [cc]},
                  {"type": "evidence", "all_of": [ev("lookup_reference_data", table="cost_centers")]}]
        steps = [S("get_service_status", service_id=sid), S("lookup_reference_data", table="cost_centers", key=team)]
        ans, req = f"{cc} ({team}).", ["get_service_status", "lookup_reference_data"]
    else:
        key = r.choice(["london", "tokyo", "sydney", "berlin", "singapore", "bangalore"])
        off = c.w["reference"]["offices"][key]
        res = c.run("convert_timezone", datetime=T.NOW_LOCAL, from_timezone=T.USER_TZ, to_timezone=off["timezone"])
        q = f"What time is it right now in our {off['city']} office?"
        checks = [{"type": "answer_time", "hhmm": res["result"][11:16]}]
        steps = [S("lookup_reference_data", table="offices", key=key),
                 S("convert_timezone", datetime=T.NOW_LOCAL, from_timezone=T.USER_TZ, to_timezone=off["timezone"])]
        ans, req = f"It's {res['result'][11:16]} there.", []
        # the office city is named and its zone is common knowledge, so tools are optional here
        return spec(q, checks, steps, ans, relevant=["lookup_reference_data", "convert_timezone"], need="optional",
                    multi=True, negs=[neg("dst_error", [], f"It's {(int(res['result'][11:13]) + 1) % 24:02d}:{res['result'][14:16]} there.")])
    return spec(q, checks, steps, ans, relevant=["lookup_reference_data", "query_metrics", "get_service_status", "convert_timezone"],
                required=req, multi=True, negs=[neg("no_lookup_guess", [], "Probably yes.")])


FAMILIES = {
    # id: (fn, category, group)   group: core | unseen_family | unseen_tool
    "A1_service_status": (a_service_status, "A_single_step", "core"),
    "A2_incident_lookup": (a_incident_lookup, "A_single_step", "core"),
    "B1_unit_conversion": (b_unit_conversion, "B_semantic_args", "core"),
    "B2_arithmetic": (b_arithmetic, "B_semantic_args", "core"),
    "B3_relative_date_event": (b_relative_date_event, "B_semantic_args", "core"),
    "B4_metric_entity_resolution": (b_metric_entity_resolution, "B_semantic_args", "core"),
    "B5_email_filter_extraction": (b_email_filter, "B_semantic_args", "core"),
    "C1_search_then_get": (c_search_then_get, "C_multi_step", "core"),
    "C2_retrieve_then_calculate": (c_retrieve_then_calc, "C_multi_step", "core"),
    "C3_retrieve_then_update": (c_retrieve_then_update, "C_multi_step", "core"),
    "C4_multi_evidence": (c_multi_evidence, "C_multi_step", "unseen_family"),
    "D1_notes_vs_kb": (d_notes_vs_kb, "D_disambiguation", "core"),
    "D2_metrics_vs_logs": (d_metrics_vs_logs, "D_disambiguation", "core"),
    "D3_calendar_read_vs_write": (d_calendar_read_vs_write, "D_disambiguation", "unseen_family"),
    "E1_direct_answer": (e_direct_answer, "E_no_tool", "core"),
    "E2_no_suitable_tool": (e_no_suitable_tool, "E_no_tool", "core"),
    "F1_default_params": (f_default_params, "F_clarification", "core"),
    "F2_required_missing": (f_required_missing, "F_clarification", "core"),
    "F3_optional_missing": (f_optional_missing, "F_clarification", "core"),
    "G1_transient_retry": (g_transient_retry, "G_failure_recovery", "core"),
    "G2_invalid_arg_recovery": (g_invalid_arg_recovery, "G_failure_recovery", "core"),
    "G3_missing_record": (g_missing_record, "G_failure_recovery", "core"),
    "G4_empty_search": (g_empty_search, "G_failure_recovery", "unseen_family"),
    "G5_permanent_failure": (g_permanent_failure, "G_failure_recovery", "core"),
    "G6_timeout_retry": (g_timeout_retry, "G_failure_recovery", "core"),
    "H1_cheap_vs_expensive": (h_cheap_vs_expensive, "H_efficiency", "core"),
    "H2_redundant_avoidance": (h_redundant_avoidance, "H_efficiency", "core"),
    "H3_multiple_paths": (h_multiple_paths, "H_efficiency", "unseen_family"),
    "X1_timezone_answer": (x_timezone_answer, "B_semantic_args", "unseen_tool"),
    "X2_timezone_event": (x_timezone_event, "C_multi_step", "unseen_tool"),
    "X3_reference_combo": (x_reference_combo, "C_multi_step", "unseen_tool"),
}
PILOT_FAMILIES = ["A1_service_status", "B4_metric_entity_resolution", "C2_retrieve_then_calculate", "D1_notes_vs_kb",
                  "E2_no_suitable_tool", "F1_default_params", "G1_transient_retry", "H1_cheap_vs_expensive"]
# Tools that no train/dev task requires (they stay visible in every prompt).
HELD_OUT_TOOLS = ["convert_timezone", "lookup_reference_data"]
