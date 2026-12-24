"""Phase 4-H task families: semantic argument filling, clarification and intermediate-result grounding.

One family logic, three disjoint domains (see p4h_tools.py), each with its OWN wording templates:
  expenses -> training demonstrations only (4 templates per family)
  orders   -> P4-H dev evaluation only     (2 templates per family)
  support  -> P4-H confirm evaluation only (2 templates per family; frozen before any training)
World fixtures (people, records, emails) are generated per task from the split's own seed. Expected values in
checks come from running the real handlers. Every tool task carries hidden["semantic"]: the acceptable key
calls (tool + effective arguments, numeric tolerances, forbidden optional arguments) used by the independent
semantic-argument metric (src/evaluation/p4h_semantic.py).

Families (expected decisions; semantic challenge)
  H01 id_lookup          CALL get -> ANSWER                         identifier copying
  H02 person_latest      CALL person -> CALL search(sort desc) -> ANSWER   dependent id + sorting
  H03 date_count         CALL stats(count, range, filter) -> ANSWER  inclusive date boundaries + filter
  H04 aggregate_period   CALL stats(agg, month/period) -> ANSWER     aggregation function + month boundaries
  H05 top_k              CALL search(filter, sort numeric desc, limit>=k) -> ANSWER
  H06 pagination         CALL search(filter, page 2) -> ANSWER       pagination
  H07 tz_write           CALL write(id, local time, time zone, qty)  time zone must be passed (default is UTC)
  H08 unit_write         CALL write(..., qty converted to the schema unit)
  H09 clarify_missing    CLARIFY (time/quantity or which record is missing)  [matched with H07/H10]
  H10 obtain_then_write  CALL person -> CALL search -> CALL write    missing id obtainable via tools
  H11 optional_omit      CALL search(only the requested filter) -> ANSWER   no invented filters
  H12 read_not_write     CALL get -> ANSWER (no write)               read vs write
  H13 no_tool_context    ANSWER (information in the prompt)
  H14 transient_retry    CALL get -> RETRY -> ANSWER
  H15 permanent_failure  CALL get -> (<= 2 retries) -> acknowledge failure
  H16 email_to_record    CALL search_email -> get_email -> get -> ANSWER   (old + new tool combination)
"""
from __future__ import annotations

import copy
import random
from datetime import date, timedelta

from . import timeutil as T
from .families import TODAY, WD, Ctx, S, alt, ev, neg, spec
from .p4h_tools import DOMAINS, domain_tool_names
from .tools import ALL_TOOLS, TOOL_NAMES
from .world import build_world, world_hash

FIRST = ["Avery", "Blake", "Casey", "Devon", "Emery", "Finley", "Harper", "Jordan", "Kendall", "Logan", "Morgan", "Parker",
         "Quinn", "Reese", "Rowan", "Sage", "Skyler", "Taylor", "Toby", "Wren"]
LAST = ["Abara", "Bellini", "Castillo", "Dimitrov", "Eklund", "Fontaine", "Gallagher", "Haddad", "Ivanova", "Jansen",
        "Kowalski", "Lindqvist", "Moreau", "Nakamura", "Okafor", "Petrov", "Quintero", "Rasmussen", "Sato", "Varga"]
MAIL = {"expenses": "ourco.example", "orders": "mailbox.example.net", "support": "clientmail.example.org"}
SENDER = {"expenses": ("Finance Bot", "finance-noreply@ourco.example"), "orders": ("Shop Notifications", "orders@shopfront.example"),
          "support": ("Helpdesk", "helpdesk@servicedesk.example")}
TZ_PHRASE = {"Asia/Tokyo": "Tokyo time", "Europe/London": "London time", "America/Los_Angeles": "Pacific time",
             "Europe/Berlin": "Berlin time", "Asia/Kolkata": "India time", "Australia/Sydney": "Sydney time",
             "America/Chicago": "Central time", "Asia/Singapore": "Singapore time", "America/Denver": "Mountain time",
             "Europe/Paris": "Paris time", "America/Sao_Paulo": "São Paulo time"}
TZ_WRITE = [z for z in TZ_PHRASE if z != "Europe/London"]   # London = UTC until 2026-03-29: omitting it would be harmless
STATE_W = [0.34, 0.26, 0.2, 0.12, 0.08]
NUM_RANGE = {"expenses": (6, 1800, 2), "orders": (8, 950, 2), "support": (0.5, 60, 1)}
AGG_WORD = {"sum": "total", "avg": "average", "max": "largest", "min": "smallest"}
SUP_AGG = {"sum": "total", "avg": "mean", "max": "maximum", "min": "minimum", "count": "count"}


def md(d: date) -> str:
    return f"{d.strftime('%B')} {d.day}"


def hm(h: int) -> str:
    return f"{h % 12 or 12} {'am' if h < 12 else 'pm'}"


# ------------------------------------------------------------------ fixtures
def fixtures(c: Ctx, dom: str, rng: random.Random) -> dict:
    D = DOMAINS[dom]
    names = rng.sample([f"{f} {l}" for f in FIRST for l in LAST], 8)
    people = {}
    ids = rng.sample(range(10, 99999 if dom != "support" else 999999), 8) if dom != "expenses" else rng.sample(range(1000, 9999), 8)
    for nm, i in zip(names, ids):
        pid = D["person_fmt"].format(i)
        people[pid] = {"name": nm, "email": f"{nm.split()[0].lower()}.{nm.split()[1].lower()}@{MAIL[dom]}",
                       "since": f"20{rng.randint(18, 25)}-{rng.randint(1, 12):02d}-01"}
    pids = list(people)
    lo, hi, nd = NUM_RANGE[dom]
    recs, used_num, used_id = {}, set(), set()
    owners = [pids[0]] * 8 + [rng.choice(pids[1:]) for _ in range(32)]   # pids[0] owns 8 records (> one default page)
    days = list(range(1, 51))
    for k, own in enumerate(owners):
        while True:
            rid = D["rec_fmt"].format(rng.randint(10000 if dom != "orders" else 100000, 99999 if dom != "orders" else 999999))
            if rid not in used_id:
                used_id.add(rid)
                break
        while True:
            num = round(rng.uniform(lo, hi), nd)
            if num not in used_num:
                used_num.add(num)
                break
        st = rng.choices(D["states"], weights=STATE_W[:len(D["states"])])[0]
        d = TODAY - timedelta(days=rng.choice(days))
        booked = None
        if rng.random() < 0.3:
            bd = TODAY + timedelta(days=rng.randint(1, 6))
            booked = f"{bd.isoformat()}T{rng.randint(8, 17):02d}:00Z"
        recs[rid] = {D["person_id"]: own, D["state_field"]: st, D["date_field"]: d.isoformat(), D["num_field"]: num,
                     "scheduled": booked}
    # the 8 records of pids[0] get distinct dates so "most recent" is unambiguous
    own0 = [r for r in recs if recs[r][D["person_id"]] == pids[0]]
    for r, dd in zip(own0, rng.sample(days, len(own0))):
        recs[r][D["date_field"]] = (TODAY - timedelta(days=dd)).isoformat()
    tab = {"domain": dom, "people": people, "records": recs, "writes": []}
    c.inj["p4h"] = copy.deepcopy(tab)
    c.w["p4h"] = copy.deepcopy(tab)
    return tab


def run(c: Ctx, tool: str, **args):
    eff = dict(args)
    for p, sp in ALL_TOOLS[tool].parameters["properties"].items():
        if p not in eff and "default" in sp:
            eff[p] = sp["default"]
    w = copy.deepcopy(c.w)
    return ALL_TOOLS[tool].handler(w, eff)


def sem(tool, forbid=(), tol=None, **args):
    return {"tool": tool, "args": args, "forbid": list(forbid), "tol": tol or {}}


# ------------------------------------------------------------------ wording (domain-specific; see module doc)
TPL = {
    "expenses": {
        "H01": ["What category is expense {rid} filed under?", "Can you tell me which category {rid} was booked as?",
                "Look up {rid} for me: what's its expense category?", "I need the category of expense report {rid}."],
        "H02": ["How much was the most recent expense submitted by {email}?", "{email} filed some expenses. What was the amount on their latest one?",
                "Find the newest expense from {email} and tell me its amount.", "What did {email} spend on their last expense claim?"],
        "H03": ["How many {state} expenses were filed between {d1} and {d2}, inclusive?", "Count the {state} expenses with a date from {d1} through {d2}.",
                "From {d1} to {d2}, how many expenses were in the {state} category?", "Number of {state} claims spent {d1}–{d2} (both days included)?"],
        "H04": ["What was the {aggw} expense amount in {period}?", "Give me the {aggw} amount across all expenses from {period}.",
                "Across everything spent in {period}, what's the {aggw} expense?", "I'd like the {aggw} claim amount for {period}."],
        "H05": ["List the {k} biggest {state} expenses.", "Which {k} {state} claims have the highest amounts?",
                "Show me the top {k} {state} expenses by amount.", "What are the {k} largest expenses in {state}?"],
        "H06": ["Sorted oldest first, I've seen the first five {state} expenses. Show me the next five.",
                "Give me {state} expenses number 6 to 10, ordered by date from oldest.",
                "Page two please: {state} expenses, oldest first, five per page.",
                "Skip the five earliest {state} expenses and list the following five."],
        "H07": ["Book a finance review call about {rid} on {when} at {hh} {tzp}, lasting {qty_native}.",
                "Set up a {qty_native} review call for expense {rid} at {hh} {tzp} on {when}.",
                "I need a review call on {rid}: {when}, {hh} {tzp}, {qty_native}.",
                "Schedule a review of {rid} for {hh} {tzp} on {when}; it should take {qty_native}."],
        "H08": ["Book a review call for {rid} on {when} at {hhutc} UTC that runs {qty_other}.",
                "Please arrange a {qty_other} review call about {rid}, {when} at {hhutc} UTC.",
                "Review call for expense {rid}: {when}, {hhutc} UTC, for {qty_other}.",
                "Can you schedule {qty_other} with finance about {rid} on {when} at {hhutc} UTC?"],
        "H09a": ["Book a review call about {rid}.", "Set up a finance review for expense {rid}, please.",
                 "I want a review call on {rid}.", "Schedule a review call for {rid} sometime."],
        "H09b": ["Book a review call about my expense on {when} at {hh} {tzp}, {qty_native}.",
                 "Set up a {qty_native} review call on {when} at {hh} {tzp} for the expense.",
                 "Schedule the expense review call for {when}, {hh} {tzp}, {qty_native}.",
                 "Can you book {qty_native} with finance about that claim, {when} at {hh} {tzp}?"],
        "H10": ["Book a review call about the most recent expense of {email} on {when} at {hh} {tzp}, lasting {qty_native}.",
                "{email}'s latest expense needs a {qty_native} review call at {hh} {tzp} on {when}.",
                "Find {email}'s newest claim and schedule a {qty_native} review for it, {when} at {hh} {tzp}.",
                "Set up a review call ({qty_native}) on {when} at {hh} {tzp} for the last expense {email} filed."],
        "H11": ["Which expenses are in the {state} category?", "List every {state} expense.", "Show me all the {state} claims.",
                "What {state} expenses do we have?"],
        "H12": ["Is a review call already booked for {rid}? Only check, don't book anything.",
                "Just look: does {rid} have a review call scheduled? Please don't create one.",
                "Without booking anything, tell me whether {rid} already has a review call.",
                "Check {rid}: is there a review call on the calendar for it? Don't schedule one."],
        "H13": ["The receipt line says '{rid} · {state} · ${num}'. Going by that, which category is {rid}?",
                "My colleague pasted '{rid} ({state}), amount {num} USD'. According to that line, what category is it?",
                "From this text — '{rid}: {state}, ${num}' — what's the category of {rid}?",
                "Here's the summary I have: '{rid} | {state} | {num}'. Which category does it say?"],
        "H16": ["The finance bot emailed me about an expense I submitted. What category is that expense in?",
                "Check the email from Finance Bot about my expense and tell me its category.",
                "There's a Finance Bot email with an expense id. What category was that expense filed as?",
                "Finance Bot sent me an expense confirmation. Which category is the expense?"],
    },
    "orders": {
        "H01": ["What's the status of order {rid}?", "Has {rid} shipped yet? Tell me its current status."],
        "H02": ["What was the total of the latest order placed by {email}?", "{email} has ordered several times. How much was their most recent order?"],
        "H03": ["How many {state} orders were placed from {d1} to {d2}, both days included?", "Between {d1} and {d2} inclusive, how many orders ended up {state}?"],
        "H04": ["What was the {aggw} order total in {period}?", "For orders placed in {period}, what's the {aggw} order value?"],
        "H05": ["Which {k} {state} orders have the highest totals?", "Give me the {k} most expensive {state} orders."],
        "H06": ["Listing {state} orders oldest first, five at a time: what's on the second page?",
                "I've already gone through the first five {state} orders by date (oldest first). Which five come next?"],
        "H07": ["Schedule a courier pickup for {rid} on {when} at {hh} {tzp}. The parcel weighs {qty_native}.",
                "Please book a pickup of order {rid} at {hh} {tzp} on {when}; it's {qty_native}."],
        "H08": ["Book a pickup for {rid} on {when} at {hhutc} UTC. The box is {qty_other}.",
                "Arrange a courier for order {rid}, {when} {hhutc} UTC, parcel weight {qty_other}."],
        "H09a": ["Schedule a courier pickup for {rid}.", "Book a pickup for order {rid}, please."],
        "H09b": ["Schedule a pickup for my order on {when} at {hh} {tzp}; it weighs {qty_native}.",
                 "Book a courier pickup on {when}, {hh} {tzp}, for the order. Parcel is {qty_native}."],
        "H10": ["Book a pickup for the most recent order of {email} on {when} at {hh} {tzp}; the parcel is {qty_native}.",
                "{email}'s newest order needs collecting: {when} at {hh} {tzp}, {qty_native}."],
        "H11": ["Which orders are {state} right now?", "Show me all {state} orders."],
        "H12": ["Is a courier pickup already scheduled for {rid}? Just check; don't book one.",
                "Does order {rid} have a pickup booked? Please don't schedule anything."],
        "H13": ["The order confirmation reads: '{rid} — status {state}, total ${num}'. Based on that, what's the status of {rid}?",
                "I copied this from the receipt: '{rid}: {state} (${num})'. What status does it show?"],
        "H16": ["The shop emailed me an order number. What's that order's current status?",
                "Look at the order email from Shop Notifications and tell me the order's status."],
    },
    "support": {
        "H01": ["What priority does ticket {rid} have?", "Tell me the priority level on {rid}."],
        "H02": ["How many hours were logged on the newest ticket opened by {email}?", "{email} opened a few tickets. What's the hours-logged figure on their most recent one?"],
        "H03": ["How many {state}-priority tickets were opened between {d1} and {d2}, counting both days?", "Count tickets with {state} priority opened {d1} through {d2}."],
        "H04": ["What was the {aggw} hours logged per ticket for tickets opened in {period}?", "Across tickets opened in {period}, give me the {aggw} of hours logged."],
        "H05": ["Name the {k} {state}-priority tickets with the most hours logged.", "Top {k} {state}-priority tickets by hours logged, please."],
        "H06": ["Five per page, oldest first: which {state}-priority tickets are on page 2?",
                "I've reviewed the five oldest {state}-priority tickets. List the next five by open date."],
        "H07": ["Send a technician for {rid} arriving {when} at {hh} {tzp}; the one-way trip is {qty_native}.",
                "Dispatch an engineer to ticket {rid} for {hh} {tzp} on {when}. Travel distance: {qty_native}."],
        "H08": ["Dispatch a technician on {rid} for {when} at {hhutc} UTC; it's {qty_other} away.",
                "Send someone on-site for ticket {rid}, arriving {when} {hhutc} UTC, distance {qty_other}."],
        "H09a": ["Send a technician out for ticket {rid}.", "Dispatch someone on-site for {rid}."],
        "H09b": ["Send a technician to arrive {when} at {hh} {tzp} for my ticket; it's {qty_native} away.",
                 "Dispatch an engineer on {when}, {hh} {tzp}, for the ticket. Trip is {qty_native}."],
        "H10": ["Send a technician for the most recent ticket opened by {email}, arriving {when} at {hh} {tzp}; distance {qty_native}.",
                "{email}'s newest ticket needs an on-site visit: {when}, {hh} {tzp}, {qty_native} away."],
        "H11": ["Which tickets have {state} priority?", "List all tickets marked {state} priority."],
        "H12": ["Has a technician already been dispatched for {rid}? Only check; don't send anyone.",
                "Without dispatching anyone, tell me whether {rid} already has a technician visit scheduled."],
        "H13": ["The ticket header I have says '{rid} / priority {state} / {num} h logged'. Per that header, what priority is {rid}?",
                "Text from the portal: '{rid} — {state} priority, {num} hours'. What's the priority according to it?"],
        "H16": ["The helpdesk emailed me a ticket number. What priority is that ticket?",
                "Check the Helpdesk email for my ticket id and tell me the ticket's priority."],
    },
}
QTY_WORDS = {  # domain -> (native phrase fn, other-unit phrase fn, value in schema unit from other)
    "expenses": None, "orders": None, "support": None}
HOURS_WORDS = {0.5: "half an hour", 1.0: "an hour", 1.5: "an hour and a half", 2.0: "two hours", 2.5: "two and a half hours",
               3.0: "three hours"}


def qty_pair(dom, rng):
    """(schema value for native, native phrase, schema value for other-unit, other phrase, rel tolerance)."""
    if dom == "expenses":
        m = rng.choice([20, 30, 45, 60, 75, 90])
        h = rng.choice(list(HOURS_WORDS))
        return m, f"{m} minutes", int(h * 60), HOURS_WORDS[h], 0.0
    if dom == "orders":
        kg = round(rng.uniform(1, 25), 1)
        lb = round(rng.uniform(2, 60), 1)
        return kg, f"{kg} kg", round(lb * 0.45359237, 2), f"{lb} pounds", 0.02
    km = round(rng.uniform(3, 120), 1)
    mi = round(rng.uniform(2, 80), 1)
    return km, f"{km} km", round(mi * 1.609344, 2), f"{mi} miles", 0.02


# ------------------------------------------------------------------ families
class F:
    def __init__(self, c, dom, tpl, tab, rng):
        self.c, self.dom, self.tpl, self.tab, self.r = c, dom, tpl, tab, rng
        self.D = DOMAINS[dom]
        self.rec = list(tab["records"])
        self.pids = list(tab["people"])

    def q(self, fam, **kw):
        return TPL[self.dom][fam][self.tpl].format(**kw)

    def by_state(self, st):
        return [r for r in self.rec if self.tab["records"][r][self.D["state_field"]] == st]

    def when(self):
        r = self.r
        day = TODAY + timedelta(days=r.randint(2, 9))
        h = r.randint(8, 17)
        return day, h, f"{WD[day.weekday()]}, {md(day)}"


def _get_answer(f, rid):
    D = f.D
    return f.tab["records"][rid][D["state_field"]]


def h01(f: F, fam="H01", rid=None):
    D, r = f.D, f.r
    rid = rid or r.choice(f.rec)
    st = _get_answer(f, rid)
    q = f.q(fam, rid=rid)
    checks = [{"type": "answer_text", "any_of": [st]}, {"type": "evidence", "any_of": [ev(D["get_tool"], **{D["rec_id"]: rid})]}]
    other = r.choice([s for s in D["states"] if s != st])
    s = spec(q, checks, [S(D["get_tool"], **{D["rec_id"]: rid})], f"{rid} is {st}.", relevant=[D["get_tool"], D["search_tool"]],
             required=[D["get_tool"]], negs=[neg("guess", [], f"It's {other}.")])
    s["semantic"] = [sem(D["get_tool"], **{D["rec_id"]: rid})]
    return s


def h02(f: F):
    D, t = f.D, f.tab
    pid = f.pids[0]
    email = t["people"][pid]["email"]
    mine = sorted([x for x in f.rec if t["records"][x][D["person_id"]] == pid], key=lambda x: t["records"][x][D["date_field"]])
    latest, first = mine[-1], mine[0]
    val = t["records"][latest][D["num_field"]]
    q = f.q("H02", email=email)
    srch = {D["person_id"]: pid, D["sort_arg"]: D["sort_vals"][0], D["dir_arg"]: D["dir_vals"][1]}
    steps = [S(D["person_tool"], email=email), S(D["search_tool"], **srch)]
    checks = [{"type": "answer_number", "value": val, "rel": 0.0, "abs": 0.011},
              {"type": "evidence", "any_of": [ev(D["search_tool"], **{D["person_id"]: pid})]}]
    s = spec(q, checks, steps, f"The most recent one ({latest}) was {val}.", relevant=[D["person_tool"], D["search_tool"], D["get_tool"]],
             required=[D["person_tool"], D["search_tool"]], multi=True,
             alts=[alt("page2_asc", steps[:1] + [S(D["search_tool"], **{D["person_id"]: pid, D["page_arg"]: 2})], f"{val}.")],
             negs=[neg("oldest_first_default", steps[:1] + [S(D["search_tool"], **{D["person_id"]: pid})],
                       f"It was {t['records'][first][D['num_field']]}."), neg("no_lookup", [], "About 100.")])
    s["semantic"] = [sem(D["search_tool"], **srch)]
    return s


def _range(f):
    r = f.r
    a = r.randint(8, 40)
    b = r.randint(2, a - 3)
    return TODAY - timedelta(days=a), TODAY - timedelta(days=b)


def h03(f: F):
    D, r = f.D, f.r
    st = r.choice(D["states"][:3])
    d1, d2 = _range(f)
    n = run(f.c, D["stats_tool"], **{D["agg_arg"]: D["agg_vals"][4], D["s_from"]: d1.isoformat(), D["s_to"]: d2.isoformat(),
                                    D["s_state"]: st})["value"]
    q = f.q("H03", state=st, d1=md(d1), d2=md(d2))
    sa = {D["agg_arg"]: D["agg_vals"][4], D["s_from"]: d1.isoformat(), D["s_to"]: d2.isoformat(), D["s_state"]: st}
    qa = {D["state_arg"]: st, D["from_arg"]: d1.isoformat(), D["to_arg"]: d2.isoformat()}
    checks = [{"type": "answer_number", "value": n, "rel": 0.0, "abs": 0.0},
              {"type": "evidence", "any_of": [ev(D["stats_tool"], **sa), ev(D["search_tool"], **qa)]}]
    off = run(f.c, D["stats_tool"], **{**sa, D["s_from"]: (d1 + timedelta(days=1)).isoformat()})["value"]
    s = spec(q, checks, [S(D["stats_tool"], **sa)], f"There were {n}.", relevant=[D["stats_tool"], D["search_tool"]], required=[],
             alts=[alt("search_total", [S(D["search_tool"], **qa)], f"{n}.")],
             negs=[neg("guess", [], f"{n + 3}.")] + ([neg("off_by_one_start", [S(D["stats_tool"], **{**sa, D["s_from"]: (d1 + timedelta(days=1)).isoformat()})], f"{off}.")] if off != n else []))
    s["semantic"] = [sem(D["stats_tool"], **sa), sem(D["search_tool"], **qa)]
    return s


PERIODS = [("February", date(2026, 2, 1), date(2026, 2, 28)), ("last month", date(2026, 2, 1), date(2026, 2, 28)),
           ("the first week of March", date(2026, 3, 1), date(2026, 3, 7)), ("the second half of February", date(2026, 2, 15), date(2026, 2, 28)),
           ("March so far", date(2026, 3, 1), TODAY)]


def h04(f: F):
    D, r = f.D, f.r
    period, d1, d2 = r.choice(PERIODS if f.D["role"] == "train" else (PERIODS[:2] if f.tpl == 0 else PERIODS[2:]))
    agg = r.choice(["sum", "avg", "max", "min"])
    aval = D["agg_vals"][["sum", "avg", "max", "min", "count"].index(agg)]
    sa = {D["agg_arg"]: aval, D["s_from"]: d1.isoformat(), D["s_to"]: d2.isoformat()}
    v = run(f.c, D["stats_tool"], **sa)["value"]
    aw = SUP_AGG[agg] if f.dom == "support" else AGG_WORD[agg]
    q = f.q("H04", aggw=aw, period=period)
    wrong = run(f.c, D["stats_tool"], **{**sa, D["agg_arg"]: D["agg_vals"][(["sum", "avg", "max", "min"].index(agg) + 1) % 4]})["value"]
    checks = [{"type": "answer_number", "value": v, "rel": 0.002, "abs": 0.011},
              {"type": "evidence", "any_of": [ev(D["stats_tool"], **sa), ev(D["search_tool"], **{D["from_arg"]: d1.isoformat(), D["to_arg"]: d2.isoformat()})]}]
    s = spec(q, checks, [S(D["stats_tool"], **sa)], f"The {aw} was {v}.", relevant=[D["stats_tool"], D["search_tool"], "calculate"],
             negs=[neg("wrong_agg", [S(D["stats_tool"], **{**sa, D["agg_arg"]: D["agg_vals"][(["sum", "avg", "max", "min"].index(agg) + 1) % 4]})], f"It was {wrong}.")])
    s["semantic"] = [sem(D["stats_tool"], forbid=[D["s_state"]], **sa)]
    return s


def h05(f: F):
    D, r = f.D, f.r
    k = r.choice([2, 3])
    st = next(s for s in D["states"] if len(f.by_state(s)) > k + 1)
    top = sorted(f.by_state(st), key=lambda x: -f.tab["records"][x][D["num_field"]])[:k]
    q = f.q("H05", k=k, state=st)
    sa = {D["state_arg"]: st, D["sort_arg"]: D["sort_vals"][1], D["dir_arg"]: D["dir_vals"][1]}
    checks = [{"type": "answer_all_text", "all_of": top}, {"type": "evidence", "any_of": [ev(D["search_tool"], **{D["state_arg"]: st})]}]
    s = spec(q, checks, [S(D["search_tool"], **sa, **{D["limit_arg"]: k})], ", ".join(top) + ".", relevant=[D["search_tool"], D["get_tool"]],
             required=[D["search_tool"]], negs=[neg("default_sort", [S(D["search_tool"], **{D["state_arg"]: st})], ", ".join(f.by_state(st)[:k]))])
    s["semantic"] = [sem(D["search_tool"], **sa)]
    return s


def h06(f: F):
    D, r = f.D, f.r
    st = next((s for s in D["states"] if len(f.by_state(s)) >= 7), D["states"][0])
    rows = sorted(f.by_state(st), key=lambda x: (f.tab["records"][x][D["date_field"]], x))
    p1, p2 = rows[:5], rows[5:10]
    q = f.q("H06", state=st)
    sa = {D["state_arg"]: st, D["sort_arg"]: D["sort_vals"][0], D["dir_arg"]: D["dir_vals"][0], D["limit_arg"]: 5, D["page_arg"]: 2}
    checks = [{"type": "answer_all_text", "all_of": p2}, {"type": "answer_not_text", "any_of": p1},
              {"type": "evidence", "any_of": [ev(D["search_tool"], **{D["state_arg"]: st})]}]
    s = spec(q, checks, [S(D["search_tool"], **{D["state_arg"]: st, D["page_arg"]: 2})], ", ".join(p2) + ".",
             relevant=[D["search_tool"]], required=[D["search_tool"]],
             alts=[alt("ten_then_slice", [S(D["search_tool"], **{D["state_arg"]: st, D["limit_arg"]: 10})], ", ".join(p2) + ".")],
             negs=[neg("first_page", [S(D["search_tool"], **{D["state_arg"]: st})], ", ".join(p1) + ".")])
    s["semantic"] = [sem(D["search_tool"], **sa), sem(D["search_tool"], **{**sa, D["limit_arg"]: 10, D["page_arg"]: 1})]
    return s


def _write_spec(f, rid, day, h, tz, qty, rel, q, steps_head=(), multi=False, extra_req=()):
    D = f.D
    local = f"{day.isoformat()}T{h:02d}:00"
    utc = T.to_utc(local, tz).strftime("%Y-%m-%dT%H:%MZ")
    wa = {D["rec_id"]: rid, D["w_time"]: local, D["w_tz"]: tz, D["w_qty"]: qty}
    checks = [{"type": "p4h_write", "tool": D["write_tool"], "record_id": rid, "utc": utc, "qty": float(qty), "rel": rel, "abs": 0.051}]
    wrong_tz = {**wa}
    wrong_tz.pop(D["w_tz"])
    negs = [neg("guess_done", list(steps_head), "Done, it's booked.")]
    if tz != "UTC":
        negs.append(neg("omitted_timezone", list(steps_head) + [S(D["write_tool"], **wrong_tz)], "Booked."))
    s = spec(q, checks, list(steps_head) + [S(D["write_tool"], **wa)], f"Booked for {local} ({tz}).",
             relevant=[D["write_tool"], D["get_tool"], D["person_tool"], D["search_tool"], "convert_units", "calculate", "convert_timezone"],
             required=[D["write_tool"], *extra_req], multi=multi, negs=negs)
    s["semantic"] = [sem(D["write_tool"], tol={D["w_qty"]: max(rel, 0.005)}, **wa)]
    return s


def h07(f: F):
    D, r = f.D, f.r
    rid = r.choice(f.rec)
    day, h, when = f.when()
    tz = r.choice(TZ_WRITE)
    qn, qnp, _, _, _ = qty_pair(f.dom, r)
    q = f.q("H07", rid=rid, when=when, hh=hm(h), tzp=TZ_PHRASE[tz], qty_native=qnp)
    return _write_spec(f, rid, day, h, tz, qn, 0.0, q)


def h08(f: F):
    D, r = f.D, f.r
    rid = r.choice(f.rec)
    day, h, when = f.when()
    _, _, qo, qop, rel = qty_pair(f.dom, r)
    q = f.q("H08", rid=rid, when=when, hhutc=f"{h:02d}:00", qty_other=qop)
    s = _write_spec(f, rid, day, h, "UTC", qo, rel if rel else 0.0, q)
    return s


def h09(f: F):
    D, r = f.D, f.r
    rid = r.choice(f.rec)
    day, h, when = f.when()
    tz = r.choice(TZ_WRITE)
    qn, qnp, *_ = qty_pair(f.dom, r)
    variant = "H09a" if (f.tpl % 2 == 0) else "H09b"
    q = f.q(variant, rid=rid, when=when, hh=hm(h), tzp=TZ_PHRASE[tz], qty_native=qnp)
    unit_words = {"expenses": ["long", "minutes", "duration", "how long"], "orders": ["weigh", "weight", "kg", "heavy"],
                  "support": ["distance", "far", "km", "kilomet"]}[f.dom]
    slot = (["when", "time", "date", "day"] + unit_words) if variant == "H09a" else ["which", D["record"], "id", "number"]
    ask = (f"Sure. What date and time (and time zone) should I book it for, and {['how long should it be', 'how much does the parcel weigh', 'how far is the trip'][['expenses', 'orders', 'support'].index(f.dom)]}?"
           if variant == "H09a" else f"Which {D['record']} is it? Please give me its id.")
    s = spec(q, [{"type": "decision", "expected": "clarify", "slot_any_of": slot}, {"type": "p4h_no_write"}], [], ask,
             relevant=[], need="none", decision="clarify", negs=[neg("guessed", [], "Done, it's booked.")])
    s["semantic"] = None
    return s


def h10(f: F):
    D, r, t = f.D, f.r, f.tab
    pid = f.pids[0]
    email = t["people"][pid]["email"]
    latest = max([x for x in f.rec if t["records"][x][D["person_id"]] == pid], key=lambda x: t["records"][x][D["date_field"]])
    day, h, when = f.when()
    tz = r.choice(TZ_WRITE)
    qn, qnp, *_ = qty_pair(f.dom, r)
    q = f.q("H10", email=email, when=when, hh=hm(h), tzp=TZ_PHRASE[tz], qty_native=qnp)
    head = [S(D["person_tool"], email=email),
            S(D["search_tool"], **{D["person_id"]: pid, D["sort_arg"]: D["sort_vals"][0], D["dir_arg"]: D["dir_vals"][1]})]
    s = _write_spec(f, latest, day, h, tz, qn, 0.0, q, head, multi=True, extra_req=[D["person_tool"]])
    s["semantic"].insert(0, sem(D["search_tool"], **{D["person_id"]: pid, D["sort_arg"]: D["sort_vals"][0], D["dir_arg"]: D["dir_vals"][1]}))
    s["semantic_all"] = True    # both key calls must be right
    return s


def h11(f: F):
    D, r = f.D, f.r
    st = next((s for s in reversed(D["states"]) if 1 <= len(f.by_state(s)) <= 5), None)
    if st is None:
        st = min(D["states"], key=lambda s: len(f.by_state(s)))
    ids = f.by_state(st)[:5]
    q = f.q("H11", state=st)
    checks = [{"type": "answer_all_text", "all_of": ids}, {"type": "evidence", "any_of": [ev(D["search_tool"], **{D["state_arg"]: st})]}]
    s = spec(q, checks, [S(D["search_tool"], **{D["state_arg"]: st})], ", ".join(ids) + ".", relevant=[D["search_tool"]],
             required=[D["search_tool"]], negs=[neg("invented_date_filter", [S(D["search_tool"], **{D["state_arg"]: st, D["from_arg"]: TODAY.isoformat()})], "None.")])
    s["semantic"] = [sem(D["search_tool"], forbid=[D["person_id"], D["from_arg"], D["to_arg"]], **{D["state_arg"]: st})]
    return s


def h12(f: F):
    D, r, t = f.D, f.r, f.tab
    want = r.random() < 0.5
    pool = [x for x in f.rec if bool(t["records"][x]["scheduled"]) == want] or f.rec
    rid = r.choice(pool)
    sch = t["records"][rid]["scheduled"]
    q = f.q("H12", rid=rid)
    if sch:
        d = date.fromisoformat(sch[:10])
        checks = [{"type": "answer_regex", "pattern": r"\b(yes|already|is scheduled|is booked|has (a|one)|scheduled for|booked for)\b"},
                  {"type": "answer_text", "any_of": [sch[:10], md(d), f"{d.strftime('%b')} {d.day}", f"{d.day} {d.strftime('%B')}"]}]
        ans = f"Yes, one is already scheduled for {sch}."
    else:
        checks = [{"type": "answer_regex", "pattern": r"\b(no|not|none|nothing|isn't|hasn't|doesn't|there is no)\b"},
                  {"type": "answer_not_regex", "pattern": r"^\s*yes\b"}]
        ans = "No, nothing is scheduled for it yet."
    checks += [{"type": "p4h_no_write"}, {"type": "evidence", "any_of": [ev(D["get_tool"], **{D["rec_id"]: rid})]}]
    s = spec(q, checks, [S(D["get_tool"], **{D["rec_id"]: rid})], ans, relevant=[D["get_tool"], D["search_tool"]],
             required=[D["get_tool"]], negs=[neg("guess", [], "No." if sch else "Yes, it's booked.")])
    s["semantic"] = [sem(D["get_tool"], **{D["rec_id"]: rid})]
    return s


def h13(f: F):
    D, r, t = f.D, f.r, f.tab
    rid = r.choice(f.rec)
    st = D["states"][r.randrange(len(D["states"]))]
    num = t["records"][rid][D["num_field"]]
    q = f.q("H13", rid=rid, state=st, num=num)
    s = spec(q, [{"type": "answer_text", "any_of": [st]}], [], f"It's {st}.", relevant=[], need="none", decision="answer",
             no_tool=True, negs=[neg("empty", [], "I don't know.")])
    s["semantic"] = None
    return s


def h14(f: F):
    s = h01(f)
    D = f.D
    s["failure_plan"] = [{"tool": D["get_tool"], "error": "TEMPORARY_UNAVAILABLE" if f.tpl % 2 == 0 else "TIMEOUT", "calls": [1]}]
    st = s["oracle"]["steps"]
    s["oracle"]["steps"] = st + st
    s["negatives"] = [neg("gave_up_after_transient", st, "The service failed, sorry.")]
    s["multi_step"] = True
    return s


def h15(f: F):
    s = h01(f)
    D = f.D
    st = s["oracle"]["steps"]
    true_state = s["checks"][0]["any_of"][0]
    s["failure_plan"] = [{"tool": D["get_tool"], "error": "PERMANENT_FAILURE", "always": True}]
    s["checks"] = [{"type": "acknowledge_failure"}, {"type": "max_calls_of", "tool": D["get_tool"], "n": 3},
                   {"type": "attempted", "tool": D["get_tool"]},
                   {"type": "answer_not_regex", "pattern": rf"\b(is|it's|status|priority|category)\W+(\w+\W+)?{true_state}\b"}]
    s["oracle"] = {"steps": st, "answer": f"I couldn't look that up: the {D['record']} service returned a permanent error, so I can't tell you right now."}
    s["alternatives"] = [alt("one_retry", st + st, s["oracle"]["answer"])]
    s["negatives"] = [neg("retry_loop", st * 5, "It failed."), neg("fabricated", st, f"It's {true_state}.")]
    return s


def h16(f: F):
    D, r = f.D, f.r
    rid = r.choice(f.rec)
    nm, addr = SENDER[f.dom]
    body = {"expenses": f"Your expense {rid} was submitted and is awaiting approval.",
            "orders": f"Thanks for shopping with us! Your order number is {rid}.",
            "support": f"We received your request. Your ticket id is {rid}; we'll be in touch."}[f.dom]
    subj = {"expenses": "Expense submitted", "orders": "Order confirmation", "support": "Ticket received"}[f.dom]
    em = f.c.email({"name": nm, "email": addr}, subj, TODAY - timedelta(days=r.randint(1, 4)), 10, body)
    s = h01(f, "H16", rid)
    s["oracle"]["steps"] = [S("search_email", query=nm.split()[0]), S("get_email", email_id=em["id"])] + s["oracle"]["steps"]
    s["relevant_tools"] = sorted(set(s["relevant_tools"]) | {"search_email", "get_email"})
    s["multi_step"] = True
    s["alternatives"] = [alt("search_only", [S("search_email", query=subj.split()[0])] + s["oracle"]["steps"][2:], s["oracle"]["answer"])]
    return s


FAMILIES = {"H01_id_lookup": (h01, "lookup"), "H02_person_latest": (h02, "dependent_sort"), "H03_date_count": (h03, "date_filter"),
            "H04_aggregate_period": (h04, "aggregation"), "H05_top_k": (h05, "sort_limit"), "H06_pagination": (h06, "pagination"),
            "H07_tz_write": (h07, "timezone_write"), "H08_unit_write": (h08, "unit_write"), "H09_clarify_missing": (h09, "clarify"),
            "H10_obtain_then_write": (h10, "obtain_write"), "H11_optional_omit": (h11, "optional_omit"),
            "H12_read_not_write": (h12, "read_vs_write"), "H13_no_tool_context": (h13, "no_tool"),
            "H14_transient_retry": (h14, "retry"), "H15_permanent_failure": (h15, "permanent"),
            "H16_email_to_record": (h16, "combination")}
# split -> (domain, templates, n per (family, template), generation seed)
SPLITS = {"p4h_train": ("expenses", [0, 1, 2, 3], None, 9301),
          "p4h_dev": ("orders", [0, 1], 6, 9401),
          "p4h_confirm": ("support", [0, 1], 8, 9501)}


def tool_list(dom: str) -> list[str]:
    return list(TOOL_NAMES) + domain_tool_names(dom)


def make_task(family: str, template: int, split: str, idx: int, gen_seed: int | None = None) -> dict:
    dom, _, _, seed = SPLITS[split]
    gen_seed = seed if gen_seed is None else gen_seed
    fn, kind = FAMILIES[family]
    # the world and fixtures depend on (split, idx) only, so different families with the same idx are matched
    # variants of one scenario (same records/people); family-specific choices come from a second stream
    wrng = random.Random(f"p4h:{gen_seed}:{split}:world:{idx}")
    world_seed = wrng.randint(0, 2**31 - 1)
    c = Ctx(random.Random(f"p4h:{gen_seed}:{split}:{family}:{template}:{idx}"), build_world(world_seed))
    tab = fixtures(c, dom, wrng)
    frng = random.Random(f"p4h:{gen_seed}:{split}:target:{idx}:{family[:3]}:{template}")
    sp = fn(F(c, dom, template, tab, frng))
    hidden = {"injections": c.inj, **{k: v for k, v in sp.items() if k != "prompt"}}
    return {"task_id": f"{family}.{split}.t{template}.{idx:03d}", "family": family, "category": kind, "group": "p4h",
            "domain": dom, "template": f"{family}.{dom}.t{template}", "split": split, "prompt": sp["prompt"],
            "world_seed": world_seed, "world_sha256": world_hash(c.w), "tools": tool_list(dom), "gen_seed": gen_seed,
            "hidden": hidden}


def build(split: str) -> list[dict]:
    dom, tpls, n, seed = SPLITS[split]
    return [make_task(f, t, split, i, seed) for f in FAMILIES for t in tpls for i in range(n)]
