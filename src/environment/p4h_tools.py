"""Phase 4-H tools: three disjoint synthetic record domains, one per data role.

  expenses  (TRAINING ONLY)     find_employee, get_expense, list_expenses, expense_totals, book_review_call
  orders    (P4-H DEV ONLY)     get_customer_by_email, get_order, search_orders, order_stats, schedule_pickup
  support   (P4-H CONFIRM ONLY) find_requester, get_ticket, list_tickets, ticket_stats, dispatch_technician

Every domain exposes the same five capabilities (person lookup by email -> id, record lookup by id, filtered /
sorted / paginated search, aggregation over a date range, and a write that takes a local date-time, a time
zone and a quantity in a fixed unit), but tool names, argument names, identifier formats, enums, defaults,
the quantity's unit (training: minutes, dev: kilograms, confirm: kilometres) and the world fixtures differ.
A tool is shown only to tasks that list it in task["tools"]; the 15 original and the 4 P4-G tools are
unchanged. Tools read the task's own `world["p4h"]` table (fixtures generated per task by p4h_families).
Writes append to world["counters"]["p4h_writes"] (a mutable, per-episode collection, so the environment's
state-change tracking and the validator's final state see them).
"""
from __future__ import annotations

from . import timeutil as T

DATE = r"^\d{4}-\d{2}-\d{2}$"
DATETIME = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$"

DOMAINS = {
    "expenses": {
        "role": "train", "person": "employee", "record": "expense",
        "person_tool": "find_employee", "person_id": "employee_id", "person_pat": r"^E-\d{4}$", "person_fmt": "E-{:04d}",
        "get_tool": "get_expense", "rec_id": "expense_id", "rec_pat": r"^EXP-\d{5}$", "rec_fmt": "EXP-{:05d}",
        "search_tool": "list_expenses", "state_arg": "category",
        "states": ["travel", "meals", "lodging", "software", "training"],
        "from_arg": "spent_after", "to_arg": "spent_before", "sort_arg": "sort_by", "sort_vals": ["spent_on", "amount_usd"],
        "dir_arg": "order", "dir_vals": ["asc", "desc"], "limit_arg": "limit", "page_arg": "page",
        "stats_tool": "expense_totals", "agg_arg": "aggregation", "agg_vals": ["sum", "avg", "max", "min", "count"],
        "s_from": "start_date", "s_to": "end_date", "s_state": "category",
        "write_tool": "book_review_call", "w_time": "start_local", "w_tz": "timezone", "w_qty": "duration_minutes",
        "qty_type": "integer", "qty_desc": "Length of the call in minutes.", "qty_range": (10, 240),
        "date_field": "spent_on", "num_field": "amount_usd", "state_field": "category",
        "write_desc": "Book a review call with finance about one expense, at a local date-time in the given time zone.",
    },
    "orders": {
        "role": "dev", "person": "customer", "record": "order",
        "person_tool": "get_customer_by_email", "person_id": "customer_id", "person_pat": r"^C-\d{5}$", "person_fmt": "C-{:05d}",
        "get_tool": "get_order", "rec_id": "order_id", "rec_pat": r"^ORD-\d{6}$", "rec_fmt": "ORD-{:06d}",
        "search_tool": "search_orders", "state_arg": "status",
        "states": ["pending", "shipped", "delivered", "cancelled", "returned"],
        "from_arg": "placed_after", "to_arg": "placed_before", "sort_arg": "sort_by", "sort_vals": ["placed_on", "total_usd"],
        "dir_arg": "sort_order", "dir_vals": ["asc", "desc"], "limit_arg": "max_results", "page_arg": "page",
        "stats_tool": "order_stats", "agg_arg": "aggregation", "agg_vals": ["sum", "avg", "max", "min", "count"],
        "s_from": "from_date", "s_to": "to_date", "s_state": "status",
        "write_tool": "schedule_pickup", "w_time": "pickup_time", "w_tz": "timezone", "w_qty": "weight_kg",
        "qty_type": "number", "qty_desc": "Parcel weight in kilograms.", "qty_range": (0.1, 70),
        "date_field": "placed_on", "num_field": "total_usd", "state_field": "status",
        "write_desc": "Schedule a courier pickup for an order at a local date-time in the given time zone.",
    },
    "support": {
        "role": "confirm", "person": "requester", "record": "ticket",
        "person_tool": "find_requester", "person_id": "requester_id", "person_pat": r"^U\d{6}$", "person_fmt": "U{:06d}",
        "get_tool": "get_ticket", "rec_id": "ticket_id", "rec_pat": r"^TCK-\d{5}$", "rec_fmt": "TCK-{:05d}",
        "search_tool": "list_tickets", "state_arg": "priority",
        "states": ["low", "normal", "high", "urgent"],
        "from_arg": "opened_from", "to_arg": "opened_to", "sort_arg": "sort_field", "sort_vals": ["opened_on", "hours_logged"],
        "dir_arg": "direction", "dir_vals": ["ascending", "descending"], "limit_arg": "page_size", "page_arg": "page_number",
        "stats_tool": "ticket_stats", "agg_arg": "statistic", "agg_vals": ["total", "mean", "maximum", "minimum", "count"],
        "s_from": "window_start", "s_to": "window_end", "s_state": "priority",
        "write_tool": "dispatch_technician", "w_time": "arrival_local", "w_tz": "tz", "w_qty": "travel_km",
        "qty_type": "number", "qty_desc": "One-way travel distance for the technician, in kilometres.", "qty_range": (0.5, 500),
        "date_field": "opened_on", "num_field": "hours_logged", "state_field": "priority",
        "write_desc": "Send an on-site technician for a ticket, arriving at a local date-time in the given time zone.",
    },
}
AGG_FN = {"sum": "sum", "avg": "avg", "max": "max", "min": "min", "count": "count",
          "total": "sum", "mean": "avg", "maximum": "max", "minimum": "min"}


class _E(Exception):
    pass


def _tab(w, dom):
    p = w.get("p4h") or {}
    if p.get("domain") != dom:
        return None
    return p


def _err(code, msg, field=None):
    from .tools import ToolError
    return ToolError(code, msg, field)


def _make(dom: str):
    D = DOMAINS[dom]

    def person(w, a):
        p = _tab(w, dom)
        email = a["email"].strip().lower()
        for pid, r in (p or {}).get("people", {}).items():
            if r["email"] == email:
                return {D["person_id"]: pid, "name": r["name"], "email": r["email"], "since": r["since"]}
        raise _err("NOT_FOUND", f"no {D['person']} with email {a['email']}", "email")

    def get(w, a):
        p = _tab(w, dom)
        rid = a[D["rec_id"]].strip().upper()
        r = (p or {}).get("records", {}).get(rid)
        if not r:
            raise _err("NOT_FOUND", f"no {D['record']} {a[D['rec_id']]}", D["rec_id"])
        return {D["rec_id"]: rid, **r}

    def _filter(p, a, pid_arg, st_arg, f_arg, t_arg):
        rows = []
        for rid, r in p.get("records", {}).items():
            if pid_arg and a.get(pid_arg) and r[D["person_id"]] != a[pid_arg]:
                continue
            if st_arg and a.get(st_arg) and r[D["state_field"]] != a[st_arg]:
                continue
            if f_arg and a.get(f_arg) and r[D["date_field"]] < a[f_arg]:
                continue
            if t_arg and a.get(t_arg) and r[D["date_field"]] > a[t_arg]:
                continue
            rows.append({D["rec_id"]: rid, **r})
        return rows

    def search(w, a):
        p = _tab(w, dom) or {}
        if a.get(D["from_arg"]) and a.get(D["to_arg"]) and a[D["from_arg"]] > a[D["to_arg"]]:
            raise _err("INVALID_ARGUMENT", f"{D['from_arg']} is after {D['to_arg']}", D["from_arg"])
        rows = _filter(p, a, D["person_id"], D["state_arg"], D["from_arg"], D["to_arg"])
        key = D["date_field"] if a[D["sort_arg"]] == D["sort_vals"][0] else D["num_field"]
        rows.sort(key=lambda r: (r[key], r[D["rec_id"]]), reverse=a[D["dir_arg"]] == D["dir_vals"][1])
        n, pg = a[D["limit_arg"]], a[D["page_arg"]]
        chunk = rows[(pg - 1) * n: pg * n]
        return {"total_matches": len(rows), D["page_arg"]: pg, "results": [
            {k: r[k] for k in (D["rec_id"], D["person_id"], D["state_field"], D["date_field"], D["num_field"])} for r in chunk]}

    def stats(w, a):
        p = _tab(w, dom) or {}
        if a[D["s_from"]] > a[D["s_to"]]:
            raise _err("INVALID_ARGUMENT", f"{D['s_from']} is after {D['s_to']}", D["s_from"])
        rows = _filter(p, a, None, D["s_state"], D["s_from"], D["s_to"])
        vals = [r[D["num_field"]] for r in rows]
        fn = AGG_FN[a[D["agg_arg"]]]
        if fn == "count":
            v = len(vals)
        elif not vals:
            v = None
        else:
            v = round({"sum": sum, "avg": lambda x: sum(x) / len(x), "max": max, "min": min}[fn](vals), 2)
        return {D["agg_arg"]: a[D["agg_arg"]], "field": D["num_field"], D["s_from"]: a[D["s_from"]], D["s_to"]: a[D["s_to"]],
                "n_records": len(vals), "value": v}

    def write(w, a):
        p = _tab(w, dom)
        rid = a[D["rec_id"]].strip().upper()
        if not p or rid not in p.get("records", {}):
            raise _err("NOT_FOUND", f"no {D['record']} {a[D['rec_id']]}", D["rec_id"])
        try:
            utc = T.to_utc(a[D["w_time"]], a[D["w_tz"]])
        except ValueError:
            raise _err("INVALID_ARGUMENT", f"bad {D['w_time']}", D["w_time"])
        if utc < T.now_utc():
            raise _err("INVALID_ARGUMENT", f"{D['w_time']} is in the past", D["w_time"])
        log = w["counters"].setdefault("p4h_writes", [])
        ref = f"{dom[:3].upper()}W-{len(log) + 1:03d}"
        log.append({"tool": D["write_tool"], "record_id": rid, "utc": utc.strftime("%Y-%m-%dT%H:%MZ"),
                            "qty": a[D["w_qty"]], "local": a[D["w_time"]], "tz": a[D["w_tz"]], "ref": ref})
        return {"confirmation": ref, D["rec_id"]: rid, "scheduled_utc": utc.strftime("%Y-%m-%dT%H:%MZ"),
                D["w_qty"]: a[D["w_qty"]]}

    return person, get, search, stats, write


def build_tools(Tool, _obj) -> dict:
    out = {}
    for dom, D in DOMAINS.items():
        person, get, search, stats, write = _make(dom)
        P, R = D["person"], D["record"]
        out[D["person_tool"]] = Tool(D["person_tool"], "enterprise", f"Look up a {P} by email address; returns their {D['person_id']}.",
                                     _obj({"email": {"type": "string", "pattern": r"^[^@\s]+@[^@\s]+\.[^@\s]+$", "description": f"The {P}'s email."}},
                                          ["email"]), person, 0.5, 80)
        out[D["get_tool"]] = Tool(D["get_tool"], "enterprise", f"Get one {R} by its id.",
                                  _obj({D["rec_id"]: {"type": "string", "pattern": D["rec_pat"], "description": f"{R.title()} id."}},
                                       [D["rec_id"]]), get, 0.5, 80)
        out[D["search_tool"]] = Tool(D["search_tool"], "enterprise",
                                     f"Search {R}s with optional filters; results are sorted and paginated.",
                                     _obj({D["person_id"]: {"type": "string", "pattern": D["person_pat"], "description": f"Only {R}s of this {P}."},
                                           D["state_arg"]: {"type": "string", "enum": D["states"], "description": f"Only {R}s with this {D['state_field']}."},
                                           D["from_arg"]: {"type": "string", "pattern": DATE, "description": f"Only {R}s on or after this date (YYYY-MM-DD)."},
                                           D["to_arg"]: {"type": "string", "pattern": DATE, "description": f"Only {R}s on or before this date (YYYY-MM-DD)."},
                                           D["sort_arg"]: {"type": "string", "enum": D["sort_vals"], "default": D["sort_vals"][0], "description": "Sort key."},
                                           D["dir_arg"]: {"type": "string", "enum": D["dir_vals"], "default": D["dir_vals"][0], "description": "Sort direction."},
                                           D["limit_arg"]: {"type": "integer", "minimum": 1, "maximum": 20, "default": 5, "description": "Results per page."},
                                           D["page_arg"]: {"type": "integer", "minimum": 1, "maximum": 50, "default": 1, "description": "Page number, starting at 1."}},
                                          []), search, 1.0, 120)
        out[D["stats_tool"]] = Tool(D["stats_tool"], "enterprise",
                                    f"Aggregate the {D['num_field']} of {R}s whose {D['date_field']} falls in an inclusive date range.",
                                    _obj({D["agg_arg"]: {"type": "string", "enum": D["agg_vals"], "description": "Aggregation function."},
                                          D["s_from"]: {"type": "string", "pattern": DATE, "description": "First day, inclusive (YYYY-MM-DD)."},
                                          D["s_to"]: {"type": "string", "pattern": DATE, "description": "Last day, inclusive (YYYY-MM-DD)."},
                                          D["s_state"]: {"type": "string", "enum": D["states"], "description": f"Only {R}s with this {D['state_field']}."}},
                                         [D["agg_arg"], D["s_from"], D["s_to"]]), stats, 1.0, 150)
        qty = {"type": D["qty_type"], "minimum": D["qty_range"][0], "maximum": D["qty_range"][1], "description": D["qty_desc"]}
        out[D["write_tool"]] = Tool(D["write_tool"], "enterprise", D["write_desc"],
                                    _obj({D["rec_id"]: {"type": "string", "pattern": D["rec_pat"], "description": f"{R.title()} id."},
                                          D["w_time"]: {"type": "string", "pattern": DATETIME, "description": f"Local date-time, YYYY-MM-DDTHH:MM, in `{D['w_tz']}`."},
                                          D["w_tz"]: {"type": "string", "enum": T.TIMEZONES, "default": "UTC", "description": "IANA time zone of the local time."},
                                          D["w_qty"]: qty},
                                         [D["rec_id"], D["w_time"], D["w_qty"]]), write, 2.0, 250, read_only=False)
    return out


def domain_tool_names(dom: str) -> list[str]:
    D = DOMAINS[dom]
    return [D["person_tool"], D["get_tool"], D["search_tool"], D["stats_tool"], D["write_tool"]]
