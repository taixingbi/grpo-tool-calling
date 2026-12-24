"""The allowlisted tool registry: 15 tools in three domains, each a JSON Schema definition plus a
pure-Python handler over the synthetic world. No handler touches the network, the file system,
a subprocess or eval/exec; `calculate` uses the AST walker in safe_math.

Handlers receive (world, args) where `args` has passed JSON Schema validation and defaults are
filled in. They raise ToolError for semantic problems (structured, never a Python traceback).
Write tools mutate only `world["calendar"]`, `world["incidents"]` and `world["counters"]`, on a
copy that the environment commits only if the handler returns normally.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Callable

from . import timeutil as T
from .safe_math import MathError, safe_eval
from .world import INCIDENT_STATUSES, METRICS, SERVICE_IDS, SEVERITIES

DATE = r"^\d{4}-\d{2}-\d{2}$"
DATETIME = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?$"
EMAIL = r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"


class ToolError(Exception):
    def __init__(self, code: str, message: str, field: str | None = None, retryable: bool = False):
        super().__init__(message)
        self.code, self.message, self.field, self.retryable = code, message, field, retryable

    def to_dict(self) -> dict:
        d = {"code": self.code, "message": self.message, "retryable": self.retryable}
        if self.field:
            d["field"] = self.field
        return d


@dataclass(frozen=True)
class Tool:
    name: str
    domain: str
    description: str
    parameters: dict
    handler: Callable
    cost: float
    latency_ms: int
    read_only: bool = True
    tags: tuple = field(default_factory=tuple)

    def definition(self) -> dict:
        """What the model sees (OpenAI/Qwen function format). No cost or handler internals."""
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


def _obj(props: dict, required: list) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


def _date(s: str, fieldname: str) -> date:
    try:
        return date.fromisoformat(s)
    except ValueError:
        raise ToolError("INVALID_ARGUMENT", f"'{s}' is not a valid calendar date", fieldname) from None


def _dt(s: str, fieldname: str):
    try:
        return T.parse_local(s)
    except ValueError:
        raise ToolError("INVALID_ARGUMENT", f"'{s}' is not a valid date-time", fieldname) from None


def _words(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", s.lower()) if len(t) > 1 or t.isdigit()]


def _matches(query: str, *texts: str) -> bool:
    hay = " ".join(texts).lower()
    toks = _words(query)
    return bool(toks) and all(t in hay for t in toks)


# ---------------------------------------------------------------- personal
def search_email(w, a):
    after = _date(a["after"], "after") if "after" in a else None
    before = _date(a["before"], "before") if "before" in a else None
    if after and before and before < after:
        raise ToolError("INVALID_ARGUMENT", "'before' must not be earlier than 'after'", "before")
    out = []
    for e in w["emails"].values():
        d = T.parse_local(e["date"]).date()
        if after and d < after or before and d > before:
            continue
        if "sender" in a and a["sender"].strip().lower() not in f"{e['from']} {e['from_name']}".lower():
            continue
        if a.get("query") and not _matches(a["query"], e["subject"], e["body"], e["from_name"]):
            continue
        out.append({"id": e["id"], "from": e["from"], "from_name": e["from_name"],
                    "subject": e["subject"], "date": e["date"]})
    out.sort(key=lambda e: (e["date"], e["id"]), reverse=True)
    return {"total": len(out), "results": out[: a["limit"]]}


def get_email(w, a):
    e = w["emails"].get(a["email_id"])
    if not e:
        raise ToolError("NOT_FOUND", f"no email with id {a['email_id']}", "email_id")
    return dict(e)


def search_calendar(w, a):
    s, e = _date(a["start_date"], "start_date"), _date(a["end_date"], "end_date")
    if e < s:
        raise ToolError("INVALID_ARGUMENT", "end_date must not be earlier than start_date", "end_date")
    if (e - s).days > 31:
        raise ToolError("INVALID_ARGUMENT", "date range may not exceed 31 days", "end_date")
    out = []
    for ev in w["calendar"].values():
        es = T.from_utc(T.to_utc(ev["start"], ev["timezone"]), T.USER_TZ).date()
        if s <= es <= e and (not a.get("query") or _matches(a["query"], ev["title"], ev.get("location", ""))):
            out.append({k: ev[k] for k in ("id", "title", "start", "end", "timezone", "attendees", "location")})
    out.sort(key=lambda x: (T.to_utc(x["start"], x["timezone"]), x["id"]))
    return {"total": len(out), "events": out}


def create_calendar_event(w, a):
    tz = a["timezone"]
    start_local = _dt(a["start"], "start")
    start_utc = T.to_utc(a["start"], tz)
    if start_utc <= T.now_utc():
        raise ToolError("INVALID_ARGUMENT", "start must be in the future", "start")
    if not a["title"].strip():
        raise ToolError("INVALID_ARGUMENT", "title must not be empty", "title")
    end = start_local + timedelta(minutes=a["duration_minutes"])
    w["counters"]["event"] += 1
    eid = f"ev-{w['counters']['event']:04d}"
    ev = {"id": eid, "title": a["title"].strip(), "start": T.fmt(start_local), "end": T.fmt(end),
          "timezone": tz, "attendees": sorted({x.lower() for x in a.get("attendees", [])}),
          "location": a.get("location", "")}
    w["calendar"][eid] = ev
    return {"created": True, "event": dict(ev)}


def search_notes(w, a):
    out = []
    for n in w["notes"].values():
        if "tag" in a and a["tag"].lower() not in [t.lower() for t in n["tags"]]:
            continue
        if _matches(a["query"], n["title"], n["body"], " ".join(n["tags"])):
            out.append(dict(n))
    out.sort(key=lambda n: (n["updated"], n["id"]), reverse=True)
    return {"total": len(out), "notes": out[:10]}


# ---------------------------------------------------------------- enterprise
def get_service_status(w, a):
    s = dict(w["services"][a["service_id"]])
    s["open_incidents"] = sorted(i["id"] for i in w["incidents"].values()
                                 if i["service_id"] == a["service_id"] and i["status"] != "resolved")
    return s


def _window(pts, minutes):
    cutoff = (T.now_utc() - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%MZ")
    return [p for p in pts if p[0] > cutoff]


AGG = {"avg": lambda v: round(sum(v) / len(v), 2), "max": max, "min": min, "latest": lambda v: v[-1],
       "sum": lambda v: round(sum(v), 1)}


def query_metrics(w, a):
    pts = _window(w["metrics"][a["service_id"]][a["metric"]], a["window_minutes"])
    vals = [p[1] for p in pts]
    return {"service_id": a["service_id"], "metric": a["metric"], "unit": METRICS[a["metric"]],
            "window_minutes": a["window_minutes"], "aggregation": a["aggregation"],
            "value": AGG[a["aggregation"]](vals), "points": len(vals)}


LEVEL_RANK = {"DEBUG": 0, "INFO": 1, "WARN": 2, "ERROR": 3}


def query_logs(w, a):
    cutoff = (T.now_utc() - timedelta(minutes=a["window_minutes"])).strftime("%Y-%m-%dT%H:%MZ")
    out = [e for e in w["logs"][a["service_id"]]
           if e["ts"] > cutoff and LEVEL_RANK[e["level"]] >= LEVEL_RANK[a["min_level"]]
           and (not a.get("contains") or a["contains"].lower() in f"{e['code'] or ''} {e['message']}".lower())]
    out = sorted(out, key=lambda e: e["ts"], reverse=True)
    return {"service_id": a["service_id"], "total_matched": len(out), "entries": out[: a["limit"]]}


def search_knowledge_base(w, a):
    out = []
    for k in w["kb"].values():
        if _matches(a["query"], k["title"], k["summary"], k["body"], " ".join(k["tags"]), " ".join(k["error_codes"])):
            out.append({"id": k["id"], "title": k["title"], "summary": k["summary"], "body": k["body"]})
    out.sort(key=lambda k: k["id"])
    return {"total": len(out), "articles": out[: a["limit"]]}


def get_incident(w, a):
    i = w["incidents"].get(a["incident_id"])
    if not i:
        raise ToolError("NOT_FOUND", f"no incident with id {a['incident_id']}", "incident_id")
    return {**i, "notes": list(i["notes"])}


ALLOWED = {"open": {"investigating", "mitigated", "resolved"}, "investigating": {"mitigated", "resolved"},
           "mitigated": {"investigating", "resolved"}, "resolved": set()}


def update_incident(w, a):
    i = w["incidents"].get(a["incident_id"])
    if not i:
        raise ToolError("NOT_FOUND", f"no incident with id {a['incident_id']}", "incident_id")
    fields = [k for k in ("status", "severity", "assignee", "note") if k in a]
    if not fields:
        raise ToolError("INVALID_ARGUMENT", "nothing to update: give status, severity, assignee or note")
    if "status" in a and a["status"] != i["status"]:
        if a["status"] not in ALLOWED[i["status"]]:
            raise ToolError("INVALID_TRANSITION", f"cannot move an incident from {i['status']} to {a['status']}",
                            "status")
        if a["status"] == "resolved" and not a.get("note", "").strip():
            raise ToolError("INVALID_ARGUMENT", "resolving an incident requires a note", "note")
        i["status"] = a["status"]
    for k in ("severity", "assignee"):
        if k in a:
            i[k] = a[k].lower() if k == "assignee" else a[k]
    if a.get("note", "").strip():
        i["notes"].append(a["note"].strip())
    return {"updated": True, "incident": {**i, "notes": list(i["notes"])}}


# ---------------------------------------------------------------- utility
def calculate(w, a):
    try:
        return {"expression": a["expression"], "result": safe_eval(a["expression"])}
    except MathError as e:
        raise ToolError("INVALID_ARGUMENT", f"cannot evaluate expression: {e}", "expression") from None


UNITS = {  # unit -> (dimension, factor to SI base) ; temperature handled separately
    "m": ("length", 1.0), "km": ("length", 1000.0), "cm": ("length", 0.01), "mm": ("length", 0.001),
    "mi": ("length", 1609.344), "ft": ("length", 0.3048), "in": ("length", 0.0254), "yd": ("length", 0.9144),
    "kg": ("mass", 1.0), "g": ("mass", 0.001), "lb": ("mass", 0.45359237), "oz": ("mass", 0.028349523125),
    "L": ("volume", 1.0), "mL": ("volume", 0.001), "gal": ("volume", 3.785411784), "fl_oz": ("volume", 0.0295735295625),
    "km/h": ("speed", 1 / 3.6), "mph": ("speed", 0.44704), "m/s": ("speed", 1.0), "kn": ("speed", 0.514444),
    "s": ("time", 1.0), "min": ("time", 60.0), "h": ("time", 3600.0), "day": ("time", 86400.0),
    "B": ("data", 1.0), "KB": ("data", 1e3), "MB": ("data", 1e6), "GB": ("data", 1e9), "TB": ("data", 1e12),
    "C": ("temperature", None), "F": ("temperature", None), "K": ("temperature", None),
}


def _temp(v, f, t):
    c = v if f == "C" else (v - 32) * 5 / 9 if f == "F" else v - 273.15
    return c if t == "C" else c * 9 / 5 + 32 if t == "F" else c + 273.15


def convert_units(w, a):
    f, t, v = a["from_unit"], a["to_unit"], a["value"]
    if UNITS[f][0] != UNITS[t][0]:
        raise ToolError("INVALID_ARGUMENT", f"cannot convert {UNITS[f][0]} ({f}) to {UNITS[t][0]} ({t})", "to_unit")
    if UNITS[f][0] == "temperature":
        r = _temp(v, f, t)
    else:
        r = v * UNITS[f][1] / UNITS[t][1]
    return {"value": v, "from_unit": f, "to_unit": t, "result": round(r, 4)}


def convert_timezone(w, a):
    dt = _dt(a["datetime"], "datetime")
    src = dt.replace(tzinfo=T.zone(a["from_timezone"]))
    out = src.astimezone(T.zone(a["to_timezone"]))
    return {"input": T.fmt(dt), "from_timezone": a["from_timezone"], "to_timezone": a["to_timezone"],
            "result": T.fmt(out), "result_utc_offset": T.utc_offset(out), "weekday": out.strftime("%A")}


def lookup_reference_data(w, a):
    table = w["reference"][a["table"]]
    if "key" not in a:
        return {"table": a["table"], "rows": table}
    key = a["key"].strip().lower()
    for k, v in table.items():
        if k.lower() == key:
            return {"table": a["table"], "key": k, "row": v}
    raise ToolError("NOT_FOUND", f"no row '{a['key']}' in table {a['table']}", "key")


# ---------------------------------------------------------------- registry
SVC = {"type": "string", "enum": SERVICE_IDS, "description": "Service identifier."}
TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("search_email", "personal",
         "Search the user's mailbox. Returns matching emails (id, sender, subject, date), newest first, without "
         "the body; use get_email for the full text. All query words must match.",
         _obj({"query": {"type": "string", "minLength": 1, "description": "Keywords to match in subject, body or sender name."},
               "sender": {"type": "string", "description": "Only emails from this address or sender name."},
               "after": {"type": "string", "pattern": DATE, "description": "Only emails on or after this date (YYYY-MM-DD)."},
               "before": {"type": "string", "pattern": DATE, "description": "Only emails on or before this date (YYYY-MM-DD)."},
               "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10,
                         "description": "Maximum results. Defaults to 10."}}, []),
         search_email, 1.0, 120),
    Tool("get_email", "personal", "Get the full content of one email by id.",
         _obj({"email_id": {"type": "string", "pattern": r"^em-\d{4}$", "description": "Email id, e.g. em-1234."}},
              ["email_id"]), get_email, 1.0, 80),
    Tool("search_calendar", "personal",
         "List the user's calendar events that start between two dates (inclusive, user's time zone).",
         _obj({"start_date": {"type": "string", "pattern": DATE, "description": "First day (YYYY-MM-DD)."},
               "end_date": {"type": "string", "pattern": DATE, "description": "Last day (YYYY-MM-DD), at most 31 days after start_date."},
               "query": {"type": "string", "description": "Optional keywords to match in the title or location."}},
              ["start_date", "end_date"]), search_calendar, 1.0, 100),
    Tool("create_calendar_event", "personal",
         "Create an event on the user's calendar.",
         _obj({"title": {"type": "string", "minLength": 1, "description": "Event title."},
               "start": {"type": "string", "pattern": DATETIME, "description": "Local start time, YYYY-MM-DDTHH:MM, in `timezone`."},
               "duration_minutes": {"type": "integer", "minimum": 5, "maximum": 480, "default": 30,
                                    "description": "Length in minutes. Defaults to 30."},
               "timezone": {"type": "string", "enum": T.TIMEZONES, "default": T.USER_TZ,
                            "description": f"IANA time zone of `start`. Defaults to the user's zone ({T.USER_TZ})."},
               "attendees": {"type": "array", "items": {"type": "string", "pattern": EMAIL}, "maxItems": 20,
                             "description": "Attendee email addresses. Optional."},
               "location": {"type": "string", "description": "Optional location."}},
              ["title", "start"]), create_calendar_event, 2.0, 250, read_only=False),
    Tool("search_notes", "personal", "Search the user's personal notes. Returns matching notes with their full text.",
         _obj({"query": {"type": "string", "minLength": 1, "description": "Keywords; all must match."},
               "tag": {"type": "string", "description": "Only notes with this tag."}}, ["query"]),
         search_notes, 1.0, 90),
    Tool("get_service_status", "enterprise", "Current health status of a service, with its open incidents.",
         _obj({"service_id": SVC}, ["service_id"]), get_service_status, 1.0, 100),
    Tool("query_metrics", "enterprise",
         "Aggregate a monitoring metric for a service over a recent time window (5-minute resolution). Expensive.",
         _obj({"service_id": SVC,
               "metric": {"type": "string", "enum": list(METRICS), "description": "Metric name."},
               "window_minutes": {"type": "integer", "minimum": 5, "maximum": 360, "default": 60,
                                  "description": "Look-back window in minutes, up to 360. Defaults to 60."},
               "aggregation": {"type": "string", "enum": list(AGG), "default": "avg",
                               "description": "avg, max, min, latest or sum over the window. Defaults to avg."}},
              ["service_id", "metric"]), query_metrics, 5.0, 900),
    Tool("query_logs", "enterprise",
         "Search a service's logs in a recent window, newest first. Returns the number of matching entries and "
         "up to `limit` of them. Expensive.",
         _obj({"service_id": SVC,
               "min_level": {"type": "string", "enum": list(LEVEL_RANK), "default": "ERROR",
                             "description": "Minimum level to include. Defaults to ERROR."},
               "window_minutes": {"type": "integer", "minimum": 5, "maximum": 360, "default": 60,
                                  "description": "Look-back window in minutes, up to 360. Defaults to 60."},
               "contains": {"type": "string", "description": "Only entries whose code or message contains this text."},
               "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20,
                         "description": "Maximum entries returned. Defaults to 20."}},
              ["service_id"]), query_logs, 3.0, 600),
    Tool("search_knowledge_base", "enterprise",
         "Search the company knowledge base (runbooks, policies, known issues). All query words must match.",
         _obj({"query": {"type": "string", "minLength": 1, "description": "Keywords or an error code."},
               "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5,
                         "description": "Maximum results. Defaults to 5."}}, ["query"]),
         search_knowledge_base, 2.0, 300),
    Tool("get_incident", "enterprise", "Get an incident record by id.",
         _obj({"incident_id": {"type": "string", "pattern": r"^INC-\d{4}$", "description": "Incident id, e.g. INC-1234."}},
              ["incident_id"]), get_incident, 1.0, 80),
    Tool("update_incident", "enterprise",
         "Update an incident: change status, severity or assignee, and/or append a note. Resolving requires a note.",
         _obj({"incident_id": {"type": "string", "pattern": r"^INC-\d{4}$", "description": "Incident id."},
               "status": {"type": "string", "enum": INCIDENT_STATUSES, "description": "New status."},
               "severity": {"type": "string", "enum": SEVERITIES, "description": "New severity."},
               "assignee": {"type": "string", "pattern": EMAIL, "description": "New assignee email."},
               "note": {"type": "string", "description": "Note to append."}}, ["incident_id"]),
         update_incident, 2.0, 250, read_only=False),
    Tool("calculate", "utility", "Evaluate an arithmetic expression (+ - * / // % **, parentheses, round, abs, min, max, sqrt, floor, ceil).",
         _obj({"expression": {"type": "string", "minLength": 1, "maxLength": 200, "description": "e.g. (1284.60 / 7) * 1.18"}},
              ["expression"]), calculate, 0.1, 5),
    Tool("convert_units", "utility", "Convert a value between units of the same dimension (length, mass, volume, speed, time, data, temperature).",
         _obj({"value": {"type": "number", "description": "Value to convert."},
               "from_unit": {"type": "string", "enum": list(UNITS), "description": "Unit of `value`."},
               "to_unit": {"type": "string", "enum": list(UNITS), "description": "Target unit."}},
              ["value", "from_unit", "to_unit"]), convert_units, 0.1, 5),
    Tool("convert_timezone", "utility", "Convert a local date-time from one IANA time zone to another (daylight saving aware).",
         _obj({"datetime": {"type": "string", "pattern": DATETIME, "description": "Local date-time, YYYY-MM-DDTHH:MM."},
               "from_timezone": {"type": "string", "enum": T.TIMEZONES, "description": "Zone of `datetime`."},
               "to_timezone": {"type": "string", "enum": T.TIMEZONES, "description": "Target zone."}},
              ["datetime", "from_timezone", "to_timezone"]), convert_timezone, 0.1, 5),
    Tool("lookup_reference_data", "utility",
         "Read a company reference table: offices (city, time zone, address), sla_targets (per service), "
         "cost_centers (per team) or currency_rates. Give `key` for one row, or omit it for the whole table.",
         _obj({"table": {"type": "string", "enum": ["offices", "sla_targets", "cost_centers", "currency_rates"],
                         "description": "Table name."},
               "key": {"type": "string", "description": "Row key, e.g. 'london', 'payments-api', 'platform', 'USD/EUR'."}},
              ["table"]), lookup_reference_data, 0.5, 50),
]}
TOOL_NAMES = list(TOOLS)


# ---------------------------------------------------------------- Phase 4-G additional tools
# Shown ONLY to tasks that list them in task["tools"] (P4-G evaluation sets); the default tool list of
# every earlier task stays the 15 tools above (TOOL_NAMES), so earlier prompts are byte-identical.
# They read the task-specific `world["p4g"]` tables injected by the P4-G generator.
def _p4g(w):
    return w.get("p4g") or {}


def get_shipment_status(w, a):
    s = _p4g(w).get("shipments", {}).get(a["tracking_number"].strip().upper())
    if not s:
        raise ToolError("NOT_FOUND", f"no shipment with tracking number {a['tracking_number']}", "tracking_number")
    return {"tracking_number": a["tracking_number"].strip().upper(), **s}


def get_on_call(w, a):
    r = _p4g(w).get("oncall", {}).get(a["team"])
    if not r:
        raise ToolError("NOT_FOUND", f"no on-call rota for team {a['team']}", "team")
    return {"team": a["team"], **r}


def get_public_holidays(w, a):
    rows = _p4g(w).get("holidays", {}).get(a["country"], {}).get(str(a["year"]))
    if rows is None:
        raise ToolError("NOT_FOUND", f"no holiday calendar for {a['country']} {a['year']}", "country")
    return {"country": a["country"], "year": a["year"], "holidays": rows}


def get_report_status(w, a):
    """Polling endpoint: a report becomes ready after `ready_after` status checks (identical repeated
    calls are legitimate here). The poll counter lives in the episode's own world copy."""
    p = _p4g(w)
    r = p.get("reports", {}).get(a["report_id"])
    if not r:
        raise ToolError("NOT_FOUND", f"no report with id {a['report_id']}", "report_id")
    polls = p.setdefault("_polls", {})
    polls[a["report_id"]] = polls.get(a["report_id"], 0) + 1
    if polls[a["report_id"]] < r["ready_after"]:
        return {"report_id": a["report_id"], "status": "running", "progress_pct": 100 * polls[a["report_id"]] // r["ready_after"],
                "message": "still generating; check again"}
    return {"report_id": a["report_id"], "status": "ready", "download_url": r["url"], "rows": r["rows"]}


COUNTRIES = ["US", "GB", "DE", "JP", "IN", "AU", "SG", "CA"]
EXTRA_TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("get_shipment_status", "personal", "Track a parcel by its carrier tracking number: carrier, status, last scan and estimated delivery date.",
         _obj({"tracking_number": {"type": "string", "minLength": 6, "maxLength": 20, "description": "Carrier tracking number."}},
              ["tracking_number"]), get_shipment_status, 1.0, 150),
    Tool("get_on_call", "enterprise", "Who is currently on call for an engineering team (primary and secondary, with email).",
         _obj({"team": {"type": "string", "enum": ["platform", "payments", "identity", "search", "fulfillment", "data"],
                        "description": "Team name."}}, ["team"]), get_on_call, 1.0, 100),
    Tool("get_public_holidays", "utility", "List the public holidays of a country in a given year (date and name).",
         _obj({"country": {"type": "string", "enum": COUNTRIES, "description": "ISO country code."},
               "year": {"type": "integer", "minimum": 2020, "maximum": 2030, "description": "Calendar year."}},
              ["country", "year"]), get_public_holidays, 0.5, 60),
    Tool("get_report_status", "enterprise", "Check the status of an asynchronously generated report. Returns 'running' until it is ready, then a download link.",
         _obj({"report_id": {"type": "string", "pattern": r"^RPT-\d{5}$", "description": "Report id, e.g. RPT-12345."}},
              ["report_id"]), get_report_status, 0.5, 200),
]}
ALL_TOOLS: dict[str, Tool] = {**TOOLS, **EXTRA_TOOLS}


# ---------------------------------------------------------------- Phase 4-H domain tools (see p4h_tools.py)
# Shown ONLY to tasks that list them; three disjoint domains (training / P4-H dev / P4-H confirm).
from .p4h_tools import build_tools as _p4h_build  # noqa: E402

P4H_TOOLS: dict[str, Tool] = _p4h_build(Tool, _obj)
ALL_TOOLS.update(P4H_TOOLS)
