"""Deterministic synthetic world (fixtures) for the Phase 3 environment.

`build_world(seed)` returns plain JSON-serializable dicts. Every name, address and record is
synthetic: people use reserved example domains (RFC 2606), services and incidents are invented.
Task generators add task-specific records through `apply_injections`, and the environment
rebuilds `build_world(seed)` + injections on every reset, so no state is shared between
episodes. `world_hash` lets a task file pin the exact world it was generated against.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
from datetime import timedelta

from . import timeutil as T

USER = {"name": "Alex Morgan", "email": "alex.morgan@example.com", "timezone": T.USER_TZ}

FIRST = ["Dana", "Priya", "Jordan", "Mateo", "Aisha", "Kenji", "Lena", "Omar", "Sofia", "Tomas",
         "Grace", "Ravi", "Nadia", "Elliot", "Mei", "Felix", "Imani", "Lucas", "Hana", "Victor"]
LAST = ["Whitfield", "Raman", "Okafor", "Lindqvist", "Castillo", "Moreau", "Tanaka", "Hughes",
        "Petrova", "Ndiaye", "Brennan", "Sato", "Alvarez", "Kowalski", "Haddad", "Fischer"]
DOMAINS = ["example.com", "example.org", "example.net"]

SERVICES = [("payments-api", "Payments API", "payments"), ("checkout-api", "Checkout API", "checkout"),
            ("auth-service", "Auth Service", "auth"), ("search-api", "Search API", "search"),
            ("inventory-svc", "Inventory Service", "inventory"),
            ("notifications-svc", "Notifications Service", "notifications"),
            ("billing-worker", "Billing Worker", "billing"), ("reporting-db", "Reporting DB", "reporting")]
SERVICE_IDS = [s[0] for s in SERVICES]
SERVICE_NAME = {s[0]: s[1] for s in SERVICES}
METRICS = {"latency_p95_ms": "ms", "error_rate_pct": "%", "requests_per_min": "req/min", "cpu_pct": "%"}
METRIC_BASE = {"latency_p95_ms": (120, 600), "error_rate_pct": (0.2, 4.0),
               "requests_per_min": (300, 5000), "cpu_pct": (15, 85)}
LOG_CODES = {"E-TIMEOUT-504": "upstream request timed out after 30s",
             "E-DB-CONN": "database connection pool exhausted",
             "E-AUTH-401": "token validation failed: signature expired",
             "E-RATE-429": "rate limit exceeded for client",
             "E-DISK-FULL": "write failed: no space left on device",
             "E-DNS-FAIL": "could not resolve upstream host",
             "E-TLS-HANDSHAKE": "TLS handshake failed with upstream",
             "E-QUEUE-LAG": "consumer lag exceeded threshold"}
STATUSES = ["healthy", "degraded", "down"]
INCIDENT_STATUSES = ["open", "investigating", "mitigated", "resolved"]
SEVERITIES = ["SEV1", "SEV2", "SEV3", "SEV4"]
TEAMS = ["platform", "payments", "identity", "search", "fulfillment", "data"]

OFFICES = {"new york": {"city": "New York", "timezone": "America/New_York", "address": "200 Example Ave, Floor 12"},
           "london": {"city": "London", "timezone": "Europe/London", "address": "14 Sample Street"},
           "berlin": {"city": "Berlin", "timezone": "Europe/Berlin", "address": "Beispielweg 3"},
           "tokyo": {"city": "Tokyo", "timezone": "Asia/Tokyo", "address": "2-1 Rei-cho, Minato"},
           "singapore": {"city": "Singapore", "timezone": "Asia/Singapore", "address": "8 Demo Road #09-01"},
           "sydney": {"city": "Sydney", "timezone": "Australia/Sydney", "address": "55 Placeholder Pde"},
           "bangalore": {"city": "Bengaluru", "timezone": "Asia/Kolkata", "address": "7 Sample Layout"},
           "denver": {"city": "Denver", "timezone": "America/Denver", "address": "1600 Mock Blvd"}}
CURRENCY = {"USD/EUR": 0.9213, "USD/GBP": 0.7864, "USD/JPY": 148.62, "EUR/USD": 1.0854,
            "GBP/USD": 1.2716, "USD/CAD": 1.3541}
NOTE_TOPICS = ["offsite", "quarterly planning", "hiring", "reading list", "vendor review", "gym schedule",
               "trip packing", "budget"]


def _person(rng: random.Random, used: set) -> dict:
    while True:
        f, l = rng.choice(FIRST), rng.choice(LAST)
        if (f, l) not in used:
            used.add((f, l))
            return {"name": f"{f} {l}", "email": f"{f.lower()}.{l.lower()}@{rng.choice(DOMAINS)}"}


def _ts(minutes_ago: int) -> str:
    """UTC timestamp `minutes_ago` before the fixed clock."""
    return (T.now_utc() - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%MZ")


def _local(days: int, hour: int, minute: int = 0) -> str:
    return T.fmt(T.today().replace(hour=hour, minute=minute) + timedelta(days=days))


def build_world(seed: int) -> dict:
    rng = random.Random(f"world:{seed}")
    used: set = set()
    contacts = [_person(rng, used) for _ in range(12)]
    w: dict = {"seed": seed, "user": dict(USER), "now": T.NOW_LOCAL, "contacts": contacts,
               "emails": {}, "calendar": {}, "notes": {}, "services": {}, "metrics": {}, "logs": {},
               "kb": {}, "incidents": {}, "reference": {}, "counters": {"event": 9000}}
    # generic emails (team updates, newsletters): deliberately no invoices, contracts or shipments,
    # which are injected only by the tasks that need them
    subjects = ["Team sync notes", "Weekly newsletter", "Lunch on Friday?", "Re: onboarding docs",
                "Conference recap", "Parking garage closure", "Benefits enrollment reminder",
                "Re: design review feedback", "Office plants", "Quarterly all-hands agenda"]
    for i, subj in enumerate(rng.sample(subjects, 8)):
        p = rng.choice(contacts)
        eid = f"em-{1000 + i:04d}"
        w["emails"][eid] = {"id": eid, "from": p["email"], "from_name": p["name"], "to": USER["email"],
                            "subject": subj, "date": _local(-rng.randint(1, 20), rng.randint(8, 17)),
                            "body": f"Hi Alex, quick note about {subj.lower()}. Thanks, {p['name'].split()[0]}",
                            "labels": ["inbox"]}
    titles = ["1:1 with manager", "Sprint planning", "Dentist", "Coffee chat", "Architecture review",
              "Yoga class", "Customer call", "Interview loop"]
    for i, t in enumerate(rng.sample(titles, 6)):
        d, h = rng.randint(1, 12), rng.randint(9, 16)
        eid = f"ev-{1000 + i:04d}"
        w["calendar"][eid] = {"id": eid, "title": t, "start": _local(d, h), "end": _local(d, h, 45),
                              "timezone": T.USER_TZ, "attendees": [rng.choice(contacts)["email"]],
                              "location": rng.choice(["Room 4B", "Video call", "Cafe", ""])}
    for i, topic in enumerate(rng.sample(NOTE_TOPICS, 5)):
        nid = f"nt-{100 + i:03d}"
        w["notes"][nid] = {"id": nid, "title": topic.title(), "body": f"Scratch notes on {topic}.",
                           "tags": [topic.split()[0]], "updated": _local(-rng.randint(1, 30), 12)}
    for sid, name, _ in SERVICES:
        w["services"][sid] = {"service_id": sid, "name": name,
                              "status": rng.choices(STATUSES, [0.7, 0.2, 0.1])[0],
                              "region": rng.choice(["us-east-1", "us-west-2", "eu-west-1"]),
                              "owner_team": rng.choice(TEAMS), "updated_at": _ts(rng.randint(1, 30))}
        w["metrics"][sid] = {}
        for m, (lo, hi) in METRIC_BASE.items():
            base = rng.uniform(lo, hi)
            pts = []
            for k in range(72):  # 5-minute points covering the last 6 hours, newest last
                v = base * (1 + rng.uniform(-0.25, 0.25))
                pts.append([_ts(5 * (71 - k)), round(v, 1)])
            w["metrics"][sid][m] = pts
        logs = []
        for _ in range(30):
            lvl = rng.choices(["INFO", "WARN", "ERROR", "DEBUG"], [0.5, 0.2, 0.2, 0.1])[0]
            code = rng.choice(list(LOG_CODES)) if lvl in ("WARN", "ERROR") else None
            logs.append({"ts": _ts(rng.randint(1, 359)), "level": lvl, "code": code,
                         "message": LOG_CODES[code] if code else "request completed"})
        w["logs"][sid] = sorted(logs, key=lambda e: e["ts"])
    kb_titles = ["How to rotate API keys", "VPN setup guide", "Expense policy", "On-call handbook",
                 "Release checklist", "Laptop refresh program"]
    for i, t in enumerate(kb_titles):
        kid = f"KB-{1100 + i}"
        w["kb"][kid] = {"id": kid, "title": t, "summary": f"Internal article: {t.lower()}.",
                        "body": f"{t}. See the steps in this article.", "tags": [t.split()[-1].lower()],
                        "error_codes": []}
    for i in range(4):
        iid = f"INC-{1000 + rng.randint(0, 899):04d}"
        while iid in w["incidents"]:
            iid = f"INC-{1000 + rng.randint(0, 899):04d}"
        sid = rng.choice(SERVICE_IDS)
        w["incidents"][iid] = {"id": iid, "service_id": sid, "title": f"{SERVICE_NAME[sid]} elevated errors",
                               "status": rng.choice(INCIDENT_STATUSES[:3]), "severity": rng.choice(SEVERITIES),
                               "assignee": rng.choice(contacts)["email"], "opened_at": _ts(rng.randint(60, 2000)),
                               "notes": []}
    w["reference"] = {
        "offices": copy.deepcopy(OFFICES),
        "sla_targets": {sid: {"availability_pct": rng.choice([99.9, 99.95, 99.99]),
                              "latency_p95_ms_max": rng.choice([250, 300, 400, 500]),
                              "error_rate_pct_max": rng.choice([1.0, 2.0, 2.5])} for sid in SERVICE_IDS},
        "cost_centers": {t: f"CC-{4100 + 7 * i}" for i, t in enumerate(TEAMS)},
        "currency_rates": dict(CURRENCY),
    }
    return w


MUTABLE_KEYS = ("calendar", "incidents", "counters")


def apply_injections(world: dict, inj: dict) -> dict:
    """Add/override records. `inj` keys mirror world keys; dict-valued collections are merged
    by id, `services` entries are merged field-wise, `logs` lists are appended (and re-sorted),
    `metrics` entries replace whole series, `reference` tables are merged by key."""
    for coll in ("emails", "calendar", "notes", "kb", "incidents"):
        for rec in inj.get(coll, []):
            world[coll][rec["id"]] = copy.deepcopy(rec)
    for coll in ("emails", "calendar", "notes", "kb", "incidents"):
        for rid in inj.get(f"remove_{coll}", []):
            world[coll].pop(rid, None)
    for sid, fields in inj.get("services", {}).items():
        world["services"][sid].update(fields)
    for sid, entries in inj.get("logs", {}).items():
        world["logs"][sid] = sorted(world["logs"][sid] + copy.deepcopy(entries), key=lambda e: e["ts"])
    for sid, logs in inj.get("replace_logs", {}).items():
        world["logs"][sid] = sorted(copy.deepcopy(logs), key=lambda e: e["ts"])
    for sid, ms in inj.get("metrics", {}).items():
        for m, pts in ms.items():
            world["metrics"][sid][m] = copy.deepcopy(pts)
    for table, rows in inj.get("reference", {}).items():
        world["reference"][table].update(copy.deepcopy(rows))
    if "p4g" in inj:  # Phase 4-G tool tables (absent from every earlier task, so their worlds are unchanged)
        world["p4g"] = copy.deepcopy(inj["p4g"])
    if "p4h" in inj:  # Phase 4-H domain fixtures (absent from every earlier task)
        world["p4h"] = copy.deepcopy(inj["p4h"])
    return world


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def world_hash(world: dict) -> str:
    return hashlib.sha256(canonical(world).encode()).hexdigest()


def mutable_hash(world: dict) -> str:
    return hashlib.sha256(canonical({k: world[k] for k in MUTABLE_KEYS}).encode()).hexdigest()
