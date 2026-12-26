"""Paper 1 / N9 (D-092): rule-based functional relation between a gold tool and a similar distractor (CPU, deterministic).

relation(gold, distractor) -> (tag, detail). Tags (first match wins; `functional` tags are usable hard negatives):
  equivalent             same operation class, same entity tokens, no scope / time / aggregation marker difference,
                         or near-identical descriptions -> NEVER used as a negative (excluded)
  read_vs_write          one reads (get / search / list), the other writes (create / update / delete / send)
  create_vs_modify       create vs update / delete
  search_vs_retrieval    search / list vs get-by-key
  current_vs_historical  different time scope (current / historical / future markers)
  individual_vs_aggregate exactly one side is an aggregate (stats, summary, list, count, top, ...)
  same_entity_diff_op    shared entity (Jaccard >= 0.5), different operation class
  scope_prerequisite     same operation and entity, different scope / prerequisite marker (user, account, admin, id, ...)
  same_op_diff_entity    same operation class, different entity (entity Jaccard < 0.5)
  different_op_and_entity both the operation class and the entity differ
  unclassified           none of the above detected (possible functional equivalence) -> flagged, never silently relabelled
The rules are lexical heuristics over tool names and descriptions; they are an automated proxy, not human validation.
"""
from __future__ import annotations

import re

OPS = {
    "read": "get fetch retrieve read show view lookup obtain load download info detail details describe check display "
            "return access extract",
    "search": "search find query discover browse explore match filter scan autocomplete suggest locate",
    "list": "list enumerate",
    "create": "create add new insert register make generate build upload submit book schedule open start initiate",
    "update": "update edit modify change set patch rename replace adjust move toggle enable disable assign upgrade",
    "delete": "delete remove cancel drop clear close unsubscribe revoke erase terminate stop",
    "send": "send notify email message share publish forward reply post broadcast",
    "compute": "calculate compute convert estimate analyze analyse predict sum translate format validate verify detect "
               "classify evaluate solve measure compare score",
}
OP_OF = {w: c for c, ws in OPS.items() for w in ws.split()}
READS, WRITES = {"read", "search", "list"}, {"create", "update", "delete", "send"}
TIME = {"current": "current latest live realtime now today recent instant",
        "historical": "historical history past archive archived previous old timeseries series yesterday",
        "future": "forecast upcoming future predicted tomorrow"}
TIME_OF = {w: c for c, ws in TIME.items() for w in ws.split()}
AGG = set("stats statistics summary summaries aggregate aggregated count counts total totals average avg top ranking rankings "
          "leaderboard overview trends trending all bulk batch list lists multiple many".split())
SCOPE = set("user users account accounts admin my global public private team org organization company auth token login "
            "session premium id ids key keys by owner personal".split())
STOP = set("a an the of to in on for and or is are be with from at as it this that api data using based given specified "
           "specific provided information details detail".split())
FUNCTIONAL = ("read_vs_write", "create_vs_modify", "search_vs_retrieval", "current_vs_historical", "individual_vs_aggregate",
              "same_entity_diff_op", "scope_prerequisite", "same_op_diff_entity",
              "different_op_and_entity")


def words(s: str) -> list[str]:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s or "")
    return re.findall(r"[a-z0-9]+", s.lower())


def stem(w: str) -> str:
    for suf in ("ies", "es", "s", "ing", "ed"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def op_class(name: str, desc: str):
    for w in words(name):
        if w in OP_OF:
            return OP_OF[w]
        if stem(w) in OP_OF:
            return OP_OF[stem(w)]
    dw = words(desc)[:3]
    for w in dw:
        s = stem(w)
        if w in OP_OF or s in OP_OF:
            return OP_OF.get(w, OP_OF.get(s))
    return None


def profile(name: str, desc: str) -> dict:
    nw = words(name)
    dw = words(desc)
    allw = set(nw) | set(dw[:12])
    ent = {stem(w) for w in nw if w not in OP_OF and stem(w) not in OP_OF and w not in TIME_OF and w not in AGG
           and w not in SCOPE and w not in STOP and not w.isdigit()}
    return {"op": op_class(name, desc), "ent": frozenset(ent),
            "time": frozenset(TIME_OF[w] for w in allw if w in TIME_OF),
            "agg": bool(set(nw) & AGG) or bool({stem(w) for w in nw} & AGG),
            "scope": frozenset(w for w in nw if w in SCOPE),
            "dtok": frozenset(stem(w) for w in dw if w not in STOP)}


def _j(a, b):
    return len(a & b) / max(1, len(a | b))


def relation(g: dict, d: dict) -> tuple[str, dict]:
    """g, d: {"name", "description"} (or precomputed profiles under key "_p")"""
    pg = g.get("_p") or profile(g["name"], g["description"])
    pd = d.get("_p") or profile(d["name"], d["description"])
    ej, dj = _j(pg["ent"], pd["ent"]), _j(pg["dtok"], pd["dtok"])
    og, od = pg["op"], pd["op"]
    det = {"op": [og, od], "entity_jaccard": round(ej, 3), "desc_jaccard": round(dj, 3)}
    same_markers = pg["time"] == pd["time"] and pg["agg"] == pd["agg"] and pg["scope"] == pd["scope"]
    if (og == od and pg["ent"] == pd["ent"] and same_markers) or (dj >= 0.6 and og == od and same_markers):
        return "equivalent", det
    if og and od and og != od:
        if (og in READS and od in WRITES) or (od in READS and og in WRITES):
            return "read_vs_write", det
        if {og, od} <= {"create", "update", "delete"} and "create" in (og, od):
            return "create_vs_modify", det
        if {og, od} in ({"search", "read"}, {"list", "read"}):
            return "search_vs_retrieval", det
    if pg["time"] != pd["time"] and (pg["time"] or pd["time"]):
        return "current_vs_historical", det
    if pg["agg"] != pd["agg"] and ej >= 0.34:
        return "individual_vs_aggregate", det
    if og != od and ej >= 0.5:
        return "same_entity_diff_op", det
    if og == od and ej >= 0.5 and pg["scope"] != pd["scope"]:
        return "scope_prerequisite", det
    if og == od and ej < 0.5:
        return "same_op_diff_entity", det
    if og and od and og != od:
        return "different_op_and_entity", det
    return "unclassified", det
