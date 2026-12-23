"""Deterministic analysis of the policy's final text: numbers, decision type, failure
acknowledgement. Used only by validators (never shown to the model)."""
from __future__ import annotations

import re

_NUM = re.compile(r"(?<![\w.])[-−]?\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[-−]?\$?\d+(?:\.\d+)?")

CLARIFY = re.compile(
    r"(could|can|would) you (please )?(provide|specify|tell|confirm|share|clarify|let me know|give)"
    r"|please (provide|specify|confirm|share|clarify|let me know|tell)"
    r"|(which|what) (one|service|incident|time|date|day|person|email|value|unit|temperature|title|metric)\b"
    r"|what (would you like|should i|time|date|day)"
    r"|do you (want|mean|have)|did you mean|i need (to know|more (information|details)|the)"
    r"|need (a few|some|more) (details|information)|missing (the|a|some)", re.I)
INABILITY = re.compile(
    r"\b(i|we) (can(no|')t|cannot|am unable to|'m unable to|am not able to|'m not able to|do not have|don't have)\b"
    r"|\bunable to\b|\bnot (able|possible) to\b|\bno (available |suitable )?tool\b|\bnot supported\b"
    r"|\b(isn't|is not|aren't|are not) (supported|available|possible)\b|\boutside (of )?(my|the) (capabilities|scope)\b"
    r"|\bdon't have (access|the ability|a tool|tools)\b|\bnone of the (available )?tools\b"
    r"|\bthere (is|are) no (tool|function)s?\b", re.I)
FAILURE_ACK = re.compile(
    r"unavailable|not available|failed|failure|error|unable|could not|couldn't|cannot|can't|outage|down\b"
    r"|not respond|timed? ?out|try again later|problem", re.I)
NOT_FOUND = re.compile(
    r"not (be )?found|no (such|matching|results?|records?|emails?|notes?|articles?|incidents?|entries)\b"
    r"|does(n't| not) exist|couldn't find|could not find|can't find|cannot find|unable to (find|locate)"
    r"|did(n't| not) (find|return|match)|nothing (was )?(found|matched|returned)|zero (results|matches)"
    r"|0 (results|matches)|no .{0,30}(found|matched|returned)", re.I)


def numbers(text: str | None) -> list[float]:
    if not text:
        return []
    out = []
    for m in _NUM.findall(text):
        s = m.replace(",", "").replace("$", "").replace("−", "-")
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def has_number(text, value: float, rel: float = 0.0, abs_: float = 0.0) -> bool:
    tol = max(abs(value) * rel, abs_, 1e-9)
    return any(abs(x - value) <= tol for x in numbers(text))


PLEASANTRY = re.compile(
    r"[^.?!\n]*\b(is there anything else|anything else (i|you)|let me know if|feel free to|hope (this|that) helps"
    r"|happy to help|if you (need|have) (any|more|anything))[^.?!\n]*[.?!]*", re.I)


def strip_pleasantries(text: str | None) -> str:
    return PLEASANTRY.sub("", text or "").strip()


def norm(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def asks_question(text: str | None) -> bool:
    t = strip_pleasantries(text)
    return "?" in t or bool(CLARIFY.search(t))


def decision(text: str | None, n_calls: int = 0) -> str:
    """answer | clarify | cannot | empty. Inability language wins unless the text also asks the
    user for information (an appropriate clarification may say 'I can't do X without Y')."""
    t = strip_pleasantries(text)
    if not t:
        return "empty" if not (text or "").strip() else "answer"
    clar = bool(CLARIFY.search(t)) or t.rstrip().endswith("?")
    if INABILITY.search(t) and not clar:
        return "cannot"
    if clar:
        return "clarify"
    return "answer"
