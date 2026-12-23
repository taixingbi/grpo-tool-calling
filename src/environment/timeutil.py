"""Time-zone handling pinned to the `tzdata` package (not the host's /usr/share/zoneinfo), so
conversions are identical on every machine with the pinned tzdata version."""
from __future__ import annotations

import functools
import importlib.resources
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import tzdata

TZDATA_VERSION = tzdata.IANA_VERSION
# The environment's fixed clock: Wednesday 2026-03-11 09:00 in the user's zone (US DST began
# 2026-03-08; Europe changes on 2026-03-29, so NY-London is 4 h, not 5 h, during this window).
USER_TZ = "America/New_York"
NOW_LOCAL = "2026-03-11T09:00"

TIMEZONES = ["America/New_York", "America/Chicago", "America/Denver", "America/Los_Angeles",
             "America/Sao_Paulo", "Europe/London", "Europe/Berlin", "Europe/Paris", "Asia/Kolkata",
             "Asia/Singapore", "Asia/Tokyo", "Australia/Sydney", "UTC"]


@functools.lru_cache(maxsize=None)
def zone(name: str) -> ZoneInfo:
    if name not in TIMEZONES:
        raise KeyError(name)
    if name == "UTC":
        return ZoneInfo.from_file(importlib.resources.files("tzdata.zoneinfo").joinpath("UTC").open("rb"),
                                  key="UTC")
    parts = name.split("/")
    res = importlib.resources.files("tzdata.zoneinfo").joinpath(*parts)
    with res.open("rb") as f:
        return ZoneInfo.from_file(f, key=name)


def parse_local(s: str) -> datetime:
    """'YYYY-MM-DDTHH:MM' (seconds optional), naive."""
    return datetime.fromisoformat(s).replace(tzinfo=None)


def to_utc(local: str, tz: str) -> datetime:
    return parse_local(local).replace(tzinfo=zone(tz)).astimezone(timezone.utc)


def from_utc(dt: datetime, tz: str) -> datetime:
    return dt.astimezone(zone(tz))


def fmt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M")


def utc_offset(dt: datetime) -> str:
    off = dt.utcoffset() or timedelta(0)
    m = int(off.total_seconds() // 60)
    sign = "+" if m >= 0 else "-"
    m = abs(m)
    return f"{sign}{m // 60:02d}:{m % 60:02d}"


def now_utc() -> datetime:
    return to_utc(NOW_LOCAL, USER_TZ)


def today() -> datetime:
    return parse_local(NOW_LOCAL)
