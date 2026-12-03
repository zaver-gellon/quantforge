"""Move the UPRO sleeve to SSO or SPY on a scheduled FOMC or CPI day.

The dates are the advance calendar in ``studies/spy_upro_trend/macro_calendar.json``.
A session is an event only when that calendar names it. The decision at the
close of t is filled at the next open, so the flag at t is true when the next
session is an event. Nothing in the flag uses a price.

The event sets and the vehicles were fixed before this sample was scored.
Do not add a cell after seeing the result. The live book, which never moves
the sleeve off UPRO because of a calendar date, is not a cell.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from quantforge.calendar import next_nyse_session
from quantforge.data.base import DataError

# One step on either axis is a neighbor. ``both`` sits between the two
# single-event sets. SSO is a step down from 3x; SPY is the next step down.
EVENTS = ("fomc", "both", "cpi")
VEHICLES = ("SSO", "SPY")
OFF_NAME = "ev_off"
_CALENDAR = Path(__file__).resolve().parents[3] / "studies" / "spy_upro_trend" / "macro_calendar.json"


def cells() -> list[tuple[str, str]]:
    return [(event, vehicle) for event in EVENTS for vehicle in VEHICLES]


def variant_name(event: str, vehicle: str) -> str:
    if event not in EVENTS:
        raise ValueError(f"unknown event set {event!r}")
    if vehicle not in VEHICLES:
        raise ValueError(f"unknown sleeve vehicle {vehicle!r}")
    return f"zev_{event}_{vehicle.lower()}"


def parse_cell(name: str) -> tuple[str, str]:
    for event, vehicle in cells():
        if variant_name(event, vehicle) == name:
            return event, vehicle
    raise ValueError(f"unknown event-day cell {name!r}")


def load_calendar(path=None) -> dict:
    calendar_path = _CALENDAR if path is None else Path(path)
    if not calendar_path.exists():
        raise DataError(f"no macro calendar at {calendar_path}")
    payload = json.loads(calendar_path.read_text())
    for key in ("fomc", "cpi"):
        dates = (payload.get(key) or {}).get("dates")
        if not isinstance(dates, list) or not dates:
            raise DataError(f"macro calendar is missing {key} dates")
    return payload


def _stamps(dates) -> set[pd.Timestamp]:
    found = set()
    for value in dates:
        stamp = pd.Timestamp(value)
        if getattr(stamp, "tzinfo", None) is not None:
            stamp = stamp.tz_convert("America/New_York").tz_localize(None)
        found.add(pd.Timestamp(stamp).normalize())
    return found


def dates_for(calendar: dict, event: str) -> set[pd.Timestamp]:
    """Scheduled dates for one event set. ``both`` is the union."""
    if event not in EVENTS:
        raise ValueError(f"unknown event set {event!r}")
    fomc = _stamps(calendar["fomc"]["dates"])
    cpi = _stamps(calendar["cpi"]["dates"])
    if event == "fomc":
        return fomc
    if event == "cpi":
        return cpi
    return fomc | cpi


def decision_derisk(index: pd.Index, event_dates) -> pd.Series:
    """True when the weight set at this close is for an event session.

    The flag at t uses the next session and the calendar only. For every
    close but the last, the next session is the next timestamp in ``index``.
    The last close uses the next NYSE session, which is the session the
    signal is for. A calendar date that is not a session does not bind.
    """
    calendar = _stamps(event_dates)
    stamps = pd.DatetimeIndex(pd.to_datetime(index)).tz_localize(None).normalize()
    if stamps.has_duplicates:
        raise ValueError("price index has duplicate sessions")
    flags = []
    for i, stamp in enumerate(stamps):
        if i + 1 < len(stamps):
            nxt = stamps[i + 1]
        else:
            nxt = next_nyse_session(stamp)
        flags.append(bool(nxt in calendar))
    return pd.Series(flags, index=pd.DatetimeIndex(index), name="event_derisk")


def _kept_entry(iterations_path) -> dict | None:
    path = Path(iterations_path)
    if not path.exists():
        return None
    entries = json.loads(path.read_text())
    kept = [
        row for row in entries
        if row.get("kept") and row.get("status") == "tested" and row.get("overlay") == "event_day"
    ]
    if not kept:
        return None
    return kept[-1]


def has_kept_event_day(iterations_path) -> bool:
    return _kept_entry(iterations_path) is not None


def _params(entry: dict, name: str | None) -> tuple[str, str] | None:
    if name is None or name == OFF_NAME:
        return None
    for row in entry.get("variants") or []:
        if row.get("name") != name:
            continue
        event = row.get("event")
        vehicle = row.get("vehicle")
        if event is None or vehicle is None:
            raise DataError(f"kept event-day rule {name} has no parameters")
        pair = (str(event), str(vehicle))
        if pair not in cells():
            raise DataError(f"kept event-day rule {name} is outside the grid")
        if variant_name(*pair) != name:
            raise DataError(f"kept event-day rule {name} does not match its parameters")
        return pair
    raise DataError(f"kept event-day rule has no parameters for {name}")


def _selection(entry: dict, as_of) -> str | None:
    chosen = None
    stamp = pd.Timestamp(as_of).tz_localize(None).normalize()
    for date, name in entry.get("walk_forward_picks") or []:
        if pd.Timestamp(date) <= stamp:
            chosen = name
    return chosen


def kept_event_day(iterations_path, close: pd.Series, as_of=None, calendar=None):
    """Derisk flag for a kept event-day rule, or ``(None, None)``.

    True means the UPRO sleeve is replaced for the next session. A rejected
    iteration, and a pick of the current book, return ``(None, None)``.
    Sessions after ``as_of`` are not used.
    """
    entry = _kept_entry(iterations_path)
    if entry is None:
        return None, None
    prices = close.dropna().astype(float).sort_index()
    if prices.empty:
        raise DataError("no closes for the event-day rule")
    stamp = prices.index[-1] if as_of is None else pd.Timestamp(as_of)
    if getattr(stamp, "tzinfo", None) is not None:
        stamp = stamp.tz_convert("America/New_York").tz_localize(None)
    stamp = pd.Timestamp(stamp).normalize()
    visible = prices.loc[:stamp]
    if visible.empty:
        raise DataError("as_of is before the price history")
    chosen = _selection(entry, visible.index[-1])
    pair = _params(entry, chosen)
    if pair is None:
        return None, None
    loaded = calendar if calendar is not None else load_calendar()
    flag = decision_derisk(visible.index, dates_for(loaded, pair[0]))
    info = {
        "event_rule": variant_name(*pair),
        "event_set": pair[0],
        "event_vehicle": pair[1],
        "event_live": False,
        "event_on": bool(flag.iloc[-1]),
    }
    return flag, info
