"""Multi-index 200-day vote for the UPRO sleeve.

The live book gates UPRO with SPY's own 200-day average and a 2% band. The
2026-10-27 vote scores several windows of that same SPY series. This rule does
not rescore that vote. SPY, QQQ, IWM, and RSP each keep their own 200-day
hysteresis state, and the sleeve is on only when enough of those states are on.
QQQ, IWM, and RSP are votes, not holdings. The indexes, the window, the
quorums, and the bands below were fixed before this sample was scored. Do not
add a cell after seeing the result.

The value at t uses closes at t and earlier only. Before an index has a
200-day average its vote is off. A later session with no print keeps the
previous vote. Inside the band the previous vote is kept.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.data.base import DataError
from quantforge.strategies.trend import trend_state

# One step on one axis is a neighbor. Majority of four is 3. Unanimity is 4.
# The live book's 2% band sits between a zero band and a 4% band.
INDICES = ("SPY", "QQQ", "IWM", "RSP")
WINDOW = 200
QUORUMS = (3, 4)
BANDS = (0.0, 0.02, 0.04)
OFF_NAME = "cx_off"


def cells() -> list[tuple[int, float]]:
    return [(quorum, band) for quorum in QUORUMS for band in BANDS]


def _band_points(band: float) -> int:
    return int(round(float(band) * 100))


def _as_band(band: float) -> float:
    points = _band_points(band)
    for known in BANDS:
        if _band_points(known) == points:
            return float(known)
    raise ValueError(f"band must be one of {BANDS}")


def quorum_rule(quorum: int) -> str:
    found = int(quorum)
    if found == 3:
        return "majority"
    if found == 4:
        return "unanimity"
    raise ValueError(f"quorum must be one of {QUORUMS}")


def variant_name(quorum: int, band: float) -> str:
    found = int(quorum)
    if found not in QUORUMS:
        raise ValueError(f"quorum must be one of {QUORUMS}")
    width = _as_band(band)
    return f"zcx_k{found}_b{_band_points(width):02d}"


def parse_cell(name: str) -> tuple[int, float]:
    for quorum, band in cells():
        if variant_name(quorum, band) == name:
            return quorum, band
    raise ValueError(f"unknown consensus cell {name!r}")


def _clean_close(name: str, series: pd.Series) -> pd.Series:
    if not isinstance(series, pd.Series):
        raise ValueError(f"{name} closes must be a series")
    prices = series.astype(float).sort_index()
    if getattr(prices.index, "tz", None) is not None:
        prices = prices.copy()
        prices.index = prices.index.tz_convert("America/New_York").tz_localize(None)
        prices.index = pd.DatetimeIndex(prices.index).normalize()
    prices = prices[~prices.index.duplicated(keep="last")]
    values = prices.to_numpy(dtype=float)
    prices = prices[np.isfinite(values)]
    if prices.empty:
        raise ValueError(f"{name} has no finite closes")
    return prices


def index_votes(
    closes: dict[str, pd.Series],
    band: float,
    index: pd.Index,
    window: int = WINDOW,
) -> pd.DataFrame:
    """One hysteresis state per index, aligned to ``index``.

    A date before that index's average exists is False. A date the index did
    not print, after it has started, keeps the previous state. Nothing in the
    state uses a later close.
    """
    if float(band) < 0:
        raise ValueError("band must be non-negative")
    lookback = int(window)
    if lookback < 2:
        raise ValueError("window must be at least 2")
    book = pd.DatetimeIndex(pd.to_datetime(index))
    if getattr(book, "tz", None) is not None:
        book = book.tz_convert("America/New_York").tz_localize(None)
    book = pd.DatetimeIndex(book).normalize()
    if book.has_duplicates:
        raise ValueError("price index has duplicate sessions")
    missing = [name for name in INDICES if name not in closes]
    if missing:
        raise ValueError(f"missing closes for {', '.join(missing)}")
    columns = {}
    for name in INDICES:
        prices = _clean_close(name, closes[name])
        state = trend_state(prices, lookback, float(band), "daily")
        aligned = state.reindex(book).ffill().fillna(False)
        columns[name] = aligned.astype(bool)
    return pd.DataFrame(columns, index=book)


def consensus_state(
    closes: dict[str, pd.Series],
    band: float,
    min_votes: int,
    index: pd.Index,
    window: int = WINDOW,
) -> pd.Series:
    """True when at least ``min_votes`` indexes are in an uptrend."""
    votes = int(min_votes)
    if votes not in QUORUMS:
        raise ValueError(f"quorum must be one of {QUORUMS}")
    frame = index_votes(closes, float(band), index, window=window)
    on = frame.sum(axis=1) >= votes
    on.name = "consensus_on"
    return on.astype(bool)


def _kept_entry(iterations_path) -> dict | None:
    path = Path(iterations_path)
    if not path.exists():
        return None
    entries = json.loads(path.read_text())
    kept = [
        row for row in entries
        if row.get("kept") and row.get("status") == "tested" and row.get("overlay") == "index_consensus"
    ]
    if not kept:
        return None
    return kept[-1]


def has_kept_consensus(iterations_path) -> bool:
    return _kept_entry(iterations_path) is not None


def _selection(entry: dict, as_of) -> tuple[str | None, int | None, float | None]:
    chosen = None
    stamp = pd.Timestamp(as_of).tz_localize(None).normalize()
    for date, name in entry.get("walk_forward_picks") or []:
        if pd.Timestamp(date) <= stamp:
            chosen = name
    if chosen is None or chosen == OFF_NAME:
        return chosen, None, None
    for row in entry.get("variants") or []:
        if row.get("name") != chosen:
            continue
        quorum = row.get("quorum")
        band = row.get("band")
        if quorum is None or band is None:
            raise DataError(f"kept consensus rule {chosen} has no quorum or band")
        pair = (int(quorum), _as_band(band))
        if pair not in cells():
            raise DataError(f"kept consensus rule {chosen} is outside the grid")
        if variant_name(*pair) != chosen:
            raise DataError(f"kept consensus rule {chosen} does not match its parameters")
        return chosen, pair[0], pair[1]
    raise DataError(f"kept consensus rule has no parameters for {chosen}")


def kept_consensus(iterations_path, closes: dict[str, pd.Series], as_of=None):
    """Sleeve state for a kept multi-index vote, or ``(None, None)``.

    The parameters are the walk-forward pick in force on ``as_of``. Every
    close after ``as_of`` is dropped before the vote is built. A pick of the
    current 200-day book returns ``(None, None)``. A rejected iteration also
    returns ``(None, None)``.
    """
    entry = _kept_entry(iterations_path)
    if entry is None:
        return None, None
    if "SPY" not in closes:
        raise DataError("a kept consensus rule needs SPY closes")
    spy = _clean_close("SPY", closes["SPY"])
    stamp = spy.index[-1] if as_of is None else pd.Timestamp(as_of)
    if getattr(stamp, "tzinfo", None) is not None:
        stamp = stamp.tz_convert("America/New_York").tz_localize(None)
    stamp = pd.Timestamp(stamp).normalize()
    visible = {}
    for name in INDICES:
        if name not in closes:
            raise DataError(f"a kept consensus rule needs {name} closes")
        prices = _clean_close(name, closes[name]).loc[:stamp]
        if prices.empty:
            raise DataError(f"as_of is before the {name} history")
        visible[name] = prices
    if visible["SPY"].empty:
        raise DataError("as_of is before the price history")
    rule, quorum, band = _selection(entry, visible["SPY"].index[-1])
    if rule is None or quorum is None or band is None:
        return None, None
    frame = index_votes(visible, band, visible["SPY"].index)
    state = (frame.sum(axis=1) >= int(quorum)).astype(bool)
    state.name = "consensus_on"
    last = frame.iloc[-1]
    info = {
        "consensus_rule": rule,
        "consensus_quorum": int(quorum),
        "consensus_rule_name": quorum_rule(quorum),
        "consensus_band": float(band),
        "consensus_indices": list(INDICES),
        "consensus_window": WINDOW,
        "consensus_live": False,
        "consensus_on": bool(state.iloc[-1]),
        "consensus_votes": {name: bool(last[name]) for name in INDICES},
    }
    return state, info
