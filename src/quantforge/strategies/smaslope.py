"""Step the on-trend UPRO sleeve to SPY when the 200-day average is not rising.

The live band asks only where the close sits relative to the 200-day average.
It stays long the 3x sleeve while that average is flat or falling, until the
close travels through the lower band. This gate keeps the sleeve in UPRO only
when the same average is strictly above its value a fixed number of sessions
earlier. Otherwise the sleeve is SPY. The comparison at t uses the average
through t and the average through t minus the lookback, and nothing later.
A missing comparison is not a rise.

While the 200-day 2% band is on and the average is not rising, the sleeve's
UPRO share is 0 and the rest of the sleeve is SPY. The share is 1 otherwise,
including while the band is off. The floor is 0 and is not a searched axis.

The lookbacks were fixed before this sample was scored. Do not add a cell
after seeing the result. The current book, which keeps the share at 1
whenever the band is on, is not a cell. It is already counted. Every slope
cell is a new trial.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.data.base import DataError
from quantforge.strategies.trend import trend_state

# One step on the only axis is a neighbor. Twenty sessions is about a month,
# forty about two months, and sixty about a quarter. The sleeve goes to SPY,
# not to a partial UPRO weight.
LOOKBACKS = (20, 40, 60)
FLOOR = 0.0
WINDOW = 200
BAND = 0.02
OFF_NAME = "sl_off"


def cells() -> list[tuple[int]]:
    return [(int(lookback),) for lookback in LOOKBACKS]


def variant_name(lookback: int) -> str:
    span = int(lookback)
    if span not in LOOKBACKS:
        raise ValueError(f"unknown SMA slope lookback {lookback!r}")
    return f"zsl_n{span:03d}"


def parse_cell(name: str) -> tuple[int]:
    for (lookback,) in cells():
        if variant_name(lookback) == name:
            return (int(lookback),)
    raise ValueError(f"unknown SMA slope cell {name!r}")


def _check_lookback(lookback: int) -> int:
    span = int(lookback)
    if span not in LOOKBACKS:
        raise ValueError(f"unknown SMA slope lookback {lookback!r}")
    return span


def rising_state(close: pd.Series, lookback: int) -> pd.Series:
    """True when the 200-day average is strictly above its value ``lookback`` sessions earlier.

    The value at t uses closes through t only. Before both averages exist the
    state is false. An equal average is not rising.
    """
    span = _check_lookback(lookback)
    prices = close.astype(float).sort_index()
    values = prices.to_numpy(dtype=float)
    if len(values) and (not np.isfinite(values).all() or np.any(values <= 0.0)):
        raise ValueError("closes must be finite and positive")
    average = prices.rolling(WINDOW, min_periods=WINDOW).mean()
    earlier = average.shift(span)
    rising = (average > earlier) & average.notna() & earlier.notna()
    return rising.fillna(False).astype(bool).rename("sma_rising")


def slope_share(close: pd.Series, trend_on: pd.Series, lookback: int) -> pd.Series:
    """UPRO share of the sleeve known at the close.

    The value at t uses the close and the trend state through t only. It is 0
    when the trend is on and the 200-day average is not strictly rising over
    ``lookback`` sessions, and 1 otherwise. The caller ignores it while the
    sleeve is off. The floor is 0.
    """
    prices = close.astype(float).sort_index()
    trend = trend_on.reindex(prices.index)
    if trend.isna().any():
        raise ValueError("trend state is missing sessions")
    rising = rising_state(prices, lookback).to_numpy(dtype=bool)
    on = trend.astype(bool).to_numpy()
    decided = np.where(on & ~rising, FLOOR, 1.0).astype(float)
    return pd.Series(decided, index=prices.index, name="slope_share")


def _kept_entry(iterations_path) -> dict | None:
    path = Path(iterations_path)
    if not path.exists():
        return None
    entries = json.loads(path.read_text())
    kept = [
        row for row in entries
        if row.get("kept") and row.get("status") == "tested" and row.get("overlay") == "sma_slope"
    ]
    if not kept:
        return None
    return kept[-1]


def has_kept_sma_slope(iterations_path) -> bool:
    return _kept_entry(iterations_path) is not None


def _params_for(entry: dict, name: str) -> int | None:
    if name == OFF_NAME:
        return None
    for row in entry.get("variants") or []:
        if row.get("name") != name:
            continue
        lookback = row.get("lookback")
        if lookback is None:
            raise DataError(f"kept SMA slope gate {name} has no lookback")
        return _check_lookback(int(lookback))
    raise DataError(f"kept SMA slope gate has no parameters for {name}")


def _selection(entry: dict, as_of) -> str | None:
    chosen = None
    stamp = pd.Timestamp(as_of).tz_localize(None).normalize()
    for date, name in entry.get("walk_forward_picks") or []:
        if pd.Timestamp(date) <= stamp:
            chosen = name
    return chosen


def kept_sma_slope(iterations_path, close: pd.Series | None = None, as_of=None):
    """UPRO share of the sleeve for a kept SMA slope gate, or ``(None, None)``.

    The share is 1 when the walk-forward pick is the current book. The caller
    ignores the share while the 200-day band is off. Sessions after ``as_of``
    are not used. The band is the live 200-day 2% state of ``close``.
    """
    entry = _kept_entry(iterations_path)
    if entry is None:
        return None, None
    if close is None:
        raise DataError("a kept SMA slope gate needs the SPY close")
    prices = close.dropna().astype(float).sort_index()
    if prices.empty:
        raise DataError("no closes for the SMA slope gate")
    stamp = prices.index[-1] if as_of is None else pd.Timestamp(as_of)
    if getattr(stamp, "tzinfo", None) is not None:
        stamp = stamp.tz_convert("America/New_York").tz_localize(None)
    stamp = pd.Timestamp(stamp).normalize()
    visible = prices.loc[:stamp]
    if visible.empty:
        raise DataError("as_of is before the price history")
    trend = trend_state(visible, WINDOW, BAND, "daily")
    states = {
        variant_name(lookback): slope_share(visible, trend, lookback)
        for (lookback,) in cells()
    }
    rising = {
        variant_name(lookback): rising_state(visible, lookback)
        for (lookback,) in cells()
    }
    averages = visible.rolling(WINDOW, min_periods=WINDOW).mean()
    picks = []
    for date, name in entry.get("walk_forward_picks") or []:
        decision = pd.Timestamp(date)
        if decision <= visible.index[-1]:
            picks.append((decision, name))
    picks.sort(key=lambda item: item[0])
    values = np.ones(len(visible), dtype=float)
    cursor = 0
    current_name = OFF_NAME
    for i, ts in enumerate(visible.index):
        while cursor < len(picks) and picks[cursor][0] <= ts:
            current_name = picks[cursor][1]
            _params_for(entry, current_name)
            cursor += 1
        if current_name != OFF_NAME:
            values[i] = float(states[current_name].loc[ts])
    series = pd.Series(values, index=visible.index, name="slope_share")
    chosen = _selection(entry, visible.index[-1]) or OFF_NAME
    lookback = _params_for(entry, chosen)
    if lookback is None:
        share_now = 1.0
        rising_now = False
        earlier = np.nan
    else:
        name = variant_name(lookback)
        share_now = float(states[name].iloc[-1])
        rising_now = bool(rising[name].iloc[-1])
        earlier_series = averages.shift(lookback)
        earlier = float(earlier_series.iloc[-1]) if np.isfinite(earlier_series.iloc[-1]) else np.nan
    last_average = averages.iloc[-1]
    info = {
        "slope_rule": chosen,
        "slope_lookback": None if lookback is None else int(lookback),
        "slope_floor": None if lookback is None else FLOOR,
        "sma": None if not np.isfinite(last_average) else float(last_average),
        "sma_lookback": None if lookback is None or not np.isfinite(earlier) else float(earlier),
        "slope_rising": bool(rising_now) if lookback is not None else False,
        "slope_share": share_now,
        "slope_on": bool(share_now < 1.0 - 1e-8),
        "slope_live": lookback is None,
    }
    return series, info
