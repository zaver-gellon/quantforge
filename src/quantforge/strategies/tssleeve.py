"""Always-on time-series-momentum sleeve beside the trend core.

A fixed share of the book is split equally across gold, intermediate
Treasuries, and a broad commodity fund. Each name is held only when its own
close is above its own average. The equity trend does not decide the sleeve,
and a name that is off, or not yet listed, earns T-bills. The assets, the
weights, and the windows below were fixed before this sample was scored.
Do not add a cell after seeing the result.

The current book, which holds no sleeve, is not a cell. It is already counted.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from quantforge.data.base import DataError
from quantforge.strategies.idle import idle_state

# Alphabetical. The basket is fixed, so asset order is not a searched axis.
ASSETS = ("DBC", "GLD", "IEF")
WEIGHTS = (0.10, 0.15, 0.20)
WINDOWS = (100, 200)
BAND = 0.0
OFF_NAME = "ts_off"


def cells() -> list[tuple[float, int]]:
    """New trials. The live book is not in this list."""
    return [(float(weight), int(window)) for weight in WEIGHTS for window in WINDOWS]


def variant_name(weight: float, window: int) -> str:
    pair = (float(weight), int(window))
    if pair not in cells():
        raise ValueError(f"unknown time-series sleeve cell {pair!r}")
    points = int(round(pair[0] * 100))
    return f"zts_w{points:02d}_n{pair[1]}"


def parse_cell(name: str) -> tuple[float, int]:
    for weight, window in cells():
        if variant_name(weight, window) == name:
            return weight, window
    raise ValueError(f"unknown time-series sleeve cell {name!r}")


def asset_held(close: pd.Series, window: int, calendar: pd.DatetimeIndex) -> pd.Series:
    """True when the close is above its own average and the average exists.

    The value on a session uses that session's close and earlier closes only.
    Before the window is complete, and where no price is available, the slot
    is off and earns T-bills. A hole of at most five sessions carries the last
    state. Nothing is filled backward.
    """
    state, _ready = idle_state(close, int(window), BAND, calendar)
    return state.rename("ts_on")


def apply_ts_weights(
    weights: dict[str, float],
    sleeve_weight: float,
    on_by_asset: dict[str, bool],
    cash_symbol: str = "BIL",
) -> dict[str, float]:
    """Scale the equity book by ``1 - sleeve_weight`` and fill the sleeve.

    An asset that is on takes an equal share of the sleeve. An asset that is
    off adds that share to cash. The result sums to 1.
    """
    weight = float(sleeve_weight)
    names = tuple(on_by_asset)
    if names != ASSETS:
        raise ValueError("time-series sleeve assets do not match the fixed basket")
    if not (0.0 < weight < 1.0):
        raise ValueError("time-series sleeve weight must be in (0, 1)")
    slot = weight / len(names)
    scale = 1.0 - weight
    out: dict[str, float] = {}
    for symbol, held in weights.items():
        scaled = round(float(held) * scale, 6)
        if scaled > 0.0:
            out[symbol] = scaled
    for symbol, held in on_by_asset.items():
        if held and symbol in out and symbol != cash_symbol:
            raise ValueError(f"{symbol} is already in the equity book")
        target = symbol if held else cash_symbol
        out[target] = round(out.get(target, 0.0) + slot, 6)
    out = {symbol: value for symbol, value in out.items() if value > 0.0}
    gap = round(1.0 - sum(out.values()), 6)
    if gap != 0.0 and out:
        largest = max(out, key=out.get)
        out[largest] = round(out[largest] + gap, 6)
        if out[largest] <= 0.0:
            del out[largest]
    return out


def _kept_entry(iterations_path) -> dict | None:
    path = Path(iterations_path)
    if not path.exists():
        return None
    entries = json.loads(path.read_text())
    kept = [
        row for row in entries
        if row.get("kept") and row.get("status") == "tested" and row.get("overlay") == "ts_sleeve"
    ]
    if not kept:
        return None
    return kept[-1]


def _selection(entry: dict, as_of) -> tuple[float, int] | None:
    chosen = None
    stamp = pd.Timestamp(as_of).tz_localize(None).normalize()
    for date, name in entry.get("walk_forward_picks") or []:
        if pd.Timestamp(date) <= stamp:
            chosen = name
    if chosen is None or chosen == OFF_NAME:
        return None
    for row in entry.get("variants") or []:
        if row.get("name") != chosen:
            continue
        weight = row.get("sleeve_weight")
        window = row.get("window")
        if weight is None or window is None:
            raise DataError(f"kept time-series sleeve {chosen} has no parameters")
        pair = (float(weight), int(window))
        if pair not in cells() or variant_name(*pair) != chosen:
            raise DataError(f"kept time-series sleeve {chosen} is outside the grid")
        return pair
    raise DataError(f"kept time-series sleeve has no parameters for {chosen}")


def kept_ts_sleeve(iterations_path, close: pd.Series, as_of=None, closes: dict | None = None):
    """Held-asset flags and the parameter record, or ``(None, None)``.

    ``closes`` maps each sleeve asset to its own close. A rejected iteration,
    and a pick of the live book, return ``(None, None)``. The flags use closes
    at or before ``as_of`` only.
    """
    entry = _kept_entry(iterations_path)
    if entry is None:
        return None, None
    prices = close.dropna().astype(float).sort_index()
    if prices.empty:
        raise DataError("no closes for the time-series sleeve")
    stamp = prices.index[-1] if as_of is None else pd.Timestamp(as_of)
    if getattr(stamp, "tzinfo", None) is not None:
        stamp = stamp.tz_convert("America/New_York").tz_localize(None)
    stamp = pd.Timestamp(stamp).normalize()
    visible = prices.loc[:stamp]
    if visible.empty:
        raise DataError("as_of is before the price history")
    pair = _selection(entry, visible.index[-1])
    if pair is None:
        return None, None
    weight, window = pair
    if closes is None:
        from quantforge.data import YahooSource, load_bars

        frames = load_bars(YahooSource(), list(ASSETS), start="1993-01-01")
        closes = {asset: frames[asset]["close"] for asset in ASSETS}
    missing = [asset for asset in ASSETS if asset not in closes]
    if missing:
        raise DataError(f"time-series sleeve is missing {', '.join(missing)}")
    flags = {}
    on_now = {}
    for asset in ASSETS:
        series = pd.Series(closes[asset]).astype(float).sort_index()
        if getattr(series.index, "tz", None) is not None:
            series.index = series.index.tz_convert("America/New_York").tz_localize(None)
        state = asset_held(series.loc[:stamp], window, visible.index)
        flags[asset] = state
        on_now[asset] = bool(state.iloc[-1])
    info = {
        "ts_rule": variant_name(weight, window),
        "ts_weight": float(weight),
        "ts_window": int(window),
        "ts_assets": list(ASSETS),
        "ts_band": BAND,
        "ts_live": False,
        "ts_held": on_now,
    }
    return flags, info
