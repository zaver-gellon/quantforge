"""Size the three-down dip by how far SPY is below its 52-week high.

The live overlay swaps the entire SPY half into SSO after three strictly down
closes, whether that streak is a wiggle at the high or a deep break. The
floors and the full-swap depths below were fixed before this sample was
scored. Do not add a cell after seeing the result.

The unsized full swap is the live book. It is already counted. Every depth
cell is a new trial. The entry, the first-up exit, the five-session cap, and
the 252-session window are not searched. The UPRO sleeve is not an input.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.data.base import DataError
from quantforge.strategies.dipbuy import dip_active

# One step on either axis is a neighbor. The window is the trading-year
# 52-week high and is not an axis. A floor of 0 scales from the high. A
# floor of 0.05 leaves the core in SPY until the close is 5% below that high.
# ``full`` is the depth at which the core pile is entirely SSO.
FLOORS = (0.0, 0.05)
FULLS = (0.10, 0.15, 0.20)
WINDOW = 252
OFF_NAME = "dd_off"
RULE = "3_down_closes"
MAX_HOLD = 5


def cells() -> list[tuple[float, float]]:
    return [(float(floor), float(full)) for floor in FLOORS for full in FULLS]


def variant_name(floor: float, full: float) -> str:
    floor_value, full_value = _pair(floor, full)
    floor_tag = int(round(floor_value * 1000))
    full_tag = int(round(full_value * 1000))
    return f"zdd_f{floor_tag:03d}_u{full_tag:03d}"


def parse_cell(name: str) -> tuple[float, float]:
    for floor, full in cells():
        if variant_name(floor, full) == name:
            return float(floor), float(full)
    raise ValueError(f"unknown dip-depth cell {name!r}")


def _pair(floor: float, full: float) -> tuple[float, float]:
    floor_value = float(floor)
    full_value = float(full)
    if not any(abs(floor_value - item) <= 1e-12 for item in FLOORS):
        raise ValueError(f"unknown dip-depth floor {floor!r}")
    if not any(abs(full_value - item) <= 1e-12 for item in FULLS):
        raise ValueError(f"unknown dip-depth full level {full!r}")
    canonical_floor = next(item for item in FLOORS if abs(floor_value - item) <= 1e-12)
    canonical_full = next(item for item in FULLS if abs(full_value - item) <= 1e-12)
    if canonical_full <= canonical_floor:
        raise ValueError("the full-swap depth must sit strictly above the floor")
    return float(canonical_floor), float(canonical_full)


def drawdown_depth(close: pd.Series) -> pd.Series:
    """Drawdown from the trailing 252-session high, known at the close.

    The value at t is ``1 - close[t] / max(close[t-251:t])``. It is missing
    until 252 closes exist. A new high is a depth of 0. Nothing after t is used.
    """
    prices = close.astype(float).sort_index()
    if prices.isna().any():
        raise ValueError("SPY close is missing sessions")
    values = prices.to_numpy(dtype=float)
    if len(values) and (not np.isfinite(values).all() or np.any(values <= 0.0)):
        raise ValueError("closes must be finite and positive")
    high = prices.rolling(WINDOW, min_periods=WINDOW).max()
    depth = 1.0 - prices / high
    return depth.rename("drawdown_depth")


def depth_boost(close: pd.Series, floor: float, full: float) -> pd.Series:
    """Share of the core pile that should be SSO on the next session.

    The clock is the live three-down dip. While it is off the share is 0.
    While it is on, the share is 0 at or below ``floor`` (and when the
    252-session high does not exist yet), 1 at or beyond ``full``, and linear
    in between. The value at t uses closes through t only.
    """
    floor_value, full_value = _pair(floor, full)
    series = close.astype(float).sort_index()
    dip = dip_active(series, RULE, MAX_HOLD).reindex(series.index)
    if dip.isna().any():
        raise ValueError("dip state is missing sessions")
    depth = drawdown_depth(series).to_numpy(dtype=float)
    span = full_value - floor_value
    scaled = (depth - floor_value) / span
    scaled = np.where(np.isfinite(scaled), scaled, 0.0)
    scaled = np.clip(scaled, 0.0, 1.0)
    on = dip.astype(bool).to_numpy(dtype=bool)
    out = np.where(on, scaled, 0.0).astype(float)
    return pd.Series(out, index=series.index, name="dip_boost")


def _kept_entry(iterations_path) -> dict | None:
    path = Path(iterations_path)
    if not path.exists():
        return None
    entries = json.loads(path.read_text())
    kept = [
        row for row in entries
        if row.get("kept") and row.get("status") == "tested" and row.get("overlay") == "dip_depth"
    ]
    if not kept:
        return None
    return kept[-1]


def has_kept_dip_depth(iterations_path) -> bool:
    return _kept_entry(iterations_path) is not None


def _params(entry: dict, name: str | None) -> tuple[float, float] | None:
    if name is None or name == OFF_NAME:
        return None
    for row in entry.get("variants") or []:
        if row.get("name") != name:
            continue
        floor = row.get("floor")
        full = row.get("full")
        if floor is None or full is None:
            raise DataError(f"kept dip-depth rule {name} has no parameters")
        try:
            pair = _pair(float(floor), float(full))
        except ValueError as exc:
            raise DataError(f"kept dip-depth rule {name} is outside the grid") from exc
        if variant_name(*pair) != name:
            raise DataError(f"kept dip-depth rule {name} does not match its parameters")
        return pair
    raise DataError(f"kept dip-depth rule has no parameters for {name}")


def _selection(entry: dict, as_of) -> str | None:
    chosen = None
    stamp = pd.Timestamp(as_of).tz_localize(None).normalize()
    for date, name in entry.get("walk_forward_picks") or []:
        if pd.Timestamp(date) <= stamp:
            chosen = name
    return chosen


def kept_dip_depth(iterations_path, close: pd.Series, as_of=None):
    """SSO fraction for a kept depth-sized dip, or ``(None, None)``.

    A rejected iteration, and a pick of the unsized book, return
    ``(None, None)``. The fraction at each session is the rule selected for
    that session. Sessions after ``as_of`` are not used.
    """
    entry = _kept_entry(iterations_path)
    if entry is None:
        return None, None
    prices = close.dropna().astype(float).sort_index()
    if prices.empty:
        raise DataError("no closes for the depth-sized dip")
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
    boost = depth_boost(visible, pair[0], pair[1])
    depth = drawdown_depth(visible).iloc[-1]
    info = {
        "dip_depth_rule": variant_name(*pair),
        "dip_depth_floor": float(pair[0]),
        "dip_depth_full": float(pair[1]),
        "dip_depth_window": WINDOW,
        "dip_depth_live": False,
        "dip_depth": None if not np.isfinite(depth) else float(depth),
    }
    return boost, info
