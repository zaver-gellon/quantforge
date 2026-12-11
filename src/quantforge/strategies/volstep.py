"""Step the on-trend sleeve from UPRO to SSO to SPY as realized vol rises.

The 2026-10-26 volatility scale cut the sleeve toward T-bills. The 2026-11-09
vol gear blends SPY and UPRO continuously and never holds SSO. This grid does
neither. While the 200-day band is on, the sleeve is exactly one listed fund:
UPRO while trailing realized volatility is below the first threshold, SSO from
that threshold up to but not including the second, and SPY at or above the
second. While the band is off, the sleeve is T-bills and this series is ignored.

Realized volatility is the sample standard deviation of SPY close-to-close
simple returns over the lookback, annualized with ``sqrt(252)``, known at the
close and filled at the next open. A missing window, or a non-positive
volatility, leaves the sleeve in UPRO. The rule is memoryless: each close
uses only its own window.

The lookbacks and thresholds were fixed before this sample was scored. Do not
add a cell after seeing the result. The current book, which keeps the sleeve
in UPRO whenever the band is on, is not a cell. It is already counted. Every
step cell is a new trial.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.data.base import DataError

# One step on either axis is a neighbor. 20 sessions is the precommitted
# center. 10 and 40 are one step faster and slower. The rung pairs are
# ordered from a tight ladder to a loose one. The first number is where the
# sleeve leaves UPRO for SSO. The second is where it leaves SSO for SPY.
LOOKBACKS = (10, 20, 40)
RUNGS = (
    (0.12, 0.20),
    (0.16, 0.24),
    (0.20, 0.32),
)
VEHICLES = ("UPRO", "SSO", "SPY")
OFF_NAME = "vs_off"
_GRID_TOL = 1e-12


def cells() -> list[tuple[int, float, float]]:
    return [
        (int(lookback), float(sso_at), float(spy_at))
        for lookback in LOOKBACKS
        for sso_at, spy_at in RUNGS
    ]


def variant_name(lookback: int, sso_at: float, spy_at: float) -> str:
    lookback, sso_at, spy_at = _check_grid(lookback, sso_at, spy_at)
    sso_points = int(round(sso_at * 100))
    spy_points = int(round(spy_at * 100))
    return f"zvs_lb{lookback:03d}_s{sso_points:02d}_p{spy_points:02d}"


def parse_cell(name: str) -> tuple[int, float, float]:
    for lookback, sso_at, spy_at in cells():
        if variant_name(lookback, sso_at, spy_at) == name:
            return int(lookback), float(sso_at), float(spy_at)
    raise ValueError(f"unknown vol-step cell {name!r}")


def _check_grid(lookback: int, sso_at: float, spy_at: float) -> tuple[int, float, float]:
    window = int(lookback)
    low = float(sso_at)
    high = float(spy_at)
    if window not in LOOKBACKS:
        raise ValueError(f"unknown vol-step lookback {lookback!r}")
    pair = None
    for sso, spy in RUNGS:
        if abs(low - sso) <= _GRID_TOL and abs(high - spy) <= _GRID_TOL:
            pair = (float(sso), float(spy))
            break
    if pair is None:
        raise ValueError(f"unknown vol-step rungs {(sso_at, spy_at)!r}")
    if not pair[0] < pair[1]:
        raise ValueError("the SSO threshold must be below the SPY threshold")
    return window, pair[0], pair[1]


def realized_vol(close: pd.Series, lookback: int) -> pd.Series:
    """Annualized sample volatility known at the close. Early windows are missing.

    The value at t uses returns through t and nothing later. A window shorter
    than ``lookback`` is missing, not a partial estimate.
    """
    window, _, _ = _check_grid(lookback, RUNGS[0][0], RUNGS[0][1])
    prices = close.astype(float).sort_index()
    returns = prices.pct_change()
    vol = returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(252.0)
    vol.name = "realized_vol"
    return vol


def sleeve_vehicle(close: pd.Series, lookback: int, sso_at: float, spy_at: float) -> pd.Series:
    """Sleeve fund known at the close: UPRO, then SSO, then SPY.

    A missing or non-positive volatility stays in UPRO. A volatility at the
    SSO threshold has already left UPRO. A volatility at the SPY threshold
    has already left SSO. The caller ignores the label while the 200-day
    band is off.
    """
    window, low, high = _check_grid(lookback, sso_at, spy_at)
    vol = realized_vol(close, window)
    values = vol.to_numpy(dtype=float)
    labels = np.full(len(values), "UPRO", dtype=object)
    finite = np.isfinite(values) & (values > 0.0)
    labels[finite & (values >= high)] = "SPY"
    labels[finite & (values >= low) & (values < high)] = "SSO"
    return pd.Series(labels, index=vol.index, name="sleeve_vehicle")


def _kept_entry(iterations_path) -> dict | None:
    path = Path(iterations_path)
    if not path.exists():
        return None
    entries = json.loads(path.read_text())
    kept = [
        row for row in entries
        if row.get("kept") and row.get("status") == "tested" and row.get("overlay") == "vol_step"
    ]
    if not kept:
        return None
    return kept[-1]


def has_kept_vol_step(iterations_path) -> bool:
    return _kept_entry(iterations_path) is not None


def _params_for(entry: dict, name: str) -> tuple[int, float, float] | None:
    if name == OFF_NAME:
        return None
    for row in entry.get("variants") or []:
        if row.get("name") != name:
            continue
        lookback = row.get("lookback")
        sso_at = row.get("sso_at")
        spy_at = row.get("spy_at")
        if lookback is None or sso_at is None or spy_at is None:
            raise DataError(f"kept vol-step rule {name} has no lookback or thresholds")
        return _check_grid(int(lookback), float(sso_at), float(spy_at))
    raise DataError(f"kept vol-step rule has no parameters for {name}")


def _selection(entry: dict, as_of) -> str | None:
    chosen = None
    stamp = pd.Timestamp(as_of).tz_localize(None).normalize()
    for date, name in entry.get("walk_forward_picks") or []:
        if pd.Timestamp(date) <= stamp:
            chosen = name
    return chosen


def kept_vol_step(iterations_path, close: pd.Series, as_of=None):
    """Sleeve vehicle for a kept vol step, or ``(None, None)``.

    The vehicle is UPRO when the walk-forward pick is the current book. The
    caller ignores it while the 200-day band is off. Sessions after ``as_of``
    are not used.
    """
    entry = _kept_entry(iterations_path)
    if entry is None:
        return None, None
    prices = close.dropna().astype(float).sort_index()
    if prices.empty:
        raise DataError("no closes for the vol-step rule")
    stamp = prices.index[-1] if as_of is None else pd.Timestamp(as_of)
    if getattr(stamp, "tzinfo", None) is not None:
        stamp = stamp.tz_convert("America/New_York").tz_localize(None)
    stamp = pd.Timestamp(stamp).normalize()
    visible = prices.loc[:stamp]
    if visible.empty:
        raise DataError("as_of is before the price history")
    states = {
        variant_name(lookback, sso_at, spy_at): sleeve_vehicle(visible, lookback, sso_at, spy_at)
        for lookback, sso_at, spy_at in cells()
    }
    picks = []
    for date, name in entry.get("walk_forward_picks") or []:
        decision = pd.Timestamp(date)
        if decision <= visible.index[-1]:
            picks.append((decision, name))
    picks.sort(key=lambda item: item[0])
    labels = np.full(len(visible), "UPRO", dtype=object)
    cursor = 0
    current_name = OFF_NAME
    for i, ts in enumerate(visible.index):
        while cursor < len(picks) and picks[cursor][0] <= ts:
            current_name = picks[cursor][1]
            _params_for(entry, current_name)
            cursor += 1
        if current_name == OFF_NAME:
            labels[i] = "UPRO"
        else:
            labels[i] = str(states[current_name].loc[ts])
    series = pd.Series(labels, index=visible.index, name="sleeve_vehicle")
    chosen = _selection(entry, visible.index[-1]) or OFF_NAME
    params = _params_for(entry, chosen)
    vehicle_now = "UPRO" if params is None else str(states[variant_name(*params)].iloc[-1])
    vol_now = None
    if params is not None:
        trailing = realized_vol(visible, params[0])
        last = float(trailing.iloc[-1])
        vol_now = None if not np.isfinite(last) else last
    info = {
        "vol_step_rule": chosen,
        "vol_step_lookback": None if params is None else int(params[0]),
        "vol_step_sso_at": None if params is None else float(params[1]),
        "vol_step_spy_at": None if params is None else float(params[2]),
        "vol_step_vehicle": vehicle_now,
        "vol_step_realized_vol": vol_now,
        "vol_step_live": params is None,
    }
    return series, info
