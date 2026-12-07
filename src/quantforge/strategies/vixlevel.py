"""Cut the on-trend UPRO sleeve to SPY when the VIX close is high.

The 3x sleeve stays fully invested until SPY closes through its 200-day band.
A same-session VIX close is the options market's price of near-term variance,
which is the input to a daily-reset fund's drag. The gate uses that close
only. A missing or non-positive print is missing. There is no forward fill.

While the 200-day 2% band is on and the gate is stressed, the sleeve's UPRO
share is 0 and the rest of the sleeve is SPY. The share is 1 otherwise,
including while the band is off. The stress state itself keeps updating while
the band is off, so a spell that has not released is still on when the band
turns back on. A release of 0 is memoryless: stressed only on a session whose
own VIX close is at least the threshold. A release of 5 points keeps the
stress on until VIX closes at or below the threshold minus 5. The state
starts unstressed. The floor is 0 and is not a searched axis.

The thresholds and releases were fixed before this sample was scored. Do not
add a cell after seeing the result. The current book, which keeps the share
at 1 whenever the band is on, is not a cell. It is already counted. Every
VIX-level cell is a new trial.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.data.base import DataError
from quantforge.strategies.trend import trend_state

# One step on either axis is a neighbor. 25 is elevated, 30 is stress, and
# 40 is a crisis print. A release of 0 has no memory. A release of 5 points
# is the hysteresis. The sleeve goes to SPY, not to a partial UPRO weight.
THRESHOLDS = (25.0, 30.0, 40.0)
RELEASES = (0.0, 5.0)
FLOOR = 0.0
WINDOW = 200
BAND = 0.02
OFF_NAME = "vx_off"
_GRID_TOL = 1e-8


def cells() -> list[tuple[float, float]]:
    return [(float(threshold), float(release)) for threshold in THRESHOLDS for release in RELEASES]


def variant_name(threshold: float, release: float) -> str:
    if not any(abs(float(threshold) - item) <= _GRID_TOL for item in THRESHOLDS):
        raise ValueError(f"unknown VIX level {threshold!r}")
    if not any(abs(float(release) - item) <= _GRID_TOL for item in RELEASES):
        raise ValueError(f"unknown VIX release {release!r}")
    points = int(round(float(threshold)))
    gap = int(round(float(release)))
    return f"zvx_t{points:03d}_r{gap:02d}"


def parse_cell(name: str) -> tuple[float, float]:
    for threshold, release in cells():
        if variant_name(threshold, release) == name:
            return float(threshold), float(release)
    raise ValueError(f"unknown VIX-level cell {name!r}")


def align_vix(vix_close: pd.Series, index: pd.Index) -> pd.Series:
    """Same-session VIX close. A missing, non-positive, or off-calendar print is missing.

    The value at t uses the close dated t and nothing later. There is no
    forward fill. A print on a session that is not in ``index`` is ignored.
    """
    calendar = pd.DatetimeIndex(pd.to_datetime(index)).tz_localize(None).normalize()
    close = vix_close.astype(float).copy()
    close.index = pd.DatetimeIndex(pd.to_datetime(close.index))
    if getattr(close.index, "tz", None) is not None:
        close.index = close.index.tz_convert("America/New_York").tz_localize(None)
    close.index = close.index.normalize()
    close = close[~close.index.duplicated(keep="last")].sort_index()
    aligned = close.reindex(calendar)
    values = aligned.to_numpy(dtype=float)
    bad = ~np.isfinite(values) | (values <= 0.0)
    aligned = aligned.mask(bad)
    aligned.index = pd.DatetimeIndex(index)
    aligned.name = "vix"
    return aligned


def _check_grid(threshold: float, release: float) -> tuple[float, float]:
    level = float(threshold)
    gap = float(release)
    if not np.isfinite(level) or level <= 0.0:
        raise ValueError("threshold must be finite and positive")
    if not np.isfinite(gap) or gap < 0.0 or gap >= level:
        raise ValueError("release must be finite, non-negative, and below the threshold")
    if not any(abs(level - item) <= _GRID_TOL for item in THRESHOLDS):
        raise ValueError(f"unknown VIX level {threshold!r}")
    if not any(abs(gap - item) <= _GRID_TOL for item in RELEASES):
        raise ValueError(f"unknown VIX release {release!r}")
    return level, gap


def stress_state(vix: pd.Series, threshold: float, release: float) -> pd.Series:
    """True when the VIX gate is stressed at that close.

    The value at t uses VIX through t only. A release of 0 is stressed only
    when that session's own close is finite and at least the threshold. A
    positive release enters at the threshold and leaves only at or below the
    threshold minus the release. A missing print does not change a positive
    release's state, and it is not a stress on the memoryless rule.
    """
    level, gap = _check_grid(threshold, release)
    series = vix.astype(float)
    values = series.to_numpy(dtype=float)
    if np.any(np.isinf(values)):
        raise ValueError("VIX must be finite or missing")
    stressed = np.zeros(len(values), dtype=bool)
    on = False
    for i, value in enumerate(values):
        finite = bool(np.isfinite(value))
        if gap == 0.0:
            on = bool(finite and value >= level)
        elif finite:
            if on:
                if value <= level - gap:
                    on = False
            elif value >= level:
                on = True
        stressed[i] = on
    return pd.Series(stressed, index=series.index, name="vix_stress")


def vix_share(
    vix: pd.Series,
    trend_on: pd.Series,
    threshold: float,
    release: float,
) -> pd.Series:
    """UPRO share of the sleeve known at the close.

    The value at t uses the VIX close and the trend state through t only. It
    is 0 when the trend is on and the gate is stressed, and 1 otherwise. The
    caller ignores it while the sleeve is off. The floor is 0.
    """
    series = vix.astype(float).sort_index()
    trend = trend_on.reindex(series.index)
    if trend.isna().any():
        raise ValueError("trend state is missing sessions")
    stressed = stress_state(series, threshold, release).to_numpy(dtype=bool)
    on = trend.astype(bool).to_numpy()
    decided = np.where(stressed & on, FLOOR, 1.0).astype(float)
    return pd.Series(decided, index=series.index, name="vix_share")


def _kept_entry(iterations_path) -> dict | None:
    path = Path(iterations_path)
    if not path.exists():
        return None
    entries = json.loads(path.read_text())
    kept = [
        row for row in entries
        if row.get("kept") and row.get("status") == "tested" and row.get("overlay") == "vix_level"
    ]
    if not kept:
        return None
    return kept[-1]


def has_kept_vix_level(iterations_path) -> bool:
    return _kept_entry(iterations_path) is not None


def _params_for(entry: dict, name: str) -> tuple[float, float] | None:
    if name == OFF_NAME:
        return None
    for row in entry.get("variants") or []:
        if row.get("name") != name:
            continue
        threshold = row.get("threshold")
        release = row.get("release")
        if threshold is None or release is None:
            raise DataError(f"kept VIX level gate {name} has no threshold or release")
        return _check_grid(float(threshold), float(release))
    raise DataError(f"kept VIX level gate has no parameters for {name}")


def _selection(entry: dict, as_of) -> str | None:
    chosen = None
    stamp = pd.Timestamp(as_of).tz_localize(None).normalize()
    for date, name in entry.get("walk_forward_picks") or []:
        if pd.Timestamp(date) <= stamp:
            chosen = name
    return chosen


def kept_vix_level(
    iterations_path,
    close: pd.Series | None = None,
    vix_close: pd.Series | None = None,
    as_of=None,
):
    """UPRO share of the sleeve for a kept VIX level gate, or ``(None, None)``.

    The share is 1 when the walk-forward pick is the current book. The caller
    ignores the share while the 200-day band is off. Sessions after ``as_of``
    are not used. The band is the live 200-day 2% state of ``close``. VIX
    uses only closes on or before ``as_of``.
    """
    entry = _kept_entry(iterations_path)
    if entry is None:
        return None, None
    if close is None or vix_close is None:
        raise DataError("a kept VIX level gate needs the SPY close and the VIX close")
    prices = close.dropna().astype(float).sort_index()
    if prices.empty:
        raise DataError("no closes for the VIX level gate")
    stamp = prices.index[-1] if as_of is None else pd.Timestamp(as_of)
    if getattr(stamp, "tzinfo", None) is not None:
        stamp = stamp.tz_convert("America/New_York").tz_localize(None)
    stamp = pd.Timestamp(stamp).normalize()
    visible = prices.loc[:stamp]
    if visible.empty:
        raise DataError("as_of is before the price history")
    level = align_vix(vix_close.loc[:stamp], visible.index)
    trend = trend_state(visible, WINDOW, BAND, "daily")
    states = {
        variant_name(threshold, release): vix_share(level, trend, threshold, release)
        for threshold, release in cells()
    }
    stresses = {
        variant_name(threshold, release): stress_state(level, threshold, release)
        for threshold, release in cells()
    }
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
    series = pd.Series(values, index=visible.index, name="vix_share")
    chosen = _selection(entry, visible.index[-1]) or OFF_NAME
    params = _params_for(entry, chosen)
    if params is None:
        share_now = 1.0
        stressed_now = False
    else:
        name = variant_name(*params)
        share_now = float(states[name].iloc[-1])
        stressed_now = bool(stresses[name].iloc[-1])
    last = level.iloc[-1]
    info = {
        "vix_level_rule": chosen,
        "vix_level_threshold": None if params is None else float(params[0]),
        "vix_level_release": None if params is None else float(params[1]),
        "vix_level_floor": None if params is None else FLOOR,
        "vix_close": None if not np.isfinite(last) else float(last),
        "vix_level_stressed": stressed_now,
        "vix_level_share": share_now,
        "vix_level_on": bool(share_now < 1.0 - 1e-8),
        "vix_level_live": params is None,
    }
    return series, info
