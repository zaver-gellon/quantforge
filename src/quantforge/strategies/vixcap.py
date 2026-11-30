"""Cap the 2x dip when the same-session VIX close is above a threshold.

The live overlay swaps the entire SPY half into SSO after three strictly down
closes, and it leaves at the first up close or after five sessions. The
thresholds and the scales below were fixed before this sample was scored.
Do not add a cell after seeing the result.

The uncapped swap is the live book. It is already counted. Every cap is a
new trial. The entry, the first-up exit, and the five-session cap are not
searched, and the UPRO sleeve is not an input.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.data.base import DataError
from quantforge.strategies.dipbuy import dip_active

# One step on either axis is a neighbor. A scale of 0 skips the 2x buy.
# A scale of 0.5 leaves half of the core pile in SSO. The cap binds only
# when VIX is strictly above the threshold.
THRESHOLDS = (20.0, 25.0, 30.0, 35.0)
SCALES = (0.0, 0.5)
OFF_NAME = "vc_off"
RULE = "3_down_closes"
MAX_HOLD = 5


def cells() -> list[tuple[float, float]]:
    return [(float(threshold), float(scale)) for threshold in THRESHOLDS for scale in SCALES]


def variant_name(threshold: float, scale: float) -> str:
    if not any(abs(float(threshold) - item) <= 1e-12 for item in THRESHOLDS):
        raise ValueError(f"unknown VIX cap {threshold!r}")
    if not any(abs(float(scale) - item) <= 1e-12 for item in SCALES):
        raise ValueError(f"unknown dip scale {scale!r}")
    points = int(round(float(threshold)))
    share = int(round(float(scale) * 100))
    return f"zvc_t{points:03d}_s{share:03d}"


def parse_cell(name: str) -> tuple[float, float]:
    for threshold, scale in cells():
        if variant_name(threshold, scale) == name:
            return float(threshold), float(scale)
    raise ValueError(f"unknown VIX-cap cell {name!r}")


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


def capped_boost(
    close: pd.Series,
    vix_close: pd.Series,
    threshold: float,
    scale: float,
) -> pd.Series:
    """Share of the core pile that should be SSO on the next session.

    The clock is the live three-down dip. While it is off the share is 0.
    While it is on, the share is 1 when VIX is missing or at or below
    ``threshold``, and ``scale`` when VIX is strictly above it. The value at
    t uses the SPY close and the VIX close through t only.
    """
    if not any(abs(float(threshold) - item) <= 1e-12 for item in THRESHOLDS):
        raise ValueError(f"unknown VIX cap {threshold!r}")
    if not any(abs(float(scale) - item) <= 1e-12 for item in SCALES):
        raise ValueError(f"unknown dip scale {scale!r}")
    series = close.astype(float).sort_index()
    if series.isna().any():
        raise ValueError("SPY close is missing sessions")
    level = float(threshold)
    fraction = float(scale)
    dip = dip_active(series, RULE, MAX_HOLD).reindex(series.index)
    if dip.isna().any():
        raise ValueError("dip state is missing sessions")
    vix = align_vix(vix_close, series.index)
    above = vix.gt(level).fillna(False).to_numpy(dtype=bool)
    on = dip.astype(bool).to_numpy(dtype=bool)
    out = np.where(on & above, fraction, np.where(on, 1.0, 0.0)).astype(float)
    return pd.Series(out, index=series.index, name="dip_boost")


def _kept_entry(iterations_path) -> dict | None:
    path = Path(iterations_path)
    if not path.exists():
        return None
    entries = json.loads(path.read_text())
    kept = [
        row for row in entries
        if row.get("kept") and row.get("status") == "tested" and row.get("overlay") == "vix_cap"
    ]
    if not kept:
        return None
    return kept[-1]


def has_kept_vix_cap(iterations_path) -> bool:
    return _kept_entry(iterations_path) is not None


def _params(entry: dict, name: str | None) -> tuple[float, float] | None:
    if name is None or name == OFF_NAME:
        return None
    for row in entry.get("variants") or []:
        if row.get("name") != name:
            continue
        threshold = row.get("threshold")
        scale = row.get("scale")
        if threshold is None or scale is None:
            raise DataError(f"kept VIX cap {name} has no parameters")
        pair = (float(threshold), float(scale))
        if not any(abs(pair[0] - cell[0]) <= 1e-12 and abs(pair[1] - cell[1]) <= 1e-12 for cell in cells()):
            raise DataError(f"kept VIX cap {name} is outside the grid")
        if variant_name(*pair) != name:
            raise DataError(f"kept VIX cap {name} does not match its parameters")
        return pair
    raise DataError(f"kept VIX cap has no parameters for {name}")


def _selection(entry: dict, as_of) -> str | None:
    chosen = None
    stamp = pd.Timestamp(as_of).tz_localize(None).normalize()
    for date, name in entry.get("walk_forward_picks") or []:
        if pd.Timestamp(date) <= stamp:
            chosen = name
    return chosen


def kept_vix_cap(iterations_path, close: pd.Series, vix_close: pd.Series | None = None, as_of=None):
    """SSO fraction for a kept VIX cap, or ``(None, None)``.

    A rejected iteration, and a pick of the uncapped book, return
    ``(None, None)``. The fraction at each session is the rule selected for
    that session. Sessions after ``as_of`` are not used.
    """
    entry = _kept_entry(iterations_path)
    if entry is None:
        return None, None
    prices = close.dropna().astype(float).sort_index()
    if prices.empty:
        raise DataError("no closes for the VIX cap")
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
    if vix_close is None:
        raise DataError("a kept VIX cap needs the VIX close")
    boost = capped_boost(visible, vix_close, pair[0], pair[1])
    level = align_vix(vix_close, visible.index).iloc[-1]
    info = {
        "vix_cap_rule": variant_name(*pair),
        "vix_cap_threshold": float(pair[0]),
        "vix_cap_scale": float(pair[1]),
        "vix_cap_live": False,
        "vix_cap_level": None if not np.isfinite(level) else float(level),
    }
    return boost, info
