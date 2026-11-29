"""Inverse-vol weights for the core and the UPRO sleeve.

The live book splits dollars 50/50. UPRO's volatility is about three times
SPY's and about one and a half times SSO's, so the 3x sleeve carries most of
the book's risk. This grid sets the two equity weights proportional to inverse
trailing realized volatility, shrunk toward one half. The lookbacks and the
shrinks were fixed before this sample was scored. Do not add a cell after
seeing the result.

The current 50/50 book is not a cell. It is already counted.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.data.base import DataError

# One step on either axis is a neighbor. Lookbacks are sessions. A shrink of 1
# is full inverse-vol. A shrink of 1/2 is halfway back to an equal dollar split.
LOOKBACKS = (63, 126, 252)
SHRINKS = (0.5, 1.0)
OFF_NAME = "rp_off"


def cells() -> list[tuple[int, float]]:
    """New trials. The live book is not in this list."""
    return [(int(lookback), float(shrink)) for lookback in LOOKBACKS for shrink in SHRINKS]


def variant_name(lookback: int, shrink: float) -> str:
    pair = (int(lookback), float(shrink))
    if not any(pair[0] == cell[0] and abs(pair[1] - cell[1]) <= 1e-12 for cell in cells()):
        raise ValueError(f"unknown sleeve-parity cell {pair!r}")
    points = int(round(pair[1] * 100))
    return f"zrp_lb{pair[0]:03d}_s{points:03d}"


def parse_cell(name: str) -> tuple[int, float]:
    for lookback, shrink in cells():
        if variant_name(lookback, shrink) == name:
            return lookback, shrink
    raise ValueError(f"unknown sleeve-parity cell {name!r}")


def _vol(close: pd.Series, lookback: int) -> pd.Series:
    """Annualized sample volatility known at the close. A short window is missing."""
    returns = close.astype(float).sort_index().pct_change()
    return returns.rolling(int(lookback), min_periods=int(lookback)).std(ddof=1) * np.sqrt(252.0)


def parity_target(
    spy_close: pd.Series,
    sso_close: pd.Series,
    upro_close: pd.Series,
    dip_on: pd.Series,
    lookback: int,
    shrink: float,
) -> pd.Series:
    """UPRO weight of a fully invested book, known at the close.

    The core vehicle is SSO while ``dip_on`` is true and SPY otherwise. Each
    weight is proportional to the inverse of that vehicle's own close-to-close
    volatility. ``shrink`` pulls the UPRO weight toward one half:
    ``0.5 + shrink * (raw - 0.5)``. A missing window, or a non-positive
    volatility, leaves the raw weight at one half. The value on a session uses
    that session's close and earlier closes only.
    """
    if int(lookback) < 2:
        raise ValueError("lookback must be at least 2")
    tilt = float(shrink)
    if not np.isfinite(tilt) or tilt < 0.0 or tilt > 1.0 + 1e-12:
        raise ValueError("shrink must be in [0, 1]")
    spy = spy_close.astype(float).sort_index()
    sso = sso_close.astype(float).reindex(spy.index)
    upro = upro_close.astype(float).reindex(spy.index)
    if sso.isna().any() or upro.isna().any():
        raise ValueError("SSO or UPRO is missing a SPY session")
    dip = dip_on.reindex(spy.index)
    if dip.isna().any():
        raise ValueError("dip state is missing sessions")
    dip_flag = dip.astype(bool)
    core_vol = _vol(sso, lookback).where(dip_flag, _vol(spy, lookback))
    upro_vol = _vol(upro, lookback)
    valid = (core_vol > 0.0) & (upro_vol > 0.0)
    raw = (1.0 / upro_vol) / (1.0 / core_vol + 1.0 / upro_vol)
    raw = raw.where(valid, 0.5).fillna(0.5)
    weight = 0.5 + tilt * (raw - 0.5)
    weight = weight.clip(lower=0.0, upper=1.0)
    weight.name = "parity_target"
    return weight


def applied_sleeve_weight(
    target: pd.Series,
    trend_on: pd.Series,
    dip_on: pd.Series,
    mix: pd.Series,
) -> pd.Series:
    """Sleeve weight in force for the next session.

    While the trend is off the desired weight is one half. While it is on the
    desired weight is ``target``. The applied weight updates on a mix date, and
    on a close where the desired weight changes because the trend or the dip
    flipped. Otherwise it stays put, and the piles drift. A constant target of
    one half never changes the desired weight, so this series stays at one half.
    """
    desired_on = target.astype(float).sort_index()
    idx = desired_on.index
    trend = trend_on.reindex(idx)
    dip = dip_on.reindex(idx)
    calendar = mix.reindex(idx)
    if trend.isna().any() or dip.isna().any() or calendar.isna().any():
        raise ValueError("trend, dip, or mix is missing a target session")
    if not np.isfinite(desired_on.to_numpy()).all():
        raise ValueError("parity target is not finite")
    if (desired_on < -1e-8).any() or (desired_on > 1.0 + 1e-8).any():
        raise ValueError("parity target must be in [0, 1]")
    trend_np = trend.astype(bool).to_numpy()
    dip_np = dip.astype(bool).to_numpy()
    mix_np = calendar.astype(bool).to_numpy()
    raw = desired_on.to_numpy(dtype=float)
    out = np.empty(len(idx), dtype=float)
    held = 0.5
    prev_trend = False
    prev_dip = False
    for i in range(len(idx)):
        on = bool(trend_np[i])
        desired = float(raw[i]) if on else 0.5
        trend_flip = on != prev_trend
        dip_flip = bool(dip_np[i]) != prev_dip
        if i == 0 or bool(mix_np[i]) or ((trend_flip or dip_flip) and abs(desired - held) > 1e-10):
            held = desired
        out[i] = held
        prev_trend = on
        prev_dip = bool(dip_np[i])
    return pd.Series(out, index=idx, name="sleeve_weight")


def _kept_entry(iterations_path) -> dict | None:
    path = Path(iterations_path)
    if not path.exists():
        return None
    entries = json.loads(path.read_text())
    kept = [
        row for row in entries
        if row.get("kept") and row.get("status") == "tested" and row.get("overlay") == "sleeve_parity"
    ]
    if not kept:
        return None
    return kept[-1]


def _selection(entry: dict, as_of) -> tuple[int, float] | None:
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
        lookback = row.get("lookback")
        shrink = row.get("shrink")
        if lookback is None or shrink is None:
            raise DataError(f"kept sleeve parity {chosen} has no parameters")
        pair = (int(lookback), float(shrink))
        if not any(pair[0] == cell[0] and abs(pair[1] - cell[1]) <= 1e-12 for cell in cells()):
            raise DataError(f"kept sleeve parity {chosen} is outside the grid")
        if variant_name(*pair) != chosen:
            raise DataError(f"kept sleeve parity {chosen} does not match its parameters")
        return pair
    raise DataError(f"kept sleeve parity has no parameters for {chosen}")


def kept_sleeve_parity(iterations_path, spy_close: pd.Series, as_of=None):
    """Applied UPRO weight and the parameter record, or ``(None, None)``.

    A rejected iteration, and a pick of the live book, return ``(None, None)``.
    The weight uses closes at or before ``as_of`` only. SSO and UPRO are the
    same synthetic series the backtest trades.
    """
    entry = _kept_entry(iterations_path)
    if entry is None:
        return None, None
    prices = spy_close.dropna().astype(float).sort_index()
    if prices.empty:
        raise DataError("no closes for sleeve parity")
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
    lookback, shrink = pair
    from quantforge.engine.leverage import FINANCING_SPREAD, LEVERAGED_ETFS, synthesize_leveraged
    from quantforge.engine.schedule import rebalance_mask
    from quantforge.strategies.dipbuy import dip_active
    from quantforge.strategies.trend import trend_state

    # The signal builder's SPY close has no open or T-bill. Reload both so the
    # synthetic funds match the study. Sessions after ``as_of`` are dropped.
    from quantforge.data import YahooSource, load_bars

    frames = load_bars(YahooSource(), ["SPY", "^IRX"], start="1993-01-01")
    spy = frames["SPY"].loc[:stamp]
    irx = frames["^IRX"]["close"].astype(float).sort_index()
    if getattr(irx.index, "tz", None) is not None:
        irx.index = irx.index.tz_convert("America/New_York").tz_localize(None)
    rf = (irx.reindex(spy.index).ffill() / 100.0 / 252.0).shift(1).fillna(0.0)
    synth = {}
    for symbol, leverage in (("SSO", 2), ("UPRO", 3)):
        meta = LEVERAGED_ETFS[symbol]
        synth[leverage] = synthesize_leveraged(
            spy["open"], spy["close"], rf, leverage, meta["expense_ratio"], FINANCING_SPREAD,
        )
    trend = trend_state(spy["close"], 200, 0.02, "daily")
    dip = dip_active(spy["close"], "3_down_closes").reindex(spy.index).fillna(False)
    target = parity_target(
        spy["close"], synth[2]["close"], synth[3]["close"], dip, lookback, shrink,
    )
    applied = applied_sleeve_weight(target, trend, dip, rebalance_mask(spy.index, "quarterly"))
    info = {
        "parity_rule": variant_name(lookback, shrink),
        "parity_lookback": int(lookback),
        "parity_shrink": float(shrink),
        "parity_rebalance": "quarterly",
        "parity_live": False,
    }
    return applied, info
