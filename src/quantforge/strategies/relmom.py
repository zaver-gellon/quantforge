"""Relative-strength choice for the leveraged sleeve: UPRO or TQQQ.

The live sleeve is UPRO whenever SPY's 200-day band is on. This rule does not
move that band, the three-down dip, or the quarterly mix. It only chooses the
fund inside the sleeve. The alternative is a daily-reset 3x Nasdaq-100 fund,
the same leverage as UPRO, so a day that stays in the S&P fund is the live
book. A 2x Nasdaq fund would change the sleeve's exposure on those days, so
QLD is not a cell.

The score at t is the trailing total return of the synthetic 3x S&P fund minus
the same window of the synthetic 3x Nasdaq fund. Both series use the repo's
expense ratio and financing spread, and both use closes at t and earlier only.
The sleeve switches to TQQQ only when the Nasdaq fund leads by more than the
margin, and switches back to UPRO only when the S&P fund leads by more than
the margin. Inside the margin the previous fund is kept. Before either window
is complete the fund is UPRO.

The lookbacks and the margins below were fixed before this sample was scored.
Do not add a cell after seeing the result.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.data.base import DataError
from quantforge.engine.leverage import FINANCING_SPREAD, LEVERAGED_ETFS, synthesize_leveraged

# One step on one axis is a neighbor. 126 sessions sits between 63 and 252.
# A 5 point margin sits between no margin and 10 points.
LOOKBACKS = (63, 126, 252)
MARGINS = (0.0, 0.05, 0.10)
OFF_NAME = "rs_off"
SPY_FUND = "UPRO"
NASDAQ_FUND = "TQQQ"


def cells() -> list[tuple[int, float]]:
    return [(lookback, margin) for lookback in LOOKBACKS for margin in MARGINS]


def _margin_points(margin: float) -> int:
    return int(round(float(margin) * 100))


def _as_margin(margin: float) -> float:
    points = _margin_points(margin)
    for known in MARGINS:
        if _margin_points(known) == points:
            return float(known)
    raise ValueError(f"margin must be one of {MARGINS}")


def variant_name(lookback: int, margin: float) -> str:
    window = int(lookback)
    if window not in LOOKBACKS:
        raise ValueError(f"lookback must be one of {LOOKBACKS}")
    width = _as_margin(margin)
    return f"zrs_L{window:03d}_m{_margin_points(width):02d}"


def parse_cell(name: str) -> tuple[int, float]:
    for lookback, margin in cells():
        if variant_name(lookback, margin) == name:
            return lookback, margin
    raise ValueError(f"unknown relative-strength cell {name!r}")


def _normalize_index(index: pd.Index) -> pd.DatetimeIndex:
    book = pd.DatetimeIndex(pd.to_datetime(index))
    if getattr(book, "tz", None) is not None:
        book = book.tz_convert("America/New_York").tz_localize(None)
    book = pd.DatetimeIndex(book).normalize()
    if book.has_duplicates:
        raise ValueError("price index has duplicate sessions")
    return book


def _clean_close(name: str, series: pd.Series) -> pd.Series:
    if not isinstance(series, pd.Series):
        raise ValueError(f"{name} must be a series")
    prices = series.astype(float).sort_index()
    if getattr(prices.index, "tz", None) is not None:
        prices = prices.copy()
        prices.index = prices.index.tz_convert("America/New_York").tz_localize(None)
        prices.index = pd.DatetimeIndex(prices.index).normalize()
    prices = prices[~prices.index.duplicated(keep="last")]
    values = prices.to_numpy(dtype=float)
    prices = prices[np.isfinite(values) & (values > 0)]
    if prices.empty:
        raise ValueError(f"{name} has no finite positive closes")
    return prices


def nasdaq_sleeve(
    qqq_open: pd.Series,
    qqq_close: pd.Series,
    rf_daily: pd.Series,
    calendar: pd.Index,
) -> tuple[pd.Series, pd.DataFrame]:
    """Synthetic 3x QQQ on ``calendar``.

    The returned close is NaN before QQQ has a print, then carried forward
    across a missing session. That series is the one the score uses. The
    frame is finite on every calendar session so the engine can mark a day
    the sleeve is actually in TQQQ. Sessions before the first print are a
    flat placeholder and are not a score.
    """
    q_close = _clean_close("QQQ", qqq_close)
    q_open = _clean_close("QQQ open", qqq_open).reindex(q_close.index)
    if q_open.isna().any():
        q_open = q_open.fillna(q_close)
    if (q_open <= 0).any() or not np.isfinite(q_open.to_numpy()).all():
        raise ValueError("QQQ opens must be finite and positive")
    book = _normalize_index(calendar)
    rf = rf_daily.reindex(q_close.index).astype(float).ffill().fillna(0.0)
    meta = LEVERAGED_ETFS[NASDAQ_FUND]
    if int(meta["leverage"]) != 3:
        raise ValueError("TQQQ must stay a 3x fund to match the UPRO sleeve")
    synth = synthesize_leveraged(
        q_open, q_close, rf, meta["leverage"], meta["expense_ratio"], FINANCING_SPREAD,
    )
    scored = synth["close"].reindex(book).ffill()
    filled = synth.reindex(book).ffill().fillna(100.0)
    if not np.isfinite(filled.to_numpy()).all() or (filled.to_numpy() <= 0).any():
        raise ValueError("synthetic TQQQ prices are not finite and positive")
    scored.name = "tqqq_close"
    return scored, filled


def relative_state(
    upro_close: pd.Series,
    tqqq_close: pd.Series,
    lookback: int,
    margin: float,
    index: pd.Index,
) -> pd.Series:
    """True when the sleeve's next open should buy TQQQ instead of UPRO.

    The value at t uses closes at t and t minus ``lookback`` only. A window
    that is not yet complete keeps the previous fund, which starts as UPRO.
    Nothing in the state uses a later close.
    """
    window = int(lookback)
    if window not in LOOKBACKS:
        raise ValueError(f"lookback must be one of {LOOKBACKS}")
    width = _as_margin(margin)
    if width < 0:
        raise ValueError("margin must be non-negative")
    book = _normalize_index(index)
    up = upro_close.reindex(book).astype(float)
    nq = tqqq_close.reindex(book).astype(float)
    up_ret = up / up.shift(window) - 1.0
    nq_ret = nq / nq.shift(window) - 1.0
    gap = (nq_ret - up_ret).to_numpy(dtype=float)
    state = False
    out = np.zeros(len(book), dtype=bool)
    for i in range(len(book)):
        lead = gap[i]
        if np.isfinite(lead):
            if (not state) and lead > width:
                state = True
            elif state and lead < -width:
                state = False
        out[i] = state
    return pd.Series(out, index=book, name="nasdaq_on")


def _kept_entry(iterations_path) -> dict | None:
    path = Path(iterations_path)
    if not path.exists():
        return None
    entries = json.loads(path.read_text())
    kept = [
        row for row in entries
        if row.get("kept") and row.get("status") == "tested" and row.get("overlay") == "sleeve_rs"
    ]
    if not kept:
        return None
    return kept[-1]


def has_kept_relmom(iterations_path) -> bool:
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
        lookback = row.get("lookback")
        margin = row.get("margin")
        if lookback is None or margin is None:
            raise DataError(f"kept relative-strength rule {chosen} has no lookback or margin")
        pair = (int(lookback), _as_margin(margin))
        if pair not in cells():
            raise DataError(f"kept relative-strength rule {chosen} is outside the grid")
        if variant_name(*pair) != chosen:
            raise DataError(f"kept relative-strength rule {chosen} does not match its parameters")
        return chosen, pair[0], pair[1]
    raise DataError(f"kept relative-strength rule has no parameters for {chosen}")


def kept_relmom(
    iterations_path,
    spy_open: pd.Series,
    spy_close: pd.Series,
    qqq_open: pd.Series,
    qqq_close: pd.Series,
    rf_daily: pd.Series,
    as_of=None,
):
    """TQQQ flag for a kept relative-strength rule, or ``(None, None)``.

    True means the on-trend sleeve holds TQQQ. The parameters are the
    walk-forward pick in force on ``as_of``. Every price after ``as_of`` is
    dropped before the funds are built. A pick of the current UPRO sleeve
    returns ``(None, None)``. A rejected iteration also returns ``(None, None)``.
    """
    entry = _kept_entry(iterations_path)
    if entry is None:
        return None, None
    spy = _clean_close("SPY", spy_close)
    stamp = spy.index[-1] if as_of is None else pd.Timestamp(as_of)
    if getattr(stamp, "tzinfo", None) is not None:
        stamp = stamp.tz_convert("America/New_York").tz_localize(None)
    stamp = pd.Timestamp(stamp).normalize()
    visible_spy = spy.loc[:stamp]
    if visible_spy.empty:
        raise DataError("as_of is before the price history")
    rule, lookback, margin = _selection(entry, visible_spy.index[-1])
    if rule is None or lookback is None or margin is None:
        return None, None
    book = visible_spy.index
    spy_o = _clean_close("SPY open", spy_open).reindex(book).fillna(_clean_close("SPY", spy_close).reindex(book))
    q_close = _clean_close("QQQ", qqq_close).loc[:stamp]
    q_open = _clean_close("QQQ open", qqq_open).reindex(q_close.index).fillna(q_close)
    rf = rf_daily.reindex(book).astype(float).ffill().fillna(0.0)
    meta = LEVERAGED_ETFS[SPY_FUND]
    upro = synthesize_leveraged(
        spy_o, visible_spy, rf, meta["leverage"], meta["expense_ratio"], FINANCING_SPREAD,
    )
    scored, _filled = nasdaq_sleeve(q_open, q_close, rf, book)
    state = relative_state(upro["close"], scored, lookback, margin, book)
    info = {
        "rs_rule": rule,
        "rs_lookback": int(lookback),
        "rs_margin": float(margin),
        "rs_vehicle": NASDAQ_FUND,
        "rs_spy_fund": SPY_FUND,
        "rs_live": False,
        "rs_nasdaq": bool(state.iloc[-1]),
    }
    return state, info
