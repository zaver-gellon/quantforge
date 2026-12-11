"""Core plus a trend-gated sleeve. Decisions use the close; fills are next open."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from quantforge.calendar import next_nyse_session
from quantforge.engine.schedule import rebalance_mask
from quantforge.signals.schema import ALLOWED_TREND_TICKERS, validate_signal
from quantforge.strategies.dipbuy import dip_active

SLEEVE_SYMBOL = {1: "SPY", 2: "SSO", 3: "UPRO"}


@dataclass(frozen=True)
class TrendCoreSpec:
    """50/50 SPY + UPRO-when-trending is the default, not a fitted result.

    ``core_weight`` stays in ``core_symbol``. ``sleeve_weight`` is invested in
    the leveraged sleeve while the trend filter is on and in ``cash_symbol``
    (BIL) while it is off. ``freq`` is how often the filter is evaluated.
    ``rebalance`` is how often the mix is reset to those strategic weights.
    A trend flip between mix dates moves only the sleeve.
    """

    core_symbol: str = "SPY"
    core_weight: float = 0.5
    leverage: int = 3
    window: int = 200
    band: float = 0.02
    freq: str = "daily"
    rebalance: str = "quarterly"
    cash_symbol: str = "BIL"
    sleeve_weight: float | None = None

    def __post_init__(self):
        sleeve = self.sleeve_weight
        if sleeve is None:
            sleeve = round(1.0 - float(self.core_weight), 10)
        object.__setattr__(self, "sleeve_weight", float(sleeve))
        if self.leverage not in SLEEVE_SYMBOL:
            raise ValueError("leverage must be 1, 2, or 3")
        if self.core_weight < 0 or sleeve < 0 or self.core_weight + sleeve > 1 + 1e-8:
            raise ValueError("core and sleeve weights must be non-negative and sum to at most 1")
        if self.freq not in ("daily", "weekly", "monthly"):
            raise ValueError("freq must be daily, weekly, or monthly")
        if self.rebalance not in ("daily", "monthly", "quarterly"):
            raise ValueError("rebalance must be daily, monthly, or quarterly")
        if self.core_symbol not in ALLOWED_TREND_TICKERS or self.cash_symbol not in ALLOWED_TREND_TICKERS:
            raise ValueError("core and cash symbols must be SPY, UPRO, SSO, or BIL")

    @property
    def sleeve_symbol(self) -> str:
        return SLEEVE_SYMBOL[self.leverage]

    def name(self) -> str:
        core = int(round(self.core_weight * 100))
        sleeve = int(round(self.sleeve_weight * 100))
        band = int(round(self.band * 100))
        return (
            f"core{core}_slv{sleeve}_L{self.leverage}"
            f"_sma{self.window}_band{band}_{self.freq}_{self.rebalance}"
        )

    def params(self) -> dict:
        return {
            "core_symbol": self.core_symbol,
            "core_weight": self.core_weight,
            "sleeve_symbol": self.sleeve_symbol,
            "sleeve_weight": self.sleeve_weight,
            "leverage": self.leverage,
            "window": self.window,
            "band": self.band,
            "freq": self.freq,
            "rebalance": self.rebalance,
            "cash_symbol": self.cash_symbol,
        }


def trend_state(close: pd.Series, window: int, band: float = 0.0, freq: str = "daily") -> pd.Series:
    """True when the next session should be long the risky sleeve.

    The value at t uses the close at t and earlier bars only. With a band, the
    sleeve turns on only when price is above ``SMA * (1 + band)`` and turns off
    only when price is below ``SMA * (1 - band)``. Inside the band the previous
    state is kept, and the book stays off until the first real entry. Weekly
    evaluation updates only on the last session of each ISO week. Monthly
    evaluation updates only on month-end closes. Between those checks the
    previous state is carried forward. Before the SMA exists the state is off.
    """
    series = close.astype(float).sort_index()
    average = series.rolling(window, min_periods=window).mean()
    if freq == "daily":
        evaluate = np.ones(len(series), dtype=bool)
    elif freq in ("weekly", "monthly"):
        evaluate = rebalance_mask(series.index, freq).to_numpy()
    else:
        raise ValueError("freq must be daily, weekly, or monthly")
    prices = series.to_numpy(dtype=float)
    means = average.to_numpy(dtype=float)
    state = False
    out = np.zeros(len(series), dtype=bool)
    for i in range(len(series)):
        if evaluate[i] and np.isfinite(means[i]) and np.isfinite(prices[i]):
            upper = prices[i] > means[i] * (1.0 + band)
            lower = prices[i] < means[i] * (1.0 - band)
            if upper:
                state = True
            elif lower:
                state = False
        out[i] = state
    return pd.Series(out, index=series.index, name="trend_on")


def _take_sleeve_slice(weights: dict[str, float], sleeve_symbol: str, symbol: str, weight: float) -> dict[str, float]:
    """Move ``weight`` of the book from the leveraged sleeve into ``symbol``."""
    take = round(float(weight), 6)
    if take <= 0.0:
        return dict(weights)
    out = dict(weights)
    held = float(out.get(sleeve_symbol, 0.0))
    if held + 1e-8 < take:
        raise ValueError("the leveraged sleeve is smaller than the diversifier slice")
    left = round(held - take, 6)
    if left > 1e-12:
        out[sleeve_symbol] = left
    else:
        out.pop(sleeve_symbol, None)
    out[symbol] = round(float(out.get(symbol, 0.0)) + take, 6)
    return out


def _swap_sleeve(
    weights: dict[str, float],
    sleeve_symbol: str,
    vehicle: str,
    budget: float,
) -> dict[str, float]:
    """Move the on-trend sleeve budget from UPRO onto ``vehicle``."""
    if not vehicle or vehicle == sleeve_symbol:
        raise ValueError(f"sleeve vehicle must differ from {sleeve_symbol}")
    out = dict(weights)
    held = float(out.get(sleeve_symbol, 0.0))
    move = min(held, float(budget))
    if move <= 1e-12:
        raise ValueError("the leveraged sleeve is not in the book to rotate")
    left = round(held - move, 6)
    if left > 1e-12:
        out[sleeve_symbol] = left
    else:
        out.pop(sleeve_symbol, None)
    out[vehicle] = round(float(out.get(vehicle, 0.0)) + move, 6)
    return out


def _retarget_sleeve(
    weights: dict[str, float],
    sleeve_symbol: str,
    vehicle: str,
    budget: float,
) -> dict[str, float]:
    """Move the on-trend sleeve budget from UPRO onto SSO or SPY."""
    if vehicle not in ("SSO", "SPY"):
        raise ValueError(f"unknown event vehicle {vehicle!r}")
    out = dict(weights)
    held = float(out.get(sleeve_symbol, 0.0))
    move = min(held, float(budget))
    if move <= 1e-12:
        raise ValueError("the UPRO sleeve is not in the book to move")
    left = round(held - move, 6)
    if left > 1e-12:
        out[sleeve_symbol] = left
    else:
        out.pop(sleeve_symbol, None)
    out[vehicle] = round(float(out.get(vehicle, 0.0)) + move, 6)
    return out


def _relocate_sleeve_cash(
    weights: dict[str, float],
    cash_symbol: str,
    sleeve_weight: float,
    symbol: str,
) -> dict[str, float]:
    """Move the sleeve budget from cash into ``symbol``. Core cash stays put."""
    budget = round(float(sleeve_weight), 6)
    if budget <= 0.0:
        return dict(weights)
    out = dict(weights)
    held = float(out.get(cash_symbol, 0.0))
    move = min(held, budget)
    if move <= 1e-12:
        raise ValueError("sleeve cash is not in the book to move into the diversifier")
    out[symbol] = round(float(out.get(symbol, 0.0)) + move, 6)
    left = round(held - move, 6)
    if left > 1e-12:
        out[cash_symbol] = left
    else:
        out.pop(cash_symbol, None)
    return out


def strategic_weights(
    spec: TrendCoreSpec,
    trend_on: bool,
    dip_on: bool = False,
    sleeve_fraction: float = 1.0,
    core_hold: float = 1.0,
    trend_is_on: bool | None = None,
    dip_boost: float | None = None,
    sleeve_unlevered: bool = False,
    sleeve_upro_share: float | None = None,
) -> dict[str, float]:
    """Strategic weights. A dip moves part of the core from SPY to SSO and leaves the sleeve budget alone.

    ``sleeve_fraction`` is the share of the sleeve budget kept in the leveraged
    fund while the trend is on. The rest of that budget is cash. The fraction
    is ignored when the trend is off. ``core_hold`` is the share of the core
    budget left in SPY or SSO while the equity trend is off. The rest of that
    budget is cash. It is ignored while the equity trend is on. ``trend_is_on``
    is that equity trend when a credit hedge has already turned ``trend_on``
    into the sleeve flag. When it is omitted, the sleeve flag is the equity trend.
    ``dip_boost`` is the share of the invested core held in SSO. When it is
    omitted, the whole invested core is SSO if ``dip_on`` and SPY otherwise.
    ``sleeve_unlevered`` puts the sleeve budget in the core symbol instead of
    the leveraged fund. It applies only while the equity trend is on, and the
    dip does not cover that stake. ``sleeve_upro_share`` is the share of the
    sleeve budget held in the leveraged fund while the sleeve is on. The rest
    of that budget is the core symbol, not cash. It is ignored when the sleeve
    is off. A missing share leaves the whole sleeve in the leveraged fund.
    """
    raw: dict[str, float] = {}

    def add(symbol: str, weight: float) -> None:
        if weight > 0:
            raw[symbol] = raw.get(symbol, 0.0) + float(weight)

    equity_trend = bool(trend_on) if trend_is_on is None else bool(trend_is_on)
    hold = 1.0 if equity_trend else min(1.0, max(0.0, float(core_hold)))
    fraction = min(1.0, max(0.0, float(sleeve_fraction))) if trend_on else 0.0
    if dip_boost is None:
        boost = 1.0 if dip_on else 0.0
    else:
        boost = min(1.0, max(0.0, float(dip_boost)))
    add(spec.core_symbol, spec.core_weight * hold * (1.0 - boost))
    add("SSO", spec.core_weight * hold * boost)
    if sleeve_upro_share is not None and bool(trend_on):
        if bool(sleeve_unlevered):
            raise ValueError("vol gear and an unlevered sleeve cannot both apply")
        share = min(1.0, max(0.0, float(sleeve_upro_share)))
        add(spec.sleeve_symbol, spec.sleeve_weight * share)
        add(spec.core_symbol, spec.sleeve_weight * (1.0 - share))
        add(spec.cash_symbol, spec.core_weight * (1.0 - hold))
    elif bool(sleeve_unlevered) and equity_trend:
        add(spec.core_symbol, spec.sleeve_weight)
        add(spec.cash_symbol, spec.core_weight * (1.0 - hold))
    else:
        add(spec.sleeve_symbol, spec.sleeve_weight * fraction)
        add(spec.cash_symbol, spec.sleeve_weight * (1.0 - fraction) + spec.core_weight * (1.0 - hold))
    rounded = {symbol: round(weight, 6) for symbol, weight in raw.items() if round(weight, 6) > 0}
    total = sum(rounded.values())
    if total > 1.0:
        largest = max(rounded, key=rounded.get)
        rounded[largest] = round(rounded[largest] - (total - 1.0), 6)
        if rounded[largest] <= 0:
            del rounded[largest]
    return rounded


def build_trend_signal(
    spec: TrendCoreSpec,
    spy_close: pd.Series,
    as_of=None,
    strategy_id: str = "trend_core",
    generated_at: str | None = None,
    apply_dip: bool = True,
    dip_rule: str = "3_down_closes",
    dip_hold: int = 5,
    hedge_on: pd.Series | None = None,
    hedge_rule: str | None = None,
    hedge_info: dict | None = None,
    sleeve_scale: pd.Series | None = None,
    vol_info: dict | None = None,
    trend_override: pd.Series | None = None,
    vote_info: dict | None = None,
    confirm_info: dict | None = None,
    dd_info: dict | None = None,
    idle_on: pd.Series | None = None,
    idle_ready: pd.Series | None = None,
    idle_symbol: str | None = None,
    idle_info: dict | None = None,
    core_hold: pd.Series | None = None,
    core_hold_info: dict | None = None,
    curve_on: pd.Series | None = None,
    curve_info: dict | None = None,
    dip_boost: pd.Series | None = None,
    dip_size_info: dict | None = None,
    drift_mix: pd.Series | None = None,
    drift_info: dict | None = None,
    sym_mix: pd.Series | None = None,
    sym_info: dict | None = None,
    sleeve_fast: pd.Series | None = None,
    sleeve_gear_info: dict | None = None,
    ema_info: dict | None = None,
    sleeve_cash_on: pd.Series | None = None,
    sleeve_cash_ready: pd.Series | None = None,
    sleeve_cash_symbol: str | None = None,
    sleeve_cash_info: dict | None = None,
    sleeve_upro_share: pd.Series | None = None,
    vol_gear_info: dict | None = None,
    cushion_share: pd.Series | None = None,
    cushion_info: dict | None = None,
    bill_share: pd.Series | None = None,
    bill_info: dict | None = None,
    pause_share: pd.Series | None = None,
    pause_info: dict | None = None,
    term_share: pd.Series | None = None,
    term_info: dict | None = None,
    vix_share: pd.Series | None = None,
    vix_level_info: dict | None = None,
    slope_share: pd.Series | None = None,
    slope_info: dict | None = None,
    slice_symbol: str | None = None,
    slice_weight: float | None = None,
    slice_ready: pd.Series | None = None,
    slice_info: dict | None = None,
    dip_hold_flag: pd.Series | None = None,
    dip_hold_info: dict | None = None,
    reentry_info: dict | None = None,
    exit_info: dict | None = None,
    breaker_info: dict | None = None,
    mom_info: dict | None = None,
    dip_cut_info: dict | None = None,
    cadence_info: dict | None = None,
    dip_mr_flag: pd.Series | None = None,
    dip_mr_info: dict | None = None,
    turn_on: pd.Series | None = None,
    turn_info: dict | None = None,
    ts_on: dict | None = None,
    ts_info: dict | None = None,
    parity_weight: pd.Series | None = None,
    parity_info: dict | None = None,
    vix_cap_info: dict | None = None,
    dip_depth_info: dict | None = None,
    event_on: pd.Series | None = None,
    event_info: dict | None = None,
    consensus_info: dict | None = None,
    rs_on: pd.Series | None = None,
    rs_info: dict | None = None,
    vol_step_vehicle: pd.Series | None = None,
    vol_step_info: dict | None = None,
) -> dict:
    """Target weights for the next NYSE session after ``as_of``.

    The default book is half SPY and half UPRO while SPY is above its 200-day
    SMA by 2% (enter above 1.02x, exit below 0.98x, hold the previous state in
    between). The UPRO half is replaced by BIL when the trend is off. After
    three strictly down SPY closes, only the SPY half switches to SSO, for at
    most five sessions or until the first up close. The UPRO half is not resized.
    ``hedge_on`` true at the signal close moves that sleeve to BIL instead.
    ``sleeve_scale`` at the signal close is the fraction of the sleeve left in
    the leveraged fund when the sleeve is on. A missing scale leaves it at 1.
    ``trend_override`` replaces the single-average state. It is used only when
    a walk-forward vote or confirmation rule cleared the materiality bar.
    ``consensus_info`` records a kept vote of SPY, QQQ, IWM, and RSP. The
    sleeve state is ``trend_override``. It does not change the weights by itself.
    ``confirm_info`` marks a kept N-day confirmation of the band. ``dd_info`` marks a scale
    that came from a kept trailing-peak stop.     ``idle_symbol`` is set only when
    a walk-forward diversifier cleared the materiality bar. While the equity
    trend is off and ``idle_ready`` is true, the whole book holds that asset
    if ``idle_on`` is true and BIL if it is false. ``core_hold`` is the share
    of the core budget left in equities while the equity trend is off, and only
    when a walk-forward core-hold rule cleared the materiality bar.
    ``curve_on`` true at the signal close parks the whole book in BIL. It is
    set only when a walk-forward yield-curve clock cleared the materiality bar.
    ``dip_boost`` is the share of the invested core held in SSO. It is set only
    when a walk-forward sized dip, or a walk-forward VIX cap on that dip,
    cleared the materiality bar. A missing series leaves the three-down-close
    overlay at a full SSO swap. ``vix_cap_info`` records the kept cap. It does
    not change the weights beyond ``dip_boost``. ``dip_depth_info`` records a
    kept rule that scales that same share by the drawdown from the 252-session
    high. It does not change the weights beyond ``dip_boost``.
    ``drift_mix`` replaces the quarterly mix date when a walk-forward drift
    band cleared the materiality bar and the cell in force is not the calendar.
    True at the signal close resets both piles at the next open. Dates after
    ``as_of`` are ignored. A missing value on or before ``as_of`` is an error.
    ``sym_mix`` is that same replacement when a walk-forward two-sided drift
    band cleared the bar. It cannot replace the calendar together with
    ``drift_mix``.
    ``sleeve_fast`` is set only when a walk-forward sleeve-gear rule cleared
    the materiality bar. False at the signal close, while the equity trend is
    on and no credit hedge has moved the sleeve, holds that sleeve in SPY
    instead of the leveraged fund. The dip does not cover that stake. True
    leaves the sleeve in the leveraged fund. The flag is ignored while the
    equity trend is off. ``ema_info`` records a kept exponential filter when
    ``trend_override`` is that filter. It does not change the weights.
    ``sleeve_cash_symbol`` is set only when a walk-forward sleeve diversifier
    cleared the materiality bar. While the equity trend is off, the filter is
    ready, and ``sleeve_cash_on`` is true, the sleeve budget is held in that
    asset instead of BIL. The core is not moved. The flag is ignored while the
    equity trend is on.
    ``turn_on`` is set only when a walk-forward turn-of-month tilt cleared the
    materiality bar. True at the signal close means the next session is inside
    the kept window. While the equity trend is on and the book is not parked
    by the yield-curve clock, the core and sleeve targets become the raised
    weights in ``turn_info``. While the trend is off the window does not
    change the book. A missing series leaves the 50/50 targets.
    ``parity_weight`` is set only when a walk-forward inverse-vol split cleared
    the materiality bar. It is the UPRO weight for the next session. While the
    equity trend is on and the book is not parked, the core weight is one minus
    that and the sleeve weight is that. While the trend is off the series is
    one half and the book is unchanged. A missing series leaves the 50/50 targets.
    ``ts_on`` is set only when a walk-forward time-series sleeve cleared the
    materiality bar. Each asset is held, for an equal share of ``ts_weight``,
    when its own flag is true. The equity book is scaled by one minus that
    weight whether or not the equity trend is on. An asset that is off adds
    its share to cash. A missing series leaves the book unscaled.
    ``sleeve_upro_share`` is set only when a walk-forward vol-gear rule cleared
    the materiality bar. While the sleeve is on, that share of the sleeve
    budget is UPRO and the rest is SPY. The dip does not cover the SPY stake.
    The share is ignored while the sleeve is off.
    ``cushion_share`` is that same blend when a walk-forward cushion scale
    cleared the bar. It cannot be set together with ``sleeve_upro_share``.
    ``bill_share`` is that same blend when a walk-forward bill-yield gear
    cleared the bar. It cannot be set together with either of those shares.
    While the sleeve is on and the bill yield is expensive, the share is the
    kept floor and the rest of the sleeve is SPY.
    ``pause_share`` is that same blend when a walk-forward down-streak pause
    cleared the bar. It cannot be set together with any of those shares.
    While the sleeve is on and a short run of down closes is still in force,
    the share is the kept floor and the rest of the sleeve is SPY.
    ``term_share`` is that same blend when a walk-forward VIX term-structure
    gate cleared the bar. It cannot be set together with any of those shares.
    While the sleeve is on and the kept ratio threshold is still in force,
    the share is the kept floor and the rest of the sleeve is SPY.
    ``vix_share`` is that same blend when a walk-forward VIX level gate
    cleared the bar. It cannot be set together with any of those shares.
    While the sleeve is on and the kept VIX level is stressed, the share is
    0 and the rest of the sleeve is SPY.
    ``slope_share`` is that same blend when a walk-forward SMA slope gate
    cleared the bar. It cannot be set together with any of those shares.
    While the sleeve is on and the 200-day average is not strictly rising
    over the kept lookback, the share is 0 and the rest of the sleeve is SPY.
    ``slice_symbol`` is set only when a walk-forward on-trend slice cleared
    the materiality bar. While the sleeve is on and ``slice_ready`` is true,
    ``slice_weight`` of the book is moved from the leveraged sleeve into that
    asset.     The slice is not held while the sleeve is off.
    ``dip_hold_flag`` replaces the three-down overlay's exit when a walk-forward
    hold rule cleared the materiality bar. It is the decision to hold SSO in
    the core on the next session. It cannot be set together with a sized dip.
    ``reentry_info`` records a kept delay of the sleeve's re-entry. The delayed
    state is ``trend_override``. The exit is still the first close below the
    lower band. It does not change the weights by itself.
    ``exit_info`` records a kept delay of the sleeve's exit. The delayed state
    is ``trend_override``. The entry is still the first close above the upper
    band. It does not change the weights by itself.
    ``breaker_info`` records a kept book-level drawdown breaker. The sleeve
    scale is ``sleeve_scale``: 0 while the breaker is on, so the UPRO budget
    is cash, and 1 otherwise. It cannot be set together with a trailing-peak
    stop.
    ``mom_info`` records a kept absolute-momentum ensemble. The sleeve state
    is ``trend_override``. It does not change the weights by itself.
    ``cadence_info`` records a kept weekly or monthly evaluation of the same
    200-day band. The sleeve state is ``trend_override``. The published
    ``freq`` becomes that cadence. It does not change the weights by itself.
    ``dip_cut_info`` records a kept off-trend dip cut. The invested share is
    ``core_hold`` and the SSO share of that stake is ``dip_boost``. The
    published dip flag stays the live hold clock.
    ``dip_mr_flag`` replaces the three-down trigger when a walk-forward
    RSI(2) overlay cleared the materiality bar. True at the signal close
    holds the core in SSO on the next session. It cannot be set together
    with a sized dip, a dip-hold exit, or an off-trend dip cut.
    ``dip_mr_info`` records that cell. When it is not the live three-down
    book, ``dip_rule`` becomes the cell name.
    ``rs_on`` is true when a kept relative-strength rule holds the on-trend
    sleeve in TQQQ instead of UPRO. The flag at the close is filled on the
    next session, and only while the sleeve is on. ``rs_info`` records the
    cell. It cannot be set together with an event-day rule.
    """
    if breaker_info and dd_info:
        raise ValueError("a trailing-peak stop and a book drawdown breaker cannot both be kept")
    close = spy_close.dropna().astype(float).sort_index()
    if close.empty:
        raise ValueError("SPY close series is empty")
    if trend_override is None:
        state = trend_state(close, spec.window, spec.band, spec.freq)
    else:
        state = trend_override.reindex(close.index)
    if as_of is None:
        as_of_ts = close.index[-1]
    else:
        as_of_ts = pd.Timestamp(as_of)
        if as_of_ts.tzinfo is not None:
            as_of_ts = as_of_ts.tz_convert("America/New_York").tz_localize(None)
        as_of_ts = as_of_ts.normalize()
    history = state.loc[:as_of_ts]
    if history.empty:
        raise ValueError("as_of is before the price history")
    as_of_ts = history.index[-1]
    history = state.loc[:as_of_ts]
    if history.isna().any():
        raise ValueError("trend override is missing sessions at or before as_of")
    history = history.astype(bool)
    visible = close.loc[:as_of_ts]
    if dip_boost is not None and dip_hold_flag is not None:
        raise ValueError("a sized dip and a dip-hold exit cannot both be kept")
    if dip_cut_info is not None and dip_hold_flag is not None:
        raise ValueError("an off-trend dip cut and a dip-hold exit cannot both be kept")
    if dip_cut_info is not None and dip_size_info is not None:
        raise ValueError("an off-trend dip cut and a sized dip cannot both be kept")
    if dip_mr_flag is not None and dip_hold_flag is not None:
        raise ValueError("a mean-reversion dip trigger and a dip-hold exit cannot both be kept")
    if dip_mr_flag is not None and dip_boost is not None:
        raise ValueError("a mean-reversion dip trigger and a sized dip cannot both be kept")
    if dip_mr_flag is not None and dip_cut_info is not None:
        raise ValueError("a mean-reversion dip trigger and an off-trend dip cut cannot both be kept")
    if dip_boost is not None:
        aligned_boost = dip_boost.reindex(visible.index).astype(float)
        if aligned_boost.isna().any() or not np.isfinite(aligned_boost.to_numpy(dtype=float)).all():
            raise ValueError("dip boost is missing sessions at or before as_of")
        if (aligned_boost < -1e-12).any() or (aligned_boost > 1.0 + 1e-12).any():
            raise ValueError("dip boost must be in [0, 1]")
        boost_now = min(1.0, max(0.0, float(aligned_boost.iloc[-1])))
        boost_prev = min(1.0, max(0.0, float(aligned_boost.iloc[-2]))) if len(aligned_boost) > 1 else 0.0
    elif dip_hold_flag is not None:
        aligned_hold = dip_hold_flag.reindex(visible.index)
        if aligned_hold.isna().any():
            raise ValueError("dip hold flag is missing sessions at or before as_of")
        aligned_hold = aligned_hold.astype(bool)
        boost_now = 1.0 if bool(aligned_hold.iloc[-1]) else 0.0
        boost_prev = 1.0 if len(aligned_hold) > 1 and bool(aligned_hold.iloc[-2]) else 0.0
    elif dip_mr_flag is not None:
        aligned_mr = dip_mr_flag.reindex(visible.index)
        if aligned_mr.isna().any():
            raise ValueError("dip mean-reversion flag is missing sessions at or before as_of")
        aligned_mr = aligned_mr.astype(bool)
        boost_now = 1.0 if bool(aligned_mr.iloc[-1]) else 0.0
        boost_prev = 1.0 if len(aligned_mr) > 1 and bool(aligned_mr.iloc[-2]) else 0.0
    else:
        dips = dip_active(visible, dip_rule, dip_hold) if apply_dip else pd.Series(False, index=visible.index)
        dip_flag = bool(dips.iloc[-1]) if len(dips) else False
        prev_flag = bool(dips.iloc[-2]) if len(dips) > 1 else False
        boost_now = 1.0 if dip_flag else 0.0
        boost_prev = 1.0 if prev_flag else 0.0
    on = bool(history.iloc[-1])
    dip_on = boost_now > 1e-12
    previous = bool(history.iloc[-2]) if len(history) > 1 else None
    hedge_now = False
    hedge_prev = False
    if hedge_on is not None:
        hedge = hedge_on.reindex(visible.index).fillna(False).astype(bool)
        if len(hedge):
            hedge_now = bool(hedge.iloc[-1])
        if len(hedge) > 1:
            hedge_prev = bool(hedge.iloc[-2])
    idle_now = False
    idle_prev = False
    ready_now = False
    ready_prev = False
    if idle_symbol is not None:
        if idle_on is None or idle_ready is None:
            raise ValueError("idle symbol requires idle_on and idle_ready")
        aligned_idle = idle_on.reindex(visible.index)
        aligned_ready = idle_ready.reindex(visible.index)
        if aligned_idle.isna().any() or aligned_ready.isna().any():
            raise ValueError("idle state is missing sessions at or before as_of")
        aligned_idle = aligned_idle.astype(bool)
        aligned_ready = aligned_ready.astype(bool)
        idle_now = bool(aligned_idle.iloc[-1])
        ready_now = bool(aligned_ready.iloc[-1])
        if len(aligned_idle) > 1:
            idle_prev = bool(aligned_idle.iloc[-2])
            ready_prev = bool(aligned_ready.iloc[-2])
    sleeve_on = on and not hedge_now
    fraction = 1.0 if sleeve_on else 0.0
    hold_now = 1.0
    hold_prev = 1.0
    if core_hold is not None:
        aligned_hold = core_hold.reindex(visible.index).astype(float)
        if aligned_hold.isna().any() or not np.isfinite(aligned_hold.to_numpy()).all():
            raise ValueError("core hold is missing sessions at or before as_of")
        if (aligned_hold < -1e-12).any() or (aligned_hold > 1.0 + 1e-12).any():
            raise ValueError("core hold must be in [0, 1]")
        hold_now = min(1.0, max(0.0, float(aligned_hold.iloc[-1])))
        if len(aligned_hold) > 1:
            hold_prev = min(1.0, max(0.0, float(aligned_hold.iloc[-2])))
    curve_now = False
    curve_prev = False
    if curve_on is not None:
        aligned_curve = curve_on.reindex(visible.index)
        if aligned_curve.isna().any():
            raise ValueError("yield-curve clock is missing sessions at or before as_of")
        aligned_curve = aligned_curve.astype(bool)
        curve_now = bool(aligned_curve.iloc[-1])
        if len(aligned_curve) > 1:
            curve_prev = bool(aligned_curve.iloc[-2])
    turn_window_now = False
    turn_window_prev = False
    turn_core = float(spec.core_weight)
    turn_sleeve = float(spec.sleeve_weight)
    if turn_on is not None:
        if turn_info is None:
            raise ValueError("a turn-of-month tilt requires its parameter record")
        if (
            sleeve_scale is not None
            or sleeve_fast is not None
            or sleeve_upro_share is not None
            or cushion_share is not None
            or bill_share is not None
            or pause_share is not None
            or term_share is not None
            or vix_share is not None
            or slope_share is not None
            or vol_step_vehicle is not None
            or slice_symbol is not None
        ):
            raise ValueError("a turn-of-month tilt and another sleeve rule cannot both be kept")
        turn_core = float(turn_info["turn_core_weight"])
        turn_sleeve = float(turn_info["turn_sleeve_weight"])
        if (
            not np.isfinite(turn_core)
            or not np.isfinite(turn_sleeve)
            or turn_core < 0
            or turn_sleeve < 0
            or turn_core + turn_sleeve > 1 + 1e-8
        ):
            raise ValueError("turn-of-month weights must be non-negative and sum to at most 1")
        aligned_turn = turn_on.reindex(visible.index)
        if aligned_turn.isna().any():
            raise ValueError("turn-of-month window is missing sessions at or before as_of")
        aligned_turn = aligned_turn.astype(bool)
        turn_window_now = bool(aligned_turn.iloc[-1])
        if len(aligned_turn) > 1:
            turn_window_prev = bool(aligned_turn.iloc[-2])
    prev_on = False if previous is None else bool(previous)
    turn_applied_now = bool(turn_window_now and on and not hedge_now and not curve_now)
    turn_applied_prev = bool(
        turn_window_prev and prev_on and not hedge_prev and not curve_prev and previous is not None
    )
    turn_changed = bool(turn_on is not None and previous is not None and turn_applied_now != turn_applied_prev)
    ts_now: dict[str, bool] = {}
    ts_prev: dict[str, bool] = {}
    ts_weight = None
    if ts_info is not None or ts_on is not None:
        if ts_info is None or ts_on is None:
            raise ValueError("a time-series sleeve requires its states and its parameter record")
        if (
            idle_symbol is not None
            or sleeve_cash_symbol is not None
            or slice_symbol is not None
            or turn_on is not None
        ):
            raise ValueError("a time-series sleeve and another diversifier cannot both be kept")
        from quantforge.strategies.tssleeve import ASSETS

        if tuple(ts_on) != ASSETS:
            raise ValueError("time-series sleeve assets do not match the fixed basket")
        ts_weight = float(ts_info["ts_weight"])
        if not np.isfinite(ts_weight) or not 0.0 < ts_weight < 1.0:
            raise ValueError("time-series sleeve weight must be in (0, 1)")
        for symbol in ASSETS:
            aligned_ts = ts_on[symbol].reindex(visible.index)
            if aligned_ts.isna().any():
                raise ValueError(f"{symbol} trend is missing sessions at or before as_of")
            aligned_ts = aligned_ts.astype(bool)
            ts_now[symbol] = bool(aligned_ts.iloc[-1])
            if len(aligned_ts) > 1:
                ts_prev[symbol] = bool(aligned_ts.iloc[-2])
    ts_changed = bool(
        ts_weight is not None and previous is not None and any(
            ts_now[symbol] != ts_prev.get(symbol, False) for symbol in ts_now
        )
    )
    hold_changed = abs((1.0 if on else hold_now) - (1.0 if prev_on else hold_prev)) > 1e-8
    fast_now = True
    fast_prev = True
    if sleeve_fast is not None:
        aligned_fast = sleeve_fast.reindex(visible.index)
        if aligned_fast.isna().any():
            raise ValueError("sleeve gear is missing sessions at or before as_of")
        aligned_fast = aligned_fast.astype(bool)
        fast_now = bool(aligned_fast.iloc[-1])
        if len(aligned_fast) > 1:
            fast_prev = bool(aligned_fast.iloc[-2])
    unlevered_now = bool(sleeve_on and not fast_now)
    prev_sleeve_on = bool(prev_on and not hedge_prev)
    unlevered_prev = bool(prev_sleeve_on and not fast_prev)
    if cushion_share is not None and sleeve_upro_share is not None:
        raise ValueError("a cushion scale and a realized-vol gear cannot both be kept")
    if bill_share is not None and (cushion_share is not None or sleeve_upro_share is not None):
        raise ValueError("a bill-yield gear and another sleeve blend cannot both be kept")
    if pause_share is not None and (
        bill_share is not None or cushion_share is not None or sleeve_upro_share is not None
    ):
        raise ValueError("a down-streak pause and another sleeve blend cannot both be kept")
    if slope_share is not None and (
        vix_share is not None
        or term_share is not None
        or pause_share is not None
        or bill_share is not None
        or cushion_share is not None
        or sleeve_upro_share is not None
        or vol_step_vehicle is not None
    ):
        raise ValueError("an SMA slope gate and another sleeve blend cannot both be kept")
    if vix_share is not None and (
        term_share is not None
        or pause_share is not None
        or bill_share is not None
        or cushion_share is not None
        or sleeve_upro_share is not None
    ):
        raise ValueError("a VIX level gate and another sleeve blend cannot both be kept")
    if term_share is not None and (
        pause_share is not None
        or bill_share is not None
        or cushion_share is not None
        or sleeve_upro_share is not None
    ):
        raise ValueError("a VIX term-structure gate and another sleeve blend cannot both be kept")
    if slope_share is not None:
        blend_share = slope_share
        blend_label = "sma_slope"
    elif vix_share is not None:
        blend_share = vix_share
        blend_label = "vix_level"
    elif term_share is not None:
        blend_share = term_share
        blend_label = "term_gate"
    elif pause_share is not None:
        blend_share = pause_share
        blend_label = "streak_pause"
    elif bill_share is not None:
        blend_share = bill_share
        blend_label = "bill_gear"
    else:
        blend_share = cushion_share if cushion_share is not None else sleeve_upro_share
        blend_label = "cushion" if cushion_share is not None else "vol_gear"
    share_now = 1.0
    share_prev = 1.0
    if blend_share is not None:
        if sleeve_fast is not None:
            raise ValueError("a scaled sleeve and a trend sleeve gear cannot both be kept")
        if sleeve_scale is not None:
            raise ValueError("a scaled sleeve and a cash sleeve scale cannot both be kept")
        aligned_share = blend_share.reindex(visible.index).astype(float)
        if aligned_share.isna().any() or not np.isfinite(aligned_share.to_numpy(dtype=float)).all():
            raise ValueError("sleeve share is missing sessions at or before as_of")
        if (aligned_share < -1e-12).any() or (aligned_share > 1.0 + 1e-12).any():
            raise ValueError("sleeve share must be in [0, 1]")
        share_now = min(1.0, max(0.0, float(aligned_share.iloc[-1])))
        if len(aligned_share) > 1:
            share_prev = min(1.0, max(0.0, float(aligned_share.iloc[-2])))
    blend_changed = (
        blend_share is not None
        and sleeve_on
        and prev_sleeve_on
        and abs(share_now - share_prev) > 1e-8
    )
    gear_changed = (
        unlevered_now != unlevered_prev
        and bool(on) == bool(prev_on)
        and bool(on)
        and not hedge_now
        and not hedge_prev
    )
    sleeve_cash_now = False
    sleeve_cash_prev = False
    if sleeve_cash_symbol is not None:
        if idle_symbol is not None:
            raise ValueError("a sleeve diversifier and a whole-book diversifier cannot both be kept")
        if sleeve_cash_on is None or sleeve_cash_ready is None:
            raise ValueError("sleeve diversifier requires its state and ready series")
        aligned_cash_on = sleeve_cash_on.reindex(visible.index)
        aligned_cash_ready = sleeve_cash_ready.reindex(visible.index)
        if aligned_cash_on.isna().any() or aligned_cash_ready.isna().any():
            raise ValueError("sleeve diversifier is missing sessions at or before as_of")
        aligned_cash_on = aligned_cash_on.astype(bool)
        aligned_cash_ready = aligned_cash_ready.astype(bool)
        sleeve_cash_now = (not on) and bool(aligned_cash_on.iloc[-1]) and bool(aligned_cash_ready.iloc[-1])
        if len(aligned_cash_on) > 1:
            sleeve_cash_prev = (
                (not prev_on) and bool(aligned_cash_on.iloc[-2]) and bool(aligned_cash_ready.iloc[-2])
            )
    sleeve_cash_changed = bool(
        sleeve_cash_symbol is not None
        and previous is not None
        and bool(on) == bool(previous)
        and sleeve_cash_now != sleeve_cash_prev
    )
    slice_now = False
    slice_prev = False
    slice_ready_now = False
    if slice_symbol is not None:
        if slice_weight is None or slice_ready is None:
            raise ValueError("an on-trend slice requires its weight and ready series")
        if slice_weight <= 0.0 or slice_weight > float(spec.sleeve_weight) + 1e-8:
            raise ValueError("slice weight must lie inside the sleeve budget")
        if idle_symbol is not None:
            raise ValueError("an on-trend slice and a whole-book diversifier cannot both be kept")
        if sleeve_cash_symbol is not None:
            raise ValueError("an on-trend slice and an off-trend sleeve diversifier cannot both be kept")
        if blend_share is not None or sleeve_fast is not None or vol_step_vehicle is not None:
            raise ValueError("an on-trend slice and another sleeve blend cannot both be kept")
        aligned_slice_ready = slice_ready.reindex(visible.index)
        if aligned_slice_ready.isna().any():
            raise ValueError("on-trend slice ready series is missing sessions at or before as_of")
        aligned_slice_ready = aligned_slice_ready.astype(bool)
        slice_ready_now = bool(aligned_slice_ready.iloc[-1])
        slice_ready_prev = bool(aligned_slice_ready.iloc[-2]) if len(aligned_slice_ready) > 1 else False
        prev_sleeve_for_slice = bool(previous) and not hedge_prev
        slice_now = bool(sleeve_on and slice_ready_now)
        slice_prev = bool(prev_sleeve_for_slice and slice_ready_prev)
    slice_changed = bool(slice_symbol is not None and slice_now != slice_prev)
    scale_changed = False
    if sleeve_scale is not None:
        prev_fraction = 1.0 if (bool(previous) and not hedge_prev) else 0.0
        aligned_scale = sleeve_scale.reindex(visible.index).astype(float)
        if sleeve_on and len(aligned_scale) and np.isfinite(aligned_scale.iloc[-1]):
            fraction = min(1.0, max(0.0, float(aligned_scale.iloc[-1])))
        if len(aligned_scale) > 1 and bool(previous) and not hedge_prev and np.isfinite(aligned_scale.iloc[-2]):
            prev_fraction = min(1.0, max(0.0, float(aligned_scale.iloc[-2])))
        scale_changed = abs(fraction - prev_fraction) > 1e-8
    schedule = rebalance_mask(state.index, spec.rebalance)
    scheduled = bool(schedule.loc[as_of_ts])
    drift_replaced_calendar = False
    if drift_info is not None and not bool(drift_info.get("drift_calendar", True)):
        if drift_mix is None:
            raise ValueError("a drift band requires its mix series")
        aligned_mix = drift_mix.reindex(visible.index)
        if aligned_mix.isna().any():
            raise ValueError("drift mix is missing sessions at or before as_of")
        scheduled = bool(aligned_mix.astype(bool).iloc[-1])
        drift_replaced_calendar = True
    sym_replaced_calendar = False
    if sym_info is not None and not bool(sym_info.get("sym_calendar", True)):
        if drift_replaced_calendar:
            raise ValueError("a one-sided drift band and a two-sided drift band cannot both replace the calendar")
        if sym_mix is None:
            raise ValueError("a two-sided drift band requires its mix series")
        aligned_sym = sym_mix.reindex(visible.index)
        if aligned_sym.isna().any():
            raise ValueError("two-sided drift mix is missing sessions at or before as_of")
        scheduled = bool(aligned_sym.astype(bool).iloc[-1])
        sym_replaced_calendar = True
    use_parity = False
    parity_sleeve = float(spec.sleeve_weight)
    parity_core = float(spec.core_weight)
    parity_changed = False
    if parity_weight is not None or parity_info is not None:
        if parity_weight is None or parity_info is None:
            raise ValueError("a sleeve-parity rule requires its weight and its parameter record")
        if (
            turn_on is not None
            or ts_on is not None
            or ts_info is not None
            or sleeve_scale is not None
            or sleeve_upro_share is not None
            or cushion_share is not None
            or bill_share is not None
            or pause_share is not None
            or term_share is not None
            or vix_share is not None
            or slope_share is not None
            or vol_step_vehicle is not None
            or slice_symbol is not None
            or curve_on is not None
        ):
            raise ValueError("a sleeve-parity rule and another book-weight rule cannot both be kept")
        aligned_parity = parity_weight.reindex(visible.index).astype(float)
        if aligned_parity.isna().any() or not np.isfinite(aligned_parity.to_numpy()).all():
            raise ValueError("sleeve parity weight is missing sessions at or before as_of")
        if (aligned_parity < -1e-8).any() or (aligned_parity > 1.0 + 1e-8).any():
            raise ValueError("sleeve parity weight must be in [0, 1]")
        parity_sleeve = min(1.0, max(0.0, float(aligned_parity.iloc[-1])))
        parity_core = 1.0 - parity_sleeve
        use_parity = bool(on and not hedge_now and not curve_now)
        if len(aligned_parity) > 1:
            parity_changed = abs(parity_sleeve - float(aligned_parity.iloc[-2])) > 1e-8
    event_now = False
    event_prev = False
    event_vehicle = None
    if event_on is not None or event_info is not None:
        if event_on is None or event_info is None:
            raise ValueError("an event-day rule requires its flag and its parameter record")
        if (
            sleeve_fast is not None
            or sleeve_upro_share is not None
            or cushion_share is not None
            or bill_share is not None
            or pause_share is not None
            or term_share is not None
            or vix_share is not None
            or slope_share is not None
            or vol_step_vehicle is not None
            or sleeve_scale is not None
            or turn_on is not None
            or slice_symbol is not None
            or parity_weight is not None
            or ts_on is not None
        ):
            raise ValueError("an event-day rule and another sleeve rule cannot both be kept")
        event_vehicle = event_info.get("event_vehicle")
        if event_vehicle not in ("SSO", "SPY"):
            raise ValueError("event-day vehicle must be SSO or SPY")
        aligned_event = event_on.reindex(visible.index)
        if aligned_event.isna().any():
            raise ValueError("event-day flag is missing sessions at or before as_of")
        aligned_event = aligned_event.astype(bool)
        event_now = bool(aligned_event.iloc[-1])
        if len(aligned_event) > 1:
            event_prev = bool(aligned_event.iloc[-2])
    event_applied_now = bool(event_now and sleeve_on and event_vehicle)
    event_applied_prev = bool(event_prev and prev_sleeve_on and event_vehicle and previous is not None)
    event_changed = bool(event_on is not None and previous is not None and event_applied_now != event_applied_prev)
    rs_now = False
    rs_prev = False
    if rs_on is not None or rs_info is not None:
        if rs_on is None or rs_info is None:
            raise ValueError("a relative-strength sleeve requires its flag and its parameter record")
        if event_on is not None or event_info is not None:
            raise ValueError("a relative-strength sleeve and an event-day rule cannot both be kept")
        if (
            sleeve_fast is not None
            or sleeve_upro_share is not None
            or cushion_share is not None
            or bill_share is not None
            or pause_share is not None
            or term_share is not None
            or vix_share is not None
            or slope_share is not None
            or vol_step_vehicle is not None
            or sleeve_scale is not None
            or turn_on is not None
            or slice_symbol is not None
            or parity_weight is not None
            or ts_on is not None
        ):
            raise ValueError("a relative-strength sleeve and another sleeve rule cannot both be kept")
        if rs_info.get("rs_vehicle") != "TQQQ":
            raise ValueError("relative-strength vehicle must be TQQQ")
        aligned_rs = rs_on.reindex(visible.index)
        if aligned_rs.isna().any():
            raise ValueError("relative-strength flag is missing sessions at or before as_of")
        aligned_rs = aligned_rs.astype(bool)
        rs_now = bool(aligned_rs.iloc[-1])
        if len(aligned_rs) > 1:
            rs_prev = bool(aligned_rs.iloc[-2])
    rs_applied_now = bool(rs_now and sleeve_on)
    rs_applied_prev = bool(rs_prev and prev_sleeve_on and previous is not None)
    rs_changed = bool(rs_on is not None and previous is not None and rs_applied_now != rs_applied_prev)
    vol_step_now = "UPRO"
    vol_step_prev = "UPRO"
    if vol_step_vehicle is not None or vol_step_info is not None:
        if vol_step_vehicle is None or vol_step_info is None:
            raise ValueError("a vol step requires its vehicle series and its parameter record")
        if (
            sleeve_fast is not None
            or sleeve_upro_share is not None
            or cushion_share is not None
            or bill_share is not None
            or pause_share is not None
            or term_share is not None
            or vix_share is not None
            or slope_share is not None
            or sleeve_scale is not None
            or turn_on is not None
            or slice_symbol is not None
            or parity_weight is not None
            or ts_on is not None
            or event_on is not None
            or rs_on is not None
        ):
            raise ValueError("a vol step and another sleeve rule cannot both be kept")
        aligned_step = vol_step_vehicle.reindex(visible.index)
        if aligned_step.isna().any():
            raise ValueError("vol-step vehicle is missing sessions at or before as_of")
        labels = aligned_step.astype(str)
        if not set(labels.unique()).issubset({"UPRO", "SSO", "SPY"}):
            raise ValueError("vol-step vehicle must be UPRO, SSO, or SPY")
        vol_step_now = str(labels.iloc[-1])
        if len(labels) > 1:
            vol_step_prev = str(labels.iloc[-2])
    vol_step_applied_now = vol_step_now if sleeve_on else "UPRO"
    vol_step_applied_prev = vol_step_prev if prev_sleeve_on else "UPRO"
    vol_step_changed = bool(
        vol_step_vehicle is not None
        and previous is not None
        and sleeve_on
        and prev_sleeve_on
        and vol_step_applied_now != vol_step_applied_prev
    )
    changed = previous is None or on != previous
    dip_changed = abs(boost_now - boost_prev) > 1e-8
    hedge_changed = hedge_now != hedge_prev
    if breaker_info:
        scale_label = "book_breaker"
    elif dd_info:
        scale_label = "drawdown_stop"
    else:
        scale_label = "vol_scale"
    if spec.rebalance == "daily":
        trade = True
        reason = "trend_change" if changed else "daily_target"
    elif changed and dip_changed:
        trade = True
        reason = "trend_and_dip"
    elif changed and hedge_changed:
        trade = True
        reason = "trend_and_credit_hedge"
    elif changed and scale_changed:
        trade = True
        reason = f"trend_and_{scale_label}"
    elif changed and scheduled:
        trade = True
        reason = "trend_change_and_schedule"
    elif changed:
        trade = True
        reason = "trend_change"
    elif dip_changed and hedge_changed:
        trade = True
        reason = "dip_and_credit_hedge"
    elif dip_changed and scale_changed:
        trade = True
        reason = f"dip_and_{scale_label}"
    elif dip_changed:
        trade = True
        reason = "dip_overlay"
    elif hedge_changed and scale_changed:
        trade = True
        reason = f"credit_hedge_and_{scale_label}"
    elif hedge_changed:
        trade = True
        reason = "credit_hedge"
    elif scale_changed:
        trade = True
        reason = scale_label
    elif hold_changed:
        trade = True
        if dip_cut_info:
            reason = "dip_cut"
        elif (core_hold_info or {}).get("reentry_rule"):
            reason = "fast_reentry"
        else:
            reason = "core_hold"
    elif gear_changed:
        trade = True
        reason = "sleeve_gear"
    elif blend_changed:
        trade = True
        reason = blend_label
    elif vol_step_changed:
        trade = True
        reason = "vol_step"
    elif sleeve_cash_changed:
        trade = True
        reason = "sleeve_diversifier"
    elif slice_changed:
        trade = True
        reason = "ontrend_slice"
    elif turn_changed:
        trade = True
        reason = "turn_of_month"
    elif parity_changed:
        trade = True
        reason = "sleeve_parity"
    elif event_changed:
        trade = True
        reason = "event_day"
    elif rs_changed:
        trade = True
        reason = "sleeve_rs"
    elif scheduled:
        trade = True
        if sym_replaced_calendar:
            reason = "sym_drift"
        elif drift_replaced_calendar:
            reason = "drift_band"
        else:
            reason = "scheduled_rebalance"
    else:
        trade = False
        reason = "none"

    def _book_mode(trend_flag: bool, hedge_flag: bool, ready_flag: bool, idle_flag: bool) -> str:
        if trend_flag and not hedge_flag:
            return "equity"
        # The diversifier replaces the book only after the equity trend is off.
        # A credit hedge, when one is kept, still only moves the sleeve.
        if not trend_flag and idle_symbol is not None and ready_flag and idle_flag:
            return "div"
        if not trend_flag and idle_symbol is not None and ready_flag and not idle_flag:
            return "cash"
        return "baseline"

    mode = _book_mode(on, hedge_now, ready_now, idle_now)
    prev_trend = False if previous is None else bool(previous)
    prev_mode = _book_mode(prev_trend, hedge_prev, ready_prev, idle_prev)
    if idle_symbol is not None and mode != prev_mode and not {mode, prev_mode} <= {"equity", "baseline"}:
        trade = True
        reason = "idle_diversifier"
    if curve_now != curve_prev:
        trade = True
        reason = "curve_clock"
    elif curve_now:
        trade = False
        reason = "none"
    if ts_changed:
        trade = True
        reason = "ts_sleeve"
    invested = float(spec.core_weight) + float(spec.sleeve_weight)
    if curve_now:
        weights = {spec.cash_symbol: round(invested, 6)}
    elif mode == "div":
        weights = {idle_symbol: round(invested, 6)}
    elif mode == "cash":
        weights = {spec.cash_symbol: round(invested, 6)}
    else:
        weight_spec = spec
        if use_parity:
            weight_spec = replace(spec, core_weight=parity_core, sleeve_weight=parity_sleeve)
        elif turn_applied_now:
            weight_spec = replace(spec, core_weight=turn_core, sleeve_weight=turn_sleeve)
        weights = strategic_weights(
            weight_spec, sleeve_on, dip_on, fraction if sleeve_on else 1.0,
            core_hold=hold_now, trend_is_on=on, dip_boost=boost_now,
            sleeve_unlevered=unlevered_now,
            sleeve_upro_share=None if blend_share is None else share_now,
        )
        if sleeve_cash_now:
            weights = _relocate_sleeve_cash(weights, spec.cash_symbol, spec.sleeve_weight, sleeve_cash_symbol)
        if event_applied_now:
            weights = _retarget_sleeve(weights, spec.sleeve_symbol, event_vehicle, spec.sleeve_weight)
        if rs_applied_now:
            weights = _swap_sleeve(weights, spec.sleeve_symbol, "TQQQ", spec.sleeve_weight)
        if sleeve_on and vol_step_applied_now in ("SSO", "SPY"):
            weights = _retarget_sleeve(weights, spec.sleeve_symbol, vol_step_applied_now, spec.sleeve_weight)
        if slice_now:
            weights = _take_sleeve_slice(weights, spec.sleeve_symbol, slice_symbol, float(slice_weight))
    if ts_weight is not None:
        from quantforge.strategies.tssleeve import apply_ts_weights

        weights = apply_ts_weights(weights, ts_weight, ts_now, spec.cash_symbol)
    average = close.rolling(spec.window, min_periods=spec.window).mean().loc[as_of_ts]
    payload = {
        "date": next_nyse_session(as_of_ts).strftime("%Y-%m-%d"),
        "weights": weights,
        "strategy": strategy_id,
        "strategy_name": spec.name(),
        "generated_at": generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "signal_date": pd.Timestamp(as_of_ts).strftime("%Y-%m-%d"),
        "trade": trade,
        "trade_reason": reason,
        "rebalance_mix": scheduled,
        "diagnostics": {
            "trend_on": on,
            "hedge_on": hedge_now,
            "hedge_rule": hedge_rule,
            "sleeve_on": sleeve_on,
            "dip_on": dip_on,
            "dip_rule": dip_rule if apply_dip else None,
            "reference_close": float(close.loc[as_of_ts]),
            "sma": None if not np.isfinite(average) else float(average),
            "sma_window": spec.window,
            "band": spec.band,
            "freq": spec.freq,
            "rebalance": spec.rebalance,
            "core_weight": parity_core if use_parity else (turn_core if turn_applied_now else spec.core_weight),
            "sleeve_weight": parity_sleeve if use_parity else (turn_sleeve if turn_applied_now else spec.sleeve_weight),
            "sleeve_symbol": spec.sleeve_symbol,
            "leverage": spec.leverage,
        },
    }
    if hedge_info:
        payload["diagnostics"].update(hedge_info)
    if vol_info:
        payload["diagnostics"].update(vol_info)
        payload["diagnostics"]["sleeve_scale"] = fraction
    if dd_info:
        payload["diagnostics"].update(dd_info)
        payload["diagnostics"]["sleeve_scale"] = fraction
    if breaker_info:
        payload["diagnostics"].update(breaker_info)
        payload["diagnostics"]["sleeve_scale"] = fraction
    if vote_info:
        payload["diagnostics"].update(vote_info)
    if confirm_info:
        payload["diagnostics"].update(confirm_info)
        if confirm_info.get("confirm_band") is not None:
            payload["diagnostics"]["band"] = float(confirm_info["confirm_band"])
    if reentry_info:
        payload["diagnostics"].update(reentry_info)
    if exit_info:
        payload["diagnostics"].update(exit_info)
    if mom_info:
        payload["diagnostics"].update(mom_info)
    if consensus_info:
        payload["diagnostics"].update(consensus_info)
    if cadence_info:
        payload["diagnostics"].update(cadence_info)
        if cadence_info.get("cadence"):
            payload["diagnostics"]["freq"] = str(cadence_info["cadence"])
    if dip_cut_info:
        payload["diagnostics"].update(dip_cut_info)
        if "dip_clock_on" in dip_cut_info:
            payload["diagnostics"]["dip_on"] = bool(dip_cut_info["dip_clock_on"])
    if core_hold_info:
        payload["diagnostics"].update(core_hold_info)
        payload["diagnostics"]["core_hold"] = hold_now
        payload["diagnostics"]["core_hold_applied"] = 1.0 if on else hold_now
    if curve_info or curve_on is not None:
        if curve_info:
            payload["diagnostics"].update(curve_info)
        payload["diagnostics"]["curve_on"] = bool(curve_now)
    if dip_size_info or dip_boost is not None:
        if dip_size_info:
            payload["diagnostics"].update(dip_size_info)
        payload["diagnostics"]["dip_boost"] = boost_now
    if vix_cap_info:
        payload["diagnostics"].update(vix_cap_info)
        payload["diagnostics"]["dip_boost"] = boost_now
    if dip_depth_info:
        payload["diagnostics"].update(dip_depth_info)
        payload["diagnostics"]["dip_boost"] = boost_now
    if dip_hold_info or dip_hold_flag is not None:
        if dip_hold_info:
            payload["diagnostics"].update(dip_hold_info)
    if dip_mr_info or dip_mr_flag is not None:
        if dip_mr_info:
            payload["diagnostics"].update(dip_mr_info)
            if not dip_mr_info.get("dip_mr_live", True) and dip_mr_info.get("dip_mr_rule"):
                payload["diagnostics"]["dip_rule"] = str(dip_mr_info["dip_mr_rule"])
    if turn_info or turn_on is not None:
        if turn_info:
            payload["diagnostics"].update(turn_info)
        payload["diagnostics"]["turn_window"] = bool(turn_window_now)
        payload["diagnostics"]["turn_on"] = bool(turn_applied_now)
    if ts_info is not None:
        payload["diagnostics"].update(ts_info)
        payload["diagnostics"]["ts_on"] = {symbol: bool(flag) for symbol, flag in ts_now.items()}
    if parity_info is not None:
        payload["diagnostics"].update(parity_info)
        payload["diagnostics"]["parity_sleeve_weight"] = parity_sleeve
        payload["diagnostics"]["parity_on"] = bool(use_parity)
    if event_info is not None:
        payload["diagnostics"].update(event_info)
        payload["diagnostics"]["event_on"] = bool(event_applied_now)
        payload["diagnostics"]["event_vehicle"] = event_vehicle
    if rs_info is not None:
        payload["diagnostics"].update(rs_info)
        payload["diagnostics"]["rs_on"] = bool(rs_applied_now)
        if rs_applied_now:
            payload["diagnostics"]["sleeve_symbol"] = "TQQQ"
    if vol_step_info is not None or vol_step_vehicle is not None:
        if vol_step_info:
            payload["diagnostics"].update(vol_step_info)
        payload["diagnostics"]["vol_step_applied"] = vol_step_applied_now if sleeve_on else None
        if sleeve_on and vol_step_applied_now in ("SSO", "SPY"):
            payload["diagnostics"]["sleeve_symbol"] = vol_step_applied_now
            payload["diagnostics"]["leverage"] = 2 if vol_step_applied_now == "SSO" else 1
    if drift_info:
        payload["diagnostics"].update(drift_info)
        if drift_replaced_calendar:
            payload["diagnostics"]["drift_mix"] = bool(scheduled)
    if sym_info:
        payload["diagnostics"].update(sym_info)
        if sym_replaced_calendar:
            payload["diagnostics"]["sym_mix"] = bool(scheduled)
    if sleeve_gear_info or sleeve_fast is not None:
        if sleeve_gear_info:
            payload["diagnostics"].update(sleeve_gear_info)
        payload["diagnostics"]["sleeve_fast_on"] = bool(fast_now)
        payload["diagnostics"]["sleeve_unlevered"] = bool(unlevered_now)
    if ema_info:
        payload["diagnostics"].update(ema_info)
    if sleeve_cash_info or sleeve_cash_symbol is not None:
        if sleeve_cash_info:
            payload["diagnostics"].update(sleeve_cash_info)
        payload["diagnostics"]["sleeve_cash_applied"] = bool(sleeve_cash_now)
    if slope_info or slope_share is not None:
        if slope_info:
            payload["diagnostics"].update(slope_info)
        payload["diagnostics"]["slope_share"] = None if slope_share is None else float(share_now)
        payload["diagnostics"]["sleeve_leverage_applied"] = (
            None if not sleeve_on or slope_share is None else float(1.0 + 2.0 * share_now)
        )
    elif vix_level_info or vix_share is not None:
        if vix_level_info:
            payload["diagnostics"].update(vix_level_info)
        payload["diagnostics"]["vix_level_share"] = None if vix_share is None else float(share_now)
        payload["diagnostics"]["sleeve_leverage_applied"] = (
            None if not sleeve_on or vix_share is None else float(1.0 + 2.0 * share_now)
        )
    elif term_info or term_share is not None:
        if term_info:
            payload["diagnostics"].update(term_info)
        payload["diagnostics"]["term_share"] = None if term_share is None else float(share_now)
        payload["diagnostics"]["sleeve_leverage_applied"] = (
            None if not sleeve_on or term_share is None else float(1.0 + 2.0 * share_now)
        )
    elif pause_info or pause_share is not None:
        if pause_info:
            payload["diagnostics"].update(pause_info)
        payload["diagnostics"]["pause_share"] = None if pause_share is None else float(share_now)
        payload["diagnostics"]["sleeve_leverage_applied"] = (
            None if not sleeve_on or pause_share is None else float(1.0 + 2.0 * share_now)
        )
    elif bill_info or bill_share is not None:
        if bill_info:
            payload["diagnostics"].update(bill_info)
        payload["diagnostics"]["bill_share"] = None if bill_share is None else float(share_now)
        payload["diagnostics"]["sleeve_leverage_applied"] = (
            None if not sleeve_on or bill_share is None else float(1.0 + 2.0 * share_now)
        )
    elif cushion_info or cushion_share is not None:
        if cushion_info:
            payload["diagnostics"].update(cushion_info)
        payload["diagnostics"]["cushion_share"] = None if cushion_share is None else float(share_now)
        payload["diagnostics"]["sleeve_leverage_applied"] = (
            None if not sleeve_on or cushion_share is None else float(1.0 + 2.0 * share_now)
        )
    elif vol_gear_info or sleeve_upro_share is not None:
        if vol_gear_info:
            payload["diagnostics"].update(vol_gear_info)
        payload["diagnostics"]["sleeve_upro_share"] = None if sleeve_upro_share is None else float(share_now)
        payload["diagnostics"]["sleeve_leverage_applied"] = (
            None if not sleeve_on or sleeve_upro_share is None else float(1.0 + 2.0 * share_now)
        )
    if idle_info:
        payload["diagnostics"].update(idle_info)
    if idle_symbol is not None:
        payload["diagnostics"]["idle_symbol"] = idle_symbol
        payload["diagnostics"]["idle_on"] = bool(idle_now)
        payload["diagnostics"]["idle_ready"] = bool(ready_now)
    if slice_info or slice_symbol is not None:
        if slice_info:
            payload["diagnostics"].update(slice_info)
        payload["diagnostics"]["slice_applied"] = bool(slice_now)
        payload["diagnostics"]["slice_ready"] = bool(slice_ready_now)
    allowed = set(ALLOWED_TREND_TICKERS)
    if idle_symbol is not None:
        allowed.add(idle_symbol)
    if sleeve_cash_symbol is not None:
        allowed.add(sleeve_cash_symbol)
    if slice_now and slice_symbol is not None:
        allowed.add(slice_symbol)
    if ts_info is not None:
        allowed.update(ts_now)
    if "TQQQ" in payload["weights"]:
        allowed.add("TQQQ")
    validate_signal(payload, allowed_tickers=frozenset(allowed))
    return payload
