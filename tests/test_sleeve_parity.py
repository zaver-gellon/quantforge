"""Inverse-vol split of the core and the UPRO sleeve. Synthetic prices, no market data."""

import json

import numpy as np
import pandas as pd
import pytest

from quantforge.engine.backtest import run_sleeve_parity, run_trend_core
from quantforge.engine.schedule import rebalance_mask
from quantforge.eval.materiality import adjacent_cells
from quantforge.strategies.sleeveparity import (
    LOOKBACKS,
    OFF_NAME,
    SHRINKS,
    applied_sleeve_weight,
    cells,
    kept_sleeve_parity,
    parity_target,
    variant_name,
)
from quantforge.strategies.trend import TrendCoreSpec, build_trend_signal


def test_grid_is_fixed_and_neighbors_are_one_step():
    assert LOOKBACKS == (63, 126, 252)
    assert SHRINKS == (0.5, 1.0)
    assert OFF_NAME == "rp_off"
    assert cells() == [
        (63, 0.5), (63, 1.0),
        (126, 0.5), (126, 1.0),
        (252, 0.5), (252, 1.0),
    ]
    names = [variant_name(lookback, shrink) for lookback, shrink in cells()]
    assert names[0] == "zrp_lb063_s050"
    assert names[-1] == "zrp_lb252_s100"
    assert OFF_NAME < min(names)
    assert set(adjacent_cells((126, 1.0), [list(LOOKBACKS), list(SHRINKS)])) == {
        (63, 1.0), (252, 1.0), (126, 0.5),
    }
    with pytest.raises(ValueError):
        variant_name(21, 1.0)
    with pytest.raises(ValueError):
        variant_name(63, 0.25)


def _prices(returns: np.ndarray) -> pd.Series:
    idx = pd.bdate_range("2010-01-04", periods=len(returns))
    level = 100.0 * np.cumprod(1.0 + returns)
    return pd.Series(level, index=idx)


def test_three_times_the_vol_puts_a_quarter_of_the_book_in_upro_and_a_dip_moves_it():
    spy_r = np.resize(np.array([0.01, -0.01, 0.02, -0.005], dtype=float), 80)
    spy = _prices(spy_r)
    sso = _prices(spy_r * 2.0)
    upro = _prices(spy_r * 3.0)
    quiet = pd.Series(False, index=spy.index)
    full = parity_target(spy, sso, upro, quiet, 63, 1.0)
    half = parity_target(spy, sso, upro, quiet, 63, 0.5)
    assert full.iloc[-1] == pytest.approx(0.25)
    assert half.iloc[-1] == pytest.approx(0.375)
    dipped = quiet.copy()
    dipped.iloc[-1] = True
    on_dip = parity_target(spy, sso, upro, dipped, 63, 1.0)
    assert on_dip.iloc[-1] == pytest.approx(0.4)
    assert on_dip.iloc[-2] == pytest.approx(full.iloc[-2])
    # A later close does not change yesterday's weight.
    bumped = spy.copy()
    bumped.iloc[-1] = bumped.iloc[-1] * 1.5
    changed = parity_target(bumped, sso, upro, quiet, 63, 1.0)
    pd.testing.assert_series_equal(changed.iloc[:-1], full.iloc[:-1])


def test_applied_weight_moves_only_when_the_desired_weight_or_the_calendar_does():
    idx = pd.bdate_range("2019-01-02", periods=12)
    trend = pd.Series(False, index=idx)
    trend.iloc[3:] = True
    dip = pd.Series(False, index=idx)
    dip.iloc[7:] = True
    mix = pd.Series(False, index=idx)
    mix.iloc[10] = True
    target = pd.Series(0.25, index=idx)
    target.iloc[7:] = 0.40
    applied = applied_sleeve_weight(target, trend, dip, mix)
    assert applied.iloc[:3].eq(0.5).all()
    assert applied.iloc[3] == pytest.approx(0.25)
    assert applied.iloc[6] == pytest.approx(0.25)
    assert applied.iloc[7] == pytest.approx(0.40)
    assert applied.iloc[9] == pytest.approx(0.40)
    # The calendar resets to the desired weight even when it has not changed.
    assert applied.iloc[10] == pytest.approx(0.40)
    flat = applied_sleeve_weight(pd.Series(0.5, index=idx), trend, dip, mix)
    assert flat.eq(0.5).all()


def _book(idx, spy_close=None):
    if spy_close is None:
        spy_close = pd.Series(np.linspace(100.0, 130.0, len(idx)), index=idx)
    spy_open = spy_close.shift(1).fillna(float(spy_close.iloc[0]))
    return spy_open, spy_close, spy_open * 1.01, spy_close * 1.01, spy_open * 1.02, spy_close * 1.02


def test_a_half_weight_matches_the_trend_core_and_a_quarter_does_not():
    idx = pd.bdate_range("2018-01-02", periods=40)
    spy = pd.Series(100.0 * (1.001 ** np.arange(len(idx))), index=idx)
    prices = _book(idx, spy)
    trend = pd.Series([i % 11 < 7 for i in range(len(idx))], index=idx)
    dip = pd.Series([i % 5 == 0 for i in range(len(idx))], index=idx)
    mix = rebalance_mask(idx, "monthly")
    rf = pd.Series(0.0001, index=idx)
    plain = run_trend_core(
        *prices, trend, dip, mix, 0.5, 0.5, rf,
        spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005,
    )
    half = pd.Series(0.5, index=idx)
    same = run_sleeve_parity(
        *prices, trend, dip, mix, half, rf,
        spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005,
    )
    pd.testing.assert_series_equal(same.returns, plain.returns)
    upro_c = pd.Series(100.0 * (1.004 ** np.arange(len(idx))), index=idx)
    upro_o = upro_c.shift(1).fillna(float(upro_c.iloc[0]))
    faster = (prices[0], prices[1], prices[2], prices[3], upro_o, upro_c)
    plain_fast = run_trend_core(
        *faster, trend, dip, mix, 0.5, 0.5, rf,
        spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005,
    )
    light = applied_sleeve_weight(pd.Series(0.25, index=idx), trend, dip, mix)
    cut = run_sleeve_parity(
        *faster, trend, dip, mix, light, rf,
        spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005,
    )
    assert float((cut.returns - plain_fast.returns).abs().max()) > 1e-6
    # UPRO is the faster asset here, so a smaller sleeve lags while the trend is on.
    assert (1.0 + cut.returns.fillna(0.0)).prod() < (1.0 + plain_fast.returns.fillna(0.0)).prod()


def test_signal_uses_the_parity_weight_only_while_the_trend_is_on():
    idx = pd.bdate_range("2015-01-02", periods=260)
    close = pd.Series(100.0 * (1.001 ** np.arange(len(idx))), index=idx)
    plain = build_trend_signal(TrendCoreSpec(), close, as_of=idx[-1], generated_at="2026-11-29T00:00:00Z")
    assert plain["diagnostics"]["trend_on"] is True
    assert plain["diagnostics"]["dip_on"] is False
    assert plain["weights"]["SPY"] == pytest.approx(0.5)
    assert plain["weights"]["UPRO"] == pytest.approx(0.5)
    weight = pd.Series(0.25, index=idx)
    sized = build_trend_signal(
        TrendCoreSpec(), close, as_of=idx[-1], generated_at="2026-11-29T00:00:00Z",
        parity_weight=weight,
        parity_info={"parity_rule": "zrp_lb063_s100", "parity_lookback": 63, "parity_shrink": 1.0, "parity_live": False},
    )
    assert sized["weights"]["SPY"] == pytest.approx(0.75)
    assert sized["weights"]["UPRO"] == pytest.approx(0.25)
    assert sized["diagnostics"]["parity_on"] is True
    assert sized["diagnostics"]["parity_rule"] == "zrp_lb063_s100"
    # Off trend, a one-half series does not move the book.
    stalled = close.copy()
    stalled.iloc[-40:] = float(close.iloc[-41]) * 0.70
    off = build_trend_signal(
        TrendCoreSpec(), stalled, as_of=idx[-1], generated_at="2026-11-29T00:00:00Z",
        parity_weight=pd.Series(0.5, index=idx),
        parity_info={"parity_rule": "zrp_lb063_s100", "parity_live": False},
    )
    assert off["diagnostics"]["trend_on"] is False
    assert off["diagnostics"]["parity_on"] is False
    assert off["weights"]["SPY"] == pytest.approx(0.5)
    assert off["weights"]["BIL"] == pytest.approx(0.5)


def test_a_rejected_log_does_not_reload(tmp_path):
    path = tmp_path / "iterations.json"
    path.write_text(json.dumps([
        {"kept": False, "status": "tested", "overlay": "sleeve_parity", "id": "x"},
    ]))
    close = pd.Series([100.0], index=pd.to_datetime(["2020-01-02"]))
    weight, info = kept_sleeve_parity(path, close)
    assert weight is None
    assert info is None
