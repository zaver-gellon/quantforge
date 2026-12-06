"""Relative-strength rotation of the UPRO sleeve into TQQQ. Synthetic prices only."""

import json

import numpy as np
import pandas as pd
import pytest

from quantforge.engine.backtest import run_sleeve_rs, run_trend_core
from quantforge.engine.leverage import FINANCING_SPREAD, LEVERAGED_ETFS, synthesize_leveraged
from quantforge.engine.schedule import rebalance_mask
from quantforge.eval.materiality import adjacent_cells
from quantforge.strategies.dipbuy import dip_active
from quantforge.strategies.relmom import (
    LOOKBACKS,
    MARGINS,
    NASDAQ_FUND,
    OFF_NAME,
    cells,
    has_kept_relmom,
    kept_relmom,
    nasdaq_sleeve,
    parse_cell,
    relative_state,
    variant_name,
)
from quantforge.strategies.trend import TrendCoreSpec, build_trend_signal


def test_grid_is_fixed_and_neighbors_are_one_step():
    assert LOOKBACKS == (63, 126, 252)
    assert MARGINS == (0.0, 0.05, 0.10)
    assert OFF_NAME == "rs_off"
    assert NASDAQ_FUND == "TQQQ"
    assert cells() == [
        (63, 0.0), (63, 0.05), (63, 0.10),
        (126, 0.0), (126, 0.05), (126, 0.10),
        (252, 0.0), (252, 0.05), (252, 0.10),
    ]
    names = [variant_name(*cell) for cell in cells()]
    assert names == [
        "zrs_L063_m00", "zrs_L063_m05", "zrs_L063_m10",
        "zrs_L126_m00", "zrs_L126_m05", "zrs_L126_m10",
        "zrs_L252_m00", "zrs_L252_m05", "zrs_L252_m10",
    ]
    assert OFF_NAME < min(names)
    assert parse_cell("zrs_L126_m05") == (126, 0.05)
    assert set(adjacent_cells((126, 0.05), [LOOKBACKS, MARGINS])) == {
        (63, 0.05), (252, 0.05), (126, 0.0), (126, 0.10),
    }
    assert set(adjacent_cells((63, 0.0), [LOOKBACKS, MARGINS])) == {(126, 0.0), (63, 0.05)}
    with pytest.raises(ValueError):
        variant_name(21, 0.0)
    with pytest.raises(ValueError):
        variant_name(63, 0.02)


def _prices(idx):
    spy_r = np.resize(np.array([0.002, -0.001, 0.003, -0.002], dtype=float), len(idx))
    spy = pd.Series(100.0 * np.cumprod(1.0 + spy_r), index=idx)
    spy_open = spy.shift(1).fillna(float(spy.iloc[0]))
    sso = pd.Series(100.0 * np.cumprod(1.0 + 2.0 * spy_r), index=idx)
    sso_open = sso.shift(1).fillna(float(sso.iloc[0]))
    upro = pd.Series(100.0 * np.cumprod(1.0 + 3.0 * spy_r), index=idx)
    upro_open = upro.shift(1).fillna(float(upro.iloc[0]))
    tqqq = pd.Series(100.0 * np.cumprod(1.0 + 4.0 * spy_r), index=idx)
    tqqq_open = tqqq.shift(1).fillna(float(tqqq.iloc[0]))
    return spy_open, spy, sso_open, sso, upro_open, upro, tqqq_open, tqqq


def test_an_idle_flag_matches_the_trend_core_and_an_off_trend_ignores_the_fund():
    idx = pd.bdate_range("2019-01-02", periods=40)
    trend = pd.Series(True, index=idx)
    prices = _prices(idx)
    spy_open, spy, sso_open, sso, upro_open, upro, tqqq_open, tqqq = prices
    dip = dip_active(spy)
    mix = rebalance_mask(idx, "quarterly")
    rf = pd.Series(0.0, index=idx)
    idle = run_sleeve_rs(
        spy_open, spy, sso_open, sso, upro_open, upro, tqqq_open, tqqq,
        trend, pd.Series(False, index=idx), dip, mix, 0.5, 0.5, rf,
        spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005, tqqq_cost=0.0005,
    )
    plain = run_trend_core(
        spy_open, spy, sso_open, sso, upro_open, upro,
        trend, dip, mix, 0.5, 0.5, rf,
        spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005,
    )
    pd.testing.assert_series_equal(idle.returns, plain.returns)
    off = pd.Series(False, index=idx)
    parked = run_sleeve_rs(
        spy_open, spy, sso_open, sso, upro_open, upro, tqqq_open, tqqq,
        off, pd.Series(True, index=idx), dip, mix, 0.5, 0.5, rf,
        spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005, tqqq_cost=0.0005,
    )
    plain_off = run_trend_core(
        spy_open, spy, sso_open, sso, upro_open, upro,
        off, dip, mix, 0.5, 0.5, rf,
        spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005,
    )
    pd.testing.assert_series_equal(parked.returns, plain_off.returns)


def test_a_switch_is_filled_next_open_and_pays_both_legs():
    idx = pd.bdate_range("2019-01-02", periods=15)
    flat = pd.Series(100.0, index=idx)
    trend = pd.Series(True, index=idx)
    dip = pd.Series(False, index=idx)
    mix = pd.Series(False, index=idx)
    rf = pd.Series(0.0, index=idx)
    flag = pd.Series(False, index=idx)
    flag.iloc[5] = True
    switched = run_sleeve_rs(
        flat, flat, flat, flat, flat, flat, flat, flat,
        trend, flag, dip, mix, 0.5, 0.5, rf,
        spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005, tqqq_cost=0.0005,
    )
    assert switched.returns.iloc[6] == pytest.approx(-0.0005)
    assert switched.returns.iloc[7] == pytest.approx(-0.0005)
    assert float(switched.returns.iloc[2:6].abs().max()) == pytest.approx(0.0)
    free = run_sleeve_rs(
        flat, flat, flat, flat, flat, flat, flat, flat,
        trend, flag, dip, mix, 0.5, 0.5, rf,
    )
    assert free.returns.iloc[6] == pytest.approx(0.0)
    prices = _prices(idx)
    moved = run_sleeve_rs(*prices, trend, flag, dip, mix, 0.5, 0.5, rf, upro_cost=0.0005, tqqq_cost=0.0005)
    held = run_sleeve_rs(*prices, trend, pd.Series(False, index=idx), dip, mix, 0.5, 0.5, rf, upro_cost=0.0005, tqqq_cost=0.0005)
    gap = (moved.returns - held.returns).abs()
    assert float(gap.iloc[6]) > 1e-8
    assert float(gap.iloc[1:6].max()) < 1e-12


def test_hysteresis_needs_a_full_window_and_ignores_later_closes():
    idx = pd.bdate_range("2010-01-04", periods=220)
    upro = pd.Series(100.0, index=idx)
    tqqq = pd.Series(100.0, index=idx)
    tqqq.iloc[63:126] = 103.0
    tqqq.iloc[126:190] = 103.0 * 1.08
    tqqq.iloc[190:] = 103.0 * 1.08 * 0.90
    state = relative_state(upro, tqqq, 63, 0.05, idx)
    assert bool(state.iloc[:63].any()) is False
    assert bool(state.iloc[63:126].any()) is False
    assert bool(state.iloc[126]) is True
    assert bool(state.iloc[189]) is True
    assert bool(state.iloc[190]) is False
    tight = relative_state(upro, tqqq, 63, 0.0, idx)
    assert bool(tight.iloc[63]) is True
    shocked = tqqq.copy()
    shocked.iloc[150:] = shocked.iloc[150:] * 0.4
    again = relative_state(upro, shocked, 63, 0.05, idx)
    pd.testing.assert_series_equal(state.iloc[:150], again.iloc[:150])


def test_the_signal_swaps_only_the_on_trend_sleeve():
    idx = pd.bdate_range("2016-01-04", periods=260)
    close = pd.Series(100.0 * (1.001 ** np.arange(len(idx))), index=idx)
    info = {
        "rs_rule": "zrs_L063_m00",
        "rs_lookback": 63,
        "rs_margin": 0.0,
        "rs_vehicle": "TQQQ",
        "rs_live": False,
        "rs_nasdaq": True,
    }
    off = build_trend_signal(
        TrendCoreSpec(), close, as_of=idx[-1], generated_at="2026-12-06T00:00:00Z",
        rs_on=pd.Series(False, index=idx), rs_info={**info, "rs_nasdaq": False},
    )
    assert off["weights"]["SPY"] == pytest.approx(0.5)
    assert off["weights"]["UPRO"] == pytest.approx(0.5)
    assert "TQQQ" not in off["weights"]
    assert off["diagnostics"]["rs_on"] is False
    rising = pd.Series(False, index=idx)
    rising.iloc[-1] = True
    on = build_trend_signal(
        TrendCoreSpec(), close, as_of=idx[-1], generated_at="2026-12-06T00:00:00Z",
        rs_on=rising, rs_info=info,
    )
    assert on["weights"]["SPY"] == pytest.approx(0.5)
    assert on["weights"]["TQQQ"] == pytest.approx(0.5)
    assert "UPRO" not in on["weights"]
    assert on["diagnostics"]["rs_on"] is True
    assert on["diagnostics"]["sleeve_symbol"] == "TQQQ"
    assert on["trade_reason"] == "sleeve_rs"
    gated = build_trend_signal(
        TrendCoreSpec(), close, as_of=idx[-1], generated_at="2026-12-06T00:00:00Z",
        trend_override=pd.Series(False, index=idx), rs_on=rising, rs_info=info,
    )
    assert "TQQQ" not in gated["weights"]
    assert "UPRO" not in gated["weights"]
    assert gated["weights"]["BIL"] == pytest.approx(0.5)


def _log(path, kept, pick, lookback=None, margin=None):
    variant = {"name": pick}
    if lookback is not None:
        variant["lookback"] = lookback
        variant["margin"] = margin
    path.write_text(json.dumps([
        {
            "kept": kept,
            "status": "tested",
            "overlay": "sleeve_rs",
            "walk_forward_picks": [["2010-01-04", pick]],
            "variants": [variant],
        }
    ]))


def test_a_rejected_rule_does_not_reload(tmp_path):
    idx = pd.bdate_range("2010-01-04", periods=80)
    close = pd.Series(np.linspace(100.0, 130.0, len(idx)), index=idx)
    opened = close.shift(1).fillna(float(close.iloc[0]))
    rf = pd.Series(0.0, index=idx)
    path = tmp_path / "iterations.json"
    _log(path, False, "zrs_L063_m00", 63, 0.0)
    assert has_kept_relmom(path) is False
    state, info = kept_relmom(path, opened, close, opened, close, rf, as_of=idx[-1])
    assert state is None and info is None


def test_a_kept_rule_drops_closes_after_as_of(tmp_path):
    idx = pd.bdate_range("2010-01-04", periods=400)
    spy = pd.Series(100.0 * np.exp(np.linspace(0.0, 0.3, len(idx))), index=idx)
    qqq = pd.Series(100.0 * np.exp(np.linspace(0.0, 0.9, len(idx))), index=idx)
    spy_open = spy.shift(1).fillna(float(spy.iloc[0]))
    qqq_open = qqq.shift(1).fillna(float(qqq.iloc[0]))
    rf = pd.Series(0.00001, index=idx)
    path = tmp_path / "iterations.json"
    _log(path, True, "zrs_L063_m00", 63, 0.0)
    state, info = kept_relmom(path, spy_open, spy, qqq_open, qqq, rf, as_of=idx[250])
    assert info["rs_rule"] == "zrs_L063_m00"
    assert info["rs_lookback"] == 63
    assert info["rs_margin"] == 0.0
    assert info["rs_vehicle"] == "TQQQ"
    assert info["rs_live"] is False
    assert len(state) == 251
    visible = idx[:251]
    meta = LEVERAGED_ETFS["UPRO"]
    upro = synthesize_leveraged(
        spy_open.reindex(visible), spy.reindex(visible), rf.reindex(visible),
        meta["leverage"], meta["expense_ratio"], FINANCING_SPREAD,
    )
    scored, _filled = nasdaq_sleeve(qqq_open.reindex(visible), qqq.reindex(visible), rf.reindex(visible), visible)
    direct = relative_state(upro["close"], scored, 63, 0.0, visible)
    pd.testing.assert_series_equal(state, direct)
    shocked = qqq.copy()
    shocked.iloc[251:] = shocked.iloc[251] * 0.5
    again, _info = kept_relmom(path, spy_open, spy, qqq_open, shocked, rf, as_of=idx[250])
    pd.testing.assert_series_equal(state, again)
    off = tmp_path / "off.json"
    _log(off, True, OFF_NAME)
    assert kept_relmom(off, spy_open, spy, qqq_open, qqq, rf, as_of=idx[-1]) == (None, None)
