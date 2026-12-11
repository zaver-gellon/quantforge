"""Discrete UPRO, SSO, and SPY rungs on the sleeve. Synthetic prices only."""

import json

import numpy as np
import pandas as pd
import pytest

from quantforge.engine.backtest import run_event_derisk, run_trend_core, run_vol_step
from quantforge.engine.schedule import rebalance_mask
from quantforge.eval.materiality import adjacent_cells
from quantforge.strategies.dipbuy import dip_active
from quantforge.strategies.trend import TrendCoreSpec, build_trend_signal
from quantforge.strategies.volstep import (
    LOOKBACKS,
    OFF_NAME,
    RUNGS,
    VEHICLES,
    cells,
    kept_vol_step,
    realized_vol,
    sleeve_vehicle,
    variant_name,
)


def test_grid_is_fixed_and_every_cell_has_a_neighbor():
    found = cells()
    assert found[0] == (10, 0.12, 0.20)
    assert found[-1] == (40, 0.20, 0.32)
    assert len(found) == 9
    assert LOOKBACKS == (10, 20, 40)
    assert RUNGS == ((0.12, 0.20), (0.16, 0.24), (0.20, 0.32))
    assert VEHICLES == ("UPRO", "SSO", "SPY")
    assert OFF_NAME == "vs_off"
    names = [variant_name(*cell) for cell in found]
    assert len(set(names)) == 9
    assert names[0] == "zvs_lb010_s12_p20"
    assert variant_name(20, 0.16, 0.24) == "zvs_lb020_s16_p24"
    assert variant_name(40, 0.20, 0.32) == "zvs_lb040_s20_p32"
    assert OFF_NAME not in names
    assert OFF_NAME < min(names)
    for lookback, sso_at, spy_at in found:
        neighbors = adjacent_cells((lookback, (sso_at, spy_at)), [LOOKBACKS, RUNGS])
        assert neighbors
        assert (lookback, (sso_at, spy_at)) not in neighbors
        for neighbor_lookback, pair in neighbors:
            assert (neighbor_lookback, pair[0], pair[1]) in found


def test_vehicle_does_not_read_a_future_close_and_steps_only_after_the_window():
    idx = pd.bdate_range("2014-01-02", periods=80)
    rng = np.random.default_rng(4)
    close = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, len(idx)))), index=idx)
    base = sleeve_vehicle(close, 20, 0.16, 0.24)
    future = close.copy()
    future.iloc[40:] = close.iloc[40] * 0.5
    again = sleeve_vehicle(future, 20, 0.16, 0.24)
    pd.testing.assert_series_equal(base.iloc[:40], again.iloc[:40])
    assert set(base.iloc[:20]) == {"UPRO"}
    quiet = pd.Series(100.0 * (1.0001 ** np.arange(len(idx))), index=idx)
    assert set(sleeve_vehicle(quiet, 20, 0.16, 0.24).iloc[20:]) == {"UPRO"}
    wild = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.04, len(idx)))), index=idx)
    assert set(sleeve_vehicle(wild, 20, 0.12, 0.20).iloc[20:]) == {"SPY"}
    vol = realized_vol(close, 20)
    assert vol.iloc[:20].isna().all()
    assert float(vol.iloc[20]) > 0.0
    low = sleeve_vehicle(close, 20, 0.12, 0.20)
    high = sleeve_vehicle(close, 20, 0.20, 0.32)
    rank = {"UPRO": 3, "SSO": 2, "SPY": 1}
    low_rank = low.iloc[20:].map(rank)
    high_rank = high.iloc[20:].map(rank)
    assert bool((high_rank >= low_rank).all())


def _prices(n=80, seed=5):
    idx = pd.bdate_range("2016-01-04", periods=n)
    rng = np.random.default_rng(seed)
    spy_r = rng.normal(0.0003, 0.01, n)
    spy_c = pd.Series(100.0 * np.exp(np.cumsum(spy_r)), index=idx)
    spy_o = spy_c.shift(1)
    spy_o.iloc[0] = spy_c.iloc[0]
    sso_c = pd.Series(50.0 * np.exp(np.cumsum(2.0 * spy_r)), index=idx)
    upro_c = pd.Series(40.0 * np.exp(np.cumsum(3.0 * spy_r)), index=idx)
    sso_o = sso_c.shift(1)
    upro_o = upro_c.shift(1)
    sso_o.iloc[0] = sso_c.iloc[0]
    upro_o.iloc[0] = upro_c.iloc[0]
    trend = pd.Series(True, index=idx)
    dip = dip_active(spy_c)
    mix = rebalance_mask(idx, "quarterly")
    rf = pd.Series(0.02 / 252.0, index=idx)
    return idx, spy_o, spy_c, sso_o, sso_c, upro_o, upro_c, trend, dip, mix, rf


def test_upro_matches_the_trend_core_and_the_lower_rungs_match_the_event_book():
    idx, spy_o, spy_c, sso_o, sso_c, upro_o, upro_c, trend, dip, mix, rf = _prices()
    common = dict(
        spy_open=spy_o, spy_close=spy_c, sso_open=sso_o, sso_close=sso_c,
        upro_open=upro_o, upro_close=upro_c, trend_on=trend, dip_on=dip,
        mix_rebalance=mix, core_weight=0.5, sleeve_weight=0.5, cash_yield=rf,
        spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005,
    )
    plain = run_trend_core(**common)
    full = run_vol_step(**common, vehicle=pd.Series("UPRO", index=idx))
    pd.testing.assert_series_equal(full.returns, plain.returns, check_names=False)
    closed = run_vol_step(**common, vehicle=pd.Series("UPRO", index=idx), execution="next_close")
    plain_close = run_trend_core(**common, execution="next_close")
    pd.testing.assert_series_equal(closed.returns, plain_close.returns, check_names=False)
    for label in ("SSO", "SPY"):
        stepped = run_vol_step(**common, vehicle=pd.Series(label, index=idx))
        event = run_event_derisk(
            **common, derisk_on=pd.Series(True, index=idx), vehicle=label,
        )
        pd.testing.assert_series_equal(stepped.returns, event.returns, check_names=False)
    off = trend.copy()
    off.iloc[:] = False
    ignored = run_vol_step(**{**common, "trend_on": off}, vehicle=pd.Series("SPY", index=idx))
    parked = run_trend_core(**{**common, "trend_on": off})
    pd.testing.assert_series_equal(ignored.returns, parked.returns, check_names=False)


def test_vehicle_known_at_the_close_applies_on_the_next_session():
    idx = pd.bdate_range("2020-01-02", periods=6)
    spy_c = pd.Series(100.0 * (1.01 ** np.arange(len(idx))), index=idx)
    spy_o = spy_c.shift(1)
    spy_o.iloc[0] = spy_c.iloc[0]
    sso_c = pd.Series(100.0 * (1.02 ** np.arange(len(idx))), index=idx)
    sso_o = sso_c.shift(1)
    sso_o.iloc[0] = sso_c.iloc[0]
    upro_c = pd.Series(100.0 * (1.03 ** np.arange(len(idx))), index=idx)
    upro_o = upro_c.shift(1)
    upro_o.iloc[0] = upro_c.iloc[0]
    trend = pd.Series(True, index=idx)
    dip = pd.Series(False, index=idx)
    mix = pd.Series(False, index=idx)
    rf = pd.Series(0.0, index=idx)
    vehicle = pd.Series("UPRO", index=idx)
    vehicle.iloc[2] = "SPY"
    result = run_vol_step(
        spy_o, spy_c, sso_o, sso_c, upro_o, upro_c,
        trend, vehicle, dip, mix, 0.5, 0.5, rf,
    )
    assert result.returns.iloc[1] == pytest.approx(0.5 * 0.01 + 0.5 * 0.03)
    assert result.turnover.iloc[2] == 0.0
    assert result.returns.iloc[3] == pytest.approx(0.01)
    assert result.turnover.iloc[3] > 0.0


def test_signal_steps_only_the_sleeve_while_the_trend_is_on():
    idx = pd.bdate_range("2018-01-02", periods=260)
    close = pd.Series(100.0 * (1.001 ** np.arange(len(idx))), index=idx)
    info = {
        "vol_step_rule": "zvs_lb020_s16_p24",
        "vol_step_lookback": 20,
        "vol_step_sso_at": 0.16,
        "vol_step_spy_at": 0.24,
        "vol_step_vehicle": "SSO",
        "vol_step_realized_vol": 0.18,
        "vol_step_live": False,
    }
    sso = pd.Series("SSO", index=idx)
    stepped = build_trend_signal(
        TrendCoreSpec(), close, as_of=idx[-1], apply_dip=False,
        vol_step_vehicle=sso, vol_step_info=info,
    )
    assert stepped["weights"]["SPY"] == pytest.approx(0.5)
    assert stepped["weights"]["SSO"] == pytest.approx(0.5)
    assert "UPRO" not in stepped["weights"]
    assert stepped["diagnostics"]["sleeve_symbol"] == "SSO"
    assert stepped["diagnostics"]["leverage"] == 2
    spy = pd.Series("SPY", index=idx)
    info_spy = dict(info, vol_step_vehicle="SPY")
    unlevered = build_trend_signal(
        TrendCoreSpec(), close, as_of=idx[-1], apply_dip=False,
        vol_step_vehicle=spy, vol_step_info=info_spy,
    )
    assert unlevered["weights"] == {"SPY": 1.0}
    plain = build_trend_signal(TrendCoreSpec(), close, as_of=idx[-1], apply_dip=False)
    held = build_trend_signal(
        TrendCoreSpec(), close, as_of=idx[-1], apply_dip=False,
        vol_step_vehicle=pd.Series("UPRO", index=idx),
        vol_step_info=dict(info, vol_step_vehicle="UPRO", vol_step_live=True, vol_step_rule="vs_off"),
    )
    assert held["weights"] == plain["weights"]
    off_idx = pd.bdate_range("2014-01-02", periods=260)
    fallen = pd.Series(100.0 * (0.995 ** np.arange(len(off_idx))), index=off_idx)
    parked = build_trend_signal(
        TrendCoreSpec(), fallen, as_of=off_idx[-1], apply_dip=False,
        vol_step_vehicle=pd.Series("SPY", index=off_idx), vol_step_info=info_spy,
    )
    assert parked["diagnostics"]["trend_on"] is False
    assert parked["weights"]["BIL"] == pytest.approx(0.5)
    assert parked["diagnostics"]["vol_step_applied"] is None


def test_a_rejected_rule_does_not_load_and_a_kept_rule_does_not_read_ahead(tmp_path):
    idx = pd.bdate_range("2018-01-02", periods=40)
    close = pd.Series(np.linspace(100.0, 140.0, len(idx)), index=idx)
    path = tmp_path / "iterations.json"
    path.write_text(json.dumps([{
        "kept": False,
        "status": "tested",
        "overlay": "vol_step",
        "walk_forward_picks": [["2018-01-02", "zvs_lb020_s16_p24"]],
        "variants": [{"name": "zvs_lb020_s16_p24", "lookback": 20, "sso_at": 0.16, "spy_at": 0.24}],
    }]))
    assert kept_vol_step(path, close, as_of=idx[-1]) == (None, None)
    path.write_text(json.dumps([{
        "kept": True,
        "status": "tested",
        "overlay": "vol_step",
        "walk_forward_picks": [["2018-01-02", "zvs_lb010_s12_p20"]],
        "variants": [{"name": "zvs_lb010_s12_p20", "lookback": 10, "sso_at": 0.12, "spy_at": 0.20}],
    }]))
    series, info = kept_vol_step(path, close, as_of=idx[-1])
    assert info["vol_step_rule"] == "zvs_lb010_s12_p20"
    assert info["vol_step_live"] is False
    assert set(series.unique()).issubset({"UPRO", "SSO", "SPY"})
    leaked = close.copy()
    leaked.iloc[-4:] = close.iloc[-5] * 0.4
    truncated, _info = kept_vol_step(path, leaked, as_of=idx[-5])
    untouched = kept_vol_step(path, close, as_of=idx[-5])[0]
    pd.testing.assert_series_equal(truncated, untouched)
    expected = sleeve_vehicle(close.loc[:idx[-1]], 10, 0.12, 0.20)
    pd.testing.assert_series_equal(series, expected, check_names=False)
    off = tmp_path / "off.json"
    off.write_text(json.dumps([{
        "kept": True,
        "status": "tested",
        "overlay": "vol_step",
        "walk_forward_picks": [["2018-01-02", "vs_off"]],
        "variants": [{"name": "vs_off"}],
    }]))
    flat, live = kept_vol_step(off, close, as_of=idx[-1])
    assert live["vol_step_live"] is True
    assert set(flat.unique()) == {"UPRO"}
