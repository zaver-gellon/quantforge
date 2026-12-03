"""Scheduled FOMC/CPI de-risk of the UPRO sleeve. Synthetic prices only."""

import json

import numpy as np
import pandas as pd
import pytest

from quantforge.data.base import DataError
from quantforge.engine.backtest import run_event_derisk, run_sleeve_gear, run_trend_core
from quantforge.engine.schedule import rebalance_mask
from quantforge.eval.materiality import adjacent_cells
from quantforge.strategies.dipbuy import dip_active
from quantforge.strategies.eventday import (
    EVENTS,
    OFF_NAME,
    VEHICLES,
    cells,
    dates_for,
    decision_derisk,
    has_kept_event_day,
    kept_event_day,
    load_calendar,
    variant_name,
)
from quantforge.strategies.trend import TrendCoreSpec, build_trend_signal


def test_grid_is_fixed_and_neighbors_are_one_step():
    assert EVENTS == ("fomc", "both", "cpi")
    assert VEHICLES == ("SSO", "SPY")
    assert OFF_NAME == "ev_off"
    assert cells() == [
        ("fomc", "SSO"), ("fomc", "SPY"),
        ("both", "SSO"), ("both", "SPY"),
        ("cpi", "SSO"), ("cpi", "SPY"),
    ]
    names = [variant_name(event, vehicle) for event, vehicle in cells()]
    assert names[0] == "zev_fomc_sso"
    assert names[-1] == "zev_cpi_spy"
    assert OFF_NAME < min(names)
    assert set(adjacent_cells(("both", "SSO"), [list(EVENTS), list(VEHICLES)])) == {
        ("fomc", "SSO"), ("cpi", "SSO"), ("both", "SPY"),
    }
    with pytest.raises(ValueError):
        variant_name("nfp", "SSO")
    with pytest.raises(ValueError):
        variant_name("fomc", "BIL")


def test_calendar_keeps_scheduled_dates_and_drops_emergency_meetings():
    calendar = load_calendar()
    fomc = dates_for(calendar, "fomc")
    cpi = dates_for(calendar, "cpi")
    both = dates_for(calendar, "both")
    assert pd.Timestamp("2024-09-18") in fomc
    assert pd.Timestamp("2024-01-31") in fomc
    assert pd.Timestamp("2024-12-18") in fomc
    assert pd.Timestamp("2026-12-09") in fomc
    assert pd.Timestamp("2008-09-16") in fomc
    assert pd.Timestamp("2008-01-22") not in fomc
    assert pd.Timestamp("2008-10-08") not in fomc
    assert pd.Timestamp("2020-03-03") not in fomc
    assert pd.Timestamp("2020-03-15") not in fomc
    assert pd.Timestamp("2020-03-18") not in fomc
    assert pd.Timestamp("2024-01-11") in cpi
    assert pd.Timestamp("2026-12-10") in cpi
    assert pd.Timestamp("2008-01-16") in cpi
    assert both == fomc | cpi
    assert pd.Timestamp("2024-06-12") in fomc
    assert pd.Timestamp("2024-06-12") in cpi


def test_the_flag_is_the_close_before_the_event_and_does_not_look_ahead():
    idx = pd.bdate_range("2024-09-16", periods=5)
    # 2024-09-16, 17, 18, 19, 20. FOMC statement was 2024-09-18.
    flag = decision_derisk(idx, [pd.Timestamp("2024-09-18")])
    assert list(flag.astype(int)) == [0, 1, 0, 0, 0]
    later = decision_derisk(idx, [pd.Timestamp("2024-09-18"), pd.Timestamp("2024-09-23")])
    pd.testing.assert_series_equal(later.iloc[:-1], flag.iloc[:-1])
    # The last close looks at the next NYSE session, not at a date already in the past.
    assert bool(later.iloc[-1]) is True
    missing = decision_derisk(idx, [pd.Timestamp("2024-09-21")])
    assert bool(missing.any()) is False


def _book(idx, trend, dip, derisk, vehicle):
    spy_r = np.resize(np.array([0.01, -0.02, 0.015, -0.005], dtype=float), len(idx))
    spy = pd.Series(100.0 * np.cumprod(1.0 + spy_r), index=idx)
    spy_open = spy.shift(1).fillna(float(spy.iloc[0]))
    sso = pd.Series(100.0 * np.cumprod(1.0 + 2.0 * spy_r), index=idx)
    sso_open = sso.shift(1).fillna(float(sso.iloc[0]))
    upro = pd.Series(100.0 * np.cumprod(1.0 + 3.0 * spy_r), index=idx)
    upro_open = upro.shift(1).fillna(float(upro.iloc[0]))
    mix = rebalance_mask(idx, "quarterly")
    rf = pd.Series(0.0, index=idx)
    return run_event_derisk(
        spy_open, spy, sso_open, sso, upro_open, upro,
        trend, derisk, dip, mix, vehicle, 0.5, 0.5, rf,
        spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005,
    ), (spy_open, spy, sso_open, sso, upro_open, upro, mix, rf)


def test_an_idle_flag_matches_the_trend_core_and_a_binding_flag_does_not():
    idx = pd.bdate_range("2019-01-02", periods=40)
    trend = pd.Series(True, index=idx)
    close = pd.Series(100.0, index=idx)
    dip = dip_active(close)
    idle, prices = _book(idx, trend, dip, pd.Series(False, index=idx), "SPY")
    spy_open, spy, sso_open, sso, upro_open, upro, mix, rf = prices
    plain = run_trend_core(
        spy_open, spy, sso_open, sso, upro_open, upro,
        trend, dip, mix, 0.5, 0.5, rf,
        spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005,
    )
    pd.testing.assert_series_equal(idle.returns, plain.returns)
    always = pd.Series(True, index=idx)
    to_spy, _rest = _book(idx, trend, dip, always, "SPY")
    geared = run_sleeve_gear(
        spy_open, spy, sso_open, sso, upro_open, upro,
        trend, pd.Series(False, index=idx), dip, mix, 0.5, 0.5, rf,
        spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005,
    )
    pd.testing.assert_series_equal(to_spy.returns, geared.returns)
    to_sso, _rest = _book(idx, trend, dip, always, "SSO")
    assert float((to_sso.returns - plain.returns).abs().max()) > 1e-6
    assert float((to_sso.returns - to_spy.returns).abs().max()) > 1e-6
    # The flag at t changes the next session only.
    one = pd.Series(False, index=idx)
    one.iloc[5] = True
    nudged, _rest = _book(idx, trend, dip, one, "SPY")
    gap = (nudged.returns - plain.returns).abs()
    assert float(gap.iloc[6]) > 1e-8
    assert float(gap.iloc[1:6].max()) < 1e-12


def test_signal_moves_only_the_sleeve_and_only_when_the_flag_is_on():
    idx = pd.bdate_range("2015-01-02", periods=260)
    close = pd.Series(100.0 * (1.001 ** np.arange(len(idx))), index=idx)
    info = {
        "event_rule": "zev_both_spy",
        "event_set": "both",
        "event_vehicle": "SPY",
        "event_live": False,
        "event_on": True,
    }
    off = build_trend_signal(
        TrendCoreSpec(), close, as_of=idx[-1], generated_at="2026-12-03T00:00:00Z",
        event_on=pd.Series(False, index=idx), event_info=info,
    )
    assert off["weights"]["SPY"] == pytest.approx(0.5)
    assert off["weights"]["UPRO"] == pytest.approx(0.5)
    assert off["diagnostics"]["event_on"] is False
    rising = pd.Series(False, index=idx)
    rising.iloc[-1] = True
    on = build_trend_signal(
        TrendCoreSpec(), close, as_of=idx[-1], generated_at="2026-12-03T00:00:00Z",
        event_on=rising, event_info=info,
    )
    assert on["weights"]["SPY"] == pytest.approx(1.0)
    assert "UPRO" not in on["weights"]
    assert on["diagnostics"]["event_on"] is True
    assert on["trade_reason"] == "event_day"
    sso_info = {**info, "event_vehicle": "SSO", "event_rule": "zev_fomc_sso"}
    halved = build_trend_signal(
        TrendCoreSpec(), close, as_of=idx[-1], generated_at="2026-12-03T00:00:00Z",
        event_on=rising, event_info=sso_info,
    )
    assert halved["weights"]["SPY"] == pytest.approx(0.5)
    assert halved["weights"]["SSO"] == pytest.approx(0.5)
    assert "UPRO" not in halved["weights"]


def test_a_rejected_log_does_not_reload_and_a_kept_cell_ignores_later_dates(tmp_path):
    path = tmp_path / "iterations.json"
    path.write_text(json.dumps([
        {"kept": False, "status": "tested", "overlay": "event_day", "id": "x"},
    ]))
    close = pd.Series([10.0, 11.0, 12.0], index=pd.bdate_range("2024-09-16", periods=3))
    assert has_kept_event_day(path) is False
    flag, info = kept_event_day(path, close)
    assert flag is None and info is None

    path.write_text(json.dumps([{
        "kept": True,
        "status": "tested",
        "overlay": "event_day",
        "variants": [
            {"name": "ev_off"},
            {"name": "zev_fomc_spy", "event": "fomc", "vehicle": "SPY"},
        ],
        "walk_forward_picks": [["2024-01-02", "zev_fomc_spy"]],
    }]))
    assert has_kept_event_day(path) is True
    loaded, loaded_info = kept_event_day(path, close, as_of=close.index[1])
    assert loaded_info["event_rule"] == "zev_fomc_spy"
    assert loaded_info["event_vehicle"] == "SPY"
    # 2024-09-17 is the close before the 2024-09-18 statement. The 18th is not visible.
    assert list(loaded.astype(int)) == [0, 1]
    assert loaded_info["event_on"] is True
    off_pick = json.loads(path.read_text())
    off_pick[0]["walk_forward_picks"] = [["2024-01-02", "ev_off"]]
    path.write_text(json.dumps(off_pick))
    none_flag, none_info = kept_event_day(path, close)
    assert none_flag is None and none_info is None
    broken = json.loads(path.read_text())
    broken[0]["walk_forward_picks"] = [["2024-01-02", "zev_fomc_spy"]]
    broken[0]["variants"] = [{"name": "zev_fomc_spy", "event": "fomc"}]
    path.write_text(json.dumps(broken))
    with pytest.raises(DataError):
        kept_event_day(path, close)
