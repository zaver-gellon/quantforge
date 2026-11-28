"""Always-on time-series sleeve. Synthetic prices, no market data."""

import json

import numpy as np
import pandas as pd
import pytest

from quantforge.engine.backtest import run_trend_core, run_ts_sleeve
from quantforge.eval.materiality import adjacent_cells
from quantforge.strategies.trend import TrendCoreSpec, build_trend_signal
from quantforge.strategies.tssleeve import (
    ASSETS,
    BAND,
    OFF_NAME,
    WEIGHTS,
    WINDOWS,
    apply_ts_weights,
    asset_held,
    cells,
    kept_ts_sleeve,
    variant_name,
)


def test_grid_is_fixed_and_neighbors_are_one_step():
    assert ASSETS == ("DBC", "GLD", "IEF")
    assert WEIGHTS == (0.10, 0.15, 0.20)
    assert WINDOWS == (100, 200)
    assert BAND == 0.0
    assert OFF_NAME == "ts_off"
    assert cells() == [
        (0.10, 100), (0.10, 200),
        (0.15, 100), (0.15, 200),
        (0.20, 100), (0.20, 200),
    ]
    names = [variant_name(weight, window) for weight, window in cells()]
    assert names[0] == "zts_w10_n100"
    assert names[-1] == "zts_w20_n200"
    assert OFF_NAME < min(names)
    assert set(adjacent_cells((0.10, 100), [list(WEIGHTS), list(WINDOWS)])) == {(0.15, 100), (0.10, 200)}
    assert set(adjacent_cells((0.15, 200), [list(WEIGHTS), list(WINDOWS)])) == {
        (0.10, 200), (0.20, 200), (0.15, 100),
    }
    with pytest.raises(ValueError):
        variant_name(0.25, 100)
    with pytest.raises(ValueError):
        variant_name(0.10, 150)


def test_state_uses_only_the_close_and_earlier_closes():
    idx = pd.bdate_range("2018-01-02", periods=140)
    close = pd.Series(np.linspace(100.0, 160.0, len(idx)), index=idx)
    full = asset_held(close, 100, idx)
    bumped = close.copy()
    bumped.iloc[-1] = 40.0
    changed = asset_held(bumped, 100, idx)
    pd.testing.assert_series_equal(changed.iloc[:-1], full.iloc[:-1])
    assert bool(changed.iloc[-1]) is False
    assert bool(full.iloc[-1]) is True
    for end in range(100, len(idx) - 1):
        prefix = asset_held(close.iloc[: end + 1], 100, idx[: end + 1])
        pd.testing.assert_series_equal(prefix, full.iloc[: end + 1], check_names=False)
    # Before the average exists the slot is off, including a hole at the start.
    assert not bool(full.iloc[:99].any())


def _equity(idx, spy_close=None):
    if spy_close is None:
        spy_close = pd.Series(100.0, index=idx)
    spy_o = spy_close.shift(1).fillna(float(spy_close.iloc[0]))
    return spy_o, spy_close, spy_o * 1.1, spy_close * 1.1, spy_o * 1.2, spy_close * 1.2


def _assets(idx, close, on):
    opened = close.shift(1).fillna(float(close.iloc[0]))
    frame_o = pd.DataFrame({name: opened for name in ASSETS})
    frame_c = pd.DataFrame({name: close for name in ASSETS})
    flags = pd.DataFrame({name: on for name in ASSETS})
    return frame_o, frame_c, flags


def test_zero_weight_matches_the_trend_core_and_a_quiet_sleeve_does_not():
    idx = pd.bdate_range("2019-01-02", periods=30)
    spy_c = pd.Series(np.linspace(100.0, 130.0, len(idx)), index=idx)
    prices = _equity(idx, spy_c)
    trend = pd.Series(True, index=idx)
    dip = pd.Series(False, index=idx)
    mix = pd.Series(False, index=idx)
    rf = pd.Series(0.0, index=idx)
    plain = run_trend_core(*prices, trend, dip, mix, 0.5, 0.5, rf, spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005)
    flat = pd.Series(50.0, index=idx)
    off = pd.Series(False, index=idx)
    opened, closed, flags = _assets(idx, flat, off)
    dark = run_ts_sleeve(
        *prices, opened, closed, trend, dip, mix, flags, 0.0, rf,
        spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005, asset_cost=0.0005,
    )
    pd.testing.assert_series_equal(dark.returns, plain.returns)
    carved = run_ts_sleeve(
        *prices, opened, closed, trend, dip, mix, flags, 0.20, rf,
        spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005, asset_cost=0.0005,
    )
    assert float((carved.returns - plain.returns).abs().max()) > 1e-6
    # The carved book holds less equity while the asset slot earns nothing, so it lags a rising market.
    equity = (1.0 + plain.returns.fillna(0.0)).prod()
    slowed = (1.0 + carved.returns.fillna(0.0)).prod()
    assert slowed < equity


def test_a_held_asset_earns_its_open_to_close_move_and_not_a_later_one():
    idx = pd.bdate_range("2019-01-02", periods=6)
    prices = _equity(idx)
    trend = pd.Series(False, index=idx)
    dip = pd.Series(False, index=idx)
    mix = pd.Series(False, index=idx)
    rf = pd.Series(0.0, index=idx)
    close = pd.Series([100.0, 100.0, 110.0, 110.0, 110.0, 90.0], index=idx)
    on = pd.Series(True, index=idx)
    opened, closed, flags = _assets(idx, close, on)
    # One column is enough for the arithmetic. The fixed basket is three names;
    # this test uses the engine directly with the same three, all on the same path.
    result = run_ts_sleeve(*prices, opened, closed, trend, dip, mix, flags, 0.30, rf)
    # Day 2 earns the 10% open-to-close move on a 30% sleeve. The equity book is flat.
    assert result.returns.iloc[2] == pytest.approx(0.03)
    later = close.copy()
    later.iloc[-1] = 200.0
    opened_later, closed_later, flags_later = _assets(idx, later, on)
    bumped = run_ts_sleeve(*prices, opened_later, closed_later, trend, dip, mix, flags_later, 0.30, rf)
    pd.testing.assert_series_equal(bumped.returns.iloc[:-1], result.returns.iloc[:-1])
    assert bumped.returns.iloc[-1] != result.returns.iloc[-1]
    missing = closed.copy()
    missing.iloc[2, 0] = np.nan
    with pytest.raises(ValueError, match="asset price missing"):
        run_ts_sleeve(*prices, opened, missing, trend, dip, mix, flags, 0.30, rf)


def test_weights_scale_the_book_and_park_an_off_asset_in_cash():
    base = {"SPY": 0.5, "UPRO": 0.5}
    on = {asset: True for asset in ASSETS}
    scaled = apply_ts_weights(base, 0.15, on)
    assert sum(scaled.values()) == pytest.approx(1.0)
    assert scaled["SPY"] == pytest.approx(0.425, abs=1e-4)
    assert scaled["UPRO"] == pytest.approx(0.425, abs=1e-4)
    assert set(ASSETS) <= set(scaled)
    off = {asset: asset == "GLD" for asset in ASSETS}
    mixed = apply_ts_weights(base, 0.15, off)
    assert "GLD" in mixed
    assert "DBC" not in mixed
    assert "IEF" not in mixed
    assert "BIL" in mixed
    assert sum(mixed.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        apply_ts_weights(base, 0.15, {"GLD": True})


def test_rejected_sleeve_does_not_change_the_signal_and_a_kept_one_does(tmp_path):
    idx = pd.bdate_range("2018-01-02", periods=160)
    close = pd.Series(np.linspace(80.0, 140.0, len(idx)), index=idx)
    path = tmp_path / "iterations.json"
    path.write_text(json.dumps([{
        "kept": False,
        "status": "tested",
        "overlay": "ts_sleeve",
        "walk_forward_picks": [["2018-01-02", "zts_w10_n100"]],
        "variants": [{"name": "zts_w10_n100", "sleeve_weight": 0.10, "window": 100}],
    }]))
    assert kept_ts_sleeve(path, close) == (None, None)

    path.write_text(json.dumps([{
        "kept": True,
        "status": "tested",
        "overlay": "ts_sleeve",
        "walk_forward_picks": [
            ["2018-01-02", "zts_w10_n100"],
            [str(idx[150].date()), "ts_off"],
        ],
        "variants": [
            {"name": "zts_w10_n100", "sleeve_weight": 0.10, "window": 100},
            {"name": "ts_off", "sleeve_weight": None, "window": None},
        ],
    }]))
    assert kept_ts_sleeve(path, close, as_of=idx[-1]) == (None, None)
    rising = pd.Series(np.linspace(20.0, 80.0, len(idx)), index=idx)
    flags, info = kept_ts_sleeve(
        path, close, as_of=idx[120],
        closes={asset: rising for asset in ASSETS},
    )
    assert info["ts_rule"] == "zts_w10_n100"
    assert info["ts_weight"] == 0.10
    assert info["ts_window"] == 100
    assert info["ts_live"] is False
    assert all(bool(flags[asset].iloc[-1]) for asset in ASSETS)
    on = pd.Series(True, index=idx)
    payload = build_trend_signal(
        TrendCoreSpec(window=5), close.loc[: idx[120]],
        trend_override=on.loc[: idx[120]],
        ts_on={asset: flags[asset] for asset in ASSETS}, ts_info=info,
    )
    assert sum(payload["weights"].values()) == pytest.approx(1.0)
    assert set(ASSETS) <= set(payload["weights"])
    assert payload["weights"]["SPY"] == pytest.approx(0.45, abs=1e-4)
    assert payload["weights"]["UPRO"] == pytest.approx(0.45, abs=1e-4)
    assert payload["diagnostics"]["ts_rule"] == "zts_w10_n100"
    assert payload["diagnostics"]["trend_on"] is True
    plain = build_trend_signal(
        TrendCoreSpec(window=5), close, trend_override=on,
    )
    assert set(plain["weights"]) <= {"SPY", "UPRO", "SSO", "BIL"}
    assert "ts_rule" not in plain["diagnostics"]

    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps([{
        "kept": True,
        "status": "tested",
        "overlay": "ts_sleeve",
        "walk_forward_picks": [["2018-01-02", "zts_w10_n100"]],
        "variants": [{"name": "zts_w10_n100", "sleeve_weight": 0.10, "window": 50}],
    }]))
    with pytest.raises(Exception):
        kept_ts_sleeve(broken, close, as_of=idx[120], closes={asset: rising for asset in ASSETS})
