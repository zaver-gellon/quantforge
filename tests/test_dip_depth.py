"""Dip overlay sized by drawdown from the 52-week high. Synthetic prices only."""

import json

import numpy as np
import pandas as pd
import pytest

from quantforge.data.base import DataError
from quantforge.engine.backtest import run_dip_size, run_trend_core
from quantforge.engine.schedule import rebalance_mask
from quantforge.eval.materiality import adjacent_cells
from quantforge.strategies.dipbuy import dip_active
from quantforge.strategies.dipdepth import (
    FLOORS,
    FULLS,
    OFF_NAME,
    WINDOW,
    cells,
    depth_boost,
    drawdown_depth,
    has_kept_dip_depth,
    kept_dip_depth,
    parse_cell,
    variant_name,
)
from quantforge.strategies.trend import TrendCoreSpec, build_trend_signal


def test_grid_is_fixed_and_neighbors_are_one_step():
    assert FLOORS == (0.0, 0.05)
    assert FULLS == (0.10, 0.15, 0.20)
    assert WINDOW == 252
    assert OFF_NAME == "dd_off"
    assert cells() == [
        (0.0, 0.10), (0.0, 0.15), (0.0, 0.20),
        (0.05, 0.10), (0.05, 0.15), (0.05, 0.20),
    ]
    names = [variant_name(floor, full) for floor, full in cells()]
    assert names == [
        "zdd_f000_u100", "zdd_f000_u150", "zdd_f000_u200",
        "zdd_f050_u100", "zdd_f050_u150", "zdd_f050_u200",
    ]
    assert names == sorted(names)
    assert OFF_NAME < min(names)
    assert parse_cell("zdd_f050_u150") == (0.05, 0.15)
    for cell in cells():
        neighbors = adjacent_cells(cell, [list(FLOORS), list(FULLS)])
        assert neighbors
        assert cell not in neighbors
        for neighbor in neighbors:
            assert neighbor in cells()
    assert set(adjacent_cells((0.0, 0.15), [list(FLOORS), list(FULLS)])) == {
        (0.05, 0.15), (0.0, 0.10), (0.0, 0.20),
    }
    with pytest.raises(ValueError):
        variant_name(0.02, 0.10)
    with pytest.raises(ValueError):
        variant_name(0.0, 0.12)


def _path():
    idx = pd.bdate_range("2016-01-04", periods=WINDOW + 8)
    close = pd.Series(100.0, index=idx)
    # Three down closes, then a deeper down close, then an up close.
    close.iloc[WINDOW] = 99.0
    close.iloc[WINDOW + 1] = 97.0
    close.iloc[WINDOW + 2] = 90.0
    close.iloc[WINDOW + 3] = 89.0
    close.iloc[WINDOW + 4] = 92.0
    return idx, close


def test_share_scales_with_depth_only_while_the_dip_is_on_and_does_not_read_ahead():
    idx, close = _path()
    depth = drawdown_depth(close)
    assert pd.isna(depth.iloc[WINDOW - 2])
    assert float(depth.iloc[WINDOW - 1]) == pytest.approx(0.0)
    assert float(depth.iloc[WINDOW + 2]) == pytest.approx(0.10)
    assert float(depth.iloc[WINDOW + 3]) == pytest.approx(0.11)
    live = dip_active(close)
    assert bool(live.iloc[WINDOW + 1]) is False
    assert bool(live.iloc[WINDOW + 2]) is True
    assert bool(live.iloc[WINDOW + 3]) is True
    assert bool(live.iloc[WINDOW + 4]) is False

    half = depth_boost(close, 0.0, 0.20)
    assert float(half.iloc[WINDOW + 1]) == pytest.approx(0.0)
    assert float(half.iloc[WINDOW + 2]) == pytest.approx(0.50)
    assert float(half.iloc[WINDOW + 3]) == pytest.approx(0.55)
    assert float(half.iloc[WINDOW + 4]) == pytest.approx(0.0)
    # Before the high exists the dip can be on and the share is still zero.
    early = close.iloc[:5].copy()
    early.iloc[:] = [10.0, 9.0, 8.0, 7.0, 6.0]
    early_boost = depth_boost(early, 0.0, 0.10)
    assert bool(dip_active(early).iloc[-1]) is True
    assert float(early_boost.iloc[-1]) == pytest.approx(0.0)

    full = depth_boost(close, 0.0, 0.10)
    assert float(full.iloc[WINDOW + 2]) == pytest.approx(1.0)
    skipped = depth_boost(close, 0.05, 0.20)
    # 10% depth is one third of the way from a 5% floor to a 20% full swap.
    assert float(skipped.iloc[WINDOW + 1]) == pytest.approx(0.0)
    assert float(skipped.iloc[WINDOW + 2]) == pytest.approx((0.10 - 0.05) / 0.15)
    shallow = close.copy()
    shallow.iloc[WINDOW:WINDOW + 5] = [99.6, 99.2, 98.0, 97.5, 99.0]
    # 2% below the high is inside the 5% floor, so the dip adds no SSO.
    assert float(drawdown_depth(shallow).iloc[WINDOW + 2]) == pytest.approx(0.02)
    assert bool(dip_active(shallow).iloc[WINDOW + 2]) is True
    assert float(depth_boost(shallow, 0.05, 0.10).iloc[WINDOW + 2]) == pytest.approx(0.0)

    base = depth_boost(close, 0.0, 0.20)
    leaked = close.copy()
    leaked.iloc[-1] = 40.0
    again = depth_boost(leaked, 0.0, 0.20)
    pd.testing.assert_series_equal(base.iloc[:-1], again.iloc[:-1])
    assert float(again.iloc[-1]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        depth_boost(pd.Series([np.nan, 100.0], index=idx[:2]), 0.0, 0.10)


def test_a_full_swap_matches_the_trend_core_and_a_scaled_dip_does_not():
    idx = pd.bdate_range("2018-01-02", periods=WINDOW + 30)
    spy_r = np.resize(np.array([-0.01, -0.02, 0.015, -0.005], dtype=float), len(idx))
    spy = pd.Series(100.0 * np.cumprod(1.0 + spy_r), index=idx)
    spy_open = spy.shift(1).fillna(float(spy.iloc[0]))
    sso = pd.Series(100.0 * np.cumprod(1.0 + 2.0 * spy_r), index=idx)
    sso_open = sso.shift(1).fillna(float(sso.iloc[0]))
    upro = pd.Series(100.0 * np.cumprod(1.0 + 3.0 * spy_r), index=idx)
    upro_open = upro.shift(1).fillna(float(upro.iloc[0]))
    trend = pd.Series(True, index=idx)
    dip = dip_active(spy)
    assert bool(dip.iloc[WINDOW:].any())
    mix = rebalance_mask(idx, "quarterly")
    rf = pd.Series(0.0, index=idx)
    plain = run_trend_core(
        spy_open, spy, sso_open, sso, upro_open, upro,
        trend, dip, mix, 0.5, 0.5, rf,
    )
    same = run_dip_size(
        spy_open, spy, sso_open, sso, upro_open, upro,
        trend, dip.astype(float), mix, 0.5, 0.5, rf,
    )
    pd.testing.assert_series_equal(same.returns, plain.returns)
    sized = depth_boost(spy, 0.0, 0.20)
    on = dip.to_numpy(dtype=bool)
    values = sized.to_numpy(dtype=float)
    assert bool(np.any(on & (values < 1.0 - 1e-8)))
    assert float(sized.max()) > 0.0
    book = run_dip_size(
        spy_open, spy, sso_open, sso, upro_open, upro,
        trend, sized, mix, 0.5, 0.5, rf,
    )
    assert float((book.returns - plain.returns).abs().max()) > 1e-6


def test_signal_uses_the_scaled_share_of_the_core():
    idx = pd.bdate_range("2015-01-02", periods=260)
    close = pd.Series(100.0 * (1.001 ** np.arange(len(idx))), index=idx)
    info = {
        "dip_depth_rule": "zdd_f000_u100",
        "dip_depth_floor": 0.0,
        "dip_depth_full": 0.10,
        "dip_depth_window": 252,
        "dip_depth_live": False,
        "dip_depth": 0.04,
    }
    skipped = build_trend_signal(
        TrendCoreSpec(), close, as_of=idx[-1], generated_at="2026-12-09T00:00:00Z",
        dip_boost=pd.Series(0.0, index=idx), dip_depth_info=info,
    )
    assert skipped["diagnostics"]["trend_on"] is True
    assert skipped["diagnostics"]["dip_on"] is False
    assert skipped["diagnostics"]["dip_depth_rule"] == "zdd_f000_u100"
    assert skipped["diagnostics"]["dip_boost"] == pytest.approx(0.0)
    assert skipped["weights"]["SPY"] == pytest.approx(0.5)
    assert skipped["weights"]["UPRO"] == pytest.approx(0.5)
    half = build_trend_signal(
        TrendCoreSpec(), close, as_of=idx[-1], generated_at="2026-12-09T00:00:00Z",
        dip_boost=pd.Series(0.5, index=idx),
        dip_depth_info={**info, "dip_depth_rule": "zdd_f000_u200"},
    )
    assert half["diagnostics"]["dip_on"] is True
    assert half["weights"]["SPY"] == pytest.approx(0.25)
    assert half["weights"]["SSO"] == pytest.approx(0.25)
    assert half["weights"]["UPRO"] == pytest.approx(0.5)


def test_a_rejected_log_does_not_reload_and_a_kept_cell_ignores_a_later_close(tmp_path):
    path = tmp_path / "iterations.json"
    path.write_text(json.dumps([
        {"kept": False, "status": "tested", "overlay": "dip_depth", "id": "x"},
    ]))
    close = pd.Series([10.0, 9.0, 8.0, 7.0], index=pd.bdate_range("2020-01-02", periods=4))
    assert has_kept_dip_depth(path) is False
    boost, info = kept_dip_depth(path, close)
    assert boost is None and info is None

    idx, prices = _path()
    path.write_text(json.dumps([{
        "kept": True,
        "status": "tested",
        "overlay": "dip_depth",
        "variants": [
            {"name": "dd_off"},
            {"name": "zdd_f000_u200", "floor": 0.0, "full": 0.20},
        ],
        "walk_forward_picks": [
            ["2016-01-04", "dd_off"],
            [str(idx[WINDOW + 2].date()), "zdd_f000_u200"],
        ],
    }]))
    assert has_kept_dip_depth(path) is True
    loaded, loaded_info = kept_dip_depth(path, prices, as_of=idx[WINDOW + 2])
    assert loaded_info["dip_depth_rule"] == "zdd_f000_u200"
    assert float(loaded.iloc[-1]) == pytest.approx(0.50)
    earlier, earlier_info = kept_dip_depth(path, prices, as_of=idx[WINDOW])
    assert earlier is None and earlier_info is None
    leaked = prices.copy()
    leaked.iloc[-1] = 50.0
    truncated, _truncated_info = kept_dip_depth(path, leaked, as_of=idx[WINDOW + 3])
    untouched = kept_dip_depth(path, prices, as_of=idx[WINDOW + 3])[0]
    pd.testing.assert_series_equal(truncated, untouched)
    path.write_text(json.dumps([{
        "kept": True,
        "status": "tested",
        "overlay": "dip_depth",
        "variants": [{"name": "zdd_f000_u100", "floor": 0.0, "full": 0.30}],
        "walk_forward_picks": [["2016-01-04", "zdd_f000_u100"]],
    }]))
    with pytest.raises(DataError):
        kept_dip_depth(path, prices)
