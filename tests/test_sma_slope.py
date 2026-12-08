"""SMA slope gate on the UPRO sleeve. Synthetic prices only."""

import json

import numpy as np
import pandas as pd
import pytest

from quantforge.eval.materiality import adjacent_cells
from quantforge.strategies.smaslope import (
    BAND,
    FLOOR,
    LOOKBACKS,
    OFF_NAME,
    WINDOW,
    cells,
    kept_sma_slope,
    parse_cell,
    rising_state,
    slope_share,
    variant_name,
)
from quantforge.strategies.trend import TrendCoreSpec, build_trend_signal


def test_grid_is_fixed_and_every_cell_has_a_neighbor():
    found = cells()
    assert found == [(20,), (40,), (60,)]
    assert LOOKBACKS == (20, 40, 60)
    assert FLOOR == 0.0
    assert WINDOW == 200
    assert BAND == 0.02
    assert OFF_NAME == "sl_off"
    names = [variant_name(lookback) for (lookback,) in found]
    assert names == ["zsl_n020", "zsl_n040", "zsl_n060"]
    assert names == sorted(names)
    assert names[0] > OFF_NAME
    assert parse_cell("zsl_n040") == (40,)
    assert OFF_NAME not in names
    for cell in found:
        neighbors = adjacent_cells(cell, [LOOKBACKS])
        assert neighbors
        assert cell not in neighbors
        for neighbor in neighbors:
            assert neighbor in found
    with pytest.raises(ValueError):
        variant_name(30)


def test_a_flat_or_falling_average_steps_the_sleeve_to_spy_and_does_not_read_ahead():
    index = pd.bdate_range("2010-01-04", periods=260)
    flat = pd.Series(150.0, index=index)
    on = pd.Series(True, index=index)
    parked = slope_share(flat, on, 20)
    assert bool(parked.eq(0.0).all())
    assert not bool(rising_state(flat, 20).any())

    falling = flat.copy()
    falling.iloc[200:] = np.linspace(150.0, 90.0, 60)
    cut = slope_share(falling, on, 20)
    assert float(cut.iloc[-1]) == 0.0
    assert not bool(rising_state(falling, 20).iloc[-1])
    off = pd.Series(False, index=index)
    ignored = slope_share(falling, off, 20)
    assert bool(ignored.eq(1.0).all())

    rising = pd.Series(np.linspace(100.0, 220.0, len(index)), index=index)
    held = slope_share(rising, on, 20)
    assert float(held.iloc[218]) == 0.0
    assert float(held.iloc[219]) == 1.0
    assert float(held.iloc[-1]) == 1.0
    assert bool(rising_state(rising, 60).iloc[-1])

    # The newest 20 closes sit 0.5 above the 20 closes leaving the window, so the
    # average is rising by 0.05. Cutting the last close by 11 points removes that rise.
    barely = pd.Series(100.0, index=index)
    barely.iloc[-20:] = 100.5
    confirmed = slope_share(barely, on, 20)
    assert float(confirmed.iloc[-1]) == 1.0
    future = barely.copy()
    future.iloc[-1] = 89.5
    again = slope_share(future, on, 20)
    pd.testing.assert_series_equal(confirmed.iloc[:-1], again.iloc[:-1])
    assert float(again.iloc[-1]) == 0.0
    with pytest.raises(ValueError):
        slope_share(rising, on, 15)
    with pytest.raises(ValueError):
        slope_share(pd.Series([np.inf, 100.0], index=index[:2]), on.iloc[:2], 20)


def test_signal_blend_stays_in_equities_and_a_rejected_rule_does_not_load(tmp_path):
    idx = pd.bdate_range("2018-01-02", periods=40)
    close = pd.Series(np.linspace(100.0, 140.0, len(idx)), index=idx)
    on = pd.Series(True, index=idx)
    share = pd.Series(1.0, index=idx)
    share.iloc[-1] = 0.0
    spec = TrendCoreSpec(window=20)
    blended = build_trend_signal(
        spec, close, generated_at="2026-01-01T00:00:00Z",
        apply_dip=False, trend_override=on, slope_share=share,
        slope_info={
            "slope_rule": "zsl_n020",
            "slope_live": False,
            "slope_lookback": 20,
            "slope_rising": False,
        },
    )
    assert blended["weights"]["SPY"] == pytest.approx(1.0)
    assert "UPRO" not in blended["weights"]
    assert "BIL" not in blended["weights"]
    assert blended["trade_reason"] == "sma_slope"
    assert blended["diagnostics"]["sleeve_leverage_applied"] == pytest.approx(1.0)
    assert blended["diagnostics"]["slope_share"] == pytest.approx(0.0)
    assert blended["diagnostics"]["slope_rule"] == "zsl_n020"
    plain = build_trend_signal(
        spec, close, generated_at="2026-01-01T00:00:00Z",
        apply_dip=False, trend_override=on,
    )
    assert plain["weights"]["UPRO"] == pytest.approx(0.5)
    assert "slope_share" not in plain["diagnostics"]
    off = pd.Series(False, index=idx)
    ignored = build_trend_signal(
        spec, close, generated_at="2026-01-01T00:00:00Z",
        apply_dip=False, trend_override=off, slope_share=pd.Series(0.0, index=idx),
        slope_info={"slope_rule": "zsl_n020", "slope_live": False},
    )
    assert ignored["weights"]["BIL"] == pytest.approx(0.5)
    assert ignored["weights"]["SPY"] == pytest.approx(0.5)
    assert ignored["diagnostics"]["sleeve_leverage_applied"] is None
    with pytest.raises(ValueError):
        build_trend_signal(
            spec, close, generated_at="2026-01-01T00:00:00Z",
            apply_dip=False, trend_override=on,
            vix_share=share, slope_share=share,
        )
    path = tmp_path / "iterations.json"
    path.write_text(json.dumps([{
        "kept": False,
        "status": "tested",
        "overlay": "sma_slope",
    }]))
    assert kept_sma_slope(path, close, as_of=idx[-1]) == (None, None)


def test_kept_rule_does_not_read_a_later_close(tmp_path):
    idx = pd.bdate_range("2014-01-02", periods=280)
    close = pd.Series(np.linspace(80.0, 200.0, len(idx)), index=idx)
    path = tmp_path / "iterations.json"
    path.write_text(json.dumps([{
        "kept": True,
        "status": "tested",
        "overlay": "sma_slope",
        "variants": [
            {"name": "sl_off", "lookback": None},
            {"name": "zsl_n020", "lookback": 20},
        ],
        "walk_forward_picks": [["2014-01-02", "zsl_n020"]],
    }]))
    series, info = kept_sma_slope(path, close, as_of=idx[-1])
    assert info["slope_rule"] == "zsl_n020"
    assert info["slope_live"] is False
    assert info["slope_lookback"] == 20
    assert info["slope_rising"] is True
    assert float(series.iloc[-1]) == 1.0
    assert info["slope_on"] is False
    leaked = close.copy()
    leaked.iloc[-1] = 81.0
    truncated, _info = kept_sma_slope(path, leaked, as_of=idx[-5])
    untouched = kept_sma_slope(path, close, as_of=idx[-5])[0]
    pd.testing.assert_series_equal(truncated, untouched)
    off = tmp_path / "off.json"
    off.write_text(json.dumps([{
        "kept": True,
        "status": "tested",
        "overlay": "sma_slope",
        "variants": [{"name": "sl_off", "lookback": None}],
        "walk_forward_picks": [["2014-01-02", "sl_off"]],
    }]))
    flat, live = kept_sma_slope(off, close, as_of=idx[-1])
    assert live["slope_live"] is True
    assert bool(flat.eq(1.0).all())
    assert live["slope_on"] is False
