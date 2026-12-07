"""VIX level gate on the UPRO sleeve. Synthetic prices only."""

import json

import numpy as np
import pandas as pd
import pytest

from quantforge.eval.materiality import adjacent_cells
from quantforge.strategies.trend import TrendCoreSpec, build_trend_signal
from quantforge.strategies.vixlevel import (
    BAND,
    FLOOR,
    OFF_NAME,
    RELEASES,
    THRESHOLDS,
    WINDOW,
    align_vix,
    cells,
    kept_vix_level,
    parse_cell,
    stress_state,
    variant_name,
    vix_share,
)


def test_grid_is_fixed_and_every_cell_has_a_neighbor():
    found = cells()
    assert found[0] == (25.0, 0.0)
    assert found[-1] == (40.0, 5.0)
    assert len(found) == 6
    assert THRESHOLDS == (25.0, 30.0, 40.0)
    assert RELEASES == (0.0, 5.0)
    assert FLOOR == 0.0
    assert WINDOW == 200
    assert BAND == 0.02
    assert OFF_NAME == "vx_off"
    names = [variant_name(*cell) for cell in found]
    assert len(set(names)) == 6
    assert names == sorted(names)
    assert names[0] > OFF_NAME
    assert variant_name(25.0, 0.0) == "zvx_t025_r00"
    assert variant_name(30.0, 5.0) == "zvx_t030_r05"
    assert variant_name(40.0, 0.0) == "zvx_t040_r00"
    assert parse_cell("zvx_t040_r05") == (40.0, 5.0)
    assert OFF_NAME not in names
    for cell in found:
        neighbors = adjacent_cells(cell, [THRESHOLDS, RELEASES])
        assert neighbors
        assert cell not in neighbors
        for neighbor in neighbors:
            assert neighbor in found


def test_vix_uses_the_same_session_and_does_not_fill_forward():
    index = pd.bdate_range("2020-01-02", periods=4)
    vix = pd.Series([18.0, 25.0, -1.0, 40.0], index=index)
    aligned = align_vix(vix, index)
    assert float(aligned.iloc[0]) == pytest.approx(18.0)
    assert float(aligned.iloc[1]) == pytest.approx(25.0)
    assert pd.isna(aligned.iloc[2])
    assert float(aligned.iloc[3]) == pytest.approx(40.0)
    extra = vix.copy()
    extra.loc[index[1] + pd.Timedelta(days=1)] = 90.0
    untouched = align_vix(extra, index)
    assert pd.isna(untouched.iloc[2])
    later = vix.copy()
    later.iloc[-1] = 12.0
    again = align_vix(later, index)
    pd.testing.assert_series_equal(aligned.iloc[:3], again.iloc[:3])


def test_memoryless_cut_and_hysteresis_do_not_read_a_future_close():
    index = pd.bdate_range("2020-01-02", periods=7)
    vix = pd.Series([20.0, 25.0, 23.0, 19.0, 26.0, np.nan, 18.0], index=index)
    on = pd.Series(True, index=index)
    plain = vix_share(vix, on, 25.0, 0.0)
    assert list(plain.round(6)) == [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    held = vix_share(vix, on, 25.0, 5.0)
    # 25 enters, 23 stays, 19 releases, 26 re-enters, a missing print stays, 18 releases.
    assert list(held.round(6)) == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    mixed = on.copy()
    mixed.iloc[1] = False
    mixed.iloc[2] = False
    parked = vix_share(vix, mixed, 25.0, 5.0)
    assert list(parked.round(6)) == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    assert bool(stress_state(vix, 25.0, 5.0).iloc[1])
    assert bool(stress_state(vix, 25.0, 5.0).iloc[2])
    future = vix.copy()
    future.iloc[-1] = 80.0
    again = vix_share(future, on, 25.0, 5.0)
    pd.testing.assert_series_equal(held.iloc[:6], again.iloc[:6])
    assert float(again.iloc[-1]) == 0.0
    with pytest.raises(ValueError):
        vix_share(vix, on, 22.0, 0.0)
    with pytest.raises(ValueError):
        vix_share(vix, on, 25.0, 25.0)
    with pytest.raises(ValueError):
        vix_share(pd.Series([np.inf], index=index[:1]), on.iloc[:1], 25.0, 0.0)


def test_signal_blend_stays_in_equities_and_a_rejected_rule_does_not_load(tmp_path):
    idx = pd.bdate_range("2018-01-02", periods=40)
    close = pd.Series(np.linspace(100.0, 140.0, len(idx)), index=idx)
    on = pd.Series(True, index=idx)
    share = pd.Series(1.0, index=idx)
    share.iloc[-1] = 0.0
    spec = TrendCoreSpec(window=20)
    blended = build_trend_signal(
        spec, close, generated_at="2026-01-01T00:00:00Z",
        apply_dip=False, trend_override=on, vix_share=share,
        vix_level_info={
            "vix_level_rule": "zvx_t025_r00",
            "vix_level_live": False,
            "vix_close": 28.0,
            "vix_level_stressed": True,
        },
    )
    assert blended["weights"]["SPY"] == pytest.approx(1.0)
    assert "UPRO" not in blended["weights"]
    assert "BIL" not in blended["weights"]
    assert blended["trade_reason"] == "vix_level"
    assert blended["diagnostics"]["sleeve_leverage_applied"] == pytest.approx(1.0)
    assert blended["diagnostics"]["vix_level_share"] == pytest.approx(0.0)
    assert blended["diagnostics"]["vix_close"] == pytest.approx(28.0)
    plain = build_trend_signal(
        spec, close, generated_at="2026-01-01T00:00:00Z",
        apply_dip=False, trend_override=on,
    )
    assert plain["weights"]["UPRO"] == pytest.approx(0.5)
    assert "vix_level_share" not in plain["diagnostics"]
    off = pd.Series(False, index=idx)
    ignored = build_trend_signal(
        spec, close, generated_at="2026-01-01T00:00:00Z",
        apply_dip=False, trend_override=off, vix_share=pd.Series(0.0, index=idx),
        vix_level_info={"vix_level_rule": "zvx_t025_r00", "vix_level_live": False},
    )
    assert ignored["weights"]["BIL"] == pytest.approx(0.5)
    assert ignored["weights"]["SPY"] == pytest.approx(0.5)
    assert ignored["diagnostics"]["sleeve_leverage_applied"] is None
    with pytest.raises(ValueError):
        build_trend_signal(
            spec, close, generated_at="2026-01-01T00:00:00Z",
            apply_dip=False, trend_override=on,
            term_share=share, vix_share=share,
        )
    path = tmp_path / "iterations.json"
    path.write_text(json.dumps([{
        "kept": False,
        "status": "tested",
        "overlay": "vix_level",
    }]))
    assert kept_vix_level(path, close, pd.Series(20.0, index=idx), as_of=idx[-1]) == (None, None)


def test_kept_rule_does_not_read_a_later_vix_close(tmp_path):
    idx = pd.bdate_range("2014-01-02", periods=260)
    close = pd.Series(np.linspace(80.0, 160.0, len(idx)), index=idx)
    vix = pd.Series(18.0, index=idx)
    vix.iloc[220:] = 32.0
    path = tmp_path / "iterations.json"
    path.write_text(json.dumps([{
        "kept": True,
        "status": "tested",
        "overlay": "vix_level",
        "variants": [
            {"name": "vx_off", "threshold": None, "release": None},
            {"name": "zvx_t025_r05", "threshold": 25.0, "release": 5.0},
        ],
        "walk_forward_picks": [["2014-01-02", "zvx_t025_r05"]],
    }]))
    series, info = kept_vix_level(path, close, vix, as_of=idx[-1])
    assert info["vix_level_rule"] == "zvx_t025_r05"
    assert info["vix_level_live"] is False
    assert info["vix_level_stressed"] is True
    assert float(series.iloc[-1]) == 0.0
    assert float(series.iloc[219]) == 1.0
    leaked = vix.copy()
    leaked.iloc[-1] = 10.0
    truncated, _info = kept_vix_level(path, close, leaked, as_of=idx[-5])
    untouched = kept_vix_level(path, close, vix, as_of=idx[-5])[0]
    pd.testing.assert_series_equal(truncated, untouched)
    off = tmp_path / "off.json"
    off.write_text(json.dumps([{
        "kept": True,
        "status": "tested",
        "overlay": "vix_level",
        "variants": [{"name": "vx_off", "threshold": None, "release": None}],
        "walk_forward_picks": [["2014-01-02", "vx_off"]],
    }]))
    flat, live = kept_vix_level(off, close, vix, as_of=idx[-1])
    assert live["vix_level_live"] is True
    assert bool(flat.eq(1.0).all())
