"""VIX cap on the 2x dip. Synthetic prices only, no market data."""

import json

import numpy as np
import pandas as pd
import pytest

from quantforge.data.base import DataError
from quantforge.engine.backtest import run_dip_size, run_trend_core
from quantforge.engine.schedule import rebalance_mask
from quantforge.eval.materiality import adjacent_cells
from quantforge.strategies.dipbuy import dip_active
from quantforge.strategies.trend import TrendCoreSpec, build_trend_signal
from quantforge.strategies.vixcap import (
    OFF_NAME,
    SCALES,
    THRESHOLDS,
    align_vix,
    capped_boost,
    cells,
    has_kept_vix_cap,
    kept_vix_cap,
    variant_name,
)


def test_grid_is_fixed_and_neighbors_are_one_step():
    assert THRESHOLDS == (20.0, 25.0, 30.0, 35.0)
    assert SCALES == (0.0, 0.5)
    assert OFF_NAME == "vc_off"
    assert cells() == [
        (20.0, 0.0), (20.0, 0.5),
        (25.0, 0.0), (25.0, 0.5),
        (30.0, 0.0), (30.0, 0.5),
        (35.0, 0.0), (35.0, 0.5),
    ]
    names = [variant_name(threshold, scale) for threshold, scale in cells()]
    assert names[0] == "zvc_t020_s000"
    assert names[1] == "zvc_t020_s050"
    assert names[-1] == "zvc_t035_s050"
    assert OFF_NAME < min(names)
    assert set(adjacent_cells((25.0, 0.0), [list(THRESHOLDS), list(SCALES)])) == {
        (20.0, 0.0), (30.0, 0.0), (25.0, 0.5),
    }
    with pytest.raises(ValueError):
        variant_name(22.0, 0.0)
    with pytest.raises(ValueError):
        variant_name(25.0, 0.25)


def _down():
    idx = pd.bdate_range("2020-01-02", periods=6)
    close = pd.Series([10.0, 9.0, 8.0, 7.0, 6.0, 5.0], index=idx)
    vix = pd.Series([10.0, 10.0, 10.0, 40.0, 10.0, 25.0], index=idx)
    return idx, close, vix


def test_cap_binds_only_on_a_live_dip_and_only_strictly_above_the_threshold():
    idx, close, vix = _down()
    live = dip_active(close)
    assert list(live.astype(int)) == [0, 0, 0, 1, 1, 1]
    skipped = capped_boost(close, vix, 25.0, 0.0)
    halved = capped_boost(close, vix, 25.0, 0.5)
    # Index 3 is above 25, index 4 is calm, index 5 equals 25 and stays a full swap.
    assert list(skipped) == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    assert list(halved) == [0.0, 0.0, 0.0, 0.5, 1.0, 1.0]
    higher = capped_boost(close, vix, 35.0, 0.0)
    assert list(higher) == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    calm = vix.copy()
    calm.iloc[:] = 18.0
    pd.testing.assert_series_equal(capped_boost(close, calm, 20.0, 0.0), live.astype(float), check_names=False)


def test_a_missing_or_dead_print_does_not_cap_and_a_later_print_does_not_leak():
    idx, close, vix = _down()
    base = capped_boost(close, vix, 25.0, 0.0)
    missing = vix.drop(idx[3])
    filled = capped_boost(close, missing, 25.0, 0.0)
    assert float(filled.iloc[3]) == 1.0
    assert list(filled.iloc[:3]) == list(base.iloc[:3])
    dead = vix.copy()
    dead.iloc[3] = 0.0
    assert float(capped_boost(close, dead, 25.0, 0.0).iloc[3]) == 1.0
    spiked = vix.copy()
    spiked.iloc[-1] = 80.0
    changed = capped_boost(close, spiked, 25.0, 0.0)
    pd.testing.assert_series_equal(changed.iloc[:-1], base.iloc[:-1])
    assert float(changed.iloc[-1]) == 0.0
    # A print on a date that is not a SPY session is ignored.
    extra = pd.concat([vix, pd.Series([90.0], index=[pd.Timestamp("2020-01-04")])])
    untouched = capped_boost(close, extra, 25.0, 0.0)
    pd.testing.assert_series_equal(untouched, base)


def test_align_vix_does_not_fill_a_gap():
    idx, _close, vix = _down()
    gap = vix.drop(idx[2])
    aligned = align_vix(gap, idx)
    assert pd.isna(aligned.iloc[2])
    assert float(aligned.iloc[3]) == 40.0


def test_a_calm_vix_matches_the_trend_core_and_a_binding_cap_does_not():
    idx = pd.bdate_range("2018-01-02", periods=40)
    spy_r = np.resize(np.array([-0.01, -0.02, 0.015, -0.005], dtype=float), len(idx))
    spy = pd.Series(100.0 * np.cumprod(1.0 + spy_r), index=idx)
    spy_open = spy.shift(1).fillna(float(spy.iloc[0]))
    sso = pd.Series(100.0 * np.cumprod(1.0 + 2.0 * spy_r), index=idx)
    sso_open = sso.shift(1).fillna(float(sso.iloc[0]))
    upro = pd.Series(100.0 * np.cumprod(1.0 + 3.0 * spy_r), index=idx)
    upro_open = upro.shift(1).fillna(float(upro.iloc[0]))
    trend = pd.Series(True, index=idx)
    dip = dip_active(spy)
    assert bool(dip.any())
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
    calm = capped_boost(spy, pd.Series(12.0, index=idx), 20.0, 0.0)
    calm_book = run_dip_size(
        spy_open, spy, sso_open, sso, upro_open, upro,
        trend, calm, mix, 0.5, 0.5, rf,
    )
    pd.testing.assert_series_equal(calm_book.returns, plain.returns)
    hot = capped_boost(spy, pd.Series(40.0, index=idx), 25.0, 0.0)
    assert float(hot.max()) == 0.0
    capped = run_dip_size(
        spy_open, spy, sso_open, sso, upro_open, upro,
        trend, hot, mix, 0.5, 0.5, rf,
    )
    assert float((capped.returns - plain.returns).abs().max()) > 1e-6


def test_signal_uses_the_capped_share_of_the_core():
    idx = pd.bdate_range("2015-01-02", periods=260)
    close = pd.Series(100.0 * (1.001 ** np.arange(len(idx))), index=idx)
    info = {
        "vix_cap_rule": "zvc_t025_s000",
        "vix_cap_threshold": 25.0,
        "vix_cap_scale": 0.0,
        "vix_cap_live": False,
        "vix_cap_level": 32.0,
    }
    skipped = build_trend_signal(
        TrendCoreSpec(), close, as_of=idx[-1], generated_at="2026-11-30T00:00:00Z",
        dip_boost=pd.Series(0.0, index=idx), vix_cap_info=info,
    )
    assert skipped["diagnostics"]["trend_on"] is True
    assert skipped["diagnostics"]["dip_on"] is False
    assert skipped["diagnostics"]["vix_cap_rule"] == "zvc_t025_s000"
    assert skipped["diagnostics"]["dip_boost"] == pytest.approx(0.0)
    assert skipped["weights"]["SPY"] == pytest.approx(0.5)
    assert skipped["weights"]["UPRO"] == pytest.approx(0.5)
    half = build_trend_signal(
        TrendCoreSpec(), close, as_of=idx[-1], generated_at="2026-11-30T00:00:00Z",
        dip_boost=pd.Series(0.5, index=idx),
        vix_cap_info={**info, "vix_cap_scale": 0.5, "vix_cap_rule": "zvc_t025_s050"},
    )
    assert half["diagnostics"]["dip_on"] is True
    assert half["weights"]["SPY"] == pytest.approx(0.25)
    assert half["weights"]["SSO"] == pytest.approx(0.25)
    assert half["weights"]["UPRO"] == pytest.approx(0.5)


def test_a_rejected_log_does_not_reload_and_a_kept_cell_ignores_later_vix(tmp_path):
    path = tmp_path / "iterations.json"
    path.write_text(json.dumps([
        {"kept": False, "status": "tested", "overlay": "vix_cap", "id": "x"},
    ]))
    close = pd.Series([10.0, 9.0, 8.0, 7.0], index=pd.bdate_range("2020-01-02", periods=4))
    assert has_kept_vix_cap(path) is False
    boost, info = kept_vix_cap(path, close, pd.Series(40.0, index=close.index))
    assert boost is None and info is None

    idx, prices, vix = _down()
    path.write_text(json.dumps([{
        "kept": True,
        "status": "tested",
        "overlay": "vix_cap",
        "variants": [
            {"name": "vc_off"},
            {"name": "zvc_t025_s000", "threshold": 25.0, "scale": 0.0},
        ],
        "walk_forward_picks": [["2020-01-02", "zvc_t025_s000"]],
    }]))
    assert has_kept_vix_cap(path) is True
    loaded, loaded_info = kept_vix_cap(path, prices, vix, as_of=idx[4])
    assert loaded_info["vix_cap_rule"] == "zvc_t025_s000"
    assert loaded_info["vix_cap_level"] == pytest.approx(10.0)
    assert float(loaded.iloc[-1]) == 1.0
    assert list(loaded) == [0.0, 0.0, 0.0, 0.0, 1.0]
    live_pick = json.loads(path.read_text())
    live_pick[0]["walk_forward_picks"] = [["2020-01-02", "vc_off"]]
    path.write_text(json.dumps(live_pick))
    none_boost, none_info = kept_vix_cap(path, prices, vix)
    assert none_boost is None and none_info is None
    path.write_text(json.dumps([{
        "kept": True,
        "status": "tested",
        "overlay": "vix_cap",
        "variants": [{"name": "zvc_t022_s000", "threshold": 22.0, "scale": 0.0}],
        "walk_forward_picks": [["2020-01-02", "zvc_t022_s000"]],
    }]))
    with pytest.raises(DataError):
        kept_vix_cap(path, prices, vix)
