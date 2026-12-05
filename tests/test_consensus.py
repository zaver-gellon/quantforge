"""Multi-index 200-day vote for the UPRO sleeve. Synthetic prices only."""

import json

import numpy as np
import pandas as pd
import pytest

from quantforge.engine.backtest import run_trend_core
from quantforge.engine.schedule import rebalance_mask
from quantforge.eval.materiality import adjacent_cells
from quantforge.strategies.consensus import (
    BANDS,
    INDICES,
    OFF_NAME,
    QUORUMS,
    WINDOW,
    cells,
    consensus_state,
    has_kept_consensus,
    index_votes,
    kept_consensus,
    parse_cell,
    quorum_rule,
    variant_name,
)
from quantforge.strategies.dipbuy import dip_active
from quantforge.strategies.trend import TrendCoreSpec, build_trend_signal, trend_state


def test_grid_is_fixed_and_neighbors_are_one_step():
    assert INDICES == ("SPY", "QQQ", "IWM", "RSP")
    assert WINDOW == 200
    assert QUORUMS == (3, 4)
    assert BANDS == (0.0, 0.02, 0.04)
    assert OFF_NAME == "cx_off"
    assert quorum_rule(3) == "majority"
    assert quorum_rule(4) == "unanimity"
    assert cells() == [
        (3, 0.0), (3, 0.02), (3, 0.04),
        (4, 0.0), (4, 0.02), (4, 0.04),
    ]
    names = [variant_name(*cell) for cell in cells()]
    assert names == [
        "zcx_k3_b00", "zcx_k3_b02", "zcx_k3_b04",
        "zcx_k4_b00", "zcx_k4_b02", "zcx_k4_b04",
    ]
    assert OFF_NAME < min(names)
    assert parse_cell("zcx_k3_b02") == (3, 0.02)
    assert set(adjacent_cells((3, 0.02), [QUORUMS, BANDS])) == {
        (4, 0.02), (3, 0.0), (3, 0.04),
    }
    assert set(adjacent_cells((4, 0.0), [QUORUMS, BANDS])) == {(3, 0.0), (4, 0.02)}
    with pytest.raises(ValueError):
        variant_name(2, 0.02)
    with pytest.raises(ValueError):
        variant_name(3, 0.01)
    with pytest.raises(ValueError):
        consensus_state({}, 0.02, 2, pd.bdate_range("2020-01-02", periods=5))


def _rising(idx):
    return pd.Series(100.0 * np.exp(np.linspace(0.0, 0.5, len(idx))), index=idx)


def _book(idx, trend):
    close = _rising(idx)
    spy_open = close.shift(1).fillna(float(close.iloc[0]))
    upro = pd.Series(100.0 * np.exp(np.linspace(0.0, 1.2, len(idx))), index=idx)
    upro_open = upro.shift(1).fillna(float(upro.iloc[0]))
    dip = dip_active(close, "3_down_closes")
    mix = rebalance_mask(idx, "quarterly")
    rf = pd.Series(0.0, index=idx)
    return run_trend_core(
        spy_open, close, spy_open, close, upro_open, upro,
        trend, dip, mix, 0.5, 0.5, rf,
        spy_cost=0.0005, sso_cost=0.0005, upro_cost=0.0005,
    )


def test_unanimity_on_identical_series_matches_the_single_index_gate():
    idx = pd.bdate_range("2014-01-02", periods=80)
    close = _rising(idx)
    closes = {name: close.copy() for name in INDICES}
    vote = consensus_state(closes, 0.0, 4, idx, window=20)
    single = trend_state(close, 20, 0.0, "daily")
    pd.testing.assert_series_equal(vote, single, check_names=False)
    left = _book(idx, vote)
    right = _book(idx, single)
    pd.testing.assert_series_equal(left.returns, right.returns)


def test_one_broken_index_blocks_unanimity_and_not_a_majority():
    idx = pd.bdate_range("2014-01-02", periods=80)
    up = _rising(idx)
    down = pd.Series(100.0 * np.exp(np.linspace(0.0, -0.4, len(idx))), index=idx)
    closes = {"SPY": up, "QQQ": up, "IWM": up, "RSP": down}
    majority = consensus_state(closes, 0.0, 3, idx, window=15)
    unanimity = consensus_state(closes, 0.0, 4, idx, window=15)
    assert bool(majority.iloc[-1]) is True
    assert bool(unanimity.iloc[-1]) is False
    assert bool((majority & ~unanimity).any())
    left = _book(idx, majority)
    right = _book(idx, unanimity)
    assert float((left.returns - right.returns).abs().max()) > 1e-8
    # The sleeve follows the vote known at the previous close, not the same close.
    gap = (left.returns - right.returns).abs()
    first = int(np.argmax(gap.to_numpy() > 1e-8))
    assert first > 0
    assert bool(majority.iloc[first - 1]) != bool(unanimity.iloc[first - 1])


def test_a_late_listing_does_not_vote_and_a_future_close_does_not_leak():
    idx = pd.bdate_range("2014-01-02", periods=80)
    up = _rising(idx)
    rsp = up.iloc[40:].copy()
    closes = {"SPY": up, "QQQ": up, "IWM": up, "RSP": rsp}
    votes = index_votes(closes, 0.0, idx, window=10)
    assert bool(votes["RSP"].iloc[:40].any()) is False
    majority = consensus_state(closes, 0.0, 3, idx, window=10)
    unanimity = consensus_state(closes, 0.0, 4, idx, window=10)
    assert bool(majority.iloc[25]) is True
    assert bool(unanimity.iloc[25]) is False
    shocked = {name: series.copy() for name, series in closes.items()}
    shocked["QQQ"].iloc[50:] = shocked["QQQ"].iloc[50] * 0.4
    again = consensus_state(shocked, 0.0, 3, idx, window=10)
    pd.testing.assert_series_equal(majority.iloc[:50], again.iloc[:50])


def test_the_signal_uses_the_vote_only_as_an_override():
    idx = pd.bdate_range("2016-01-04", periods=40)
    close = _rising(idx)
    off = pd.Series(False, index=idx)
    payload = build_trend_signal(
        TrendCoreSpec(window=10), close, as_of=idx[-1], generated_at="2026-12-05T00:00:00Z",
        apply_dip=False, trend_override=off,
        consensus_info={
            "consensus_rule": "zcx_k4_b02",
            "consensus_on": False,
            "consensus_live": False,
        },
    )
    assert payload["weights"]["SPY"] == pytest.approx(0.5)
    assert payload["weights"]["BIL"] == pytest.approx(0.5)
    assert "UPRO" not in payload["weights"]
    assert payload["diagnostics"]["trend_on"] is False
    assert payload["diagnostics"]["consensus_rule"] == "zcx_k4_b02"


def _log(path, kept, pick, quorum=None, band=None):
    variant = {"name": pick}
    if quorum is not None:
        variant["quorum"] = quorum
        variant["band"] = band
    path.write_text(json.dumps([
        {
            "kept": kept,
            "status": "tested",
            "overlay": "index_consensus",
            "walk_forward_picks": [["2018-01-02", pick]],
            "variants": [variant],
        }
    ]))


def test_rejected_rule_does_not_change_the_signal(tmp_path):
    idx = pd.bdate_range("2018-01-02", periods=40)
    close = _rising(idx)
    path = tmp_path / "iterations.json"
    _log(path, False, "zcx_k3_b02", 3, 0.02)
    assert has_kept_consensus(path) is False
    closes = {name: close.copy() for name in INDICES}
    state, info = kept_consensus(path, closes, as_of=idx[-1])
    assert state is None and info is None


def test_kept_rule_reloads_only_closes_through_as_of(tmp_path):
    idx = pd.bdate_range("2018-01-02", periods=80)
    close = _rising(idx)
    path = tmp_path / "iterations.json"
    _log(path, True, "zcx_k4_b00", 4, 0.0)
    closes = {name: close.copy() for name in INDICES}
    state, info = kept_consensus(path, closes, as_of=idx[60])
    assert info["consensus_rule"] == "zcx_k4_b00"
    assert info["consensus_rule_name"] == "unanimity"
    assert info["consensus_quorum"] == 4
    assert info["consensus_band"] == 0.0
    assert info["consensus_live"] is False
    assert len(state) == 61
    # Eighty closes cannot fill a 200-day average, so the reloaded sleeve stays off.
    assert bool(state.any()) is False
    full = consensus_state(closes, 0.0, 4, idx, window=WINDOW)
    pd.testing.assert_series_equal(state, full.iloc[:61], check_names=False)
    crashed = {name: series.copy() for name, series in closes.items()}
    crashed["IWM"].iloc[61:] = crashed["IWM"].iloc[61] * 0.25
    again, _info = kept_consensus(path, crashed, as_of=idx[60])
    pd.testing.assert_series_equal(state, again)

    off = tmp_path / "off.json"
    _log(off, True, OFF_NAME)
    state, info = kept_consensus(off, closes, as_of=idx[-1])
    assert state is None and info is None
