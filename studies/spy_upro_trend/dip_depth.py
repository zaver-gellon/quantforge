#!/usr/bin/env python3
"""One walk-forward test: size the 2x dip by depth below the 52-week high.

The floors, the full-swap depths, and the keep rule are fixed in
``quantforge.strategies.dipdepth`` and ``quantforge.eval.materiality``.
Do not add a cell after seeing this sample.

The unsized full swap is the current book and is not a new trial.

Run from the repo root:

    python studies/spy_upro_trend/dip_depth.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.calendar import next_nyse_session
from quantforge.data import YahooSource, load_bars
from quantforge.engine.backtest import run_dip_size
from quantforge.eval.ledger import TrialLedger
from quantforge.eval.materiality import adjacent_cells, evaluate_materiality
from quantforge.eval.metrics import summarize
from quantforge.eval.sharpe import deflated_sharpe, probabilistic_sharpe
from quantforge.strategies.dipbuy import dip_active
from quantforge.strategies.dipdepth import (
    FLOORS,
    FULLS,
    OFF_NAME,
    WINDOW,
    cells,
    depth_boost,
    drawdown_depth,
    kept_dip_depth,
    parse_cell,
    variant_name,
)
from quantforge.strategies.trend import trend_state

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEDGER_PATH = ROOT / "studies" / "trial_ledger.json"
PRIOR_ID = "2026-12-08-sma-slope"
STUDY = "spy_upro_trend"
FAMILY = "dip_depth"
RESEARCH_DAY = "2026-12-09"
EXPECTED_CLOSE = "2026-12-09"
PRIOR_CLOSE = "2026-12-08"

HYPOTHESIS = (
    "The live overlay swaps the entire SPY half into 2x SSO after three strictly "
    "down closes, then leaves at the first up close or five sessions. It uses that "
    "full swap for a shallow streak at the high and for a deep break alike. The "
    "2026-11-03 dip-size test scaled the same swap by a fixed fraction, 0.25, 0.50, "
    "0.75, or 1, and by whether the 200-day band was on. The walk-forward stitch was "
    "rejected. Those seven trials are not rerun, and they do not read the price "
    "level. The 2026-11-30 VIX cap scales the swap by the VIX close. The trailing-peak "
    "stop and the book-level breaker cut the UPRO sleeve when equity is below a peak; "
    "neither sizes the dip. No ledger family sets the SSO share from how far SPY has "
    "fallen from its own 52-week high. Short-horizon reversal is stronger after a "
    "larger move than after a small one, so a three-down trigger 10% or 20% below "
    "the high is a different bet from the same trigger near the high. This test "
    "scales only that SSO share. The high is the max close over the last 252 "
    "sessions, including the signal close, which is the trading-year 52-week high. "
    "That window is not searched. Depth is one minus the close divided by that high. "
    "Until 252 closes exist the depth is missing and is not a pullback, so the share "
    "is 0. While the three-down clock is off the share is 0. While it is on, the "
    "share is 0 at or below a floor, 1 at or beyond a full-swap depth, and linear "
    "in between. Floors are 0 and 5%. Full-swap depths are 10%, 15%, and 20%. The "
    "grid was fixed before this sample was scored. The entry, the first-up exit, "
    "and the five-session cap stay. The UPRO sleeve and the quarterly mix are "
    "unchanged. The decision is known at the close and filled at the next open. "
    "Cash pays no spread. SPY and SSO pay 5 bps one-way. The plain full swap is "
    "already counted. Its name sorts first, so a tie keeps it. One step on one "
    "axis is a neighbor. The stitched path is kept only when it clears the "
    "materiality bar."
)


def _load(name: str):
    import importlib.util

    path = HERE / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_for_dip_depth"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cell_params(floor: float, full: float) -> dict:
    return {
        "base": "dip_3_down_closes",
        "signal": "sso_share_linear_in_drawdown_from_252_session_high",
        "floor": float(floor),
        "full": float(full),
        "window": WINDOW,
        "max_hold": 5,
        "exit": "first_up_close_or_max_hold",
        "rule": "3_down_closes",
        "apply": "next_open",
        "action": "size_sso_share_of_core",
        "core_weight": 0.5,
        "sleeve_weight": 0.5,
        "dip_rule": "3_down_closes",
        "trend": "sma200_band2_daily",
        "rebalance": "quarterly",
        "cost_one_way": 0.0005,
        "missing_depth": "share_zero",
    }


def _prior_oos() -> dict | None:
    path = HERE / "iterations.json"
    if not path.exists():
        return None
    for row in reversed(json.loads(path.read_text())):
        if row.get("id") == PRIOR_ID:
            return (row.get("oos") or {}).get("current")
    return None


def _rounded_match(left: dict, right: dict) -> bool:
    return (
        round(float(left["cagr"]) * 100, 2) == round(float(right["cagr"]) * 100, 2)
        and round(float(left["sharpe"]), 3) == round(float(right["sharpe"]), 3)
        and round(float(left["max_drawdown"]) * 100, 2) == round(float(right["max_drawdown"]) * 100, 2)
    )


def _lead_refresh(refreshed: dict, baseline: pd.Series, rf: pd.Series) -> dict:
    prior = _prior_oos() or {}
    cagr_delta = None if prior.get("cagr") is None else float(refreshed["cagr"]) - float(prior["cagr"])
    sharpe_delta = None if prior.get("sharpe") is None else float(refreshed["sharpe"]) - float(prior["sharpe"])
    drawdown_delta = (
        None if prior.get("max_drawdown") is None
        else float(refreshed["max_drawdown"]) - float(prior["max_drawdown"])
    )
    same_display = bool(prior) and _rounded_match(refreshed, prior)
    overlap = None
    prior_cut_matches = None
    if prior.get("end"):
        cut = baseline.loc[: pd.Timestamp(prior["end"])]
        scored = summarize(cut, rf=rf.reindex(cut.index))
        overlap = {key: scored[key] for key in ("cagr", "sharpe", "max_drawdown", "n_days", "start", "end")}
        prior_cut_matches = _rounded_match(overlap, prior)
    if not prior:
        note = "The prior trend-core iteration row was not in iterations.json, so the refresh has no comparison row."
    elif same_display:
        note = (
            "On the write-up's rounding (CAGR and drawdown to 0.01 points, Sharpe to 0.001) "
            "the refreshed lead book matches the prior row."
        )
    else:
        note = (
            "On the write-up's rounding (CAGR and drawdown to 0.01 points, Sharpe to 0.001) "
            "the refreshed lead book differs from the prior row."
        )
    if overlap and prior:
        note += (
            f" On these prices, the lead book cut at the prior end {overlap['end']} "
            f"({overlap['n_days']} sessions) has CAGR {overlap['cagr']:.6f}, "
            f"Sharpe {overlap['sharpe']:.6f}, max drawdown {overlap['max_drawdown']:.6f}, "
            f"against the stored row CAGR {float(prior['cagr']):.6f}, "
            f"Sharpe {float(prior['sharpe']):.6f}, "
            f"max drawdown {float(prior['max_drawdown']):.6f}."
        )
        if prior_cut_matches:
            note += " That prior-cut path matches the stored row at write-up rounding."
        else:
            note += " That prior-cut path does not match the stored row at write-up rounding."
    note += (
        " The comparison row is the prior cut stored by "
        f"`{PRIOR_ID}`. That row is the live trend-core book. "
        "The SMA slope gate tested that day was rejected."
    )
    return {
        "prior_id": PRIOR_ID,
        "prior": prior,
        "refreshed": refreshed,
        "cagr_delta": cagr_delta,
        "sharpe_delta": sharpe_delta,
        "max_drawdown_delta": drawdown_delta,
        "display_unchanged": bool(same_display) if prior else None,
        "prior_cut_matches": prior_cut_matches,
        "through_prior_end": overlap,
        "note": note,
    }


def _note(result: dict, kept: bool, last_pick: str, refresh: dict, extra: str) -> str:
    current = result["oos"]["current"]
    proposed = result["oos"]["candidate"]
    delta = result["criterion_a"]
    fresh = refresh["refreshed"]
    stats = (
        f"Refreshed lead out-of-sample {fresh['start']} to {fresh['end']} "
        f"({fresh['n_days']} sessions): CAGR {fresh['cagr']:.6f}, "
        f"Sharpe {fresh['sharpe']:.6f}, max drawdown {fresh['max_drawdown']:.6f}. "
        f"{refresh['note']} "
        f"Candidate versus that refreshed book: Sharpe {current['sharpe']:.6f} -> {proposed['sharpe']:.6f} "
        f"(delta {delta['sharpe_delta']:.6f}), "
        f"CAGR {current['cagr']:.6f} -> {proposed['cagr']:.6f} "
        f"(delta {delta['cagr_delta']:.6f}), "
        f"max drawdown {current['max_drawdown']:.6f} -> {proposed['max_drawdown']:.6f} "
        f"(delta {delta['max_drawdown_delta']:.6f}). "
        f"Last walk-forward pick: {last_pick}. {extra}"
    )
    if kept:
        ending = (
            "The stitched depth-sized dip clears the materiality bar. "
            "It becomes the live size of the dip."
        )
    else:
        ending = (
            "The stitched depth-sized dip does not clear the materiality bar. "
            "The live book stays the plain trend core."
        )
    return f"{stats} {ending}"


def _calendar_note(end: pd.Timestamp) -> str:
    nxt = next_nyse_session(end)
    return (
        f" That is the {end.day_name()} {end.date()} close. "
        f"The next NYSE session is {nxt.date()}."
    )


def _published_note(last_close: pd.Timestamp) -> str:
    found = last_close.date().isoformat()
    session = (
        " Wednesday 2026-12-09 is an NYSE session."
        " The previous published close in the prior write-up was Tuesday 2026-12-08."
    )
    if found == EXPECTED_CLOSE:
        return session + f" The {EXPECTED_CLOSE} close is published."
    if found > EXPECTED_CLOSE:
        return (
            session
            + f" The {found} close is later than the Wednesday {EXPECTED_CLOSE} close "
            + f"this iteration expected. The {found} close is published."
        )
    return (
        session
        + f" The Wednesday {EXPECTED_CLOSE} close is not in the refreshed SPY series. "
        + f"The latest available close is {found}."
    )


def _committed_signal() -> dict:
    try:
        raw = subprocess.check_output(
            ["git", "show", "HEAD:studies/spy_upro_trend/signals.json"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return json.loads((HERE / "signals.json").read_text())
    return json.loads(raw)


def _price_place(close_px: float, sma: float) -> str:
    if close_px > sma * 1.02:
        return "above the upper band"
    if close_px < sma * 0.98:
        return "below the lower band"
    return "inside the 2% band"


def _publish_signal(signal: dict) -> dict:
    """Keep the publisher fields the previous signal file carried.

    A rejected rule does not replace the stored out-of-sample block.
    ``positions.json`` is not written.
    """
    from quantforge.publish import annotate_lead, load_spec
    from quantforge.signals.emit import write_signal
    from quantforge.signals.schema import ALLOWED_TREND_TICKERS

    spec = load_spec(ROOT / "studies" / "faster" / "live.json")
    annotated = annotate_lead(signal, spec)
    write_signal(annotated, HERE / "signals.json", allowed_tickers=frozenset(ALLOWED_TREND_TICKERS))
    write_signal(annotated, ROOT / "signals" / "trend-core.json", allowed_tickers=frozenset(ALLOWED_TREND_TICKERS))
    return annotated


def _paths_for(study, bundle, trend, boost, mix, index, sso, upro):
    result = run_dip_size(
        bundle["spy_open"], bundle["spy_close"],
        sso["open"], sso["close"], upro["open"], upro["close"],
        trend, boost, mix, 0.5, 0.5, bundle["rf"],
        spy_cost=study.BASE_COST, sso_cost=study.BASE_COST, upro_cost=study.BASE_COST,
    )
    returns = study._window(result.returns, index)
    turnover = result.turnover.reindex(index).fillna(0.0)
    return returns, turnover


def main() -> None:
    expected = [
        (0.0, 0.10), (0.0, 0.15), (0.0, 0.20),
        (0.05, 0.10), (0.05, 0.15), (0.05, 0.20),
    ]
    if cells() != expected:
        raise RuntimeError("the dip-depth grid changed after it was fixed")
    if list(FLOORS) != [0.0, 0.05] or list(FULLS) != [0.10, 0.15, 0.20]:
        raise RuntimeError("the dip-depth floors or full levels changed after they were fixed")
    if WINDOW != 252:
        raise RuntimeError("the 52-week window changed after it was fixed")
    symbols = ["SPY", "SSO", "UPRO", "^IRX", "^VIX", "^VIX3M", "GLD", "IEF", "TLT", "DBC"]
    refresh_frames = load_bars(YahooSource(), symbols, start="1990-01-01", refresh=True)
    listed = {symbol: refresh_frames[symbol]["close"].dropna() for symbol in symbols}
    last_close = listed["SPY"].index[-1]
    if last_close.date().isoformat() < PRIOR_CLOSE:
        raise RuntimeError(
            f"SPY ends {last_close.date()} and the prior write-up already had the {PRIOR_CLOSE} close"
        )
    iteration_date = RESEARCH_DAY
    iteration_id = f"{iteration_date}-dip-depth"
    published = _published_note(last_close)
    coverage = [
        {
            "symbol": symbol,
            "start": str(frame.index[0].date()),
            "end": str(frame.index[-1].date()),
            "n_obs": int(len(frame)),
        }
        for symbol, frame in listed.items()
    ]
    ends = ", ".join(
        f"{symbol} ends {frame.index[-1].date()}" for symbol, frame in listed.items() if symbol != "SPY"
    )
    price_note = (
        f"After a forced Yahoo refresh, SPY closes run from {listed['SPY'].index[0].date()} "
        f"to {listed['SPY'].index[-1].date()} ({len(listed['SPY'])} sessions). "
        f"{ends}."
        + _calendar_note(last_close)
        + published
    )
    hedge = _load("credit_hedge.py")
    hold = _load("dip_hold.py")
    study = hedge._load_study()
    bundle, synth, sample_index = hedge._prepare_bundle(study)
    bundle["curve_spread"] = pd.Series(dtype=float)
    if bundle["spy_close"].index[-1] != listed["SPY"].index[-1]:
        raise RuntimeError("the prepared SPY sample does not end on the refreshed close")
    live = trend_state(bundle["spy_close"], 200, 0.02, "daily")
    cached = bundle["trends"][(200, 0.02, "daily")]
    if not live.equals(cached):
        raise RuntimeError("the prepared 200-day 2% state does not match trend_state")

    preexisting = TrialLedger(LEDGER_PATH)
    taken = {
        trial.get("name")
        for trial in preexisting.trials.values()
        if trial.get("family") == FAMILY or str(trial.get("name", "")).startswith("zdd_")
    }
    if taken:
        raise RuntimeError(f"the depth-sized dip is already in the ledger: {sorted(taken)}")

    sso = synth[2]
    upro = synth[3]
    dip = dip_active(bundle["spy_close"], "3_down_closes").reindex(bundle["cal"]).fillna(False)
    quarterly = bundle["masks"]["quarterly"]
    depth = drawdown_depth(bundle["spy_close"]).reindex(bundle["cal"])

    baseline, base_turn = hedge._simulate(study, bundle, live, sample_index, sso, upro)
    identity_boost = dip.astype(float)
    identity, _identity_turn = _paths_for(
        study, bundle, live, identity_boost, quarterly, sample_index, sso, upro,
    )
    gap = float((identity - baseline).abs().max())
    if not np.isfinite(gap) or gap > 1e-8:
        raise RuntimeError(f"a full dip boost does not reproduce the trend core (max abs return gap {gap})")

    boosts = {OFF_NAME: identity_boost.reindex(bundle["cal"]).astype(float)}
    paths = {OFF_NAME: baseline}
    turns = {OFF_NAME: base_turn}
    widest = 0.0
    for floor, full_level in cells():
        name = variant_name(floor, full_level)
        boost = depth_boost(bundle["spy_close"], floor, full_level).reindex(bundle["cal"])
        if boost.isna().any():
            raise RuntimeError(f"{name} is missing a boost")
        returns, traded = _paths_for(
            study, bundle, live, boost, quarterly, sample_index, sso, upro,
        )
        widest = max(widest, float((returns - baseline).abs().max()))
        paths[name] = returns
        turns[name] = traded
        boosts[name] = boost
    if widest <= 1e-12:
        raise RuntimeError("every depth-sized cell reproduced the current book")

    decisions = study._year_starts(sample_index, study.WF_FIRST_YEAR)
    oos_index = sample_index[sample_index >= decisions[0]]
    pre_lead = summarize(baseline.reindex(oos_index), rf=bundle["rf"].reindex(oos_index))
    print(json.dumps({
        "price_note": price_note,
        "lead_oos_before_variants": {
            "cagr": pre_lead["cagr"],
            "sharpe": pre_lead["sharpe"],
            "max_drawdown": pre_lead["max_drawdown"],
            "n_days": pre_lead["n_days"],
            "start": pre_lead["start"],
            "end": pre_lead["end"],
        },
    }, default=float), flush=True)

    walk = study.walk_forward_select(
        paths, decisions, study._score_factory(bundle["rf"]), min_obs=study.MIN_OBS,
    )
    current_oos = baseline.reindex(walk.returns.index)
    if current_oos.isna().any() or not current_oos.index.equals(walk.returns.index):
        raise RuntimeError("the current book is missing walk-forward sessions")
    full_oos = baseline.loc[walk.returns.index[0]:]
    if len(walk.returns) != len(full_oos):
        raise RuntimeError(
            f"the stitched path has {len(walk.returns)} sessions and the lead book has {len(full_oos)} "
            "from the same start"
        )

    def _stitch(series_by_name: dict[str, pd.Series]) -> pd.Series:
        pieces = []
        items = list(walk.picks.items())
        for i, (label, name) in enumerate(items):
            decision = pd.Timestamp(label)
            nxt = pd.Timestamp(items[i + 1][0]) if i + 1 < len(items) else None
            chosen = series_by_name[name].dropna()
            if nxt is None:
                piece = chosen[chosen.index >= decision]
            else:
                piece = chosen[(chosen.index >= decision) & (chosen.index < nxt)]
            pieces.append(piece)
        stitched = pd.concat(pieces)
        stitched = stitched[~stitched.index.duplicated(keep="first")].sort_index()
        return stitched.reindex(walk.returns.index)

    stitched_turn = _stitch(turns).fillna(0.0)
    stitched_boost = _stitch(boosts).astype(float)
    if stitched_boost.isna().any():
        raise RuntimeError("the stitched SSO share is missing sessions")
    rf = bundle["rf"]
    base_oos_turn = base_turn.reindex(walk.returns.index).fillna(0.0)
    base_oos_summary = summarize(current_oos, rf=rf.reindex(current_oos.index), turnover=base_oos_turn)
    cand_oos_summary = summarize(walk.returns, rf=rf.reindex(walk.returns.index), turnover=stitched_turn)
    lead_oos = summarize(current_oos, rf=rf.reindex(current_oos.index))
    if abs(float(lead_oos["cagr"]) - float(pre_lead["cagr"])) > 1e-12:
        raise RuntimeError("the walk-forward window does not match the pre-judgment lead book")

    oos_dip = dip.reindex(walk.returns.index).astype(bool)
    if oos_dip.isna().any():
        raise RuntimeError("the live dip is missing an out-of-sample session")
    bound_stats = {}
    for floor, full_level in cells():
        name = variant_name(floor, full_level)
        held = boosts[name].reindex(walk.returns.index)
        if held.isna().any():
            raise RuntimeError(f"{name} is missing a boost on the out-of-sample window")
        on = oos_dip.to_numpy(dtype=bool)
        reduced = on & (held.to_numpy(dtype=float) < (1.0 - 1e-12))
        bound_stats[name] = {
            "floor": float(floor),
            "full": float(full_level),
            "window": WINDOW,
            "dip_sessions": int(on.sum()),
            "reduced_sessions": int(reduced.sum()),
            "mean_sso_share_while_dip_on": None if not on.any() else float(held.to_numpy(dtype=float)[on].mean()),
        }
    at_close = {}
    last_depth = depth.iloc[-1]
    for floor, full_level in cells():
        name = variant_name(floor, full_level)
        at_close[name] = {
            "floor": float(floor),
            "full": float(full_level),
            "depth": None if not np.isfinite(last_depth) else float(last_depth),
            "boost": float(boosts[name].iloc[-1]),
            "dip_on": bool(dip.iloc[-1]),
        }
    reduced_oos = oos_dip & stitched_boost.lt(1.0 - 1e-12)
    high = bundle["spy_close"].rolling(WINDOW, min_periods=WINDOW).max()
    extra = (
        f"Out-of-sample turnover per year {base_oos_summary['turnover_per_year']:.2f} -> "
        f"{cand_oos_summary['turnover_per_year']:.2f}. "
        f"Out-of-sample sessions the live dip is on: {int(oos_dip.sum())}. "
        f"Out-of-sample sessions a frozen rule sets the SSO share below 1 while that dip is on, "
        f"and the mean SSO share on dip sessions: {bound_stats}. "
        f"Stitched sessions with the share below 1 while the dip is on: {int(reduced_oos.sum())}. "
        f"A full swap matches the trend core (max abs return gap {gap:.3e}). "
        f"At the {last_close.date()} close the 252-session high was "
        f"{float(high.iloc[-1]):.4f} and the depth was "
        f"{float(last_depth) if np.isfinite(last_depth) else float('nan'):.6f}. "
        f"Frozen rule at that close: {at_close}. "
        f"The live trend gate is {'on' if bool(live.iloc[-1]) else 'off'}. "
        f"The live dip is {'on' if bool(dip.iloc[-1]) else 'off'}."
    )

    spy_r = study._window(bundle["spy_close"].pct_change(), sample_index)
    ledger = TrialLedger(LEDGER_PATH)
    sample_end = str(sample_index[-1].date())
    full = {}
    ordered = [(None, None, OFF_NAME)] + [
        (floor, full_level, variant_name(floor, full_level)) for floor, full_level in cells()
    ]
    for floor, full_level, name in ordered:
        full[name] = summarize(
            paths[name], rf=rf.reindex(paths[name].index), benchmark=spy_r.reindex(paths[name].index),
            turnover=turns[name],
        )
        if name == OFF_NAME:
            continue
        ledger.record(
            study=STUDY, family=FAMILY, name=name, params=_cell_params(floor, full_level),
            sample_start=study.SAMPLE_START, sample_end=sample_end,
            metrics=full[name], counts_for_deflation=True,
        )
    n_trials = ledger.n_trials()
    dispersion = ledger.sharpe_dispersion()
    for floor, full_level, name in ordered:
        if name == OFF_NAME:
            continue
        scored = dict(full[name])
        window_rf = rf.reindex(paths[name].index)
        scored["psr"] = probabilistic_sharpe(paths[name], rf=window_rf)
        scored["dsr"] = deflated_sharpe(paths[name], n_trials, dispersion, rf=window_rf)
        full[name] = scored
        ledger.record(
            study=STUDY, family=FAMILY, name=name, params=_cell_params(floor, full_level),
            sample_start=study.SAMPLE_START, sample_end=sample_end,
            metrics=scored, counts_for_deflation=True,
        )

    last_pick = list(walk.picks.values())[-1]
    if last_pick == OFF_NAME:
        cell_path = None
        neighbor_paths = None
    else:
        cell_path = paths[last_pick]
        floor, full_level = parse_cell(last_pick)
        neighbor_paths = {}
        for neighbor in adjacent_cells((floor, full_level), [list(FLOORS), list(FULLS)]):
            neighbor_name = variant_name(*neighbor)
            neighbor_paths[neighbor_name] = paths[neighbor_name]
    result = evaluate_materiality(
        walk.returns, current_oos, neighbor_paths, cell_path,
        n_trials, dispersion, rf=rf,
    )
    if abs(float(result["oos"]["current"]["cagr"]) - float(lead_oos["cagr"])) > 1e-12:
        raise RuntimeError("the scored lead book does not match the pre-judgment lead numbers")
    kept = bool(result["pass"])
    ledger.record(
        study=STUDY, family="audit", name="dip_depth_walk_forward",
        params={
            "bar": "materiality_v1",
            "floors": list(FLOORS),
            "fulls": list(FULLS),
            "window": WINDOW,
            "signal": "sso_share_linear_in_drawdown_from_252_session_high",
            "live_cell": OFF_NAME,
            "live_cell_counts": False,
            "score": "trailing_excess_sharpe",
            "first_year": study.WF_FIRST_YEAR,
            "min_obs": study.MIN_OBS,
            "last_pick": last_pick,
        },
        sample_start=str(walk.returns.index[0].date()),
        sample_end=str(walk.returns.index[-1].date()),
        metrics={
            **result["oos"]["candidate"],
            "turnover_per_year": cand_oos_summary["turnover_per_year"],
            "materiality_pass": kept,
        },
        counts_for_deflation=False,
    )

    year_counts = {name: 0 for name in paths}
    for pick in walk.picks.values():
        year_counts[pick] = year_counts.get(pick, 0) + 1
    variants = []
    for floor, full_level, name in ordered:
        row = full[name]
        variants.append({
            "name": name,
            "counts_for_deflation": name != OFF_NAME,
            "floor": floor,
            "full": full_level,
            "window": None if name == OFF_NAME else WINDOW,
            "cagr": row.get("cagr"),
            "sharpe": row.get("sharpe"),
            "max_drawdown": row.get("max_drawdown"),
            "turnover_per_year": row.get("turnover_per_year"),
            "dsr": row.get("dsr"),
            "years_selected": year_counts.get(name, 0),
            "reduced_sessions": None if name == OFF_NAME else bound_stats[name]["reduced_sessions"],
            "mean_sso_share_while_dip_on": (
                None if name == OFF_NAME else bound_stats[name]["mean_sso_share_while_dip_on"]
            ),
            "note": "The current book. Already counted as dip_3_down_closes." if name == OFF_NAME else None,
        })

    previous_signal = _committed_signal()
    refresh = _lead_refresh(result["oos"]["current"], baseline.reindex(walk.returns.index), rf)
    refresh["note"] = price_note + " " + refresh["note"]
    entry = {
        "id": iteration_id,
        "date": iteration_date,
        "title": "Dip overlay sized by drawdown from the 52-week high",
        "hypothesis": HYPOTHESIS,
        "status": "tested",
        "kept": kept,
        "overlay": "dip_depth",
        "decision": "kept" if kept else "rejected",
        "decision_note": _note(result, kept, last_pick, refresh, extra),
        "data": {
            "floors": list(FLOORS),
            "fulls": list(FULLS),
            "window": WINDOW,
            "signal": "sso_share_linear_in_drawdown_from_252_session_high",
            "live_cell": OFF_NAME,
            "price_sample_end": sample_end,
            "spy_close_end": str(listed["SPY"].index[-1].date()),
            "expected_close": EXPECTED_CLOSE,
            "research_day": RESEARCH_DAY,
            "coverage": coverage,
            "depth_at_close": None if not np.isfinite(last_depth) else float(last_depth),
            "high_at_close": None if not np.isfinite(high.iloc[-1]) else float(high.iloc[-1]),
            "rule_at_close": at_close,
            "trend_on_at_close": bool(live.iloc[-1]),
            "dip_on_at_close": bool(dip.iloc[-1]),
            "bound_stats": bound_stats,
            "identity_max_abs_return_gap": gap,
            "lead_oos_before_judgment": {
                "cagr": lead_oos["cagr"],
                "sharpe": lead_oos["sharpe"],
                "max_drawdown": lead_oos["max_drawdown"],
                "n_days": lead_oos["n_days"],
                "start": lead_oos["start"],
                "end": lead_oos["end"],
            },
            "oos_turnover_per_year": {
                "current": base_oos_summary["turnover_per_year"],
                "candidate": cand_oos_summary["turnover_per_year"],
            },
        },
        "variants": variants,
        "walk_forward_picks": [[str(date), name] for date, name in walk.picks.items()],
        "oos_window": {
            "start": str(walk.returns.index[0].date()),
            "end": str(walk.returns.index[-1].date()),
            "n_days": int(len(walk.returns)),
        },
        "oos": result["oos"],
        "lead_oos": {
            "before": result["oos"]["current"],
            "after": result["oos"]["candidate"] if kept else result["oos"]["current"],
        },
        "lead_refresh": refresh,
        "materiality": result,
        "n_trials": n_trials,
        "sharpe_dispersion_daily": dispersion,
        "last_pick": last_pick,
        "previous_signal": {
            "date": previous_signal.get("date"),
            "weights": previous_signal.get("weights"),
            "trend_on": (previous_signal.get("diagnostics") or {}).get("trend_on"),
            "dip_on": (previous_signal.get("diagnostics") or {}).get("dip_on"),
            "signal_date": previous_signal.get("signal_date"),
        },
    }
    hedge._write_outputs(entry)
    irx_pct, _unit = study._yield_series(refresh_frames["^IRX"]["close"])
    from quantforge.strategies.billgear import align_bill_yield

    bill_yield = align_bill_yield(irx_pct, bundle["cal"])
    signal = hold._write_live_signal(
        bundle, sso, upro, bill_yield, listed["^VIX"], listed["^VIX3M"],
        {asset: listed[asset] for asset in ("GLD", "IEF", "TLT", "DBC")},
    )
    signal = _publish_signal(signal)
    diagnostics = signal.get("diagnostics") or {}
    close_px = float(diagnostics["reference_close"])
    sma = float(diagnostics["sma"])
    levels = signal.get("levels") or {}
    exit_level = levels.get("exit_level")
    entry_level = levels.get("entry_level")
    level_sentence = (
        f" SPY close {close_px:.4f} versus the 200-day average {sma:.4f} "
        f"({close_px / sma - 1.0:+.2%} versus the average), {_price_place(close_px, sma)}."
    )
    if exit_level is not None:
        level_sentence += f" The exit is a close below {float(exit_level):.4f}."
    if entry_level is not None:
        level_sentence += f" The re-entry is a close above {float(entry_level):.4f}."
    if np.isfinite(last_depth) and np.isfinite(high.iloc[-1]):
        level_sentence += (
            f" SPY is {float(last_depth):.2%} below its 252-session high of {float(high.iloc[-1]):.4f}."
        )
    entry["decision_note"] = (
        entry["decision_note"]
        + level_sentence
        + " "
        + hold._signal_sentence(previous_signal, signal)
    )
    entry["signal"] = {
        "date": signal.get("date"),
        "signal_date": signal.get("signal_date"),
        "weights": signal.get("weights"),
        "trend_on": diagnostics.get("trend_on"),
        "dip_on": diagnostics.get("dip_on"),
        "dip_rule": diagnostics.get("dip_rule"),
        "dip_depth_rule": diagnostics.get("dip_depth_rule"),
        "dip_depth": diagnostics.get("dip_depth"),
        "dip_boost": diagnostics.get("dip_boost"),
        "reference_close": diagnostics.get("reference_close"),
        "sma": diagnostics.get("sma"),
        "high_252": None if not np.isfinite(high.iloc[-1]) else float(high.iloc[-1]),
        "depth": None if not np.isfinite(last_depth) else float(last_depth),
        "exit_level": None if exit_level is None else float(exit_level),
        "entry_level": None if entry_level is None else float(entry_level),
        "rebalance_mix": signal.get("rebalance_mix"),
        "trade_reason": signal.get("trade_reason"),
    }
    hedge._write_outputs(entry)
    again_boost, again_info = kept_dip_depth(
        HERE / "iterations.json", bundle["spy_close"], as_of=bundle["spy_close"].index[-1],
    )
    if kept and last_pick != OFF_NAME:
        if again_info is None or again_boost is None:
            raise RuntimeError("a kept depth-sized dip did not reload")
        if again_info["dip_depth_rule"] != last_pick:
            raise RuntimeError("a kept depth-sized dip reloaded a different cell")
        published_boost = float((signal.get("diagnostics") or {}).get("dip_boost"))
        reloaded = float(again_boost.iloc[-1])
        if abs(published_boost - reloaded) > 1e-6:
            raise RuntimeError("the published dip boost does not match the reloaded depth rule")
    elif again_boost is not None or again_info is not None:
        raise RuntimeError("a rejected or live-cell depth rule reloaded as if it were part of the book")
    ledger.save()
    print(json.dumps({
        "decision": entry["decision"],
        "kept": kept,
        "iteration_id": iteration_id,
        "last_pick": last_pick,
        "n_trials": n_trials,
        "dispersion": dispersion,
        "lead_oos_before_judgment": entry["data"]["lead_oos_before_judgment"],
        "prior_cut_matches": refresh.get("prior_cut_matches"),
        "through_prior_end": refresh.get("through_prior_end"),
        "oos": result["oos"],
        "checks": result["checks"],
        "criterion_b": result["criterion_b"],
        "neighbors": result["criterion_c"]["neighbors"],
        "picks": entry["walk_forward_picks"],
        "variants": [
            {
                "name": row["name"],
                "cagr": row["cagr"],
                "sharpe": row["sharpe"],
                "max_drawdown": row["max_drawdown"],
                "years_selected": row["years_selected"],
            }
            for row in variants
        ],
        "signal": entry["signal"],
        "rule_at_close": at_close,
        "trend_on_at_close": bool(live.iloc[-1]),
        "dip_on_at_close": bool(dip.iloc[-1]),
        "price_note": price_note,
    }, indent=2, default=float))


if __name__ == "__main__":
    main()
