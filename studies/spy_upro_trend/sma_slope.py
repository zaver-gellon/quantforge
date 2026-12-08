#!/usr/bin/env python3
"""One walk-forward test: keep UPRO only while the 200-day average is rising.

The lookbacks and the keep rule are fixed in ``quantforge.strategies.smaslope``
and ``quantforge.eval.materiality``. Do not add a cell after seeing this sample.

The plain UPRO sleeve is the current book and is not a new trial.

Run from the repo root:

    python studies/spy_upro_trend/sma_slope.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.calendar import next_nyse_session
from quantforge.data import YahooSource, load_bars
from quantforge.eval.ledger import TrialLedger
from quantforge.eval.materiality import adjacent_cells, evaluate_materiality
from quantforge.eval.metrics import summarize
from quantforge.eval.sharpe import deflated_sharpe, probabilistic_sharpe
from quantforge.strategies.dipbuy import dip_active
from quantforge.strategies.smaslope import (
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
from quantforge.strategies.trend import trend_state

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEDGER_PATH = ROOT / "studies" / "trial_ledger.json"
PRIOR_ID = "2026-12-07-vix-level"
STUDY = "spy_upro_trend"
FAMILY = "sma_slope"
RESEARCH_DAY = "2026-12-08"
EXPECTED_CLOSE = "2026-12-08"
PRIOR_CLOSE = "2026-12-07"

HYPOTHESIS = (
    "The live book's out-of-sample max drawdown is still about -46.8% because "
    "the 3x sleeve stays invested until SPY closes through the lower side of "
    "its 200-day band. The average can already be falling while the close is "
    "still above that exit. The 2026-12-07 VIX level gate was the hypothesis "
    "for a faster stress signal, and the ledger already has it. That test "
    "stepped the on-trend sleeve to SPY at VIX closes of 25, 30, and 40, with "
    "and without a 5-point release. The walk-forward stitch was rejected. "
    "Those six trials are not rerun. The N-day confirmation tested on "
    "2026-10-31 waits for extra closes through the band and does not read the "
    "change in the average. The exponential filter tested on 2026-11-06 "
    "replaces the average. The cushion tested on 2026-11-10 scales the sleeve "
    "by how far the close sits above the average. No ledger family compares "
    "the 200-day average with its own earlier value. This test does. While "
    "the 200-day 2% band is on, the sleeve stays in UPRO only when that "
    "average is strictly higher than it was 20, 40, or 60 sessions earlier. "
    "Otherwise the sleeve steps to SPY. The grid was fixed before this sample "
    "was scored. A missing comparison, which is the case until both averages "
    "exist, is not a rise. An equal average is not a rise. The floor is 0, "
    "so the sleeve is SPY rather than a partial UPRO weight or T-bills, and "
    "that floor is not searched. The core, the three-down dip, and the "
    "quarterly mix are unchanged. While the band is off the sleeve is already "
    "in T-bills and the share is ignored. The decision is known at the close "
    "and filled at the next open. Cash pays no spread. SPY and UPRO pay 5 bps "
    "one-way. The plain book is already counted. Its name sorts first, so a "
    "tie keeps it. One step on the lookback axis is a neighbor. The stitched "
    "path is kept only when it clears the materiality bar."
)


def _load(name: str):
    import importlib.util

    path = HERE / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_for_sma_slope"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cell_params(lookback: int) -> dict:
    return {
        "base": "dip_3_down_closes",
        "signal": "sma200_strictly_above_its_value_lookback_sessions_earlier",
        "lookback": int(lookback),
        "window": WINDOW,
        "floor": FLOOR,
        "residual": "SPY",
        "action": "sleeve_upro_share_to_floor",
        "apply": "next_open",
        "core_weight": 0.5,
        "sleeve_weight": 0.5,
        "dip_rule": "3_down_closes",
        "trend": "sma200_band2_daily",
        "rebalance": "quarterly",
        "cost_one_way": 0.0005,
        "missing": "not_a_rise",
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
        "The VIX level gate tested that day was rejected."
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
            "The stitched SMA slope gate clears the materiality bar. "
            "It becomes the live choice for the UPRO sleeve."
        )
    else:
        ending = (
            "The stitched SMA slope gate does not clear the materiality bar. "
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
        " Tuesday 2026-12-08 is an NYSE session."
        " The previous published close in the prior write-up was Monday 2026-12-07."
    )
    if found == EXPECTED_CLOSE:
        return session + f" The {EXPECTED_CLOSE} close is published."
    if found > EXPECTED_CLOSE:
        return (
            session
            + f" The {found} close is later than the Tuesday {EXPECTED_CLOSE} close "
            + f"this iteration expected. The {found} close is published."
        )
    return (
        session
        + f" The Tuesday {EXPECTED_CLOSE} close is not in the refreshed SPY series. "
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


def _fmt_num(value) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{float(value):.4f}"


def main() -> None:
    expected = [(20,), (40,), (60,)]
    if cells() != expected:
        raise RuntimeError("the SMA slope grid changed after it was fixed")
    if list(LOOKBACKS) != [20, 40, 60]:
        raise RuntimeError("the lookbacks changed after they were fixed")
    if FLOOR != 0.0 or WINDOW != 200:
        raise RuntimeError("the sleeve floor or the average window changed after it was fixed")
    symbols = ["SPY", "SSO", "UPRO", "^IRX", "^VIX", "^VIX3M", "GLD", "IEF", "TLT", "DBC"]
    refresh_frames = load_bars(YahooSource(), symbols, start="1990-01-01", refresh=True)
    listed = {symbol: refresh_frames[symbol]["close"].dropna() for symbol in symbols}
    last_close = listed["SPY"].index[-1]
    if last_close.date().isoformat() < PRIOR_CLOSE:
        raise RuntimeError(
            f"SPY ends {last_close.date()} and the prior write-up already had the {PRIOR_CLOSE} close"
        )
    iteration_date = RESEARCH_DAY
    iteration_id = f"{iteration_date}-sma-slope"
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
    gear = _load("bill_gear.py")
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
        if trial.get("family") == FAMILY or str(trial.get("name", "")).startswith("zsl_")
    }
    if taken:
        raise RuntimeError(f"the SMA slope gate is already in the ledger: {sorted(taken)}")

    sso = synth[2]
    upro = synth[3]
    baseline, base_turn = hedge._simulate(study, bundle, live, sample_index, sso, upro)
    ones = pd.Series(1.0, index=bundle["cal"])
    identity, _identity_turn = gear._simulate(study, bundle, live, ones, sample_index, sso, upro)
    gap = float((identity - baseline).abs().max())
    if not np.isfinite(gap) or gap > 1e-12:
        raise RuntimeError(f"a full 3x sleeve does not reproduce the trend core (max abs return gap {gap})")

    states = {}
    rising = {}
    paths = {OFF_NAME: baseline}
    turns = {OFF_NAME: base_turn}
    shares = {OFF_NAME: pd.Series(1.0, index=sample_index)}
    widest = 0.0
    for (lookback,) in cells():
        name = variant_name(lookback)
        share = slope_share(bundle["spy_close"], live, lookback).reindex(bundle["cal"])
        if share.isna().any():
            raise RuntimeError(f"{name} is missing a sleeve share")
        flag = rising_state(bundle["spy_close"], lookback).reindex(bundle["cal"])
        if flag.isna().any():
            raise RuntimeError(f"{name} is missing a rising flag")
        returns, traded = gear._simulate(study, bundle, live, share, sample_index, sso, upro)
        widest = max(widest, float((returns - baseline).abs().max()))
        states[name] = share
        rising[name] = flag.astype(bool)
        paths[name] = returns
        turns[name] = traded
        shares[name] = share.reindex(sample_index).astype(float)
    if widest <= 1e-12:
        raise RuntimeError("every SMA slope cell reproduced the current book")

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

    stitched_turn = gear._stitch(turns, walk.picks, walk.returns.index).fillna(0.0)
    stitched_share = gear._stitch(shares, walk.picks, walk.returns.index).astype(float)
    if stitched_share.isna().any():
        raise RuntimeError("the stitched UPRO share is missing sessions")
    rf = bundle["rf"]
    base_oos_turn = base_turn.reindex(walk.returns.index).fillna(0.0)
    base_oos_summary = summarize(current_oos, rf=rf.reindex(current_oos.index), turnover=base_oos_turn)
    cand_oos_summary = summarize(walk.returns, rf=rf.reindex(walk.returns.index), turnover=stitched_turn)
    lead_oos = summarize(current_oos, rf=rf.reindex(current_oos.index))
    if abs(float(lead_oos["cagr"]) - float(pre_lead["cagr"])) > 1e-12:
        raise RuntimeError("the walk-forward window does not match the pre-judgment lead book")

    trend_oos = live.reindex(walk.returns.index).fillna(False).astype(bool)
    average = bundle["spy_close"].rolling(WINDOW, min_periods=WINDOW).mean()
    bound_stats = {}
    for (lookback,) in cells():
        name = variant_name(lookback)
        share = shares[name].reindex(walk.returns.index).astype(float)
        flag = rising[name].reindex(bundle["cal"]).astype(bool)
        entered = (~flag) & flag.shift(1).fillna(False).astype(bool)
        oos_entered = entered.reindex(walk.returns.index).fillna(False).astype(bool)
        bound_stats[name] = {
            "lookback": int(lookback),
            "floor": FLOOR,
            "oos_sessions_trend_on": int(trend_oos.sum()),
            "oos_sessions_share_below_one": int((trend_oos & share.lt(1.0 - 1e-8)).sum()),
            "oos_rising_breaks": int(oos_entered.sum()),
        }
    at_close = {}
    for (lookback,) in cells():
        name = variant_name(lookback)
        earlier = average.shift(lookback).iloc[-1]
        at_close[name] = {
            "lookback": int(lookback),
            "rising": bool(rising[name].iloc[-1]),
            "share": float(states[name].iloc[-1]),
            "sma": None if not np.isfinite(average.iloc[-1]) else float(average.iloc[-1]),
            "sma_lookback": None if not np.isfinite(earlier) else float(earlier),
        }
    dip_oos = dip_active(bundle["spy_close"], "3_down_closes").reindex(walk.returns.index).fillna(False)
    reduced = trend_oos & stitched_share.lt(1.0 - 1e-8)
    extra = (
        f"Out-of-sample turnover per year {base_oos_summary['turnover_per_year']:.2f} -> "
        f"{cand_oos_summary['turnover_per_year']:.2f}. "
        f"Out-of-sample sessions the live sleeve is on: {int(trend_oos.sum())}. "
        f"Out-of-sample sessions a frozen gate sets the UPRO share below 1 while that sleeve is on, "
        f"and breaks of a rising average on the out-of-sample window: {bound_stats}. "
        f"Stitched sessions with the share below 1 while the band is on: {int(reduced.sum())}. "
        f"Of those, {int((reduced & dip_oos).sum())} also had the core dip on. "
        f"A share of 1 matches the trend core (max abs return gap {gap:.3e}). "
        f"At the {last_close.date()} close the 200-day average was "
        f"{_fmt_num(float(average.iloc[-1]) if pd.notna(average.iloc[-1]) else np.nan)}. "
        f"Frozen gate at that close: {at_close}. "
        f"The live trend gate is {'on' if bool(live.iloc[-1]) else 'off'}."
    )

    spy_r = study._window(bundle["spy_close"].pct_change(), sample_index)
    ledger = TrialLedger(LEDGER_PATH)
    sample_end = str(sample_index[-1].date())
    full = {}
    ordered = [(None, OFF_NAME)] + [
        (lookback, variant_name(lookback)) for (lookback,) in cells()
    ]
    for lookback, name in ordered:
        full[name] = summarize(
            paths[name], rf=rf.reindex(paths[name].index), benchmark=spy_r.reindex(paths[name].index),
            turnover=turns[name],
        )
        if name == OFF_NAME:
            continue
        ledger.record(
            study=STUDY, family=FAMILY, name=name, params=_cell_params(lookback),
            sample_start=study.SAMPLE_START, sample_end=sample_end,
            metrics=full[name], counts_for_deflation=True,
        )
    n_trials = ledger.n_trials()
    dispersion = ledger.sharpe_dispersion()
    for lookback, name in ordered:
        if name == OFF_NAME:
            continue
        scored_metrics = dict(full[name])
        window_rf = rf.reindex(paths[name].index)
        scored_metrics["psr"] = probabilistic_sharpe(paths[name], rf=window_rf)
        scored_metrics["dsr"] = deflated_sharpe(paths[name], n_trials, dispersion, rf=window_rf)
        full[name] = scored_metrics
        ledger.record(
            study=STUDY, family=FAMILY, name=name, params=_cell_params(lookback),
            sample_start=study.SAMPLE_START, sample_end=sample_end,
            metrics=scored_metrics, counts_for_deflation=True,
        )

    last_pick = list(walk.picks.values())[-1]
    if last_pick == OFF_NAME:
        cell_path = None
        neighbor_paths = None
    else:
        cell_path = paths[last_pick]
        (lookback,) = parse_cell(last_pick)
        neighbor_paths = {}
        for neighbor in adjacent_cells((lookback,), [list(LOOKBACKS)]):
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
        study=STUDY, family="audit", name="sma_slope_walk_forward",
        params={
            "bar": "materiality_v1",
            "lookbacks": list(LOOKBACKS),
            "window": WINDOW,
            "floor": FLOOR,
            "residual": "SPY",
            "signal": "sma200_strictly_above_its_value_lookback_sessions_earlier",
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
    for lookback, name in ordered:
        row = full[name]
        variants.append({
            "name": name,
            "counts_for_deflation": name != OFF_NAME,
            "lookback": None if lookback is None else int(lookback),
            "floor": None if name == OFF_NAME else FLOOR,
            "cagr": row.get("cagr"),
            "sharpe": row.get("sharpe"),
            "max_drawdown": row.get("max_drawdown"),
            "turnover_per_year": row.get("turnover_per_year"),
            "dsr": row.get("dsr"),
            "years_selected": year_counts.get(name, 0),
            "oos_sessions_share_below_one": None if name == OFF_NAME else bound_stats[name]["oos_sessions_share_below_one"],
            "note": "The current book. Already counted as dip_3_down_closes." if name == OFF_NAME else None,
        })

    previous_signal = _committed_signal()
    refresh = _lead_refresh(result["oos"]["current"], baseline.reindex(walk.returns.index), rf)
    refresh["note"] = price_note + " " + refresh["note"]
    entry = {
        "id": iteration_id,
        "date": iteration_date,
        "title": "200-day average slope confirmation on the UPRO sleeve",
        "hypothesis": HYPOTHESIS,
        "status": "tested",
        "kept": kept,
        "overlay": "sma_slope",
        "decision": "kept" if kept else "rejected",
        "decision_note": _note(result, kept, last_pick, refresh, extra),
        "data": {
            "lookbacks": list(LOOKBACKS),
            "window": WINDOW,
            "floor": FLOOR,
            "residual": "SPY",
            "signal": "sma200_strictly_above_its_value_lookback_sessions_earlier",
            "live_cell": OFF_NAME,
            "price_sample_end": sample_end,
            "spy_close_end": str(listed["SPY"].index[-1].date()),
            "expected_close": EXPECTED_CLOSE,
            "research_day": RESEARCH_DAY,
            "coverage": coverage,
            "slope_at_close": at_close,
            "trend_on_at_close": bool(live.iloc[-1]),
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
        "slope_rule": diagnostics.get("slope_rule"),
        "slope_on": diagnostics.get("slope_on"),
        "slope_share": diagnostics.get("slope_share"),
        "slope_lookback": diagnostics.get("slope_lookback"),
        "reference_close": diagnostics.get("reference_close"),
        "sma": diagnostics.get("sma"),
        "exit_level": None if exit_level is None else float(exit_level),
        "entry_level": None if entry_level is None else float(entry_level),
        "rebalance_mix": signal.get("rebalance_mix"),
        "trade_reason": signal.get("trade_reason"),
    }
    hedge._write_outputs(entry)
    again_share, again_info = kept_sma_slope(
        HERE / "iterations.json", bundle["spy_close"], bundle["spy_close"].index[-1],
    )
    if not kept:
        if again_share is not None or again_info is not None:
            raise RuntimeError("a rejected SMA slope gate reloaded as if it were part of the book")
    elif last_pick == OFF_NAME:
        if again_info is None or not again_info.get("slope_live", False):
            raise RuntimeError("a kept SMA slope gate whose current pick is the plain book reloaded a cell")
    else:
        if again_info is None or again_share is None:
            raise RuntimeError("a kept SMA slope gate did not reload")
        if again_info["slope_rule"] != last_pick:
            raise RuntimeError("a kept SMA slope gate reloaded a different cell")
        if abs(float(again_share.iloc[-1]) - float(states[last_pick].iloc[-1])) > 1e-12:
            raise RuntimeError("a kept SMA slope gate reloaded a different close")
        published_on = bool((signal.get("diagnostics") or {}).get("slope_on"))
        if published_on != bool(again_info["slope_on"]):
            raise RuntimeError("the published sleeve does not match the reloaded SMA slope gate")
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
        "slope_at_close": at_close,
        "trend_on_at_close": bool(live.iloc[-1]),
        "price_note": price_note,
    }, indent=2, default=float))


if __name__ == "__main__":
    main()
