#!/usr/bin/env python3
"""One walk-forward test: cut the on-trend UPRO sleeve when VIX is high.

The thresholds, the releases, and the keep rule are fixed in
``quantforge.strategies.vixlevel`` and ``quantforge.eval.materiality``.
Do not add a cell after seeing this sample.

The plain UPRO sleeve is the current book and is not a new trial.

Run from the repo root:

    python studies/spy_upro_trend/vix_level.py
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
from quantforge.strategies.trend import trend_state
from quantforge.strategies.vixlevel import (
    FLOOR,
    OFF_NAME,
    RELEASES,
    THRESHOLDS,
    align_vix,
    cells,
    kept_vix_level,
    parse_cell,
    stress_state,
    variant_name,
    vix_share,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEDGER_PATH = ROOT / "studies" / "trial_ledger.json"
PRIOR_ID = "2026-12-06-sleeve-rs"
STUDY = "spy_upro_trend"
FAMILY = "vix_level"
RESEARCH_DAY = "2026-12-07"
EXPECTED_CLOSE = "2026-12-07"
PRIOR_CLOSE = "2026-12-04"

HYPOTHESIS = (
    "The live book's out-of-sample max drawdown is still about -46.8%, and the "
    "book trails SPY in the fast 2020 and 2022 breaks, because the 3x sleeve stays "
    "invested until SPY closes through the lower side of its 200-day band. A "
    "book-level drawdown breaker was the hypothesis for this session. The ledger "
    "already has that family. On 2026-11-19 the test cut the UPRO sleeve to "
    "T-bills when this book's own equity was 15%, 20%, or 25% below its running "
    "peak, and it re-entered either when the drawdown had healed to half the cut "
    "with the trend on, or when the trend had gone off and then back on. The "
    "walk-forward picked the unbraked book in every year, and the stitched path "
    "was rejected. Those six trials are not rerun, and a 30% cut or a different "
    "heal fraction would be another cell of the same equity-curve family. "
    "Realized-vol targeting of the sleeve is also already counted: vol_sleeve "
    "scales the UPRO budget by trailing SPY volatility, and vol_gear blends SPY "
    "into the sleeve from that same trailing volatility. A short-horizon "
    "mean-reversion sleeve is already counted too, as the meanrev account, the "
    "RSI(2) boost, and the RSI(2) replacement of the three-down dip. This test "
    "is a different signal. Cheng and Madhavan (2009) show that a daily-reset "
    "leveraged fund's drag grows with the variance of the underlying. The VIX "
    "close is the option market's price of the next 30 days of that variance, "
    "and it jumps in the first leg of a crash, before a 200-day average turns "
    "(Whaley 2009). The 2026-11-13 term-structure gate uses VIX divided by "
    "VIX3M and does not read the level. VIX3M starts in 2006, so a missing "
    "ratio does not cut. The 2026-11-30 VIX cap scales only the three-down SSO "
    "dip, and that write-up states the UPRO sleeve is not an input. Neither "
    "rule, and no other ledger family, replaces the on-trend UPRO sleeve with "
    "SPY when the VIX close itself is high. The grid was fixed before this "
    "sample was scored. Thresholds are 25, 30, and 40. A release of 0 is "
    "memoryless: the sleeve steps down to SPY only on a session whose own VIX "
    "close is at least the threshold. A release of 5 points keeps that step-down "
    "until VIX closes at or below the threshold minus 5. The state starts "
    "unstressed. A missing or non-positive print is not a level. It does not "
    "cut the memoryless rule, and it does not change the hysteresis state. "
    "There is no forward fill. The floor is 0, so the sleeve is SPY rather than "
    "a partial UPRO weight or T-bills, and that floor is not searched. The "
    "core, the three-down dip, and the quarterly mix are unchanged. While the "
    "band is off the sleeve is already in T-bills and the share is ignored, but "
    "the stress state keeps updating. The decision is known at the close and "
    "filled at the next open. Cash pays no spread. SPY and UPRO pay 5 bps "
    "one-way. The plain book is already counted. Its name sorts first, so a tie "
    "keeps it. One step on one axis is a neighbor. The stitched path is kept "
    "only when it clears the materiality bar."
)


def _load(name: str):
    import importlib.util

    path = HERE / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_for_vix_level"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cell_params(threshold: float, release: float) -> dict:
    return {
        "base": "dip_3_down_closes",
        "signal": "same_session_vix_close",
        "threshold": float(threshold),
        "release": float(release),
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
        "missing": "no_forward_fill",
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
        "The relative-strength sleeve tested that day was rejected."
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
            "The stitched VIX level gate clears the materiality bar. "
            "It becomes the live choice for the UPRO sleeve."
        )
    else:
        ending = (
            "The stitched VIX level gate does not clear the materiality bar. "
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
        " Monday 2026-12-07 is an NYSE session."
        " The previous published close in the prior write-up was Friday 2026-12-04."
    )
    if found == EXPECTED_CLOSE:
        return session + f" The {EXPECTED_CLOSE} close is published."
    if found > EXPECTED_CLOSE:
        return (
            session
            + f" The {found} close is later than the Monday {EXPECTED_CLOSE} close "
            + f"this iteration expected. The {found} close is published."
        )
    return (
        session
        + f" The Monday {EXPECTED_CLOSE} close is not in the refreshed SPY series. "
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
    expected = [
        (25.0, 0.0), (25.0, 5.0),
        (30.0, 0.0), (30.0, 5.0),
        (40.0, 0.0), (40.0, 5.0),
    ]
    if cells() != expected:
        raise RuntimeError("the VIX level grid changed after it was fixed")
    if list(THRESHOLDS) != [25.0, 30.0, 40.0] or list(RELEASES) != [0.0, 5.0]:
        raise RuntimeError("the thresholds or the releases changed after they were fixed")
    if FLOOR != 0.0:
        raise RuntimeError("the sleeve floor changed after it was fixed")
    symbols = ["SPY", "SSO", "UPRO", "^IRX", "^VIX", "^VIX3M", "GLD", "IEF", "TLT", "DBC"]
    refresh_frames = load_bars(YahooSource(), symbols, start="1990-01-01", refresh=True)
    listed = {symbol: refresh_frames[symbol]["close"].dropna() for symbol in symbols}
    last_close = listed["SPY"].index[-1]
    if last_close.date().isoformat() < PRIOR_CLOSE:
        raise RuntimeError(
            f"SPY ends {last_close.date()} and the prior write-up already had the {PRIOR_CLOSE} close"
        )
    if listed["^VIX"].index[-1] != last_close:
        raise RuntimeError(
            f"^VIX ends {listed['^VIX'].index[-1].date()} and SPY ends {last_close.date()}"
        )
    if listed["^VIX"].index[0] > pd.Timestamp("1993-01-01"):
        raise RuntimeError(f"^VIX starts {listed['^VIX'].index[0].date()}, after 1993-01-01")
    iteration_date = RESEARCH_DAY
    iteration_id = f"{iteration_date}-vix-level"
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
        if trial.get("family") == FAMILY or str(trial.get("name", "")).startswith("zvx_")
    }
    if taken:
        raise RuntimeError(f"the VIX level gate is already in the ledger: {sorted(taken)}")

    vix = align_vix(listed["^VIX"], bundle["spy_close"].index)
    finite = vix.dropna()
    if finite.empty:
        raise RuntimeError("VIX has no same-session closes on the SPY calendar")
    if finite.index[0] > pd.Timestamp("2000-01-03"):
        raise RuntimeError(f"aligned VIX starts {finite.index[0].date()}, after the sample start")
    sso = synth[2]
    upro = synth[3]
    baseline, base_turn = hedge._simulate(study, bundle, live, sample_index, sso, upro)
    ones = pd.Series(1.0, index=bundle["cal"])
    identity, _identity_turn = gear._simulate(study, bundle, live, ones, sample_index, sso, upro)
    gap = float((identity - baseline).abs().max())
    if not np.isfinite(gap) or gap > 1e-12:
        raise RuntimeError(f"a full 3x sleeve does not reproduce the trend core (max abs return gap {gap})")

    states = {}
    stresses = {}
    paths = {OFF_NAME: baseline}
    turns = {OFF_NAME: base_turn}
    shares = {OFF_NAME: pd.Series(1.0, index=sample_index)}
    widest = 0.0
    for threshold, release in cells():
        name = variant_name(threshold, release)
        share = vix_share(vix, live, threshold, release).reindex(bundle["cal"])
        if share.isna().any():
            raise RuntimeError(f"{name} is missing a sleeve share")
        stress = stress_state(vix, threshold, release).reindex(bundle["cal"])
        if stress.isna().any():
            raise RuntimeError(f"{name} is missing a stress state")
        returns, traded = gear._simulate(study, bundle, live, share, sample_index, sso, upro)
        widest = max(widest, float((returns - baseline).abs().max()))
        states[name] = share
        stresses[name] = stress.astype(bool)
        paths[name] = returns
        turns[name] = traded
        shares[name] = share.reindex(sample_index).astype(float)
    if widest <= 1e-12:
        raise RuntimeError("every VIX level cell reproduced the current book")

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
    bound_stats = {}
    for threshold, release in cells():
        name = variant_name(threshold, release)
        share = shares[name].reindex(walk.returns.index).astype(float)
        stress = stresses[name].reindex(bundle["cal"]).astype(bool)
        entered = stress & ~stress.shift(1).fillna(False).astype(bool)
        oos_entered = entered.reindex(walk.returns.index).fillna(False).astype(bool)
        bound_stats[name] = {
            "threshold": float(threshold),
            "release": float(release),
            "floor": FLOOR,
            "oos_sessions_trend_on": int(trend_oos.sum()),
            "oos_sessions_share_below_one": int((trend_oos & share.lt(1.0 - 1e-8)).sum()),
            "oos_stress_entries": int(oos_entered.sum()),
        }
    at_close = {}
    for threshold, release in cells():
        name = variant_name(threshold, release)
        at_close[name] = {
            "stressed": bool(stresses[name].iloc[-1]),
            "share": float(states[name].iloc[-1]),
        }
    last_vix = vix.iloc[-1]
    dip_oos = dip_active(bundle["spy_close"], "3_down_closes").reindex(walk.returns.index).fillna(False)
    reduced = trend_oos & stitched_share.lt(1.0 - 1e-8)
    extra = (
        f"Out-of-sample turnover per year {base_oos_summary['turnover_per_year']:.2f} -> "
        f"{cand_oos_summary['turnover_per_year']:.2f}. "
        f"Same-session VIX closes on the SPY calendar run from {finite.index[0].date()} "
        f"to {finite.index[-1].date()} ({len(finite)} sessions). "
        f"Out-of-sample sessions the live sleeve is on: {int(trend_oos.sum())}. "
        f"Out-of-sample sessions a frozen gate sets the UPRO share below 1 while that sleeve is on, "
        f"and stress entries on the out-of-sample window: {bound_stats}. "
        f"Stitched sessions with the share below 1 while the band is on: {int(reduced.sum())}. "
        f"Of those, {int((reduced & dip_oos).sum())} also had the core dip on. "
        f"A share of 1 matches the trend core (max abs return gap {gap:.3e}). "
        f"At the {last_close.date()} close, VIX was {_fmt_num(float(last_vix) if pd.notna(last_vix) else np.nan)}. "
        f"Frozen gate at that close: {at_close}. "
        f"The live trend gate is {'on' if bool(live.iloc[-1]) else 'off'}."
    )

    spy_r = study._window(bundle["spy_close"].pct_change(), sample_index)
    ledger = TrialLedger(LEDGER_PATH)
    sample_end = str(sample_index[-1].date())
    full = {}
    ordered = [(None, None, OFF_NAME)] + [
        (threshold, release, variant_name(threshold, release)) for threshold, release in cells()
    ]
    for threshold, release, name in ordered:
        full[name] = summarize(
            paths[name], rf=rf.reindex(paths[name].index), benchmark=spy_r.reindex(paths[name].index),
            turnover=turns[name],
        )
        if name == OFF_NAME:
            continue
        ledger.record(
            study=STUDY, family=FAMILY, name=name, params=_cell_params(threshold, release),
            sample_start=study.SAMPLE_START, sample_end=sample_end,
            metrics=full[name], counts_for_deflation=True,
        )
    n_trials = ledger.n_trials()
    dispersion = ledger.sharpe_dispersion()
    for threshold, release, name in ordered:
        if name == OFF_NAME:
            continue
        scored_metrics = dict(full[name])
        window_rf = rf.reindex(paths[name].index)
        scored_metrics["psr"] = probabilistic_sharpe(paths[name], rf=window_rf)
        scored_metrics["dsr"] = deflated_sharpe(paths[name], n_trials, dispersion, rf=window_rf)
        full[name] = scored_metrics
        ledger.record(
            study=STUDY, family=FAMILY, name=name, params=_cell_params(threshold, release),
            sample_start=study.SAMPLE_START, sample_end=sample_end,
            metrics=scored_metrics, counts_for_deflation=True,
        )

    last_pick = list(walk.picks.values())[-1]
    if last_pick == OFF_NAME:
        cell_path = None
        neighbor_paths = None
    else:
        cell_path = paths[last_pick]
        threshold, release = parse_cell(last_pick)
        neighbor_paths = {}
        for neighbor in adjacent_cells((threshold, release), [list(THRESHOLDS), list(RELEASES)]):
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
        study=STUDY, family="audit", name="vix_level_walk_forward",
        params={
            "bar": "materiality_v1",
            "thresholds": list(THRESHOLDS),
            "releases": list(RELEASES),
            "floor": FLOOR,
            "residual": "SPY",
            "signal": "same_session_vix_close",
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
    for threshold, release, name in ordered:
        row = full[name]
        variants.append({
            "name": name,
            "counts_for_deflation": name != OFF_NAME,
            "threshold": None if threshold is None else float(threshold),
            "release": None if release is None else float(release),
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
        "title": "VIX level gate on the UPRO sleeve",
        "hypothesis": HYPOTHESIS,
        "status": "tested",
        "kept": kept,
        "overlay": "vix_level",
        "decision": "kept" if kept else "rejected",
        "decision_note": _note(result, kept, last_pick, refresh, extra),
        "data": {
            "thresholds": list(THRESHOLDS),
            "releases": list(RELEASES),
            "floor": FLOOR,
            "residual": "SPY",
            "signal": "same_session_vix_close",
            "live_cell": OFF_NAME,
            "price_sample_end": sample_end,
            "spy_close_end": str(listed["SPY"].index[-1].date()),
            "expected_close": EXPECTED_CLOSE,
            "research_day": RESEARCH_DAY,
            "coverage": coverage,
            "vix_same_session": {
                "start": str(finite.index[0].date()),
                "end": str(finite.index[-1].date()),
                "n_obs": int(len(finite)),
            },
            "vix_at_close": None if pd.isna(last_vix) else float(last_vix),
            "gate_at_close": at_close,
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
    level_sentence = (
        f" SPY close {close_px:.4f} versus the 200-day average {sma:.4f} "
        f"({close_px / sma - 1.0:+.2%} versus the average), {_price_place(close_px, sma)}."
    )
    vix_sentence = f" VIX close {_fmt_num(float(last_vix) if pd.notna(last_vix) else np.nan)}."
    entry["decision_note"] = (
        entry["decision_note"]
        + level_sentence
        + vix_sentence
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
        "vix_level_rule": diagnostics.get("vix_level_rule"),
        "vix_level_on": diagnostics.get("vix_level_on"),
        "vix_level_share": diagnostics.get("vix_level_share"),
        "vix_close": diagnostics.get("vix_close"),
        "reference_close": diagnostics.get("reference_close"),
        "sma": diagnostics.get("sma"),
        "rebalance_mix": signal.get("rebalance_mix"),
        "trade_reason": signal.get("trade_reason"),
    }
    hedge._write_outputs(entry)
    again_share, again_info = kept_vix_level(
        HERE / "iterations.json", bundle["spy_close"], listed["^VIX"], bundle["spy_close"].index[-1],
    )
    if not kept:
        if again_share is not None or again_info is not None:
            raise RuntimeError("a rejected VIX level gate reloaded as if it were part of the book")
    elif last_pick == OFF_NAME:
        if again_info is None or not again_info.get("vix_level_live", False):
            raise RuntimeError("a kept VIX level gate whose current pick is the plain book reloaded a cell")
    else:
        if again_info is None or again_share is None:
            raise RuntimeError("a kept VIX level gate did not reload")
        if again_info["vix_level_rule"] != last_pick:
            raise RuntimeError("a kept VIX level gate reloaded a different cell")
        if abs(float(again_share.iloc[-1]) - float(states[last_pick].iloc[-1])) > 1e-12:
            raise RuntimeError("a kept VIX level gate reloaded a different close")
        published_on = bool((signal.get("diagnostics") or {}).get("vix_level_on"))
        if published_on != bool(again_info["vix_level_on"]):
            raise RuntimeError("the published sleeve does not match the reloaded VIX level gate")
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
        "gate_at_close": at_close,
        "vix_at_close": entry["data"]["vix_at_close"],
        "trend_on_at_close": bool(live.iloc[-1]),
        "price_note": price_note,
    }, indent=2, default=float))


if __name__ == "__main__":
    main()
