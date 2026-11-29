#!/usr/bin/env python3
"""One walk-forward test: inverse-vol weights for the core and the UPRO sleeve.

The lookbacks, the shrinks, and the keep rule are fixed in
``quantforge.strategies.sleeveparity`` and ``quantforge.eval.materiality``.
Do not add a cell after seeing this sample.

The 50/50 book is the current book and is not a new trial.

Run from the repo root:

    python studies/spy_upro_trend/sleeve_parity.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

from quantforge.calendar import next_nyse_session
from quantforge.data import YahooSource, load_bars
from quantforge.engine.backtest import run_sleeve_parity
from quantforge.engine.schedule import rebalance_mask
from quantforge.eval.ledger import TrialLedger
from quantforge.eval.materiality import adjacent_cells, evaluate_materiality
from quantforge.eval.metrics import summarize
from quantforge.eval.sharpe import deflated_sharpe, probabilistic_sharpe
from quantforge.strategies.dipbuy import dip_active
from quantforge.strategies.sleeveparity import (
    LOOKBACKS,
    OFF_NAME,
    SHRINKS,
    applied_sleeve_weight,
    cells,
    kept_sleeve_parity,
    parity_target,
    parse_cell,
    variant_name,
)
from quantforge.strategies.trend import trend_state

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEDGER_PATH = ROOT / "studies" / "trial_ledger.json"
PRIOR_ID = "2026-11-28-ts-sleeve"
STUDY = "spy_upro_trend"
FAMILY = "sleeve_parity"
RESEARCH_DAY = "2026-11-29"
EXPECTED_CLOSE = "2026-11-27"

HYPOTHESIS = (
    "Maillard, Roncalli, and Teiletche (2010) size positions by inverse volatility "
    "so each sleeve contributes the same risk, and Kirby and Ostdiek (2012) find "
    "that this simple rule is hard to beat with optimized weights. The live book "
    "splits dollars 50/50 between the core (SPY, or SSO while the three-down dip "
    "is on) and UPRO. UPRO's volatility is about three times SPY's and about one "
    "and a half times SSO's, so the 3x sleeve carries most of the risk. The "
    "flagship risk-parity trials (family risk_parity) are a different book: an "
    "inverse-vol basket of SPY, QQQ, IWM, EFA, EEM, TLT, GLD, and DBC that "
    "replaces the account. The vol sleeve cuts the UPRO budget toward T-bills "
    "using SPY's volatility against a target. The vol gear keeps the 50/50 split "
    "and blends SPY into the sleeve with clip(target / SPY vol, 1, 3). The "
    "original grid's 30 to 70 percent sleeve weights are constant. None of those "
    "sets the two weights from the realized volatility of the vehicle the book "
    "will actually hold next session. This test does. While the 200-day 2% band "
    "is on, the UPRO weight is proportional to the inverse of UPRO's trailing "
    "close-to-close volatility and the core weight to the inverse of SPY's, or "
    "SSO's while the dip is on. A shrink of 1 is that weight. A shrink of 1/2 "
    "is halfway back to one half. A missing window, or a non-positive volatility, "
    "leaves the raw weight at one half. While the band is off the desired weight "
    "is one half and the sleeve is T-bills, because cash has no equity volatility "
    "to parity against and selling the sleeve into cash on SPY's volatility was "
    "the rejected vol sleeve. The weight is applied on the live quarterly mix "
    "date and on a close where the desired weight changes because the trend or "
    "the dip flipped. Between those closes the piles drift. Volatility is the "
    "sample standard deviation of the synthetic fund the book trades, annualized "
    "with sqrt(252), known at the close and filled at the next open. Lookbacks "
    "are 63, 126, and 252 sessions. Shrinks are 1/2 and 1. Both axes were fixed "
    "before this sample was scored. One step on one axis is a neighbor. The "
    "50/50 book is already counted. Its name sorts first, so a tie keeps it. "
    "Fills stay next-open with 5 bp one-way costs. Cash pays no spread. The "
    "stitched path is kept only when it clears the materiality bar."
)


def _load(name: str):
    import importlib.util

    path = HERE / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_for_parity"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cell_params(lookback: int, shrink: float) -> dict:
    return {
        "base": "dip_3_down_closes",
        "replaces": "fixed_50_50_core_upro_split",
        "lookback": int(lookback),
        "shrink": float(shrink),
        "vol": "close_to_close_sample_std_sqrt252",
        "core_vehicle": "SSO_when_dip_else_SPY",
        "sleeve_vehicle": "UPRO",
        "off_trend_weight": 0.5,
        "rebalance": "quarterly_and_when_desired_weight_changes",
        "cost_one_way": 0.0005,
        "apply": "next_open",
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
        "The always-on gold, Treasury, and commodity sleeve tested that day was rejected."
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
            "The stitched inverse-vol split clears the materiality bar. "
            "It becomes the live split of the book."
        )
    else:
        ending = (
            "The stitched inverse-vol split does not clear the materiality bar. "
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
    weekend = (
        " Sunday 2026-11-29 is not an NYSE session. "
        "Friday 2026-11-27 was a half-day session, the day after Thanksgiving, "
        "and that close is a normal decision."
    )
    if found == EXPECTED_CLOSE:
        return weekend + f" The {EXPECTED_CLOSE} close is published."
    if found > EXPECTED_CLOSE:
        return (
            weekend
            + f" The {found} close is later than the Friday {EXPECTED_CLOSE} close "
            + f"this iteration expected. The {found} close is published."
        )
    return (
        weekend
        + f" The Friday {EXPECTED_CLOSE} close is not in the refreshed SPY series. "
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


def _paths_for(study, bundle, trend, dip, mix, index, sso, upro, applied):
    result = run_sleeve_parity(
        bundle["spy_open"], bundle["spy_close"],
        sso["open"], sso["close"], upro["open"], upro["close"],
        trend, dip, mix, applied, bundle["rf"],
        spy_cost=study.BASE_COST, sso_cost=study.BASE_COST, upro_cost=study.BASE_COST,
    )
    returns = study._window(result.returns, index)
    turnover = result.turnover.reindex(index).fillna(0.0)
    return returns, turnover


def main() -> None:
    expected = [
        (63, 0.5), (63, 1.0),
        (126, 0.5), (126, 1.0),
        (252, 0.5), (252, 1.0),
    ]
    if cells() != expected:
        raise RuntimeError("the sleeve-parity grid changed after it was fixed")
    if list(LOOKBACKS) != [63, 126, 252] or list(SHRINKS) != [0.5, 1.0]:
        raise RuntimeError("the sleeve-parity lookbacks or shrinks changed after they were fixed")
    symbols = ["SPY", "SSO", "UPRO", "^IRX", "^VIX", "^VIX3M", "GLD", "IEF", "TLT", "DBC"]
    refresh_frames = load_bars(YahooSource(), symbols, start="1990-01-01", refresh=True)
    listed = {symbol: refresh_frames[symbol]["close"].dropna() for symbol in symbols}
    last_close = listed["SPY"].index[-1]
    iteration_date = RESEARCH_DAY
    iteration_id = f"{iteration_date}-sleeve-parity"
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
        if trial.get("family") == FAMILY or str(trial.get("name", "")).startswith("zrp_")
    }
    if taken:
        raise RuntimeError(f"sleeve parity is already in the ledger: {sorted(taken)}")

    sso = synth[2]
    upro = synth[3]
    dip = dip_active(bundle["spy_close"], "3_down_closes").reindex(bundle["cal"]).fillna(False)
    quarterly = rebalance_mask(bundle["cal"], "quarterly")
    if not quarterly.equals(bundle["masks"]["quarterly"]):
        raise RuntimeError("the quarterly mix mask does not match the live book")

    baseline, base_turn = hedge._simulate(study, bundle, live, sample_index, sso, upro)
    flat = pd.Series(0.5, index=bundle["cal"])
    identity, _identity_turn = _paths_for(
        study, bundle, live, dip, quarterly, sample_index, sso, upro, flat,
    )
    gap = float((identity - baseline).abs().max())
    if gap > 1e-8:
        raise RuntimeError(f"a 50/50 sleeve does not reproduce the trend core (max abs return gap {gap})")

    applied_by_name = {}
    paths = {OFF_NAME: baseline}
    turns = {OFF_NAME: base_turn}
    for lookback, shrink in cells():
        name = variant_name(lookback, shrink)
        target = parity_target(
            bundle["spy_close"], sso["close"], upro["close"], dip, lookback, shrink,
        )
        applied = applied_sleeve_weight(target, live, dip, quarterly)
        returns, traded = _paths_for(
            study, bundle, live, dip, quarterly, sample_index, sso, upro, applied,
        )
        if float((returns - baseline).abs().max()) <= 1e-12:
            raise RuntimeError(f"{name} reproduced the current book")
        paths[name] = returns
        turns[name] = traded
        applied_by_name[name] = applied
    mild = variant_name(63, 0.5)
    full_shrink = variant_name(252, 1.0)
    if float((paths[mild] - paths[full_shrink]).abs().max()) <= 1e-12:
        raise RuntimeError("the mildest and strongest shrinks produced the same book")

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
    rf = bundle["rf"]
    base_oos_turn = base_turn.reindex(walk.returns.index).fillna(0.0)
    base_oos_summary = summarize(current_oos, rf=rf.reindex(current_oos.index), turnover=base_oos_turn)
    cand_oos_summary = summarize(walk.returns, rf=rf.reindex(walk.returns.index), turnover=stitched_turn)
    lead_oos = summarize(current_oos, rf=rf.reindex(current_oos.index))
    if abs(float(lead_oos["cagr"]) - float(pre_lead["cagr"])) > 1e-12:
        raise RuntimeError("the walk-forward window does not match the pre-judgment lead book")

    weight_stats = {}
    for lookback, shrink in cells():
        name = variant_name(lookback, shrink)
        held = applied_by_name[name].reindex(walk.returns.index)
        if held.isna().any():
            raise RuntimeError(f"{name} is missing an applied weight on the out-of-sample window")
        weight_stats[name] = {
            "mean_upro_weight": float(held.mean()),
            "sessions_away_from_half": int((held - 0.5).abs().gt(0.01).sum()),
        }
    extra = (
        f"Out-of-sample turnover per year {base_oos_summary['turnover_per_year']:.2f} -> "
        f"{cand_oos_summary['turnover_per_year']:.2f}. "
        f"Out-of-sample mean applied UPRO weight and sessions more than 1 point from one half: "
        f"{weight_stats}."
    )

    spy_r = study._window(bundle["spy_close"].pct_change(), sample_index)
    ledger = TrialLedger(LEDGER_PATH)
    sample_end = str(sample_index[-1].date())
    full = {}
    ordered = [(None, None, OFF_NAME)] + [
        (lookback, shrink, variant_name(lookback, shrink)) for lookback, shrink in cells()
    ]
    for lookback, shrink, name in ordered:
        full[name] = summarize(
            paths[name], rf=rf.reindex(paths[name].index), benchmark=spy_r.reindex(paths[name].index),
            turnover=turns[name],
        )
        if name == OFF_NAME:
            continue
        ledger.record(
            study=STUDY, family=FAMILY, name=name, params=_cell_params(lookback, shrink),
            sample_start=study.SAMPLE_START, sample_end=sample_end,
            metrics=full[name], counts_for_deflation=True,
        )
    n_trials = ledger.n_trials()
    dispersion = ledger.sharpe_dispersion()
    for lookback, shrink, name in ordered:
        if name == OFF_NAME:
            continue
        scored = dict(full[name])
        window_rf = rf.reindex(paths[name].index)
        scored["psr"] = probabilistic_sharpe(paths[name], rf=window_rf)
        scored["dsr"] = deflated_sharpe(paths[name], n_trials, dispersion, rf=window_rf)
        full[name] = scored
        ledger.record(
            study=STUDY, family=FAMILY, name=name, params=_cell_params(lookback, shrink),
            sample_start=study.SAMPLE_START, sample_end=sample_end,
            metrics=scored, counts_for_deflation=True,
        )

    last_pick = list(walk.picks.values())[-1]
    if last_pick == OFF_NAME:
        cell_path = None
        neighbor_paths = None
    else:
        cell_path = paths[last_pick]
        lookback, shrink = parse_cell(last_pick)
        neighbor_paths = {}
        for neighbor in adjacent_cells((lookback, shrink), [list(LOOKBACKS), list(SHRINKS)]):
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
        study=STUDY, family="audit", name="sleeve_parity_walk_forward",
        params={
            "bar": "materiality_v1",
            "lookbacks": list(LOOKBACKS),
            "shrinks": list(SHRINKS),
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
    ledger.save()

    year_counts = {name: 0 for name in paths}
    for pick in walk.picks.values():
        year_counts[pick] = year_counts.get(pick, 0) + 1
    variants = []
    for lookback, shrink, name in ordered:
        row = full[name]
        variants.append({
            "name": name,
            "counts_for_deflation": name != OFF_NAME,
            "lookback": lookback,
            "shrink": shrink,
            "cagr": row.get("cagr"),
            "sharpe": row.get("sharpe"),
            "max_drawdown": row.get("max_drawdown"),
            "turnover_per_year": row.get("turnover_per_year"),
            "dsr": row.get("dsr"),
            "years_selected": year_counts.get(name, 0),
            "mean_upro_weight": None if name == OFF_NAME else weight_stats[name]["mean_upro_weight"],
            "sessions_away_from_half": None if name == OFF_NAME else weight_stats[name]["sessions_away_from_half"],
            "note": "The current book. Already counted as dip_3_down_closes." if name == OFF_NAME else None,
        })

    previous_signal = _committed_signal()
    refresh = _lead_refresh(result["oos"]["current"], baseline.reindex(walk.returns.index), rf)
    refresh["note"] = price_note + " " + refresh["note"]
    entry = {
        "id": iteration_id,
        "date": iteration_date,
        "title": "Inverse-vol sizing between the core and the UPRO sleeve",
        "hypothesis": HYPOTHESIS,
        "status": "tested",
        "kept": kept,
        "overlay": "sleeve_parity",
        "decision": "kept" if kept else "rejected",
        "decision_note": _note(result, kept, last_pick, refresh, extra),
        "data": {
            "lookbacks": list(LOOKBACKS),
            "shrinks": list(SHRINKS),
            "live_cell": OFF_NAME,
            "price_sample_end": sample_end,
            "spy_close_end": str(listed["SPY"].index[-1].date()),
            "expected_close": EXPECTED_CLOSE,
            "research_day": RESEARCH_DAY,
            "coverage": coverage,
            "weight_stats": weight_stats,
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
    diagnostics = signal.get("diagnostics") or {}
    close_px = float(diagnostics["reference_close"])
    sma = float(diagnostics["sma"])
    level_sentence = (
        f" SPY close {close_px:.4f} versus the 200-day average {sma:.4f} "
        f"({close_px / sma - 1.0:+.2%} versus the average), {_price_place(close_px, sma)}."
    )
    entry["decision_note"] = (
        entry["decision_note"] + level_sentence + " " + hold._signal_sentence(previous_signal, signal)
    )
    entry["signal"] = {
        "date": signal.get("date"),
        "signal_date": signal.get("signal_date"),
        "weights": signal.get("weights"),
        "trend_on": diagnostics.get("trend_on"),
        "dip_on": diagnostics.get("dip_on"),
        "dip_rule": diagnostics.get("dip_rule"),
        "parity_rule": diagnostics.get("parity_rule"),
        "parity_on": diagnostics.get("parity_on"),
        "reference_close": diagnostics.get("reference_close"),
        "sma": diagnostics.get("sma"),
        "rebalance_mix": signal.get("rebalance_mix"),
        "trade_reason": signal.get("trade_reason"),
    }
    hedge._write_outputs(entry)
    again_weight, again_info = kept_sleeve_parity(
        HERE / "iterations.json", bundle["spy_close"], as_of=bundle["spy_close"].index[-1],
    )
    if kept and last_pick != OFF_NAME:
        if again_info is None or again_weight is None:
            raise RuntimeError("a kept sleeve-parity rule did not reload")
        if again_info["parity_rule"] != last_pick:
            raise RuntimeError("a kept sleeve-parity rule reloaded a different cell")
        published_sleeve = float((signal.get("diagnostics") or {}).get("sleeve_weight"))
        reloaded = float(again_weight.iloc[-1])
        trend_on = bool(diagnostics.get("trend_on"))
        if trend_on and abs(published_sleeve - reloaded) > 1e-6:
            raise RuntimeError("the published sleeve weight does not match the reloaded parity weight")
        if not trend_on and abs(published_sleeve - 0.5) > 1e-6:
            raise RuntimeError("an off-trend kept parity rule published a weight other than one half")
    elif again_weight is not None or again_info is not None:
        raise RuntimeError("a rejected or live-cell parity rule reloaded as if it were part of the book")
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
                "mean_upro_weight": row["mean_upro_weight"],
            }
            for row in variants
        ],
        "signal": entry["signal"],
        "extra": extra,
        "price_note": price_note,
    }, indent=2, default=float))


if __name__ == "__main__":
    main()
