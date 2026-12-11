#!/usr/bin/env python3
"""One walk-forward test: step the UPRO sleeve down to SSO, then SPY, on realized vol.

The lookbacks, the thresholds, and the keep rule are fixed in
``quantforge.strategies.volstep`` and ``quantforge.eval.materiality``. Do not
add a cell after seeing this sample.

The current book, which keeps the sleeve in UPRO while the 200-day band is on,
is not a new trial.

Run from the repo root:

    python studies/spy_upro_trend/vol_step.py
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.calendar import next_nyse_session
from quantforge.data import YahooSource, load_bars
from quantforge.engine.backtest import run_vol_step
from quantforge.eval.ledger import TrialLedger
from quantforge.eval.materiality import adjacent_cells, evaluate_materiality
from quantforge.eval.metrics import summarize
from quantforge.eval.sharpe import deflated_sharpe, probabilistic_sharpe
from quantforge.strategies.dipbuy import dip_active
from quantforge.strategies.trend import trend_state
from quantforge.strategies.volstep import (
    LOOKBACKS,
    OFF_NAME,
    RUNGS,
    cells,
    kept_vol_step,
    realized_vol,
    sleeve_vehicle,
    variant_name,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEDGER_PATH = ROOT / "studies" / "trial_ledger.json"
PRIOR_ID = "2026-12-10-exit-confirm"
STUDY = "spy_upro_trend"
FAMILY = "vol_step"
RESEARCH_DAY = "2026-12-11"
EXPECTED_CLOSE = "2026-12-11"
PRIOR_CLOSE = "2026-12-10"

HYPOTHESIS = (
    "The live book's out-of-sample max drawdown is still about -46.8% because "
    "the 3x sleeve stays invested until SPY closes through the lower side of "
    "its 200-day band. Realized-vol targeting of that sleeve is already in the "
    "ledger in two forms, and neither is rerun. The 2026-10-26 vol_sleeve "
    "family scales the UPRO budget by trailing SPY volatility and parks the "
    "residual in T-bills. The walk-forward stitch was rejected. The 2026-11-09 "
    "vol_gear family sets leverage to clip(target_vol / realized_vol, 1, 3) "
    "and holds that leverage as a blend of SPY and UPRO. It never holds SSO. "
    "Its lookbacks are 21, 63, and 126 and its targets are 36%, 48%, and 60%. "
    "That stitch was rejected too. Those trials are not a discrete three-rung "
    "ladder and they are not this grid. Cheng and Madhavan (2009) show that a "
    "daily-reset fund's variance drag is L(L-1)/2 times the variance of the "
    "underlying, so the drag rises with the square of volatility and much "
    "faster at 3x than at 2x. This test keeps the sleeve in equities, which is "
    "the residual the cash scale gave up, and it holds one listed fund at a "
    "time. While the 200-day 2% band is on, trailing realized volatility below "
    "the first threshold leaves the sleeve in UPRO, volatility from that "
    "threshold up to but not including the second holds SSO, and volatility at "
    "or above the second holds SPY. Realized volatility is the sample standard "
    "deviation of SPY close-to-close simple returns over the lookback, "
    "annualized with sqrt(252), known at the close and filled at the next "
    "open. A missing window, or a non-positive volatility, stays in UPRO. The "
    "rule is memoryless. Lookbacks are 10, 20, and 40 sessions. The 20-session "
    "window is the precommitted center. Rung pairs, as the SSO threshold and "
    "the SPY threshold, are 12%/20%, 16%/24%, and 20%/32%. The grid was fixed "
    "before this sample was scored. The floor is a full step, not a partial "
    "weight, and that is not searched. The core, the three-down dip, and the "
    "quarterly mix are unchanged. The sleeve's SPY or SSO stake is not dipped. "
    "While the band is off the sleeve is already in T-bills and the label is "
    "ignored. Cash pays no spread. SPY, SSO, and UPRO pay 5 bps one-way. The "
    "plain book is already counted. Its name sorts first, so a tie keeps it. "
    "One step on the lookback axis or on the ordered rung pair is a neighbor. "
    "The stitched path is kept only when it clears the materiality bar."
)


def _load(name: str):
    path = HERE / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_for_vol_step"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cell_params(lookback: int, sso_at: float, spy_at: float) -> dict:
    return {
        "base": "dip_3_down_closes",
        "lookback": int(lookback),
        "sso_at": float(sso_at),
        "spy_at": float(spy_at),
        "vehicles": ["UPRO", "SSO", "SPY"],
        "residual": "listed_fund",
        "memory": "none",
        "applies_to": "sleeve_only_when_trend_on",
        "core_unchanged": True,
        "dip_rule": "3_down_closes",
        "trend": "sma200_band2_daily",
        "rebalance": "quarterly",
        "cost_one_way": 0.0005,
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
        "The exit confirmation tested that day was rejected."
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
            "The stitched realized-vol step clears the materiality bar. "
            "It becomes the live sleeve rule."
        )
    else:
        ending = (
            "The stitched realized-vol step does not clear the materiality bar. "
            "The live book stays the plain trend core."
        )
    return f"{stats} {ending}"


def _variance_drag(vol: float, leverage: int) -> float:
    return float(leverage) * (float(leverage) - 1.0) / 2.0 * float(vol) * float(vol)


def _drag_sentence() -> str:
    bits = []
    for sso_at, spy_at in RUNGS:
        bits.append(
            f"{sso_at:.0%}/{spy_at:.0%} drags "
            f"3x {_variance_drag(sso_at, 3):.2%} and 2x {_variance_drag(sso_at, 2):.2%} at the SSO step, "
            f"3x {_variance_drag(spy_at, 3):.2%} and 2x {_variance_drag(spy_at, 2):.2%} at the SPY step"
        )
    return (
        "Variance drag L(L-1)/2 * vol^2 at the precommitted thresholds, computed before "
        f"any cell was scored: {'; '.join(bits)}."
    )


def _measure(close: pd.Series, trend: pd.Series, oos_index: pd.Index) -> dict:
    """How often each precommitted rung would bind. No cell is scored."""
    on = trend.reindex(oos_index).fillna(False).astype(bool)
    vol20 = realized_vol(close, 20).reindex(oos_index)
    on_vol = vol20[on].dropna()
    counted = {}
    for lookback, sso_at, spy_at in cells():
        held = sleeve_vehicle(close, lookback, sso_at, spy_at).reindex(oos_index)[on]
        counted[variant_name(lookback, sso_at, spy_at)] = {
            "lookback": int(lookback),
            "sso_at": float(sso_at),
            "spy_at": float(spy_at),
            "oos_sessions_trend_on": int(on.sum()),
            "oos_sessions_upro": int((held == "UPRO").sum()),
            "oos_sessions_sso": int((held == "SSO").sum()),
            "oos_sessions_spy": int((held == "SPY").sum()),
        }
    return {
        "oos_sessions": int(len(oos_index)),
        "oos_trend_on": int(on.sum()),
        "vol20_obs": int(len(on_vol)),
        "vol20_median": None if on_vol.empty else float(on_vol.median()),
        "vol20_p90": None if on_vol.empty else float(on_vol.quantile(0.90)),
        "cells": counted,
    }


def _measured_paragraph(stats: dict) -> str:
    median = stats["vol20_median"]
    p90 = stats["vol20_p90"]
    median_text = "n/a" if median is None else f"{median:.2%}"
    p90_text = "n/a" if p90 is None else f"{p90:.2%}"
    bits = []
    for name, row in stats["cells"].items():
        bits.append(
            f"{name} SSO {row['oos_sessions_sso']} SPY {row['oos_sessions_spy']}"
        )
    return (
        "Measured on the live 2% filter before any new cell was scored. "
        f"Of {stats['oos_sessions']} out-of-sample sessions, the sleeve was on for "
        f"{stats['oos_trend_on']}. On those sessions the 20-day realized vol, where "
        f"the window exists ({stats['vol20_obs']} sessions), had median {median_text} "
        f"and 90th percentile {p90_text}. Sessions each frozen ladder would have held "
        f"SSO or SPY while that sleeve was on: {', '.join(bits)}. {_drag_sentence()}"
    )


def _calendar_note(end: pd.Timestamp) -> str:
    nxt = next_nyse_session(end)
    return (
        f" That is the {end.day_name()} {end.date()} close. "
        f"The next NYSE session is {nxt.date()}."
    )


def _published_note(last_close: pd.Timestamp) -> str:
    found = last_close.date().isoformat()
    session = (
        " Friday 2026-12-11 is an NYSE session."
        " The previous published close in the prior write-up was Thursday 2026-12-10."
    )
    if found == EXPECTED_CLOSE:
        return session + f" The {EXPECTED_CLOSE} close is published."
    if found > EXPECTED_CLOSE:
        return (
            session
            + f" The {found} close is later than the Friday {EXPECTED_CLOSE} close "
            + f"this iteration expected. The {found} close is published."
        )
    return (
        session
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


def _simulate(study, bundle, trend, vehicle, index, sso, upro):
    dip = dip_active(bundle["spy_close"], "3_down_closes").reindex(bundle["cal"]).fillna(False)
    aligned = vehicle.reindex(bundle["cal"])
    if aligned.isna().any():
        raise RuntimeError("the sleeve vehicle is missing sessions")
    result = run_vol_step(
        bundle["spy_open"], bundle["spy_close"],
        sso["open"], sso["close"], upro["open"], upro["close"],
        trend, aligned.astype(str), dip, bundle["masks"]["quarterly"],
        0.5, 0.5, bundle["rf"],
        spy_cost=study.BASE_COST, sso_cost=study.BASE_COST, upro_cost=study.BASE_COST,
    )
    returns = study._window(result.returns, index)
    turnover = result.turnover.reindex(index).fillna(0.0)
    return returns, turnover


def _stitch(series_by_name: dict[str, pd.Series], picks: dict, index: pd.Index) -> pd.Series:
    pieces = []
    items = list(picks.items())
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
    return stitched.reindex(index)


def main() -> None:
    expected = [
        (10, 0.12, 0.20), (10, 0.16, 0.24), (10, 0.20, 0.32),
        (20, 0.12, 0.20), (20, 0.16, 0.24), (20, 0.20, 0.32),
        (40, 0.12, 0.20), (40, 0.16, 0.24), (40, 0.20, 0.32),
    ]
    if cells() != expected:
        raise RuntimeError("the vol-step grid changed after it was fixed")
    if list(LOOKBACKS) != [10, 20, 40] or list(RUNGS) != [(0.12, 0.20), (0.16, 0.24), (0.20, 0.32)]:
        raise RuntimeError("the vol-step axes changed after they were fixed")
    symbols = ["SPY", "SSO", "UPRO", "^IRX", "^VIX", "^VIX3M", "GLD", "IEF", "TLT", "DBC"]
    refresh_frames = load_bars(YahooSource(), symbols, start="1990-01-01", refresh=True)
    listed = {symbol: refresh_frames[symbol]["close"].dropna() for symbol in symbols}
    last_close = listed["SPY"].index[-1]
    if last_close.date().isoformat() < PRIOR_CLOSE:
        raise RuntimeError(
            f"SPY ends {last_close.date()} and the prior write-up already had the {PRIOR_CLOSE} close"
        )
    iteration_date = RESEARCH_DAY
    iteration_id = f"{iteration_date}-vol-step"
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
    live = trend_state(bundle["spy_close"], 200, 0.02, "daily")
    cached = bundle["trends"][(200, 0.02, "daily")]
    if not live.equals(cached):
        raise RuntimeError("the prepared 200-day 2% state does not match trend_state")
    if bundle["spy_close"].index[-1] != listed["SPY"].index[-1]:
        raise RuntimeError("the prepared SPY sample does not end on the refreshed close")

    sso = synth[2]
    upro = synth[3]
    baseline, base_turn = hedge._simulate(study, bundle, live, sample_index, sso, upro)
    upro_labels = pd.Series("UPRO", index=bundle["cal"])
    identity, _identity_turn = _simulate(study, bundle, live, upro_labels, sample_index, sso, upro)
    gap = float((identity - baseline).abs().max())
    if gap > 1e-8:
        raise RuntimeError(f"an all-UPRO sleeve does not reproduce the trend core (max abs return gap {gap})")
    decisions = study._year_starts(sample_index, study.WF_FIRST_YEAR)
    oos_index = sample_index[sample_index >= decisions[0]]
    measured = _measure(bundle["spy_close"], live, oos_index)
    measured_text = _measured_paragraph(measured)
    pre_lead = summarize(baseline.reindex(oos_index), rf=bundle["rf"].reindex(oos_index))
    print(json.dumps({
        "lead_oos_before_variants": {
            "cagr": pre_lead["cagr"],
            "sharpe": pre_lead["sharpe"],
            "max_drawdown": pre_lead["max_drawdown"],
            "n_days": pre_lead["n_days"],
            "start": pre_lead["start"],
            "end": pre_lead["end"],
        },
        "measured_before_variants_scored": measured,
        "coverage": coverage,
        "price_note": price_note,
    }, default=float), flush=True)

    paths = {OFF_NAME: baseline}
    turns = {OFF_NAME: base_turn}
    vehicles = {OFF_NAME: pd.Series("UPRO", index=sample_index)}
    widest = 0.0
    for lookback, sso_at, spy_at in cells():
        name = variant_name(lookback, sso_at, spy_at)
        label = sleeve_vehicle(bundle["spy_close"], lookback, sso_at, spy_at)
        returns, traded = _simulate(study, bundle, live, label, sample_index, sso, upro)
        widest = max(widest, float((returns - baseline).abs().max()))
        paths[name] = returns
        turns[name] = traded
        vehicles[name] = label.reindex(sample_index).astype(str)
    if widest <= 1e-12:
        raise RuntimeError("every vol-step cell reproduced the current book")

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

    rf = bundle["rf"]
    base_oos_turn = base_turn.reindex(walk.returns.index).fillna(0.0)
    stitched_turn = _stitch(turns, walk.picks, walk.returns.index).fillna(0.0)
    stitched_vehicle = _stitch(vehicles, walk.picks, walk.returns.index)
    if stitched_vehicle.isna().any():
        raise RuntimeError("the stitched sleeve vehicle is missing sessions")
    base_oos_summary = summarize(current_oos, rf=rf.reindex(current_oos.index), turnover=base_oos_turn)
    cand_oos_summary = summarize(walk.returns, rf=rf.reindex(walk.returns.index), turnover=stitched_turn)
    lead_oos = summarize(current_oos, rf=rf.reindex(current_oos.index))
    lead_before = {
        "cagr": lead_oos["cagr"],
        "sharpe": lead_oos["sharpe"],
        "max_drawdown": lead_oos["max_drawdown"],
        "n_days": lead_oos["n_days"],
        "start": lead_oos["start"],
        "end": lead_oos["end"],
    }
    if abs(float(lead_before["cagr"]) - float(pre_lead["cagr"])) > 1e-12:
        raise RuntimeError("the walk-forward window does not match the pre-judgment lead book")

    trend_oos = live.reindex(walk.returns.index).fillna(False).astype(bool)
    stepped = trend_oos & stitched_vehicle.ne("UPRO")
    at_close = {}
    for lookback, sso_at, spy_at in cells():
        name = variant_name(lookback, sso_at, spy_at)
        vol_now = float(realized_vol(bundle["spy_close"], lookback).iloc[-1])
        at_close[name] = {
            "lookback": int(lookback),
            "sso_at": float(sso_at),
            "spy_at": float(spy_at),
            "realized_vol": None if not np.isfinite(vol_now) else vol_now,
            "vehicle": str(vehicles[name].iloc[-1]),
        }
    extra = (
        f"Out-of-sample turnover per year {base_oos_summary['turnover_per_year']:.2f} -> "
        f"{cand_oos_summary['turnover_per_year']:.2f}. "
        f"Out-of-sample sessions the live sleeve is on: {int(trend_oos.sum())}. "
        f"Stitched sessions in SSO or SPY while that sleeve is on: {int(stepped.sum())}. "
        f"An all-UPRO sleeve matches the trend core (max abs return gap {gap:.3e}). "
        f"Frozen ladder at the {bundle['spy_close'].index[-1].date()} close: {at_close}. "
        f"{measured_text}"
    )

    spy_r = study._window(bundle["spy_close"].pct_change(), sample_index)
    ledger = TrialLedger(LEDGER_PATH)
    sample_end = str(sample_index[-1].date())
    full = {}
    ordered = [(None, None, None, OFF_NAME)] + [
        (lookback, sso_at, spy_at, variant_name(lookback, sso_at, spy_at))
        for lookback, sso_at, spy_at in cells()
    ]
    for lookback, sso_at, spy_at, name in ordered:
        full[name] = summarize(
            paths[name], rf=rf.reindex(paths[name].index), benchmark=spy_r.reindex(paths[name].index),
            turnover=turns[name],
        )
        if name == OFF_NAME:
            continue
        ledger.record(
            study=STUDY, family=FAMILY, name=name, params=_cell_params(lookback, sso_at, spy_at),
            sample_start=study.SAMPLE_START, sample_end=sample_end,
            metrics=full[name], counts_for_deflation=True,
        )
    n_trials = ledger.n_trials()
    dispersion = ledger.sharpe_dispersion()
    for lookback, sso_at, spy_at, name in ordered:
        if name == OFF_NAME:
            continue
        scored = dict(full[name])
        window_rf = rf.reindex(paths[name].index)
        scored["psr"] = probabilistic_sharpe(paths[name], rf=window_rf)
        scored["dsr"] = deflated_sharpe(paths[name], n_trials, dispersion, rf=window_rf)
        full[name] = scored
        ledger.record(
            study=STUDY, family=FAMILY, name=name, params=_cell_params(lookback, sso_at, spy_at),
            sample_start=study.SAMPLE_START, sample_end=sample_end,
            metrics=scored, counts_for_deflation=True,
        )

    by_name = {
        variant_name(lookback, sso_at, spy_at): (lookback, sso_at, spy_at)
        for lookback, sso_at, spy_at in cells()
    }
    last_pick = list(walk.picks.values())[-1]
    if last_pick == OFF_NAME:
        cell_path = None
        neighbor_paths = None
    else:
        cell_path = paths[last_pick]
        lookback, sso_at, spy_at = by_name[last_pick]
        neighbor_paths = {}
        for neighbor_lookback, pair in adjacent_cells((lookback, (sso_at, spy_at)), [list(LOOKBACKS), list(RUNGS)]):
            neighbor_name = variant_name(neighbor_lookback, pair[0], pair[1])
            neighbor_paths[neighbor_name] = paths[neighbor_name]
    result = evaluate_materiality(
        walk.returns, current_oos, neighbor_paths, cell_path,
        n_trials, dispersion, rf=rf,
    )
    if abs(float(result["oos"]["current"]["cagr"]) - float(lead_oos["cagr"])) > 1e-12:
        raise RuntimeError("the scored lead book does not match the pre-judgment lead numbers")
    kept = bool(result["pass"])
    ledger.record(
        study=STUDY, family="audit", name="vol_step_walk_forward",
        params={
            "bar": "materiality_v1",
            "lookbacks": list(LOOKBACKS),
            "rungs": [list(pair) for pair in RUNGS],
            "live_cell": OFF_NAME,
            "live_cell_counts": False,
            "vehicles": ["UPRO", "SSO", "SPY"],
            "score": "trailing_excess_sharpe",
            "first_year": study.WF_FIRST_YEAR,
            "min_obs": study.MIN_OBS,
            "last_pick": last_pick,
            "skipped_because_already_tested": [
                "vol_sleeve scales the UPRO budget toward T-bills",
                "vol_gear blends SPY and UPRO continuously at lookbacks 21, 63, and 126",
            ],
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
    for lookback, sso_at, spy_at, name in ordered:
        row = full[name]
        variants.append({
            "name": name,
            "counts_for_deflation": name != OFF_NAME,
            "lookback": None if lookback is None else int(lookback),
            "sso_at": None if sso_at is None else float(sso_at),
            "spy_at": None if spy_at is None else float(spy_at),
            "cagr": row.get("cagr"),
            "sharpe": row.get("sharpe"),
            "max_drawdown": row.get("max_drawdown"),
            "turnover_per_year": row.get("turnover_per_year"),
            "dsr": row.get("dsr"),
            "years_selected": year_counts.get(name, 0),
            "note": "The current book. Sleeve stays in UPRO. Already counted." if name == OFF_NAME else None,
        })

    previous_signal = _committed_signal()
    refresh = _lead_refresh(result["oos"]["current"], baseline.reindex(walk.returns.index), rf)
    refresh["note"] = price_note + " " + refresh["note"]
    entry = {
        "id": iteration_id,
        "date": iteration_date,
        "title": "Realized-vol step from UPRO to SSO to SPY",
        "hypothesis": HYPOTHESIS + "\n\n" + measured_text,
        "status": "tested",
        "kept": kept,
        "overlay": "vol_step",
        "decision": "kept" if kept else "rejected",
        "decision_note": _note(result, kept, last_pick, refresh, extra),
        "data": {
            "lookbacks": list(LOOKBACKS),
            "rungs": [list(pair) for pair in RUNGS],
            "live_cell": OFF_NAME,
            "why_not_vol_sleeve": (
                "vol_sleeve scales the UPRO weight toward T-bills. That family was rejected "
                "on 2026-10-26. This ladder does not hold T-bills while the band is on."
            ),
            "why_not_vol_gear": (
                "vol_gear blends SPY and UPRO continuously. It never holds SSO, and its "
                "lookbacks and targets are a different grid. That family was rejected on 2026-11-09."
            ),
            "price_sample_end": sample_end,
            "spy_close_end": str(listed["SPY"].index[-1].date()),
            "coverage": coverage,
            "rungs_while_trend_on": measured,
            "rule_at_close": at_close,
            "lead_oos_before_judgment": lead_before,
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
    level_sentence += f" The live trend gate is {'on' if diagnostics.get('trend_on') else 'off'}."
    level_sentence += f" The live dip is {'on' if diagnostics.get('dip_on') else 'off'}."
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
        "reference_close": diagnostics.get("reference_close"),
        "sma": diagnostics.get("sma"),
        "exit_level": None if exit_level is None else float(exit_level),
        "entry_level": None if entry_level is None else float(entry_level),
        "rebalance_mix": signal.get("rebalance_mix"),
        "trade_reason": signal.get("trade_reason"),
    }
    hedge._write_outputs(entry)
    again_vehicle, again_info = kept_vol_step(
        HERE / "iterations.json", bundle["spy_close"], as_of=bundle["spy_close"].index[-1],
    )
    if kept and last_pick != OFF_NAME:
        if again_info is None or again_vehicle is None:
            raise RuntimeError("a kept vol step did not reload")
        if again_info["vol_step_rule"] != last_pick:
            raise RuntimeError("a kept vol step reloaded a different cell")
        published_vehicle = diagnostics.get("vol_step_applied")
        if diagnostics.get("trend_on") and published_vehicle != str(again_vehicle.iloc[-1]):
            raise RuntimeError("the published sleeve vehicle does not match the reloaded vol step")
    elif again_vehicle is not None or again_info is not None:
        raise RuntimeError("a rejected vol step reloaded as if it were kept")
    ledger.save()
    print(json.dumps({
        "decision": entry["decision"],
        "kept": kept,
        "iteration_id": iteration_id,
        "last_pick": last_pick,
        "n_trials": n_trials,
        "dispersion": dispersion,
        "lead_oos_before_judgment": lead_before,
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
        "price_note": price_note,
        "measured": measured,
    }, indent=2, default=float))


if __name__ == "__main__":
    main()
