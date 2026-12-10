#!/usr/bin/env python3
"""One walk-forward test: delay the UPRO sleeve's exit, not its re-entry.

The counts and the keep rule are fixed in ``quantforge.strategies.exitconfirm``
and ``quantforge.eval.materiality``. Do not add a cell after seeing this sample.

The immediate exit is the current book and is not a new trial.

Run from the repo root:

    python studies/spy_upro_trend/exit_confirm.py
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
from quantforge.eval.ledger import TrialLedger
from quantforge.eval.materiality import adjacent_cells, evaluate_materiality
from quantforge.eval.metrics import summarize
from quantforge.eval.sharpe import deflated_sharpe, probabilistic_sharpe
from quantforge.strategies.exitconfirm import (
    AXIS,
    BAND,
    CONFIRMS,
    LIVE_CONFIRM,
    OFF_NAME,
    WINDOW,
    cells,
    exit_pending,
    exit_trend_state,
    kept_exit_confirm,
    variant_name,
)
from quantforge.strategies.trend import trend_state

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEDGER_PATH = ROOT / "studies" / "trial_ledger.json"
PRIOR_ID = "2026-12-09-dip-depth"
STUDY = "spy_upro_trend"
FAMILY = "exit_confirm"
RESEARCH_DAY = "2026-12-10"
EXPECTED_CLOSE = "2026-12-10"
PRIOR_CLOSE = "2026-12-09"

HYPOTHESIS = (
    "The live book's off-trend sleeve sits in T-bills. Parking that sleeve in "
    "intermediate Treasuries only while IEF's own trend is on is already in the "
    "ledger. The 2026-11-06 sleeve-cash test held GLD, IEF, or TLT in the "
    "off-trend sleeve when that asset's 100- or 200-day filter was on, and "
    "T-bills otherwise. The four IEF cells are sdiv_ief_w100_b0, "
    "sdiv_ief_w100_b2, sdiv_ief_w200_b0, and sdiv_ief_w200_b2. The walk-forward "
    "never selected an IEF cell, the stitch was rejected, and those trials are "
    "not rerun. The 2026-10-30 idle test moved the whole book, not only the "
    "sleeve, and the 2026-11-28 always-on GLD/IEF/DBC sleeve is a different "
    "rule. Both are already counted. The fallback is exit confirmation. The "
    "2026-10-31 test already required N consecutive closes beyond the 200-day "
    "band before either transition, including N closes below the exit band, at "
    "bands of 0.5%, 1%, 2%, and 3% and counts of 1 through 5. The 2026-11-17 "
    "test then delayed only the re-entry and left the exit immediate. Neither "
    "rule is an exit-only confirmation: the first delays the entry as well as "
    "the exit, and the second does not delay the exit at all. This test does "
    "not rescore them. The sleeve still turns on at the first close above 1.02 "
    "times the 200-day average. It turns off only after N consecutive closes "
    "below 0.98 times that average. A close that is not below the lower band "
    "resets the exit count, and the sleeve stays in UPRO until the count is "
    "met. N of 1 is the live filter, already counted, and is the walk-forward's "
    "option to keep the current book. Its name sorts first, so a tie keeps it. "
    "The new trials are N of 2, 3, 4, and 5, fixed before this sample is scored. "
    "The band stays 2%. The SPY core, the three-down-close dip, and the "
    "quarterly mix are unchanged. Fills stay next-open with 5 bp one-way costs. "
    "Cash pays no spread. The study counts, on the live filter and before any "
    "new cell is scored, how often the sleeve exits and how many of those exits "
    "stay below the lower band long enough for each longer count. The stitched "
    "path is kept only when it clears the materiality bar."
)


def _load(name: str):
    path = HERE / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_for_exit"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cell_params(confirms: int) -> dict:
    return {
        "base": "dip_3_down_closes",
        "confirms": int(confirms),
        "entry": "immediate_above_upper_band",
        "exit": "consecutive_closes_below_lower_band",
        "window": WINDOW,
        "band": BAND,
        "apply": "next_open",
        "action": "delay_sleeve_exit",
        "core_weight": 0.5,
        "sleeve_weight": 0.5,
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
        "The depth-sized dip tested that day was rejected."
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
            "The stitched exit confirmation clears the materiality bar. "
            "It becomes the live trend filter."
        )
    else:
        ending = (
            "The stitched exit confirmation does not clear the materiality bar. "
            "The live book stays the plain trend core."
        )
    return f"{stats} {ending}"


def _changes(series: pd.Series) -> int:
    flags = series.astype(bool)
    if len(flags) < 2:
        return 0
    return int(flags.ne(flags.shift(1)).iloc[1:].sum())


def _measure_exits(close: pd.Series, trend: pd.Series, oos_index: pd.Index) -> dict:
    """How the live sleeve exits. No new cell is scored."""
    series = close.astype(float).sort_index()
    average = series.rolling(WINDOW, min_periods=WINDOW).mean()
    lower = (series < average * (1.0 - BAND)).fillna(False)
    state = trend.reindex(series.index).fillna(False).astype(bool)
    oos = pd.DatetimeIndex(oos_index)
    turned_off = state.shift(1).eq(True) & ~state
    exit_dates = turned_off.loc[turned_off].index.intersection(oos)
    streaks = []
    for ts in exit_dates:
        loc = series.index.get_loc(ts)
        if not isinstance(loc, (int, np.integer)):
            raise RuntimeError("duplicate SPY session in the exit count")
        length = 0
        j = int(loc)
        while j < len(series) and bool(lower.iloc[j]):
            length += 1
            j += 1
        streaks.append(length)
    shares = {}
    for count in CONFIRMS:
        if streaks:
            shares[variant_name(count)] = sum(length >= count for length in streaks) / len(streaks)
        else:
            shares[variant_name(count)] = None
    return {
        "oos_sessions": int(len(oos)),
        "exits": int(len(streaks)),
        "median_run_below_band": None if not streaks else float(np.median(streaks)),
        "share_reaching_count": shares,
    }


def _measured_paragraph(stats: dict) -> str:
    shares = stats["share_reaching_count"]
    bits = ", ".join(
        f"{name} {share:.1%}" if share is not None else f"{name} n/a"
        for name, share in shares.items()
    )
    median = stats["median_run_below_band"]
    median_text = "n/a" if median is None else f"{median:.1f}"
    return (
        "Measured on the live 2% filter before any new cell was scored. "
        f"Of {stats['oos_sessions']} out-of-sample sessions, the sleeve exited "
        f"{stats['exits']} times. The median run of closes below the lower band, "
        f"starting at that exit, was {median_text} sessions. The share of those "
        f"exits whose run still reaches each count was {bits}."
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
        " Thursday 2026-12-10 is an NYSE session."
        " The previous published close in the prior write-up was Wednesday 2026-12-09."
    )
    if found == EXPECTED_CLOSE:
        return session + f" The {EXPECTED_CLOSE} close is published."
    if found > EXPECTED_CLOSE:
        return (
            session
            + f" The {found} close is later than the Thursday {EXPECTED_CLOSE} close "
            + f"this iteration expected. The {found} close is published."
        )
    return (
        session
        + f" The Thursday {EXPECTED_CLOSE} close is not in the refreshed SPY series. "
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


def main() -> None:
    expected = [2, 3, 4, 5]
    if cells() != expected:
        raise RuntimeError("the exit-confirmation grid changed after it was fixed")
    if list(CONFIRMS) != expected or list(AXIS) != [1, 2, 3, 4, 5]:
        raise RuntimeError("the exit-confirmation counts changed after they were fixed")
    if WINDOW != 200 or abs(BAND - 0.02) > 1e-12:
        raise RuntimeError("the exit-confirmation window or band changed after it was fixed")
    symbols = ["SPY", "SSO", "UPRO", "^IRX", "^VIX", "^VIX3M", "GLD", "IEF", "TLT", "DBC"]
    refresh_frames = load_bars(YahooSource(), symbols, start="1990-01-01", refresh=True)
    listed = {symbol: refresh_frames[symbol]["close"].dropna() for symbol in symbols}
    last_close = listed["SPY"].index[-1]
    if last_close.date().isoformat() < PRIOR_CLOSE:
        raise RuntimeError(
            f"SPY ends {last_close.date()} and the prior write-up already had the {PRIOR_CLOSE} close"
        )
    iteration_date = RESEARCH_DAY
    iteration_id = f"{iteration_date}-exit-confirm"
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
    live = trend_state(bundle["spy_close"], WINDOW, BAND, "daily")
    cached = bundle["trends"][(WINDOW, BAND, "daily")]
    if not live.equals(cached):
        raise RuntimeError("the prepared 200-day 2% state does not match trend_state")
    immediate = exit_trend_state(bundle["spy_close"], WINDOW, BAND, LIVE_CONFIRM)
    if not immediate.equals(live):
        raise RuntimeError("a one-close exit does not match the live filter")
    if bundle["spy_close"].index[-1] != listed["SPY"].index[-1]:
        raise RuntimeError("the prepared SPY sample does not end on the refreshed close")

    sso = synth[2]
    upro = synth[3]
    baseline, base_turn = hedge._simulate(study, bundle, live, sample_index, sso, upro)
    identity, _identity_turn = hedge._simulate(study, bundle, immediate, sample_index, sso, upro)
    gap = float((identity - baseline).abs().max())
    if gap > 1e-8:
        raise RuntimeError(f"a one-close exit does not reproduce the trend core (max abs return gap {gap})")
    decisions = study._year_starts(sample_index, study.WF_FIRST_YEAR)
    oos_index = sample_index[sample_index >= decisions[0]]
    measured = _measure_exits(bundle["spy_close"], live, oos_index)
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
    states = {OFF_NAME: live.astype(float)}
    pendings = {}
    widest = 0.0
    for count in cells():
        name = variant_name(count)
        state = exit_trend_state(bundle["spy_close"], WINDOW, BAND, count)
        returns, traded = hedge._simulate(study, bundle, state, sample_index, sso, upro)
        widest = max(widest, float((returns - baseline).abs().max()))
        paths[name] = returns
        turns[name] = traded
        states[name] = state.astype(float)
        pendings[name] = exit_pending(bundle["spy_close"], WINDOW, BAND, count)
    if widest <= 1e-12:
        raise RuntimeError("every exit confirmation reproduced the current book")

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
    stitched_turn = pd.Series(0.0, index=walk.returns.index)
    stitched_state = pd.Series(0.0, index=walk.returns.index)
    items = list(walk.picks.items())
    for i, (label, name) in enumerate(items):
        decision = pd.Timestamp(label)
        nxt = pd.Timestamp(items[i + 1][0]) if i + 1 < len(items) else None
        if nxt is None:
            mask = walk.returns.index >= decision
        else:
            mask = (walk.returns.index >= decision) & (walk.returns.index < nxt)
        stitched_turn.loc[mask] = turns[name].reindex(walk.returns.index).fillna(0.0).loc[mask]
        stitched_state.loc[mask] = states[name].reindex(walk.returns.index).fillna(0.0).loc[mask]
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

    live_oos = states[OFF_NAME].reindex(walk.returns.index).fillna(0.0)
    differ = {}
    for count in cells():
        name = variant_name(count)
        frozen = states[name].reindex(walk.returns.index).fillna(0.0)
        differ[name] = {
            "confirms": int(count),
            "oos_sessions_differ": int(frozen.ne(live_oos).sum()),
            "oos_sessions_on_while_live_off": int(((frozen > 0.5) & (live_oos < 0.5)).sum()),
            "oos_sessions_off_while_live_on": int(((frozen < 0.5) & (live_oos > 0.5)).sum()),
        }
    at_close = {}
    for count in cells():
        name = variant_name(count)
        at_close[name] = {
            "confirms": int(count),
            "on": bool(states[name].iloc[-1]),
            "pending": int(pendings[name].iloc[-1]),
        }
    extra = (
        f"Out-of-sample turnover per year {base_oos_summary['turnover_per_year']:.2f} -> "
        f"{cand_oos_summary['turnover_per_year']:.2f}. "
        f"Trend-state changes on that window {_changes(live_oos)} -> {_changes(stitched_state)}. "
        f"A one-close exit matches the trend core (max abs return gap {gap:.3e}). "
        f"Sessions where a frozen count differs from the live filter: {differ}. "
        f"Frozen rule at the {bundle['spy_close'].index[-1].date()} close: {at_close}. "
        f"{measured_text}"
    )

    spy_r = study._window(bundle["spy_close"].pct_change(), sample_index)
    ledger = TrialLedger(LEDGER_PATH)
    sample_end = str(sample_index[-1].date())
    full = {}
    ordered = [(LIVE_CONFIRM, OFF_NAME)] + [(count, variant_name(count)) for count in cells()]
    for count, name in ordered:
        full[name] = summarize(
            paths[name], rf=rf.reindex(paths[name].index), benchmark=spy_r.reindex(paths[name].index),
            turnover=turns[name],
        )
        if name == OFF_NAME:
            continue
        ledger.record(
            study=STUDY, family=FAMILY, name=name, params=_cell_params(count),
            sample_start=study.SAMPLE_START, sample_end=sample_end,
            metrics=full[name], counts_for_deflation=True,
        )
    n_trials = ledger.n_trials()
    dispersion = ledger.sharpe_dispersion()
    for count, name in ordered:
        if name == OFF_NAME:
            continue
        scored = dict(full[name])
        window_rf = rf.reindex(paths[name].index)
        scored["psr"] = probabilistic_sharpe(paths[name], rf=window_rf)
        scored["dsr"] = deflated_sharpe(paths[name], n_trials, dispersion, rf=window_rf)
        full[name] = scored
        ledger.record(
            study=STUDY, family=FAMILY, name=name, params=_cell_params(count),
            sample_start=study.SAMPLE_START, sample_end=sample_end,
            metrics=scored, counts_for_deflation=True,
        )

    by_name = {variant_name(count): count for count in cells()}
    last_pick = list(walk.picks.values())[-1]
    if last_pick == OFF_NAME:
        cell_path = None
        neighbor_paths = None
    else:
        cell_path = paths[last_pick]
        count = by_name[last_pick]
        neighbor_paths = {}
        for neighbor in adjacent_cells((count,), [list(AXIS)]):
            neighbor_count = neighbor[0]
            if neighbor_count == LIVE_CONFIRM:
                neighbor_paths[OFF_NAME] = paths[OFF_NAME]
            else:
                neighbor_paths[variant_name(neighbor_count)] = paths[variant_name(neighbor_count)]
    result = evaluate_materiality(
        walk.returns, current_oos, neighbor_paths, cell_path,
        n_trials, dispersion, rf=rf,
    )
    if abs(float(result["oos"]["current"]["cagr"]) - float(lead_oos["cagr"])) > 1e-12:
        raise RuntimeError("the scored lead book does not match the pre-judgment lead numbers")
    kept = bool(result["pass"])
    ledger.record(
        study=STUDY, family="audit", name="exit_confirm_walk_forward",
        params={
            "bar": "materiality_v1",
            "confirms": list(CONFIRMS),
            "live_cell": OFF_NAME,
            "live_cell_counts": False,
            "entry": "immediate_above_upper_band",
            "exit": "consecutive_closes_below_lower_band",
            "score": "trailing_excess_sharpe",
            "first_year": study.WF_FIRST_YEAR,
            "min_obs": study.MIN_OBS,
            "last_pick": last_pick,
            "skipped_because_already_tested": [
                "sleeve_cash IEF uptrend parking (sdiv_ief_w100_b0, sdiv_ief_w100_b2, sdiv_ief_w200_b0, sdiv_ief_w200_b2)",
                "trend_confirm two-sided N-day band confirmation",
                "reentry_confirm entry-only delay",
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
    for count, name in ordered:
        row = full[name]
        variants.append({
            "name": name,
            "counts_for_deflation": name != OFF_NAME,
            "confirms": int(count),
            "cagr": row.get("cagr"),
            "sharpe": row.get("sharpe"),
            "max_drawdown": row.get("max_drawdown"),
            "turnover_per_year": row.get("turnover_per_year"),
            "dsr": row.get("dsr"),
            "years_selected": year_counts.get(name, 0),
            "note": "The current book. Immediate exit. Already counted." if name == OFF_NAME else None,
        })

    previous_signal = _committed_signal()
    refresh = _lead_refresh(result["oos"]["current"], baseline.reindex(walk.returns.index), rf)
    refresh["note"] = price_note + " " + refresh["note"]
    entry = {
        "id": iteration_id,
        "date": iteration_date,
        "title": "Exit confirmation on the UPRO sleeve",
        "hypothesis": HYPOTHESIS + "\n\n" + measured_text,
        "status": "tested",
        "kept": kept,
        "overlay": "exit_confirm",
        "decision": "kept" if kept else "rejected",
        "decision_note": _note(result, kept, last_pick, refresh, extra),
        "data": {
            "confirms": list(CONFIRMS),
            "live_cell": OFF_NAME,
            "entry": "immediate_above_upper_band",
            "exit": "consecutive_closes_below_lower_band",
            "why_not_ief": (
                "The off-trend sleeve already parks in IEF when IEF's own 100- or 200-day "
                "filter is on. Those four sleeve-cash trials were rejected on 2026-11-06."
            ),
            "why_not_two_sided": (
                "N-day confirmation of both sides of the band was rejected on 2026-10-31. "
                "An entry-only delay was rejected on 2026-11-17. This grid changes only the exit."
            ),
            "price_sample_end": sample_end,
            "spy_close_end": str(listed["SPY"].index[-1].date()),
            "coverage": coverage,
            "live_exits": measured,
            "sessions_differing_from_live": differ,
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
        "exit_rule": diagnostics.get("exit_rule"),
        "exit_confirms": diagnostics.get("exit_confirms"),
        "rebalance_mix": signal.get("rebalance_mix"),
        "trade_reason": signal.get("trade_reason"),
    }
    hedge._write_outputs(entry)
    again_state, again_info = kept_exit_confirm(
        HERE / "iterations.json", bundle["spy_close"], as_of=bundle["spy_close"].index[-1],
    )
    if kept and last_pick != OFF_NAME:
        if again_info is None or again_state is None:
            raise RuntimeError("a kept exit confirmation did not reload")
        if again_info["exit_rule"] != last_pick:
            raise RuntimeError("a kept exit confirmation reloaded a different count")
        if bool(signal.get("diagnostics", {}).get("trend_on")) != bool(again_state.iloc[-1]):
            raise RuntimeError("the published trend state does not match the reloaded exit rule")
    elif again_state is not None or again_info is not None:
        raise RuntimeError("a rejected exit confirmation reloaded as if it were kept")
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
