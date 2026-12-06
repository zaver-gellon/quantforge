#!/usr/bin/env python3
"""One walk-forward test: rotate the leveraged sleeve between UPRO and TQQQ.

The lookbacks, the margins, and the keep rule are fixed in
``quantforge.strategies.relmom`` and ``quantforge.eval.materiality``.
Do not add a cell after seeing this sample.

The plain UPRO sleeve is the current book and is not a new trial.

Run from the repo root:

    python studies/spy_upro_trend/sleeve_rs.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.calendar import next_nyse_session
from quantforge.data import YahooSource, load_bars
from quantforge.engine.backtest import run_sleeve_rs
from quantforge.engine.leverage import LEVERAGED_ETFS, tracking_stats
from quantforge.eval.ledger import TrialLedger
from quantforge.eval.materiality import adjacent_cells, evaluate_materiality
from quantforge.eval.metrics import summarize
from quantforge.eval.sharpe import deflated_sharpe, probabilistic_sharpe
from quantforge.strategies.dipbuy import dip_active
from quantforge.strategies.relmom import (
    LOOKBACKS,
    MARGINS,
    NASDAQ_FUND,
    OFF_NAME,
    SPY_FUND,
    cells,
    kept_relmom,
    nasdaq_sleeve,
    parse_cell,
    relative_state,
    variant_name,
)
from quantforge.strategies.trend import trend_state

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEDGER_PATH = ROOT / "studies" / "trial_ledger.json"
PRIOR_ID = "2026-12-05-index-consensus"
STUDY = "spy_upro_trend"
FAMILY = "sleeve_rs"
RESEARCH_DAY = "2026-12-06"
EXPECTED_CLOSE = "2026-12-04"

HYPOTHESIS = (
    "The live sleeve is UPRO while SPY is inside its 200-day 2% band. "
    "Nasdaq-100's relative strength versus the S&P 500 persists for quarters "
    "at a time (Asness, Moskowitz, and Pedersen 2013; Faber 2010). The "
    "2026-11-13 rotation family is a separate weekly account that ranks UPRO "
    "or TQQQ against TMF and UGL and replaces the book. The qqq_trend trials "
    "replace SPY, SSO, and UPRO with QQQ, QLD, and TQQQ for the whole account. "
    "Neither one keeps this book's SPY trend gate, three-down dip, and "
    "quarterly mix, and then chooses only the leveraged sleeve between UPRO "
    "and a matched-leverage Nasdaq fund. The ledger has no such sleeve "
    "rotation, so this is the test. The score at the close is the trailing "
    "total return of a synthetic 3x Nasdaq-100 fund minus the trailing total "
    "return of a synthetic 3x S&P 500 fund. Lookbacks are 63, 126, and 252 "
    "sessions. The sleeve switches to the Nasdaq fund only when that gap "
    "exceeds a margin, and switches back to UPRO only when the gap is below "
    "the negative margin. Margins are 0, 5, and 10 percentage points. Inside "
    "the margin the previous fund is kept. Before either window exists the "
    "fund is UPRO. QLD is not a cell: a 2x sleeve would cut exposure on days "
    "the ranking still prefers the S&P fund, which is a leverage change "
    "rather than a relative-strength choice. Both funds are the repo's "
    "daily-reset model, expense ratio 0.91% for UPRO and 0.84% for TQQQ, "
    "financing 40 bps over the lagged T-bill, for the whole sample, including "
    "after the ETFs list, so the score and the holding do not change "
    "definition at inception. The listed TQQQ overlap is a check and is not "
    "a trial. The trend gate is unchanged, so a session with the band off "
    "holds T-bills in the sleeve either way. A switch while the band is on "
    "sells one fund and buys the other at the next open and pays 5 bps "
    "one-way on each leg. Cash pays no spread. The plain UPRO sleeve is "
    "already counted. Its name sorts first, so a tie keeps it. Both axes "
    "were fixed before this sample was scored. One step on one axis is a "
    "neighbor. The stitched path is kept only when it clears the materiality bar."
)


def _load(name: str):
    import importlib.util

    path = HERE / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_for_sleeve_rs"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cell_params(lookback: int, margin: float) -> dict:
    return {
        "base": "dip_3_down_closes",
        "replaces": "upro_when_the_sleeve_is_on",
        "spy_fund": SPY_FUND,
        "nasdaq_fund": NASDAQ_FUND,
        "leverage": 3,
        "lookback": int(lookback),
        "margin": float(margin),
        "upro_expense_ratio": float(LEVERAGED_ETFS["UPRO"]["expense_ratio"]),
        "tqqq_expense_ratio": float(LEVERAGED_ETFS["TQQQ"]["expense_ratio"]),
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
        "The multi-index consensus gate tested that day was rejected."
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
            "The stitched relative-strength sleeve clears the materiality bar. "
            "It becomes the live choice for the leveraged sleeve."
        )
    else:
        ending = (
            "The stitched relative-strength sleeve does not clear the materiality bar. "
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
        " Friday 2026-12-04 is an NYSE session."
        " Saturday 2026-12-05 and Sunday 2026-12-06 are not NYSE sessions."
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

    The raw trend signal has the weights. ``annotate_lead`` adds the levels,
    the strategy id, and the stored out-of-sample block. A rejected rule does
    not replace that stored block. ``positions.json`` is not written.
    """
    from quantforge.publish import annotate_lead, load_spec
    from quantforge.signals.emit import write_signal
    from quantforge.signals.schema import ALLOWED_TREND_TICKERS

    spec = load_spec(ROOT / "studies" / "faster" / "live.json")
    annotated = annotate_lead(signal, spec)
    allowed = set(ALLOWED_TREND_TICKERS)
    if "TQQQ" in (annotated.get("weights") or {}):
        allowed.add("TQQQ")
    write_signal(annotated, HERE / "signals.json", allowed_tickers=frozenset(allowed))
    write_signal(annotated, ROOT / "signals" / "trend-core.json", allowed_tickers=frozenset(allowed))
    return annotated


def _paths_for(study, bundle, trend, flag, index, sso, upro, tqqq):
    dip = dip_active(bundle["spy_close"], "3_down_closes").reindex(bundle["cal"]).fillna(False)
    result = run_sleeve_rs(
        bundle["spy_open"], bundle["spy_close"],
        sso["open"], sso["close"], upro["open"], upro["close"],
        tqqq["open"], tqqq["close"],
        trend, flag, dip, bundle["masks"]["quarterly"],
        0.5, 0.5, bundle["rf"],
        spy_cost=study.BASE_COST, sso_cost=study.BASE_COST,
        upro_cost=study.BASE_COST, tqqq_cost=study.BASE_COST,
    )
    returns = study._window(result.returns, index)
    turnover = result.turnover.reindex(index).fillna(0.0)
    return returns, turnover


def main() -> None:
    expected = [
        (63, 0.0), (63, 0.05), (63, 0.10),
        (126, 0.0), (126, 0.05), (126, 0.10),
        (252, 0.0), (252, 0.05), (252, 0.10),
    ]
    if cells() != expected:
        raise RuntimeError("the relative-strength grid changed after it was fixed")
    if list(LOOKBACKS) != [63, 126, 252] or list(MARGINS) != [0.0, 0.05, 0.10]:
        raise RuntimeError("the lookbacks or the margins changed after they were fixed")
    if SPY_FUND != "UPRO" or NASDAQ_FUND != "TQQQ":
        raise RuntimeError("the sleeve funds changed after they were fixed")
    symbols = [
        "SPY", "SSO", "UPRO", "^IRX", "^VIX", "^VIX3M",
        "GLD", "IEF", "TLT", "DBC", "QQQ", "TQQQ",
    ]
    refresh_frames = load_bars(YahooSource(), symbols, start="1990-01-01", refresh=True)
    listed = {symbol: refresh_frames[symbol]["close"].dropna() for symbol in symbols}
    last_close = listed["SPY"].index[-1]
    if last_close.date().isoformat() < EXPECTED_CLOSE:
        raise RuntimeError(
            f"SPY ends {last_close.date()} and this iteration needs the {EXPECTED_CLOSE} close"
        )
    if listed["QQQ"].index[-1] != last_close:
        raise RuntimeError(
            f"QQQ ends {listed['QQQ'].index[-1].date()} and SPY ends {last_close.date()}"
        )
    if listed["QQQ"].index[0] > pd.Timestamp("2000-01-01"):
        raise RuntimeError(f"QQQ starts {listed['QQQ'].index[0].date()}, after 2000-01-01")
    iteration_date = RESEARCH_DAY
    iteration_id = f"{iteration_date}-sleeve-rs"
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
        if trial.get("family") == FAMILY or str(trial.get("name", "")).startswith("zrs_")
    }
    if taken:
        raise RuntimeError(f"the relative-strength sleeve is already in the ledger: {sorted(taken)}")

    qqq = refresh_frames["QQQ"]
    scored, filled = nasdaq_sleeve(qqq["open"], qqq["close"], bundle["rf"], bundle["cal"])
    if scored.loc[: pd.Timestamp("2005-12-31")].dropna().shape[0] < 252:
        raise RuntimeError("synthetic TQQQ does not have a 252-session window before the walk-forward")
    overlap = tracking_stats(scored.dropna(), listed["TQQQ"])
    sso = synth[2]
    upro = synth[3]
    idle_flag = pd.Series(False, index=bundle["cal"])
    engine_base, _engine_turn = _paths_for(
        study, bundle, live, idle_flag, sample_index, sso, upro, filled,
    )
    baseline, base_turn = hedge._simulate(study, bundle, live, sample_index, sso, upro)
    gap = (engine_base - baseline).abs().max()
    if not np.isfinite(gap) or float(gap) > 1e-12:
        raise RuntimeError("an idle relative-strength flag does not reproduce the trend core")

    states = {}
    paths = {OFF_NAME: baseline}
    turns = {OFF_NAME: base_turn}
    for lookback, margin in cells():
        name = variant_name(lookback, margin)
        state = relative_state(upro["close"], scored, lookback, margin, bundle["cal"])
        if state.isna().any():
            raise RuntimeError(f"{name} is missing a fund choice")
        returns, traded = _paths_for(study, bundle, live, state, sample_index, sso, upro, filled)
        states[name] = state
        paths[name] = returns
        turns[name] = traded
    probe = paths[variant_name(63, 0.0)]
    if float((probe - baseline).abs().max()) <= 1e-12:
        raise RuntimeError("the 63-session rule with no margin never left UPRO")

    decisions = study._year_starts(sample_index, study.WF_FIRST_YEAR)
    oos_index = sample_index[sample_index >= decisions[0]]
    pre_lead = summarize(baseline.reindex(oos_index), rf=bundle["rf"].reindex(oos_index))
    print(json.dumps({
        "price_note": price_note,
        "tqqq_overlap": overlap,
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

    prev_live = live.shift(1).reindex(walk.returns.index).fillna(False).astype(bool)
    bound_stats = {}
    for lookback, margin in cells():
        name = variant_name(lookback, margin)
        prev = states[name].shift(1).reindex(walk.returns.index).fillna(False).astype(bool)
        bound_stats[name] = {
            "lookback": int(lookback),
            "margin": float(margin),
            "oos_sessions_tqqq": int((prev & prev_live).sum()),
            "oos_sessions_upro_while_live_on": int((~prev & prev_live).sum()),
            "oos_sessions_signal_while_live_off": int((prev & ~prev_live).sum()),
        }
    at_close = {
        variant_name(lookback, margin): bool(states[variant_name(lookback, margin)].iloc[-1])
        for lookback, margin in cells()
    }
    ready = scored.dropna()
    ready_on = None if ready.empty else str(ready.index[0].date())
    extra = (
        f"Out-of-sample turnover per year {base_oos_summary['turnover_per_year']:.2f} -> "
        f"{cand_oos_summary['turnover_per_year']:.2f}. "
        f"Out-of-sample sessions the live sleeve is on: {int(prev_live.sum())}. "
        f"Out-of-sample sessions a frozen rule would hold TQQQ while that sleeve is on: {bound_stats}. "
        f"Synthetic TQQQ close is first finite on {ready_on}. "
        f"Listed TQQQ overlap: {overlap}. "
        f"At the {last_close.date()} close the fund choice (True means TQQQ) is {at_close}. "
        f"The live trend gate is {'on' if bool(live.iloc[-1]) else 'off'}."
    )

    spy_r = study._window(bundle["spy_close"].pct_change(), sample_index)
    ledger = TrialLedger(LEDGER_PATH)
    sample_end = str(sample_index[-1].date())
    full = {}
    ordered = [(None, None, OFF_NAME)] + [
        (lookback, margin, variant_name(lookback, margin)) for lookback, margin in cells()
    ]
    for lookback, margin, name in ordered:
        full[name] = summarize(
            paths[name], rf=rf.reindex(paths[name].index), benchmark=spy_r.reindex(paths[name].index),
            turnover=turns[name],
        )
        if name == OFF_NAME:
            continue
        ledger.record(
            study=STUDY, family=FAMILY, name=name, params=_cell_params(lookback, margin),
            sample_start=study.SAMPLE_START, sample_end=sample_end,
            metrics=full[name], counts_for_deflation=True,
        )
    n_trials = ledger.n_trials()
    dispersion = ledger.sharpe_dispersion()
    for lookback, margin, name in ordered:
        if name == OFF_NAME:
            continue
        scored_metrics = dict(full[name])
        window_rf = rf.reindex(paths[name].index)
        scored_metrics["psr"] = probabilistic_sharpe(paths[name], rf=window_rf)
        scored_metrics["dsr"] = deflated_sharpe(paths[name], n_trials, dispersion, rf=window_rf)
        full[name] = scored_metrics
        ledger.record(
            study=STUDY, family=FAMILY, name=name, params=_cell_params(lookback, margin),
            sample_start=study.SAMPLE_START, sample_end=sample_end,
            metrics=scored_metrics, counts_for_deflation=True,
        )

    last_pick = list(walk.picks.values())[-1]
    if last_pick == OFF_NAME:
        cell_path = None
        neighbor_paths = None
    else:
        cell_path = paths[last_pick]
        lookback, margin = parse_cell(last_pick)
        neighbor_paths = {}
        for neighbor in adjacent_cells((lookback, margin), [list(LOOKBACKS), list(MARGINS)]):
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
        study=STUDY, family="audit", name="sleeve_rs_walk_forward",
        params={
            "bar": "materiality_v1",
            "spy_fund": SPY_FUND,
            "nasdaq_fund": NASDAQ_FUND,
            "lookbacks": list(LOOKBACKS),
            "margins": list(MARGINS),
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
    for lookback, margin, name in ordered:
        row = full[name]
        variants.append({
            "name": name,
            "counts_for_deflation": name != OFF_NAME,
            "lookback": lookback,
            "margin": margin,
            "cagr": row.get("cagr"),
            "sharpe": row.get("sharpe"),
            "max_drawdown": row.get("max_drawdown"),
            "turnover_per_year": row.get("turnover_per_year"),
            "dsr": row.get("dsr"),
            "years_selected": year_counts.get(name, 0),
            "oos_sessions_tqqq": None if name == OFF_NAME else bound_stats[name]["oos_sessions_tqqq"],
            "note": "The current book. Already counted as dip_3_down_closes." if name == OFF_NAME else None,
        })

    previous_signal = _committed_signal()
    refresh = _lead_refresh(result["oos"]["current"], baseline.reindex(walk.returns.index), rf)
    refresh["note"] = price_note + " " + refresh["note"]
    entry = {
        "id": iteration_id,
        "date": iteration_date,
        "title": "Relative-strength rotation of the leveraged sleeve between UPRO and TQQQ",
        "hypothesis": HYPOTHESIS,
        "status": "tested",
        "kept": kept,
        "overlay": "sleeve_rs",
        "decision": "kept" if kept else "rejected",
        "decision_note": _note(result, kept, last_pick, refresh, extra),
        "data": {
            "spy_fund": SPY_FUND,
            "nasdaq_fund": NASDAQ_FUND,
            "lookbacks": list(LOOKBACKS),
            "margins": list(MARGINS),
            "live_cell": OFF_NAME,
            "price_sample_end": sample_end,
            "spy_close_end": str(listed["SPY"].index[-1].date()),
            "expected_close": EXPECTED_CLOSE,
            "research_day": RESEARCH_DAY,
            "coverage": coverage,
            "tqqq_first_finite": ready_on,
            "tqqq_overlap": overlap,
            "choice_at_close": at_close,
            "trend_on_at_close": bool(live.iloc[-1]),
            "bound_stats": bound_stats,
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
        "rs_rule": diagnostics.get("rs_rule"),
        "rs_on": diagnostics.get("rs_on"),
        "rs_nasdaq": diagnostics.get("rs_nasdaq"),
        "sleeve_symbol": diagnostics.get("sleeve_symbol"),
        "reference_close": diagnostics.get("reference_close"),
        "sma": diagnostics.get("sma"),
        "rebalance_mix": signal.get("rebalance_mix"),
        "trade_reason": signal.get("trade_reason"),
    }
    hedge._write_outputs(entry)
    again_state, again_info = kept_relmom(
        HERE / "iterations.json",
        bundle["spy_open"], bundle["spy_close"],
        qqq["open"], qqq["close"], bundle["rf"],
        as_of=bundle["spy_close"].index[-1],
    )
    if kept and last_pick != OFF_NAME:
        if again_info is None or again_state is None:
            raise RuntimeError("a kept relative-strength rule did not reload")
        if again_info["rs_rule"] != last_pick:
            raise RuntimeError("a kept relative-strength rule reloaded a different cell")
        direct = states[last_pick].reindex(again_state.index)
        if not again_state.equals(direct):
            raise RuntimeError("a kept relative-strength rule reloaded a different path")
        published_nasdaq = bool((signal.get("diagnostics") or {}).get("rs_on"))
        sleeve_on = bool((signal.get("diagnostics") or {}).get("sleeve_on"))
        if published_nasdaq != bool(again_state.iloc[-1] and sleeve_on):
            raise RuntimeError("the published sleeve does not match the reloaded fund choice")
    elif again_state is not None or again_info is not None:
        raise RuntimeError("a rejected or live-cell rotation reloaded as if it were part of the book")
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
                "oos_sessions_tqqq": row["oos_sessions_tqqq"],
            }
            for row in variants
        ],
        "signal": entry["signal"],
        "choice_at_close": at_close,
        "trend_on_at_close": bool(live.iloc[-1]),
        "tqqq_overlap": overlap,
        "price_note": price_note,
    }, indent=2, default=float))


if __name__ == "__main__":
    main()
