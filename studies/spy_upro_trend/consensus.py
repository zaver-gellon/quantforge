#!/usr/bin/env python3
"""One walk-forward test: a multi-index 200-day vote on the UPRO sleeve.

The indexes, the quorums, the bands, and the keep rule are fixed in
``quantforge.strategies.consensus`` and ``quantforge.eval.materiality``.
Do not add a cell after seeing this sample.

The plain SPY 200-day band is the current book and is not a new trial.

Run from the repo root:

    python studies/spy_upro_trend/consensus.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

from quantforge.calendar import next_nyse_session
from quantforge.data import YahooSource, load_bars
from quantforge.eval.ledger import TrialLedger
from quantforge.eval.materiality import adjacent_cells, evaluate_materiality
from quantforge.eval.metrics import summarize
from quantforge.eval.sharpe import deflated_sharpe, probabilistic_sharpe
from quantforge.strategies.consensus import (
    BANDS,
    INDICES,
    OFF_NAME,
    QUORUMS,
    WINDOW,
    cells,
    consensus_state,
    index_votes,
    kept_consensus,
    parse_cell,
    quorum_rule,
    variant_name,
)
from quantforge.strategies.trend import trend_state

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEDGER_PATH = ROOT / "studies" / "trial_ledger.json"
PRIOR_ID = "2026-12-03-event-day"
STUDY = "spy_upro_trend"
FAMILY = "index_consensus"
RESEARCH_DAY = "2026-12-05"
EXPECTED_CLOSE = "2026-12-04"

HYPOTHESIS = (
    "The live sleeve stays in UPRO until SPY alone closes through its 200-day "
    "average by 2%. Faber (2007) gates one risky asset with its own moving "
    "average. The live sleeve is that idea on SPY alone. The 2026-10-27 "
    "multi-lookback vote asks several windows of the same SPY series to agree, "
    "and the 2026-11-19 absolute-momentum rule asks several trailing returns of "
    "SPY to be positive. The qqq_trend trials replace the account with QQQ, "
    "QLD, and TQQQ. The rotation trials are a separate account that ranks UPRO "
    "or TQQQ against TMF and UGL. None of those holds this UPRO sleeve only "
    "when several equity indexes agree, and the ledger has no SPY, QQQ, IWM, "
    "and RSP vote, so this is the test. Each index votes with the same "
    "hysteresis as the live book: on only above its own 200-day average times "
    "1 plus the band, off only below that average times 1 minus the band, and "
    "unchanged inside the band. The sleeve is on when at least k of the four "
    "votes are on. The core, the three-down dip, and the quarterly mix are "
    "unchanged. QQQ, IWM, and RSP are votes, not holdings, so they pay no "
    "spread. Before an index has a 200-day average its vote is off. A later "
    "session with no print keeps the previous vote. RSP is the equal-weight "
    "S&P proxy. Quorums are a majority, 3 of 4, and unanimity, 4 of 4. Bands "
    "are 0%, 2%, and 4%. Both axes were fixed before this sample was scored. "
    "One step on one axis is a neighbor. The plain SPY band is already counted. "
    "Its name sorts first, so a tie keeps it. Fills stay next-open with 5 bp "
    "one-way costs. Cash pays no spread. The stitched path is kept only when "
    "it clears the materiality bar."
)


def _load(name: str):
    import importlib.util

    path = HERE / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_for_consensus"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cell_params(quorum: int, band: float) -> dict:
    return {
        "base": "dip_3_down_closes",
        "replaces": "spy_200d_band_on_the_upro_sleeve",
        "indices": list(INDICES),
        "window": WINDOW,
        "quorum": int(quorum),
        "quorum_rule": quorum_rule(quorum),
        "band": float(band),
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
        "The FOMC and CPI event-day filter tested that day was rejected."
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
            "The stitched multi-index vote clears the materiality bar. "
            "It becomes the live gate on the UPRO sleeve."
        )
    else:
        ending = (
            "The stitched multi-index vote does not clear the materiality bar. "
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
        " Saturday 2026-12-05 is not an NYSE session."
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


def _ready_dates(closes: dict[str, pd.Series]) -> dict[str, str | None]:
    found = {}
    for name in INDICES:
        average = closes[name].astype(float).rolling(WINDOW, min_periods=WINDOW).mean().dropna()
        found[name] = None if average.empty else str(average.index[0].date())
    return found


def main() -> None:
    expected = [
        (3, 0.0), (3, 0.02), (3, 0.04),
        (4, 0.0), (4, 0.02), (4, 0.04),
    ]
    if cells() != expected:
        raise RuntimeError("the consensus grid changed after it was fixed")
    if list(INDICES) != ["SPY", "QQQ", "IWM", "RSP"] or WINDOW != 200:
        raise RuntimeError("the indexes or the window changed after they were fixed")
    if list(QUORUMS) != [3, 4] or list(BANDS) != [0.0, 0.02, 0.04]:
        raise RuntimeError("the quorums or the bands changed after they were fixed")
    symbols = [
        "SPY", "SSO", "UPRO", "^IRX", "^VIX", "^VIX3M",
        "GLD", "IEF", "TLT", "DBC", "QQQ", "IWM", "RSP",
    ]
    refresh_frames = load_bars(YahooSource(), symbols, start="1990-01-01", refresh=True)
    listed = {symbol: refresh_frames[symbol]["close"].dropna() for symbol in symbols}
    last_close = listed["SPY"].index[-1]
    if last_close.date().isoformat() < EXPECTED_CLOSE:
        raise RuntimeError(
            f"SPY ends {last_close.date()} and this iteration needs the {EXPECTED_CLOSE} close"
        )
    for name in INDICES:
        if name == "SPY":
            continue
        if listed[name].index[-1] != last_close:
            raise RuntimeError(
                f"{name} ends {listed[name].index[-1].date()} and SPY ends {last_close.date()}"
            )
    if listed["QQQ"].index[0] > pd.Timestamp("2000-01-01"):
        raise RuntimeError(f"QQQ starts {listed['QQQ'].index[0].date()}, after 2000-01-01")
    if listed["IWM"].index[0] > pd.Timestamp("2001-01-01"):
        raise RuntimeError(f"IWM starts {listed['IWM'].index[0].date()}, after 2001-01-01")
    if listed["RSP"].index[0] > pd.Timestamp("2004-01-01"):
        raise RuntimeError(f"RSP starts {listed['RSP'].index[0].date()}, after 2004-01-01")
    iteration_date = RESEARCH_DAY
    iteration_id = f"{iteration_date}-index-consensus"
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
    live = trend_state(bundle["spy_close"], WINDOW, 0.02, "daily")
    cached = bundle["trends"][(WINDOW, 0.02, "daily")]
    if not live.equals(cached):
        raise RuntimeError("the prepared 200-day 2% state does not match trend_state")
    closes = {
        "SPY": bundle["spy_close"],
        "QQQ": listed["QQQ"],
        "IWM": listed["IWM"],
        "RSP": listed["RSP"],
    }
    copies = {name: bundle["spy_close"] for name in INDICES}
    same = consensus_state(copies, 0.02, 4, bundle["cal"])
    try:
        pd.testing.assert_series_equal(same, live, check_names=False)
    except AssertionError as exc:
        raise RuntimeError("four copies of SPY at the 2% band are not the live gate") from exc
    ready = _ready_dates(closes)

    preexisting = TrialLedger(LEDGER_PATH)
    taken = {
        trial.get("name")
        for trial in preexisting.trials.values()
        if trial.get("family") == FAMILY or str(trial.get("name", "")).startswith("zcx_")
    }
    if taken:
        raise RuntimeError(f"the multi-index vote is already in the ledger: {sorted(taken)}")

    sso = synth[2]
    upro = synth[3]
    baseline, base_turn = hedge._simulate(study, bundle, live, sample_index, sso, upro)
    states = {}
    paths = {OFF_NAME: baseline}
    turns = {OFF_NAME: base_turn}
    for quorum, band in cells():
        name = variant_name(quorum, band)
        state = consensus_state(closes, band, quorum, bundle["cal"])
        if state.isna().any():
            raise RuntimeError(f"{name} is missing a vote")
        returns, traded = hedge._simulate(study, bundle, state, sample_index, sso, upro)
        if float((returns - baseline).abs().max()) <= 1e-12:
            raise RuntimeError(f"{name} reproduced the current book")
        states[name] = state
        paths[name] = returns
        turns[name] = traded
    narrow = paths[variant_name(4, 0.04)]
    wide = paths[variant_name(3, 0.0)]
    if float((narrow - wide).abs().max()) <= 1e-12:
        raise RuntimeError("the strictest and loosest votes produced the same book")

    decisions = study._year_starts(sample_index, study.WF_FIRST_YEAR)
    oos_index = sample_index[sample_index >= decisions[0]]
    pre_lead = summarize(baseline.reindex(oos_index), rf=bundle["rf"].reindex(oos_index))
    print(json.dumps({
        "price_note": price_note,
        "ready": ready,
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
    for quorum, band in cells():
        name = variant_name(quorum, band)
        prev = states[name].shift(1).reindex(walk.returns.index).fillna(False).astype(bool)
        bound_stats[name] = {
            "quorum": int(quorum),
            "quorum_rule": quorum_rule(quorum),
            "band": float(band),
            "oos_sessions_sleeve_on": int(prev.sum()),
            "oos_sessions_off_while_live_on": int((~prev & prev_live).sum()),
            "oos_sessions_on_while_live_off": int((prev & ~prev_live).sum()),
        }
    last_votes = index_votes(closes, 0.02, bundle["cal"]).iloc[-1]
    vote_bits = ", ".join(
        f"{name} {'on' if bool(last_votes[name]) else 'off'}" for name in INDICES
    )
    n_on = int(last_votes.astype(int).sum())
    vote_sentence = (
        f" At the {last_close.date()} close, 200-day 2% votes: {vote_bits}. "
        f"{n_on} of 4 on, so a majority is {'on' if n_on >= 3 else 'off'} "
        f"and unanimity is {'on' if n_on >= 4 else 'off'}."
    )
    ready_bits = ", ".join(f"{name} average from {ready[name]}" for name in INDICES)
    extra = (
        f"Out-of-sample turnover per year {base_oos_summary['turnover_per_year']:.2f} -> "
        f"{cand_oos_summary['turnover_per_year']:.2f}. "
        f"Out-of-sample sessions the live sleeve is on: {int(prev_live.sum())}. "
        f"Out-of-sample sessions a frozen vote disagrees with that sleeve: {bound_stats}. "
        f"First date each 200-day average exists: {ready_bits}."
    )

    spy_r = study._window(bundle["spy_close"].pct_change(), sample_index)
    ledger = TrialLedger(LEDGER_PATH)
    sample_end = str(sample_index[-1].date())
    full = {}
    ordered = [(None, None, OFF_NAME)] + [
        (quorum, band, variant_name(quorum, band)) for quorum, band in cells()
    ]
    for quorum, band, name in ordered:
        full[name] = summarize(
            paths[name], rf=rf.reindex(paths[name].index), benchmark=spy_r.reindex(paths[name].index),
            turnover=turns[name],
        )
        if name == OFF_NAME:
            continue
        ledger.record(
            study=STUDY, family=FAMILY, name=name, params=_cell_params(quorum, band),
            sample_start=study.SAMPLE_START, sample_end=sample_end,
            metrics=full[name], counts_for_deflation=True,
        )
    n_trials = ledger.n_trials()
    dispersion = ledger.sharpe_dispersion()
    for quorum, band, name in ordered:
        if name == OFF_NAME:
            continue
        scored = dict(full[name])
        window_rf = rf.reindex(paths[name].index)
        scored["psr"] = probabilistic_sharpe(paths[name], rf=window_rf)
        scored["dsr"] = deflated_sharpe(paths[name], n_trials, dispersion, rf=window_rf)
        full[name] = scored
        ledger.record(
            study=STUDY, family=FAMILY, name=name, params=_cell_params(quorum, band),
            sample_start=study.SAMPLE_START, sample_end=sample_end,
            metrics=scored, counts_for_deflation=True,
        )

    last_pick = list(walk.picks.values())[-1]
    if last_pick == OFF_NAME:
        cell_path = None
        neighbor_paths = None
    else:
        cell_path = paths[last_pick]
        quorum, band = parse_cell(last_pick)
        neighbor_paths = {}
        for neighbor in adjacent_cells((quorum, band), [list(QUORUMS), list(BANDS)]):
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
        study=STUDY, family="audit", name="index_consensus_walk_forward",
        params={
            "bar": "materiality_v1",
            "indices": list(INDICES),
            "window": WINDOW,
            "quorums": list(QUORUMS),
            "bands": list(BANDS),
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
    for quorum, band, name in ordered:
        row = full[name]
        variants.append({
            "name": name,
            "counts_for_deflation": name != OFF_NAME,
            "quorum": quorum,
            "quorum_rule": None if quorum is None else quorum_rule(quorum),
            "band": band,
            "cagr": row.get("cagr"),
            "sharpe": row.get("sharpe"),
            "max_drawdown": row.get("max_drawdown"),
            "turnover_per_year": row.get("turnover_per_year"),
            "dsr": row.get("dsr"),
            "years_selected": year_counts.get(name, 0),
            "oos_sessions_sleeve_on": (
                None if name == OFF_NAME else bound_stats[name]["oos_sessions_sleeve_on"]
            ),
            "note": "The current book. Already counted as dip_3_down_closes." if name == OFF_NAME else None,
        })

    previous_signal = _committed_signal()
    refresh = _lead_refresh(result["oos"]["current"], baseline.reindex(walk.returns.index), rf)
    refresh["note"] = price_note + " " + refresh["note"]
    entry = {
        "id": iteration_id,
        "date": iteration_date,
        "title": "Multi-index 200-day consensus gate on the UPRO sleeve",
        "hypothesis": HYPOTHESIS,
        "status": "tested",
        "kept": kept,
        "overlay": "index_consensus",
        "decision": "kept" if kept else "rejected",
        "decision_note": _note(result, kept, last_pick, refresh, extra),
        "data": {
            "indices": list(INDICES),
            "window": WINDOW,
            "quorums": list(QUORUMS),
            "bands": list(BANDS),
            "live_cell": OFF_NAME,
            "price_sample_end": sample_end,
            "spy_close_end": str(listed["SPY"].index[-1].date()),
            "expected_close": EXPECTED_CLOSE,
            "research_day": RESEARCH_DAY,
            "coverage": coverage,
            "average_ready": ready,
            "bound_stats": bound_stats,
            "votes_at_close_band_2pct": {name: bool(last_votes[name]) for name in INDICES},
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
    # The ledger is saved only after the signal reload check, so a crash does
    # not leave a counted trial that a rerun would refuse to score again.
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
        + vote_sentence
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
        "consensus_rule": diagnostics.get("consensus_rule"),
        "consensus_on": diagnostics.get("consensus_on"),
        "consensus_votes": diagnostics.get("consensus_votes"),
        "reference_close": diagnostics.get("reference_close"),
        "sma": diagnostics.get("sma"),
        "rebalance_mix": signal.get("rebalance_mix"),
        "trade_reason": signal.get("trade_reason"),
    }
    hedge._write_outputs(entry)
    again_state, again_info = kept_consensus(
        HERE / "iterations.json", closes, as_of=bundle["spy_close"].index[-1],
    )
    if kept and last_pick != OFF_NAME:
        if again_info is None or again_state is None:
            raise RuntimeError("a kept multi-index vote did not reload")
        if again_info["consensus_rule"] != last_pick:
            raise RuntimeError("a kept multi-index vote reloaded a different cell")
        published_on = bool((signal.get("diagnostics") or {}).get("trend_on"))
        if published_on != bool(again_state.iloc[-1]):
            raise RuntimeError("the published trend flag does not match the reloaded vote")
    elif again_state is not None or again_info is not None:
        raise RuntimeError("a rejected or live-cell vote reloaded as if it were part of the book")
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
                "oos_sessions_sleeve_on": row["oos_sessions_sleeve_on"],
            }
            for row in variants
        ],
        "signal": entry["signal"],
        "bound_stats": bound_stats,
        "votes_at_close_band_2pct": entry["data"]["votes_at_close_band_2pct"],
        "ready": ready,
        "extra": extra,
        "price_note": price_note,
    }, indent=2, default=float))


if __name__ == "__main__":
    main()
