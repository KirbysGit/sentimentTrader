"""Evening report: what each signal predicted, what happened, what changed.

Written to data/reports/evening_YYYYMMDD.md (and data/reports/latest.md) at the end of the 6 PM run.
Everything in it comes from files the evening steps already wrote, so it can be regenerated any time:
    python scripts/pipeline/run_evening.py --report-only
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

from src.i_pipeline import paths
from src.j_ledger import ledger as L

STATUS_SNAPSHOT = paths.ledger_dir / "input_status_prev.csv"


def _table(df: pd.DataFrame, cols: Optional[List[str]] = None, max_rows: int = 15) -> str:
    if df is None or df.empty:
        return "_none_\n"
    d = df[cols] if cols else df
    d = d.head(max_rows).copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            signed = any(k in str(c) for k in ("excess", "pnl", "vs_", "t_recent", "t_all", "t_12m"))
            fmt = "{:+.2f}" if signed else "{:.2f}"
            d[c] = d[c].map(lambda v, fmt=fmt: "" if pd.isna(v) else fmt.format(v) if abs(v) < 100 else f"{v:.0f}")
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join("" if pd.isna(x) else str(x) for x in r) + " |" for r in d.itertuples(index=False)) + "\n"


def _read(p) -> pd.DataFrame:
    try:
        return pd.read_csv(p) if p.exists() else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def input_status_changes() -> pd.DataFrame:
    """PASS/PARKED/NEW changes in the backtest verdicts since the last report (re-checked monthly)."""
    now = _read(paths.input_status_path)
    if now.empty:
        return pd.DataFrame()
    prev = _read(STATUS_SNAPSHOT)
    now[["feature", "status", "sign", "oos_t_12m"]].to_csv(STATUS_SNAPSHOT, index=False)
    if prev.empty:
        return pd.DataFrame()
    m = now.merge(prev, on="feature", how="left", suffixes=("", "_prev"))
    ch = m[(m["status"] != m["status_prev"]) | (m["sign"] != m["sign_prev"])]
    return ch.rename(columns={"status_prev": "was", "status": "now", "oos_t_12m": "t_12m"})[["feature", "was", "now", "t_12m"]]


def _session_day() -> str:
    from src.i_pipeline.fetch import session_day
    return session_day().isoformat()


def _snapshot_day() -> str:
    from src.i_pipeline.fetch import snapshot_day
    return snapshot_day().isoformat()


def _snapshot_health(day: str) -> List[str]:
    out = []
    o = paths.options_dir / f"options_{day.replace('-', '')}.csv"
    if o.exists():
        d = pd.read_csv(o)
        cov = d["skew_30d"].notna().mean() if "skew_30d" in d.columns else 0
        out.append(f"- Options snapshot: {len(d)} names (30-day skew filled for {cov:.0%}).")
    else:
        out.append("- Options snapshot: **missing for today** (no free history exists, so this day is lost if it isn't re-run tonight).")
    e = paths.earnings_calendar_dir / f"earnings_cal_{day.replace('-', '')}.csv"
    if e.exists():
        d = pd.read_csv(e)
        out.append(f"- Earnings calendar: {len(d)} reports scheduled in the next 2 weeks (source: {d['source'].iloc[0] if len(d) else '?'}).")
    else:
        out.append("- Earnings calendar: **missing for today**.")
    if paths.prices_path.exists():
        try:
            last = pd.read_csv(paths.prices_path, usecols=["date"])["date"].astype(str).str[:10].max()
            out.append(f"- Prices through {last}.")
        except Exception:
            pass
    return out


def _confidence_section(day: str) -> List[str]:
    from src.j_ledger import confidence as C
    hist = _read(C.hist_path)
    if hist.empty:
        return []
    snap = hist[hist["date"] == hist["date"].max()].sort_values("confidence", ascending=False)
    bar = snap["bar_t"].iloc[0]
    n = int(snap["n_tested"].iloc[0])
    lines = ["## Confidence (how sure we are, and the range)", "",
             f"Multiple-testing bar: {n} signal versions have been judged, so a record needs t >= {bar:.2f} (not 2.0) "
             "to count as CONFIRMED. Confidence = chance the true edge is above zero, measured against that bar. "
             "edge_* = expected 5-day return vs SPY, with an 80% range.", "",
             _table(snap, ["subject", "n_results", "confidence", "band", "edge_mid_%", "edge_low_%", "edge_high_%"], 12)]
    picks = _read(C.picks_path)
    if not picks.empty:
        last = picks[picks["date"].astype(str) == picks["date"].astype(str).max()]
        top = last[last["source"].isin(["model", "discovery"])]
        if not top.empty:
            lines += ["Tonight's model and discovery picks:", "",
                      _table(top, ["source", "ticker", "confidence", "band", "edge_mid_%", "edge_low_%", "edge_high_%"], 20)]
    log = _read(C.log_path)
    if not log.empty:
        today_log = log[log["date"].astype(str) == snap["date"].iloc[0]]
        if not today_log.empty:
            lines += ["Confidence changes tonight (data/ledger/confidence_log.csv):", "",
                      _table(today_log, ["subject", "from_conf", "to_conf", "to_band", "why"], 15)]
        judged = log[log["verdict"].fillna("") != ""]
        if not judged.empty:
            right = judged["verdict"].str.startswith("right").mean()
            lines += [f"Past confidence changes judged so far: {len(judged)}, right {100 * right:.0f}% of the time "
                      "(right = raised before the signal beat SPY, or lowered before it lagged).", ""]
    cal = C.calibration()
    if not cal.empty:
        lines += ["Calibration: when we said HIGH, did it beat SPY more often than LOW?", "", _table(cal)]
    return lines


def _leads_section(day: str) -> List[str]:
    from src.k_discovery import leads as L
    fs = L.files()
    w = _read(fs["weights"])
    if w.empty:
        return []
    lines = ["## Small-cap leads watchlist", "",
             "Four near-miss inputs on point-in-time Russell 2000 names: insider cluster buys, Reddit spread to new "
             "subreddits, big news that got a shrug, and a viral-peak AVOID flag. Picks (confidence >= "
             f"{L.MIN_CONFIDENCE:.0%}, max {L.MAX_PICKS} a night) go to the paper book's discovery sleeve. Each lead's "
             "weight blends its research prior with its own live record; every change is logged.", "",
             _table(w, ["lead", "horizon", "status", "prior_mean_%", "n_live", "live_mean_%", "live_t", "est_mean_%"], 10)]
    wl = _read(fs["watchlist"])
    if not wl.empty:
        lines += [f"Tonight's shortlist ({wl['date'].iloc[0]}):", "",
                  _table(wl, ["ticker", "leads", "expected_excess_5d_%", "confidence", "band", "status"], 15)]
    adj = _read(fs["adjustments"])
    if not adj.empty:
        lines += ["Latest weight changes:", "", _table(adj.tail(6), ["date", "lead", "old_status", "new_status", "reason"], 6)]
    return lines


def _discovery_section(day: str) -> List[str]:
    from src.k_discovery import discovery as D
    fs = D.files()
    picks = _read(fs["picks"])
    if picks.empty and not fs["candidates"].exists():
        return []
    lines = ["## Discovery watchlist (outside the core universe)", "",
             "Lesser-known names whose Reddit/news mentions jumped from a quiet base, filtered for liquidity. "
             "Their research record (below) is kept apart from the core ledger. Tonight's picks also go to the paper "
             "book's discovery sleeve (max 20% of the book, $40 a name, 25% stop) unless RTSA_DISCOVERY_PAPER=0.", ""]
    if not picks.empty:
        last = picks[picks["date"] == picks["date"].max()]
        lines += [f"Latest picks ({last['date'].iloc[0]}):", "",
                  _table(last, ["ticker", "recent_mentions", "base_rate", "ratio", "sources", "news_recent", "price", "dollar_vol_20d"], 10)]
    s = D.sleeve_summary()
    if s.get("n_picks"):
        lines += [f"Sleeve record: {s['n_picks']} picks over {s['n_days']} days ({s['n_live']} live), average "
                  f"{s['mean_excess_5d_%']:+.2f}% vs SPY per 5 days, beat SPY {s['hit_rate_%']:.0f}% of the time, "
                  f"paper P&L {s['paper_pnl_%']:+.2f}% vs SPY, t {s['t_stat']:.2f}. Attention kept growing after the pick "
                  f"{s['followthrough_%']:.0f}% of the time (did we see it early?).", ""]
    else:
        lines += ["Sleeve record: nothing resolved yet (a pick resolves 6 trading days after it is made).", ""]
    return lines


def _segments_section(day: str) -> List[str]:
    from src.j_ledger import segments as S
    w = S.load_weights()
    if w.empty:
        return []
    st = _read(paths.input_status_path)
    passing = set(st.loc[st["status"] == "PASS", "feature"]) if not st.empty else set()
    big = w[w["mult"] != 1.0].copy()
    big["used_now"] = big["feature"].isin(passing)
    big = big.assign(abs_t=big["dev_t"].abs()).sort_values(["used_now", "abs_t"], ascending=[False, False])
    lines = ["## Segment weights (where each input works, as of " + str(w["as_of"].iloc[0]) + ")", "",
             "Segments where an input's IC differs from its overall IC by more than luck allows (|dev_t| >= bar_t, the "
             f"multiple-testing bar for {int(len(w) / max(w['feature'].nunique(), 1))} segments). mult = its weight there vs its "
             "overall weight, after shrinking noisy segments toward 1. Only inputs that pass the overall test are used, so "
             "these tilts change picks only for them.", ""]
    lines += [_table(big, ["feature", "dimension", "segment", "seg_ic", "global_ic", "dev_t", "bar_t", "mult", "used_now"], 15)
              if not big.empty else "No segment differs from its input's overall IC by more than luck allows.\n"]
    return lines


def _checks_section() -> List[str]:
    """Data checks (src/i_pipeline/checks.py): only the problems, near the top so they're seen first."""
    from src.i_pipeline import checks
    t = _read(checks.latest_path)
    if t.empty:
        return []
    bad = t[t["level"] != "OK"]
    if bad.empty:
        return ["Data checks: all OK (" + ", ".join(t["check"].head(6)) + ").", ""]
    return ["## Data checks (look at these first)", "",
            "FAIL: tonight's numbers are probably wrong for this input. WARN: unusual, worth a look. The run carried on.", "",
            _table(bad.sort_values("level"), ["level", "check", "detail"], 30)]


def _luck_section() -> List[str]:
    """Luck tests next to the pass bar (src/i_pipeline/luck.py), re-computed with the monthly re-check."""
    from src.i_pipeline.luck import FDR_Q, load_inputs_luck
    t = load_inputs_luck()
    if t.empty:
        return []
    spa = t["family_spa_p"].iloc[0]
    lines = ["## Luck tests (second opinion on the pass bar, as of " + str(t["as_of"].iloc[0]) + ")", "",
             f"q_bh: share of flukes expected if we accept every input down to this one (real if <= {FDR_Q:.0%}). "
             f"stepm_keep: survives the data-snooping test across all inputs at once. "
             f"Family SPA p = {spa:.2f}: the chance the best input's last 12 months are pure luck"
             + (" (below 0.10: something here is probably real)." if spa == spa and spa < 0.10 else "."), ""]
    lines += [_table(t, ["feature", "status", "oos_t_12m", "p", "q_bh", "bh_pass", "stepm_keep"], 10)]
    return lines


def build_report(steps: Optional[Dict[str, str]] = None, day: Optional[str] = None) -> str:
    paths.ensure_dirs()
    # snapshots are filed under the market day they belong to (fetch.snapshot_day), which for a run that
    # GitHub starts the next morning is yesterday, not the runner's date
    snap_day = day or _snapshot_day()
    # the report is named after the market session it covers (the ledger dates its events the same way), so a run
    # GitHub starts the next morning doesn't take, or collide with, the next day's name
    day = day or _session_day()
    preds = _read(L.predictions_path)
    outs = _read(L.outcomes_path)
    card = L.current_card(_read(L.scorecard_path))   # each signal's current version only
    signals_files = sorted(paths.signals_dir.glob("signals_*.csv"))
    sig = pd.read_csv(signals_files[-1]) if signals_files else pd.DataFrame()
    if "sleeve" in sig.columns:   # discovery rows are reported in their own section
        sig = sig[sig["sleeve"].fillna("core") != "discovery"]
    eq = _read(paths.trading_dir / "paper_equity.csv")
    runs = _read(paths.trading_dir / "paper_runs.csv")
    decisions = _read(paths.trading_dir / "paper_decisions.csv")

    lines = [f"# Evening report, {day}", ""]

    # --- headline
    picks = sig[sig["pick"].astype(bool)] if not sig.empty and "pick" in sig.columns else pd.DataFrame()
    if not picks.empty:
        model_line = f"The model picked {len(picks)} names for the next 5 days: {', '.join(picks['ticker'].head(10))} (inputs: {picks['inputs_used'].iloc[0]})."
    elif not sig.empty:
        model_line = "No input passes its out-of-sample test, so the model makes no picks and the strategy holds SPY."
    else:
        model_line = "The model didn't produce signals tonight (see steps below)."
    lines += ["## Summary", "", f"- {model_line}"]
    if not eq.empty:
        r = eq.iloc[-1]
        spy = pd.to_numeric(pd.Series([r.get("spy_return_%")]), errors="coerce").iloc[0]
        vs = pd.to_numeric(pd.Series([r.get("book_vs_spy_%")]), errors="coerce").iloc[0]
        lines.append(f"- Paper book: ${r['book_value']:,.2f} ({r['book_return_%']:+.2f}% since {eq['date'].iloc[0]})"
                     + (f", SPY {spy:+.2f}% over the same time, so {vs:+.2f} points vs SPY." if spy == spy and vs == vs else "."))
    if not card.empty:
        c = card["status"].value_counts().to_dict()
        lines.append("- Signal ledger: " + ", ".join(f"{v} {k.lower().replace('_', ' ')}" for k, v in sorted(c.items())) + ".")
    lines.append("")
    lines += _checks_section()

    # --- steps
    if steps:
        lines += ["## Tonight's steps", "", _table(pd.DataFrame([{"step": k, "result": v} for k, v in steps.items()]), max_rows=50)]

    # --- what changed
    ev = L.todays_events(day) if L.events_path.exists() else pd.DataFrame()
    ch = input_status_changes()
    lines += ["## What changed", ""]
    if ev.empty and ch.empty:
        lines += ["Nothing: no signal changed status in the ledger and no input changed its backtest verdict.", ""]
    if not ev.empty:
        lines += ["Ledger (live record) status changes:", "", _table(ev, ["signal_id", "version", "from", "to", "reason"], 40)]
    if not ch.empty:
        lines += ["Backtest verdict changes (monthly re-check):", "", _table(ch, max_rows=40)]

    lines += _luck_section()

    # --- what happened (resolved today)
    lines += ["## What happened: predictions that finished their 5 days", ""]
    if not outs.empty:
        last_res = outs["resolved_on"].max()
        res = outs[outs["resolved_on"] == last_res].copy()
        res = res[res["date"] == res["date"].max()]
        res["excess_5d_%"] = 100 * res["excess_5d"]
        res["vs_universe_%"] = 100 * res["vs_universe_5d"]
        res["hit_%"] = 100 * res["hit_rate"]
        res = res.sort_values("excess_5d_%", ascending=False)
        lines += [f"Picks made on {res['date'].iloc[0]}, held 5 days, scored on {last_res} (basket return minus SPY):", ""]
        mc = res[res["signal_id"] == "model.combined"]
        if not mc.empty:
            lines.append(f"**Model picks: {mc['excess_5d_%'].iloc[0]:+.2f}% vs SPY.**")
            lines.append("")
        lines += ["Best 5 signals:", "", _table(res, ["signal_id", "excess_5d_%", "vs_universe_%", "hit_%"], 5),
                  "Worst 5 signals:", "", _table(res.iloc[::-1], ["signal_id", "excess_5d_%", "vs_universe_%", "hit_%"], 5)]
        u = res["universe_excess_5d"].iloc[0]
        lines += [f"The average stock in the universe did {100 * u:+.2f}% vs SPY over the same 5 days.", ""]
    else:
        lines += ["Nothing yet: the first predictions resolve 6 trading days after the ledger starts.", ""]

    # --- what each signal predicted tonight
    lines += ["## What each signal predicted tonight (top picks for the next 5 days)", ""]
    if not preds.empty:
        today_p = preds[preds["date"] == preds["date"].max()]
        lead = card.sort_values("t_recent", ascending=False) if not card.empty else pd.DataFrame()
        order = list(dict.fromkeys(list(lead.get("signal_id", [])) + sorted(today_p["signal_id"].unique())))
        rows = []
        for sid in order:
            g = today_p[today_p["signal_id"] == sid].sort_values("rank")
            if g.empty:
                continue
            st = card[card["signal_id"] == sid] if not card.empty else pd.DataFrame()
            rows.append({"signal": sid, "status": st["status"].iloc[0] if not st.empty else "WARMING_UP",
                         "weight": st["weight_mult"].iloc[0] if not st.empty else 1.0,
                         "top 5 picks": ", ".join(g["ticker"].head(5))})
        lines += [f"{today_p['signal_id'].nunique()} signals made picks on {today_p['date'].max()}. Ordered by recent live record:", "",
                  _table(pd.DataFrame(rows), max_rows=60)]

    # --- scorecard
    if not card.empty:
        older = _read(L.scorecard_path)
        n_old = 0 if older.empty else len(older) - len(card[card["n_resolved"] > 0])
        lines += ["## Signal scorecard (each signal's paper record vs SPY, current version)", "",
                  "mean_excess_5d_% = average 5-day basket return minus SPY; paper_pnl_% = running total if 1/5 of the money "
                  "went into each day's basket; t_recent = t-stat over the last 60 predictions, which sets the weight.", "",
                  _table(card.sort_values("t_recent", ascending=False),
                         ["signal_id", "version", "status", "weight_mult", "n_resolved", "mean_excess_5d_%", "hit_rate_%",
                          "paper_pnl_%", "t_recent"], 60)]
        if n_old > 0:
            lines += [f"{n_old} older version(s) (before a sign flip or recipe change) keep their record in data/ledger/scorecard.csv.", ""]

    # --- confidence, discovery, segments (each section is optional: a failure only drops that section)
    for section in (_confidence_section, _discovery_section, _leads_section, _segments_section):
        try:
            lines += section(day)
        except Exception as ex:
            lines += [f"_({section.__name__.strip('_').replace('_', ' ')} unavailable: {type(ex).__name__}: {str(ex)[:120]})_", ""]

    # --- paper trading
    lines += ["## Paper trading", ""]
    if not runs.empty:
        r = runs.iloc[-1]
        lines.append(f"Last run: {r.get('status', '?')} ({r.get('mode', '?')}), {int(r.get('orders', 0) or 0)} orders.")
        lines.append("")
        if not decisions.empty:
            d = decisions[decisions["run_id"] == r["run_id"]]
            lines += [_table(d, ["ticker", "action", "side", "usd", "target_usd", "reason"], 30)]
    else:
        lines += ["Paper trading hasn't run yet.", ""]

    sh = _read(paths.trading_dir / "shadow_equity.csv")
    if not sh.empty:
        last = sh[sh["date"] == sh["date"].max()]
        lines += ["## Exit-rule shadow books (same picks, simulated at the close)", "",
                  f"Since {sh['date'].min()}. A = time exits only, B = time exits + guard rails (the live book's rules), "
                  "C = active stop-losses. vs_spy_% is each book's return minus SPY's.", "",
                  _table(last, ["variant", "value", "return_%", "spy_return_%", "vs_spy_%", "mode", "names", "note"], 5)]

    lines += ["## Data snapshots (can't be backfilled for free)", ""] + _snapshot_health(snap_day) + [""]
    text = "\n".join(lines)
    out = paths.reports_dir / f"evening_{day.replace('-', '')}.md"
    out.write_text(text, encoding="utf-8")
    (paths.reports_dir / "latest.md").write_text(text, encoding="utf-8")
    return str(out)
