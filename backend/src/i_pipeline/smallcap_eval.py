"""Small-cap re-test: do the crowd / meme / reaction inputs and the four leads work on Russell 2000 names?

Research only. Features and labels come from holdout.clip_for_research and event-study exits stop before the
locked window (2026-12-07 .. 2027-06-07), so nothing here looks at it.

Parts:
  1. the universe: names per day, how many pass the sleeve's tradable floors, price coverage, survivorship note.
  2. every crowd.*, nlp_meme.*, reaction.* and reddit.* feature, on tradable small caps, at 1 / 2 / 5 days:
     whole-sample daily rank IC + t (non-overlapping blocks), top-minus-bottom fifth spread, walk-forward status
     against a pass bar that counts every feature at every horizon.
  3. the four leads as event studies (src/k_discovery/leads.py defines them, so research and the nightly
     watchlist use the same rules): after the flag, did the stock beat SPY, and the small-cap index IWM, over
     2 / 5 / 20 / 60 trading days? Each calendar week counts once in the t-stat.
  4. lead_priors.csv: each lead's result at its home horizon (vs SPY). The nightly watchlist uses it, halved,
     as its starting weight, so the small-cap evidence (not the S&P 500 numbers) sets where each lead starts.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import paths

HORIZONS = (1, 2, 5)
EVENT_HORIZONS = (2, 5, 20, 60)
FEATURE_START = "2025-10-01"
out_dir = paths.pipeline_dir / "smallcap"


def universe_table(feats: pd.DataFrame) -> pd.DataFrame:
    g = feats.groupby("date").agg(members=("ticker", "nunique"), tradable=("tradable", "sum"))
    m = g.resample("QE").median()
    m.index = [f"{d.year}-Q{(d.month - 1) // 3 + 1}" for d in m.index]
    return m.reset_index().rename(columns={"date": "quarter"})


def feature_tests(feats: pd.DataFrame) -> pd.DataFrame:
    from src.l_nlp.meme_eval import horizon_table, oos_status
    from .evaluate import pass_bar
    cols = [c for c in feats.columns if c.split(".")[0] in ("crowd", "nlp_meme", "reaction", "reddit") and feats[c].notna().any()]
    if not cols:
        return pd.DataFrame()
    tr = feats[feats["tradable"].astype(bool)] if "tradable" in feats.columns else feats
    n_tested = len(cols) * len(HORIZONS)
    tabs = []
    for h in HORIZONS:
        t = horizon_table(tr, cols, h)
        if t.empty:
            continue
        try:
            o = oos_status(tr, cols, h, n_tested)
            if len(o):
                t = t.merge(o, on=["feature", "horizon"], how="left")
        except Exception as ex:
            print(f"  walk-forward h={h} skipped: {type(ex).__name__}: {ex}")
        tabs.append(t)
    if not tabs:
        return pd.DataFrame()
    out = pd.concat(tabs, ignore_index=True)
    out["pass_bar"] = pass_bar(n_tested)
    return out.sort_values("t", key=lambda s: -s.abs(), na_position="last").reset_index(drop=True)


def lead_events(feats: pd.DataFrame, insider: Optional[pd.DataFrame], dates: pd.DatetimeIndex) -> pd.DataFrame:
    """(day, ticker, group) for every lead flag on tradable small caps, before the holdout window."""
    from src.k_discovery import leads as L
    from src.k_discovery.discovery import blocked_words
    cl = L.insider_clusters(dates, insider, tickers=set(feats["ticker"])) if insider is not None else None
    fl = L.lead_flags(feats, cl, dates=dates, blocked=blocked_words())
    if fl.empty:
        return pd.DataFrame(columns=["day", "ticker", "group"])
    # one event per (lead, ticker) per run of consecutive flagged days: the first day it fired.
    fl = fl.sort_values(["lead", "ticker", "date"])
    pos = {d: i for i, d in enumerate(dates)}
    fl["p"] = fl["date"].map(pos)
    fl = fl.dropna(subset=["p"])
    first = fl.groupby(["lead", "ticker"])["p"].diff().fillna(99) > 1
    ev = fl[first].rename(columns={"date": "day", "lead": "group"})[["day", "ticker", "group"]]
    from . import holdout
    return ev[ev["day"] < holdout.start()]


def event_tests(events: pd.DataFrame, open_: pd.DataFrame, spy_open: pd.Series, iwm_open: Optional[pd.Series]) -> pd.DataFrame:
    from .event_study import study
    from . import holdout
    hs = holdout.start()
    o = open_[open_.index < hs]
    rows = []
    for bench, b in (("SPY", spy_open), ("IWM", iwm_open)):
        if b is None or b.dropna().empty:
            continue
        r = study(events, o, b[b.index < hs], horizons=EVENT_HORIZONS)
        rows.append(r.assign(benchmark=bench))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def last_real_days(prices: pd.DataFrame, dead: set) -> pd.Series:
    """Last real trading day of each delisted name (synthetic rows excluded by the caller)."""
    p = prices[prices["ticker"].isin(dead)]
    return pd.to_datetime(p["date"]).groupby(p["ticker"]).max() if len(p) else pd.Series(dtype="datetime64[ns]")


def _enterable(days: pd.Series, tickers: pd.Series, last_real: pd.Series) -> np.ndarray:
    """Entry is the next open, so the decision day must be before the name's last real bar."""
    lim = tickers.map(last_real)
    return (lim.isna() | (pd.to_datetime(days) < lim)).to_numpy()


def blank_unenterable(feats: pd.DataFrame, last_real: pd.Series) -> pd.DataFrame:
    if feats.empty or last_real.empty:
        return feats
    bad = ~_enterable(feats["date"], feats["ticker"], last_real)
    if bad.any():
        feats = feats.copy()
        for c in [c for c in feats.columns if c.startswith("y_")]:
            feats.loc[bad, c] = np.nan
    return feats


def drop_unenterable(events: pd.DataFrame, last_real: pd.Series) -> pd.DataFrame:
    if events is None or events.empty or last_real.empty:
        return events
    return events[_enterable(events["day"], events["ticker"], last_real)].reset_index(drop=True)


def survivorship_compare(events: pd.DataFrame, open_: pd.DataFrame, spy, iwm, dead: set) -> pd.DataFrame:
    """Each lead at 2 / 5 / 20 days vs SPY: all events, survivors only (events on later-delisted names dropped),
    and the delisted names alone."""
    from src.k_discovery import leads as L
    if events is None or not len(events) or spy is None:
        return pd.DataFrame()
    rows = []
    for label, ev in (("with delisted", events), ("survivors only", events[~events["ticker"].isin(dead)]),
                      ("delisted names only", events[events["ticker"].isin(dead)])):
        if not len(ev):
            continue
        r = event_tests(ev, open_, spy, None)
        if r.empty:
            continue
        r = r[(r["period"] == "all") & (r["horizon_days"].isin([2, 5, 20]))]
        for x in r.to_dict("records"):
            rows.append({"lead": x["group"], "sample": label, "horizon_days": x["horizon_days"], "n": x["n"],
                         "mean_%": x["mean_%"], "t": x["t"],
                         "home": L.LEADS.get(x["group"], {}).get("horizon") == x["horizon_days"]})
    return pd.DataFrame(rows)


def lead_priors(ev: pd.DataFrame) -> pd.DataFrame:
    """Each lead at its home horizon vs SPY, all periods: mean (weekly-averaged), t, n, sd of event returns."""
    from src.k_discovery import leads as L
    rows = []
    if ev.empty:
        return pd.DataFrame(columns=["lead", "horizon", "mean", "t", "n", "sd", "period"])
    for lead, spec in L.LEADS.items():
        a = ev[(ev["group"] == lead) & (ev["horizon_days"] == spec["horizon"]) & (ev["period"] == "all") & (ev["benchmark"] == "SPY")]
        if a.empty:
            continue
        a = a.iloc[0]
        rows.append({"lead": lead, "horizon": spec["horizon"], "mean": a["mean_%"] / 100, "t": a["t"], "n": a["n"],
                     "sd": np.nan, "period": "pre-holdout"})
    return pd.DataFrame(rows)


def run(fetch: bool = False, save: bool = True, verbose: bool = True, feature_start: str = FEATURE_START) -> Dict:
    from . import holdout, smallcap
    from .build import build_features, load_prices
    from src.l_nlp.bakeoff import _md
    notes = []
    if fetch:
        try:
            r = smallcap.ensure_universe(verbose=verbose)
            notes.append(f"universe: {r}")
        except Exception as ex:
            notes.append(f"universe download failed: {type(ex).__name__}: {str(ex)[:300]}")
        if smallcap.membership_path.exists() and smallcap.mode() == "ishares_monthly":
            notes.append(f"prices: {smallcap.fetch_prices(verbose=verbose)}")
    if not smallcap.membership_path.exists() or not smallcap.prices_path.exists():
        return {"report": "No small-cap universe/prices on disk (run with --fetch from a machine that reaches iShares + Yahoo).\n" + "\n".join(notes)}

    # long price history for the event studies (insider clusters need years), shorter window for features.
    core = load_prices()
    sc = smallcap.load_prices()
    # benchmarks + members whose history lives in the core file (former S&P 500 names etc.)
    bench = core[core["ticker"].isin({"SPY", "IWM"} | set(smallcap.symbols_since()))]
    prices = pd.concat([bench, sc], ignore_index=True).drop_duplicates(["date", "ticker"], keep="first")
    # delisted names: after the last bar, hold the last close as the exit (src/i_pipeline/delisted.py), so a stock
    # that stopped trading inside a holding period still counts instead of silently dropping out.
    from . import delisted as DL
    dead = DL.load()
    dead_set = set(dead["ticker"]) & set(prices["ticker"])
    cal = pd.DatetimeIndex(sorted(bench.loc[bench["ticker"] == "SPY", "date"].unique())) if len(bench) else pd.DatetimeIndex([])
    syn = DL.hold_last_close(prices, dead[dead["ticker"].isin(dead_set)], cal)
    syn_idx = pd.MultiIndex.from_frame(syn[["date", "ticker"]]) if len(syn) else None
    if len(syn):
        prices = pd.concat([prices, syn.drop(columns=["synthetic"])], ignore_index=True)
        notes.append(f"delisted: {len(dead_set)} delisted names priced; last close held for {syn['ticker'].nunique()} after their last bar")
    op = prices.pivot_table(index="date", columns="ticker", values="open")
    dates = pd.DatetimeIndex(op.index[op["SPY"].notna()]) if "SPY" in op.columns else pd.DatetimeIndex(op.index)
    op = op.reindex(dates)
    have = set(prices["ticker"])
    cov = smallcap.coverage(dates, have)

    feats = build_features(prices=prices, universe="smallcap", only=["price", "news", "reaction", "reddit", "crowd", "nlp_meme"],
                           start=feature_start, verbose=verbose)
    if syn_idx is not None:
        feats = feats[~pd.MultiIndex.from_frame(feats[["date", "ticker"]]).isin(syn_idx)].reset_index(drop=True)
    # the held last close is only an EXIT: a decision on a delisted name's last real day would enter at a price
    # that never traded, so its labels are blanked (and its events dropped below).
    last_real = last_real_days(prices if syn_idx is None else prices[~pd.MultiIndex.from_frame(prices[["date", "ticker"]]).isin(syn_idx)], dead_set)
    feats = blank_unenterable(feats, last_real)
    feats = holdout.clip_for_research(feats)
    uni = universe_table(feats)
    tests = feature_tests(feats)

    # leads: flags on the feature window; insider clusters over the full price history.
    try:
        from .alt.insider import load_insider
        insider = load_insider()
    except Exception as ex:
        insider = None
        notes.append(f"insider data unavailable: {type(ex).__name__}")
    long_feats = feats
    if insider is not None and len(insider):
        # cluster events need only membership/tradability, not the other features: use a light frame since PRICE_START.
        from .smallcap import membership_mask, tradable_mask
        mm = membership_mask(dates, have).stack()
        tm = tradable_mask(prices[~prices["ticker"].isin(["SPY", "IWM"])]).reindex(index=dates).fillna(False).stack()
        both = (mm & tm.reindex(mm.index).fillna(False))
        both = both[both]
        long_feats = pd.DataFrame(list(both.index), columns=["date", "ticker"]).assign(tradable=True)
        long_feats = long_feats[long_feats["date"] < holdout.start()]
    ev_cl = lead_events(long_feats, insider, dates) if insider is not None and len(insider) else pd.DataFrame()
    ev_cl = ev_cl[ev_cl["group"] == "insider_cluster"] if len(ev_cl) else ev_cl
    ev_fe = lead_events(feats, None, dates)
    events = pd.concat([e for e in (ev_cl, ev_fe) if len(e)], ignore_index=True) if (len(ev_cl) or len(ev_fe)) else pd.DataFrame(columns=["day", "ticker", "group"])
    events = drop_unenterable(events, last_real)
    spy = op["SPY"] if "SPY" in op.columns else None
    iwm = op["IWM"] if "IWM" in op.columns else None
    ev = event_tests(events, op, spy, iwm) if len(events) and spy is not None else pd.DataFrame()
    pri = lead_priors(ev)
    surv = survivorship_compare(events, op, spy, iwm, dead_set)
    summ = pd.DataFrame()
    if len(ev):
        from .event_study import summary_table
        parts = []
        for b, g in ev.groupby("benchmark"):
            parts.append(summary_table(g).assign(benchmark=b))
        summ = pd.concat(parts, ignore_index=True)

    lab = feats.dropna(subset=["y_excess_5d"])
    period = f"{lab['date'].min().date()} to {lab['date'].max().date()}" if len(lab) else "no labelled days"
    bar = float(tests["pass_bar"].iloc[0]) if len(tests) else float("nan")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    passing = tests[(tests.get("status") == "PASS")] if len(tests) and "status" in tests.columns else pd.DataFrame()
    md = [f"# Small-cap re-test, {now}\n", smallcap.survivorship_note() + "\n",
          f"Feature sample (pre-holdout): {period}. Price coverage of member-days since {smallcap.PRICE_START}: "
          f"{cov.get('coverage_pct', float('nan')):.1f}%. Pass bar t >= {bar:.2f} ({len(tests)} feature x horizon tests). "
          f"{len(passing)} pass. Small sample: leads to watch, not verdicts.\n"]
    md += [f"- {n}" for n in notes] + [""]
    md += ["## Universe (median per quarter)\n", _md(uni, 0),
           "## Every feature on tradable small caps (1/2/5 days vs SPY)\n",
           "ic/t: daily rank IC, t from non-overlapping blocks. spread: top minus bottom fifth, % per horizon. "
           "oos_*/status: walk-forward.\n", _md(tests.head(60)),
           "## The four leads as event studies\n",
           "Mean excess return after the flag (weekly averages), vs SPY and vs IWM (the small-cap index: the size "
           "effect is removed). years_pos: calendar years with a positive mean (>= 10 events).\n", _md(summ, 2),
           "## Survivorship check: the leads with and without companies that later delisted\n",
           f"{len(dead_set)} delisted names in the price file. 'survivors only' drops every event on a name that later "
           "delisted, which is what the old universe measured. Home horizon, vs SPY.\n", _md(surv, 2),
           "## Priors handed to the nightly watchlist (home horizon, vs SPY; the watchlist halves them)\n", _md(pri, 4)]
    report = "\n".join(md)
    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"report_{now}.md").write_text(report, encoding="utf-8")
        (out_dir / "latest.md").write_text(report, encoding="utf-8")
        if len(tests):
            tests.to_csv(out_dir / f"features_{now}.csv", index=False)
        if len(ev):
            ev.to_csv(out_dir / f"events_{now}.csv", index=False)
        if len(pri):
            pri.to_csv(out_dir / "lead_priors.csv", index=False)
    # the raw pieces too, so the luck re-rank (luck_eval.py) can rebuild per-week series without redoing the work.
    if save and len(surv):
        surv.to_csv(out_dir / f"survivorship_{now}.csv", index=False)
    return {"report": report, "tests": tests, "events": ev, "priors": pri, "universe": uni, "survivorship": surv,
            "feats": feats, "lead_events": events, "open": op, "spy": spy, "iwm": iwm, "last_real": last_real}
