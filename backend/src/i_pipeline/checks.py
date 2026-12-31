"""Nightly data checks (pandera): catch broken data before it is scored, without ever stopping the run.

Three kinds of check, each a row in data/pipeline/checks/latest.csv with level OK / WARN / FAIL:

  1. feature store shape (pandera schema): date and ticker present, one row per stock per day, labels in a
     believable range (a 5-day excess return under -95% or over +300% is a data error), no infinite values.
  2. raw feeds fresh: the newest Reddit day, price bar and news headline are recent, and tonight's Reddit
     day has a normal number of rows (a night where Reddit returned zero posts shows up here).
  3. inputs that went quiet: for every source, the share of stocks with a non-zero value tonight vs its
     median over the previous 20 trading days. A drop below QUIET_RATIO of normal is a WARN.

FAIL means the numbers tonight are probably wrong (the model still runs and the report says so at the top,
but the paper book does not rebalance on them; exit rules still run).
WARN means something looks unusual. The evening step `checks` runs this after the model step, inside _step.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
import pandas as pd

from . import paths

checks_dir = paths.pipeline_dir / "checks"
latest_path = checks_dir / "latest.csv"

QUIET_RATIO = 0.25      # tonight below 25% of a source's normal coverage -> WARN
QUIET_MIN_NORMAL = 0.02 # ignore sources that are normally on for under 2% of stocks (sparse events)
LOOKBACK = 20
STALE_DAYS = {"reddit": 2, "prices": 4, "news": 4}   # calendar days (prices: weekends + a holiday)
LABEL_RANGE = (-0.95, 3.0)
_MULTIDAY = re.compile(r"_(z)?\d+d?(_|$)|_x_")


def _row(check: str, level: str, detail: str) -> dict:
    return {"check": check, "level": level, "detail": detail}


def schema_checks(feats: pd.DataFrame) -> List[dict]:
    import pandera.pandas as pa
    labels = [c for c in feats.columns if c.startswith("y_")]
    cols = {"date": pa.Column(nullable=False), "ticker": pa.Column(str, nullable=False)}
    for c in labels:
        cols[c] = pa.Column(float, pa.Check.in_range(*LABEL_RANGE), nullable=True, coerce=True)
    num = [c for c in feats.columns if c not in labels and c not in ("date", "ticker") and feats[c].dtype.kind == "f"]
    schema = pa.DataFrameSchema(cols, unique=["date", "ticker"], strict=False)
    out = []
    try:
        schema.validate(feats, lazy=True)
        out.append(_row("feature store schema", "OK", f"{len(feats):,} rows, {len(labels)} labels checked"))
    except pa.errors.SchemaErrors as ex:
        fc = ex.failure_cases
        for (col, chk), g in fc.groupby([fc["column"].astype(str), fc["check"].astype(str)]):
            out.append(_row(f"schema: {col}", "FAIL", f"{chk}: {len(g)} bad value(s), e.g. {g['failure_case'].astype(str).head(3).tolist()}"))
    inf = [c for c in num if np.isinf(feats[c].to_numpy(dtype=float, na_value=np.nan)).any()]
    if inf:
        out.append(_row("infinite values", "FAIL", f"{len(inf)} input(s): {', '.join(inf[:8])}"))
    return out


def quiet_sources(feats: pd.DataFrame, lookback: int = LOOKBACK) -> List[dict]:
    """Share of stocks with a non-zero value per source per day; tonight vs the previous `lookback` days."""
    dates = sorted(feats["date"].unique())[-(lookback + 1):]
    if len(dates) < 5:
        return [_row("inputs went quiet", "OK", "not enough days to compare yet")]
    recent = feats[feats["date"].isin(dates)]
    # only same-day features: multi-day windows (_5d, _20d, _z20 ...) keep old values alive after a feed stops.
    cols = [c for c in recent.columns if "." in c and recent[c].dtype.kind in "fi" and not _MULTIDAY.search(c)]
    out = []
    by_src = {}
    for c in cols:
        by_src.setdefault(c.split(".")[0], []).append(c)
    last = dates[-1]
    for src, cs in sorted(by_src.items()):
        v = recent[cs].to_numpy(dtype=float, na_value=np.nan)
        on = pd.Series(((~np.isnan(v)) & (v != 0)).any(axis=1), index=recent.index)
        share = on.groupby(recent["date"]).mean()
        normal = float(share.iloc[:-1].median()) if len(share) > 1 else np.nan
        tonight = float(share.get(last, np.nan))
        if normal == normal and normal >= QUIET_MIN_NORMAL and tonight < QUIET_RATIO * normal:
            out.append(_row(f"input quiet: {src}", "WARN",
                            f"{tonight:.0%} of stocks have a value tonight vs {normal:.0%} normally"))
    if not out:
        out.append(_row("inputs went quiet", "OK", f"{len(by_src)} sources at normal coverage"))
    return out


def raw_feed_checks(today: Optional[pd.Timestamp] = None) -> List[dict]:
    # default: the last COMPLETE UTC day. Reddit rows are dated by the post's UTC day and the scheduled run often
    # starts hours after midnight UTC, so "today" would hold only a few hours of posts and look like a failure.
    today = (today or pd.Timestamp((datetime.now(timezone.utc) - pd.Timedelta(days=1)).date())).normalize()
    out = []
    # Reddit: newest day, and tonight's row count vs normal.
    try:
        if paths.reddit_daily_path.exists():
            d = pd.read_csv(paths.reddit_daily_path, usecols=["date"])
            n = pd.to_datetime(d["date"]).dt.normalize().value_counts().sort_index()
            newest = n.index.max()
            age = (today - newest).days
            # tonight's collection day counts even when it is missing from the file (0 rows): a night where Reddit
            # returned nothing must not be judged by yesterday's good day.
            tonight = int(n.get(today, 0))
            prior = n[n.index < today]
            normal = float(prior.iloc[-14:].median()) if len(prior) else np.nan
            if age > STALE_DAYS["reddit"]:
                out.append(_row("reddit fresh", "FAIL", f"newest Reddit day is {newest.date()} ({age} days old): no posts collected since"))
            elif normal == normal and tonight < QUIET_RATIO * normal:
                out.append(_row("reddit fresh", "FAIL" if tonight == 0 else "WARN",
                                f"{tonight} ticker rows for {today.date()} vs ~{normal:.0f} normally"))
            else:
                out.append(_row("reddit fresh", "OK", f"{tonight} ticker rows for {today.date()} (normal ~{normal:.0f})"))
        else:
            out.append(_row("reddit fresh", "FAIL", "no Reddit table on disk"))
    except Exception as ex:
        out.append(_row("reddit fresh", "WARN", f"could not read: {type(ex).__name__}"))
    # prices: newest bar date.
    try:
        if paths.prices_path.exists():
            p = pd.read_csv(paths.prices_path, usecols=["date", "ticker"])
            newest = pd.to_datetime(p["date"]).max()
            age = (today - newest).days
            n_new = int((pd.to_datetime(p["date"]) == newest).sum())
            out.append(_row("prices fresh", "FAIL" if age > STALE_DAYS["prices"] else "OK",
                            f"newest bar {newest.date()} ({age} days old), {n_new} tickers on it"))
    except Exception as ex:
        out.append(_row("prices fresh", "WARN", f"could not read: {type(ex).__name__}"))
    # prices fallback: did Yahoo miss live names tonight that Alpaca had to fill?
    try:
        from .fetch import price_fallback_log
        if price_fallback_log.exists():
            lg = pd.read_csv(price_fallback_log)
            lg = lg[pd.to_datetime(lg["run_utc"], utc=True).dt.tz_convert(None).dt.normalize() >= today - pd.Timedelta(days=1)]
            filled = int(lg["alpaca_filled"].sum()) if len(lg) else 0
            if filled:
                out.append(_row("prices from Alpaca", "WARN", f"Yahoo missed names tonight; Alpaca filled {filled} "
                                f"({', '.join(sorted(set(lg['feed'].dropna().astype(str))))}). Volume may differ slightly."))
    except Exception:
        pass
    # news: newest headline.
    try:
        files = sorted(paths.news_dir.glob("news_*.csv.gz")) or ([paths.news_path] if paths.news_path.exists() else [])
        if files:
            nw = pd.read_csv(files[-1], usecols=["created_at"])
            newest = pd.to_datetime(nw["created_at"], utc=True, errors="coerce").max()
            age = (today.tz_localize("UTC") - newest.normalize()).days if newest == newest else 999
            out.append(_row("news fresh", "WARN" if age > STALE_DAYS["news"] else "OK", f"newest headline {newest.date() if newest == newest else '?'}"))
    except Exception as ex:
        out.append(_row("news fresh", "WARN", f"could not read: {type(ex).__name__}"))
    return out


def run(feats: Optional[pd.DataFrame] = None, today: Optional[pd.Timestamp] = None, save: bool = True) -> pd.DataFrame:
    rows = raw_feed_checks(today)
    if feats is not None and len(feats):
        for fn in (schema_checks, quiet_sources):
            try:
                rows += fn(feats)
            except Exception as ex:   # a broken check is itself a warning, never a crash
                rows.append(_row(fn.__name__, "WARN", f"check could not run: {type(ex).__name__}: {str(ex)[:120]}"))
    out = pd.DataFrame(rows, columns=["check", "level", "detail"])
    if save:
        checks_dir.mkdir(parents=True, exist_ok=True)
        stamp = (today or pd.Timestamp.now()).strftime("%Y%m%d")
        out.to_csv(checks_dir / f"checks_{stamp}.csv", index=False)
        out.to_csv(latest_path, index=False)
    return out


def failures(t: pd.DataFrame) -> List[str]:
    """Names of tonight's FAIL checks. Any of them stops the paper book from rebalancing (h_trade/paper_trader.py)."""
    return t.loc[t["level"] == "FAIL", "check"].astype(str).tolist()


def summary(t: pd.DataFrame) -> str:
    c = t["level"].value_counts().to_dict()
    bad = t[t["level"] != "OK"]["check"].tolist()
    return f"{c.get('FAIL', 0)} fail, {c.get('WARN', 0)} warn" + (f": {', '.join(bad[:6])}" if bad else "")
