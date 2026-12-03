"""Free data downloads (run on the machine that runs the daily collector).

    prices    yfinance daily OHLCV for the fixed universe (incremental after the first run)
    earnings  yfinance earnings dates + EPS surprise (refreshed weekly)
    macro     FRED fredgraph.csv series, no API key (falls back to Yahoo proxies if FRED is unreachable)
    options   today's option-chain snapshot per stock (no free history exists, so we build our own)
    reddit    point-in-time copy of today's reddit rows (removes the engagement-refresh lookahead later)
"""
from __future__ import annotations

import io
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from . import paths
from .sources.macro import SERIES as FRED_SERIES
from .universe import ALL_SYMBOLS, ETFS, current_stock_symbols, price_symbols

UA = {"User-Agent": "Mozilla/5.0 (rtsa research script)"}


def _yf():
    import yfinance as yf  # imported lazily so the rest of the package works without it
    return yf


def _download_prices(symbols, start: str) -> pd.DataFrame:
    yf = _yf()
    rows = []
    for i in range(0, len(symbols), 200):  # chunks keep one bad batch from losing everything
        chunk = symbols[i:i + 200]
        px = yf.download(chunk, start=start, auto_adjust=False, group_by="ticker", threads=True, progress=False)
        if px is None or px.empty:
            continue
        lvl0 = set(px.columns.get_level_values(0))
        for t in chunk:
            if t not in lvl0:
                continue
            d = px[t].dropna(how="all").reset_index()
            if d.empty:
                continue
            d.columns = [str(c).lower().replace(" ", "_") for c in d.columns]
            d["ticker"] = t
            rows.append(d)
    if not rows:
        return pd.DataFrame()
    new = pd.concat(rows, ignore_index=True)
    new["date"] = pd.to_datetime(new["date"]).dt.strftime("%Y-%m-%d")
    return new


def fetch_prices(start: str = "2018-01-01", full: bool = False) -> pd.DataFrame:
    """Daily OHLCV for the legacy list + every S&P 500 member since 2017. Incremental: symbols already on
    disk only get the last ~10 days; symbols new to the file get full history."""
    paths.ensure_dirs()
    symbols = price_symbols()
    old = pd.read_csv(paths.prices_path) if paths.prices_path.exists() and not full else None
    frames = [] if old is None else [old]
    if old is not None and not old.empty:
        have = set(old["ticker"])
        recent = (pd.to_datetime(old["date"]).max() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        frames.append(_download_prices([s for s in symbols if s in have], recent))
        missing = [s for s in symbols if s not in have]
        if missing:
            print(f"  prices: {len(missing)} new symbols, downloading full history")
            frames.append(_download_prices(missing, start))
    else:
        frames.append(_download_prices(symbols, start))
    out = pd.concat([f for f in frames if f is not None and not f.empty], ignore_index=True)
    out = out.drop_duplicates(["date", "ticker"], keep="last").sort_values(["ticker", "date"])
    # the evening run can see a still-settling last bar; that's fine because the next run overwrites it.
    out.to_csv(paths.prices_path, index=False)
    return out


def fetch_membership(max_age_days: int = 7):
    """Point-in-time S&P 500 member list (free, GitHub). Refreshed weekly."""
    from .membership import download_membership
    p = paths.membership_path
    if p.exists() and (time.time() - p.stat().st_mtime) < max_age_days * 86400:
        return None
    return download_membership()


def fetch_earnings(max_age_days: int = 7, pause: float = 0.3) -> pd.DataFrame | None:
    paths.ensure_dirs()
    p = paths.earnings_path
    if p.exists() and (time.time() - p.stat().st_mtime) < max_age_days * 86400:
        return None
    yf = _yf()
    frames = [pd.read_csv(p)] if p.exists() else []
    # every stock we have prices for (incl. former S&P members, for point-in-time backtests).
    for t in [s for s in price_symbols() if s not in ETFS]:
        try:
            e = yf.Ticker(t).get_earnings_dates(limit=40)
            if e is None or e.empty:
                continue
            e = e.reset_index().rename(columns={"Earnings Date": "earnings_ts"})
            e.columns = [str(c).lower().replace(" ", "_").replace("(%)", "pct") for c in e.columns]
            e["ticker"] = t
            frames.append(e)
        except Exception as ex:  # one bad ticker shouldn't stop the run
            print(f"  earnings: {t} failed ({ex})")
        time.sleep(pause)
    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    out["earnings_ts"] = out["earnings_ts"].astype(str)
    out = out.drop_duplicates(["ticker", "earnings_ts"], keep="last")
    out.to_csv(p, index=False)
    return out


def fetch_fred() -> pd.DataFrame:
    paths.ensure_dirs()
    frames = []
    for s in FRED_SERIES:
        r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}", timeout=20, headers=UA)
        r.raise_for_status()
        f = pd.read_csv(io.StringIO(r.text))
        f.columns = ["date", "value"]
        f["series"] = s
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(paths.fred_path, index=False)
    return out


YAHOO_MACRO = {"^VIX": "VIXCLS", "^TNX": "DGS10", "^IRX": "DGS3MO", "DX-Y.NYB": "DTWEXBGS", "CL=F": "DCOILWTICO",
               "HYG": "_HYG", "IEF": "_IEF"}


def fetch_macro_yahoo(start: str = "2017-06-01") -> pd.DataFrame:
    """Fallback when FRED doesn't answer: the same series via Yahoo proxies, saved in FRED's format.
    10y-2y becomes 10y-3m (Yahoo has no 2y), and the HY spread becomes 100 * IEF/HYG (rises when junk
    bonds lag treasuries)."""
    paths.ensure_dirs()
    px = _yf().download(list(YAHOO_MACRO), start=start, auto_adjust=True, progress=False)["Close"]
    px = px.rename(columns=YAHOO_MACRO)
    px["T10Y2Y"] = px["DGS10"] - px["DGS3MO"]
    px["BAMLH0A0HYM2"] = 100 * (px["_IEF"] / px["_HYG"])
    px = px.drop(columns=["_HYG", "_IEF"])
    long = px.reset_index().melt(id_vars=px.index.name or "Date", var_name="series", value_name="value")
    long = long.rename(columns={px.index.name or "Date": "date"})
    long["date"] = pd.to_datetime(long["date"]).dt.strftime("%Y-%m-%d")
    long = long.dropna()
    long.to_csv(paths.fred_path, index=False)
    return long


def fetch_macro() -> pd.DataFrame:
    """FRED first (official data); Yahoo proxies if FRED is down or blocked."""
    try:
        return fetch_fred()
    except Exception as ex:
        print(f"  FRED unavailable ({type(ex).__name__}); using Yahoo macro proxies")
        return fetch_macro_yahoo()


def snapshot_options(min_days: int = 7) -> pd.DataFrame | None:
    """Save one row per stock: ATM IV of the nearest expiry >= min_days out, put/call volume and OI."""
    paths.ensure_dirs()
    yf = _yf()
    today = datetime.now(timezone.utc).astimezone().date()
    rows = []
    for t in current_stock_symbols() + ["SPY", "QQQ", "IWM"]:
        try:
            tk = yf.Ticker(t)
            exps = [e for e in tk.options if (pd.Timestamp(e).date() - today).days >= min_days]
            if not exps:
                continue
            ch = tk.option_chain(exps[0])
            spot = tk.fast_info.get("lastPrice") or tk.history(period="1d")["Close"].iloc[-1]
            calls, puts = ch.calls, ch.puts
            atm = lambda df: df.iloc[(df["strike"] - spot).abs().argsort()[:2]]["impliedVolatility"].mean()
            rows.append({
                "date": today.isoformat(), "ticker": t, "expiry": exps[0], "spot": spot,
                "atm_iv": np.nanmean([atm(calls), atm(puts)]),
                "call_volume": calls["volume"].fillna(0).sum(), "put_volume": puts["volume"].fillna(0).sum(),
                "call_oi": calls["openInterest"].fillna(0).sum(), "put_oi": puts["openInterest"].fillna(0).sum(),
            })
        except Exception as ex:
            print(f"  options: {t} failed ({ex})")
        time.sleep(0.2)
    if not rows:
        return None
    out = pd.DataFrame(rows)
    out.to_csv(paths.options_dir / f"options_{today:%Y%m%d}.csv", index=False)
    return out


def snapshot_reddit(days_back: int = 3) -> None:
    """Copy the last few days of reddit_daily_all as they look *right now* (point-in-time record)."""
    if not paths.reddit_daily_path.exists():
        return
    paths.ensure_dirs()
    d = pd.read_csv(paths.reddit_daily_path)
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days_back)).date().isoformat()
    d = d[d["date"].astype(str) >= cutoff]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    d.assign(snapshot_utc=stamp).to_csv(paths.reddit_snapshots_dir / f"reddit_asof_{stamp}.csv", index=False)


def fetch_alpaca_news():
    """Alpaca/Benzinga headlines for the stocks we track (needs the free paper keys in .env)."""
    from .news import fetch_news, has_news
    # the daily job only tops up recent weeks; the multi-year history is a one-off:
    #   python scripts/pipeline/run_input_pipeline.py news-backfill --start 2020-01-01
    start = None if has_news() else (datetime.now(timezone.utc) - timedelta(days=45)).strftime("%Y-%m-%d")
    return fetch_news(start=start or "2020-01-01", symbols=None, only_recent=has_news())


def fetch_all(options: bool = True) -> None:
    steps = [("S&P 500 membership", fetch_membership), ("prices", fetch_prices), ("macro", fetch_macro), ("earnings", fetch_earnings), ("news", fetch_alpaca_news),
             ("reddit snapshot", snapshot_reddit)]
    if options:
        steps.append(("options snapshot", snapshot_options))
    for name, fn in steps:
        try:
            fn()
            print(f"  fetched {name}")
        except Exception as ex:
            print(f"  fetch {name} failed: {ex}")
