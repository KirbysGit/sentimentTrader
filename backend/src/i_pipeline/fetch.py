"""Free data downloads (run on the machine that runs the daily collector).

    prices    yfinance daily OHLCV for the fixed universe (incremental after the first run); names Yahoo
              misses are filled from Alpaca's free daily bars (download_prices_alpaca)
    earnings  yfinance earnings dates + EPS surprise (refreshed weekly)
    macro     FRED fredgraph.csv series, no API key (falls back to Yahoo proxies if FRED is unreachable)
    options   today's option-chain snapshot per stock (no free history exists, so we build our own)
    calendar  point-in-time earnings calendar for the next 2 weeks (Nasdaq, free; then Alpha Vantage's free
              calendar if ALPHA_VANTAGE_API_KEY is set; then the yfinance dates on disk)
    reddit    point-in-time copy of today's reddit rows (removes the engagement-refresh lookahead later)
"""
from __future__ import annotations

import io
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd
import requests

from . import paths
from .sources.macro import SERIES as FRED_SERIES
from .universe import ALL_SYMBOLS, ETFS, current_stock_symbols, price_symbols

UA = {"User-Agent": "Mozilla/5.0 (rtsa research script)"}

NY_TZ = "America/New_York"
SESSION_SETTLED_HOUR = 16.25   # 4:15 PM New York: a day's bar and option chains count as finished after this


def session_day(now: Optional[datetime] = None):
    """The market day a nightly run belongs to: the latest weekday whose 4:15 PM New York close has passed.

    GitHub starts the 6:17 PM ET nightly anywhere from on time to ~13 h late (often 4-7 AM ET the next
    morning), so "today's date" on the runner is usually the *next* day, and Friday's run lands on a
    Saturday. Snapshot files are labeled with this day instead, so they line up with that day's prices no
    matter when the run starts. Exchange holidays aren't known here; a holiday-labeled file is ignored by
    the input builder like a weekend one (rare, and no worse than before)."""
    ts = pd.Timestamp(now or datetime.now(timezone.utc))
    ny = (ts if ts.tzinfo else ts.tz_localize("UTC")).tz_convert(NY_TZ)   # naive times are taken as UTC
    day = ny.normalize().tz_localize(None)
    if ny.hour + ny.minute / 60.0 < SESSION_SETTLED_HOUR:
        day -= pd.Timedelta(days=1)
    while day.weekday() >= 5:
        day -= pd.Timedelta(days=1)
    return day.date()


def snapshot_day(now: Optional[datetime] = None):
    """The day a snapshot (option chains, earnings calendar) is filed under. Before the 9:30 AM open it still
    shows the last close, so it belongs to session_day(). From the open on it carries the live session's
    trading, so it is filed under that (still running) day: filing it under the previous day would let the
    previous day's 5-day label, which enters at this morning's open, see information from after its entry."""
    ts = pd.Timestamp(now or datetime.now(timezone.utc))
    ny = (ts if ts.tzinfo else ts.tz_localize("UTC")).tz_convert(NY_TZ)
    if ny.weekday() < 5 and ny.hour + ny.minute / 60.0 >= 9.5:
        return ny.normalize().tz_localize(None).date()
    return session_day(now)


def settled_fetch(snapshot_utc: pd.Series, day: pd.Series) -> pd.Series:
    """True where a row was fetched after its day's 4:15 PM New York close (or has no fetch time: the
    pre-2026-12 PC runs, which ran at 6 PM). Those rows show the finished session; others show it mid-day."""
    ts = pd.to_datetime(snapshot_utc, utc=True, errors="coerce").dt.tz_convert(NY_TZ).dt.tz_localize(None)
    close = pd.to_datetime(day.astype(str).str[:10]) + pd.Timedelta(hours=SESSION_SETTLED_HOUR)
    return ts.isna() | (ts >= close)


def best_snapshot_rows(d: pd.DataFrame) -> pd.DataFrame:
    """One row per (date, ticker): a fetch after that day's close beats a mid-day one; among those the earliest
    (closest to the close) wins."""
    if d.empty or "snapshot_utc" not in d.columns:
        return d.drop_duplicates(["date", "ticker"], keep="last")
    key = (~settled_fetch(d["snapshot_utc"], d["date"])).astype(int)
    return (d.assign(_mid=key).sort_values(["_mid", "snapshot_utc"], na_position="first")
             .drop_duplicates(["date", "ticker"], keep="first").drop(columns="_mid"))


def drop_unfinished_bars(px: pd.DataFrame, now: Optional[datetime] = None) -> pd.DataFrame:
    """Remove daily bars for a New York day whose session hasn't settled yet (a run that starts after the
    9:30 AM open would otherwise get a half-day "close" from Yahoo or Alpaca and file it as a full day)."""
    if px is None or px.empty or "date" not in px.columns:
        return px
    settled = session_day(now).isoformat()
    keep = px["date"].astype(str).str[:10] <= settled
    n = int((~keep).sum())
    if n:
        print(f"  prices: dropped {n} unfinished bars dated after {settled} (market still open)")
    return px[keep]


def _yf():
    import yfinance as yf  # imported lazily so the rest of the package works without it
    return yf


def _download_prices(symbols, start: str) -> pd.DataFrame:
    """Daily OHLCV from Yahoo (yfinance); names Yahoo doesn't return (blocked, rate-limited, a bad batch) are
    filled from Alpaca's free market data when the Alpaca keys are set (RTSA_ALPACA_PRICES=0 turns that off)."""
    rows = []
    try:
        yf = _yf()
    except Exception as ex:
        print(f"  prices: yfinance unavailable ({type(ex).__name__})")
        yf = None
    for i in range(0, len(symbols), 200):  # chunks keep one bad batch from losing everything
        chunk = symbols[i:i + 200]
        if yf is None:
            break
        try:
            px = yf.download(chunk, start=start, auto_adjust=False, group_by="ticker", threads=True, progress=False)
        except Exception as ex:
            print(f"  prices: Yahoo batch failed ({type(ex).__name__}: {str(ex)[:80]})")
            continue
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
    got = {str(r["ticker"].iloc[0]) for r in rows}
    missing = [t for t in symbols if t not in got]
    if missing and _alpaca_prices_on():
        alp = download_prices_alpaca(missing, start)
        _log_fallback(len(symbols), len(missing), alp)
        if len(alp):
            rows.append(alp)
    if not rows:
        return pd.DataFrame()
    new = pd.concat(rows, ignore_index=True)
    new["date"] = pd.to_datetime(new["date"]).dt.strftime("%Y-%m-%d")
    return drop_unfinished_bars(new)


# ---- Alpaca fallback for daily prices (free Basic plan; same paper keys as the news feed) -------------------
ALPACA_BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
price_fallback_log = paths.market_dir / "price_fallback_log.csv"


def _alpaca_prices_on() -> bool:
    import os
    return os.getenv("RTSA_ALPACA_PRICES", "1").strip().lower() not in ("0", "false", "no", "off")


def _alpaca_bars(symbols, start: str, adjustment: str, feed: str, headers: dict, session=None,
                 asof: Optional[str] = None) -> pd.DataFrame:
    """One adjustment of daily bars for many symbols, all pages. Symbols in Yahoo spelling (BRK-B).
    asof: a past day the symbols were in use, so a delisted or reused symbol returns that company's bars
    ("-" = no symbol mapping). Default: today's companies."""
    sess = session or requests.Session()
    to_alp = {s: s.replace("-", ".") for s in symbols}
    back = {v: k for k, v in to_alp.items()}
    # the free plan serves consolidated (SIP) history older than 15 minutes; tonight's bar is long finished.
    end = (datetime.now(timezone.utc) - timedelta(minutes=16)).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = []
    for i in range(0, len(symbols), 100):
        chunk = [to_alp[s] for s in symbols[i:i + 100]]
        params = {"symbols": ",".join(chunk), "timeframe": "1Day", "start": start, "end": end,
                  "adjustment": adjustment, "feed": feed, "limit": 10000}
        if asof:
            params["asof"] = asof
        while True:
            r = sess.get(ALPACA_BARS_URL, params=params, headers=headers, timeout=30)
            r.raise_for_status()
            js = r.json() or {}
            for sym, bars in (js.get("bars") or {}).items():
                for b in bars or []:
                    out.append({"ticker": back.get(sym, sym.replace(".", "-")), "t": b.get("t"), "open": b.get("o"),
                                "high": b.get("h"), "low": b.get("l"), "close": b.get("c"), "volume": b.get("v")})
            tok = js.get("next_page_token")
            if not tok:
                break
            params["page_token"] = tok
            time.sleep(0.35)   # 200 calls/minute on the free plan
        time.sleep(0.35)
    if not out:
        return pd.DataFrame(columns=["ticker", "date", "open", "high", "low", "close", "volume"])
    d = pd.DataFrame(out)
    d["date"] = pd.to_datetime(d.pop("t"), utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    return drop_unfinished_bars(d)   # every Alpaca caller (price fallback, delisted names) gets finished bars only


def download_prices_alpaca(symbols, start: str, session=None) -> pd.DataFrame:
    """Daily bars in Yahoo's layout (date, open/high/low/close split-adjusted, adj_close also dividend-adjusted,
    volume). Consolidated feed first, IEX-only if the plan refuses it (IEX volume is a slice of the market's)."""
    from .news import alpaca_keys
    headers = alpaca_keys()
    syms = [s for s in symbols if s and not any(ch in s for ch in "^=")]
    if not headers or not syms:
        return pd.DataFrame()
    for feed in ("sip", "iex"):
        try:
            px = _alpaca_bars(syms, start, "split", feed, headers, session)
            if px.empty:
                continue
            adj = _alpaca_bars(syms, start, "all", feed, headers, session)[["ticker", "date", "close"]]
            px = px.merge(adj.rename(columns={"close": "adj_close"}), on=["ticker", "date"], how="left")
            px["price_source"] = f"alpaca_{feed}"
            print(f"  prices: Alpaca ({feed}) filled {px['ticker'].nunique()} of {len(syms)} names Yahoo missed")
            return px
        except requests.HTTPError as ex:
            print(f"  prices: Alpaca {feed} refused ({ex.response.status_code if ex.response is not None else '?'})")
        except Exception as ex:
            print(f"  prices: Alpaca {feed} failed ({type(ex).__name__}: {str(ex)[:80]})")
    return pd.DataFrame()


def _log_fallback(n_asked: int, n_missing: int, alp: pd.DataFrame) -> None:
    try:
        paths.ensure_dirs()
        row = pd.DataFrame([{"run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "asked": n_asked,
                             "yahoo_missing": n_missing, "alpaca_filled": int(alp["ticker"].nunique()) if len(alp) else 0,
                             "feed": str(alp["price_source"].iloc[0]) if len(alp) else ""}])
        if price_fallback_log.exists():
            row = pd.concat([pd.read_csv(price_fallback_log), row], ignore_index=True).tail(500)
        row.to_csv(price_fallback_log, index=False)
    except Exception:
        pass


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


def _iv_near(df: pd.DataFrame, strike: float) -> float:
    """Implied vol of the two listed strikes closest to `strike` (yfinance IVs of 0 or ~0 are junk)."""
    d = df[(df["impliedVolatility"] > 0.01) & (df["impliedVolatility"] < 5)]
    if d.empty:
        return np.nan
    return float(d.iloc[(d["strike"] - strike).abs().argsort()[:2]]["impliedVolatility"].mean())


def _pick_expiries(expiries, today, min_days: int = 7, target_days: int = 30):
    """Nearest expiry >= min_days out, and the one closest to ~30 days (may be the same)."""
    ok = [(e, (pd.Timestamp(e).date() - today).days) for e in expiries]
    ok = [(e, d) for e, d in ok if d >= min_days]
    if not ok:
        return None, None
    near = ok[0][0]
    t30 = min(ok, key=lambda x: abs(x[1] - target_days))[0]
    return near, t30


def options_symbols() -> list:
    """Which names get an options snapshot. RTSA_OPTIONS_UNIVERSE=legacy -> the fixed ~110-name list only
    (fast, ~3 min); default 'sp500' -> legacy list + today's S&P 500 members (~550 names, ~15 min)."""
    import os
    from .universe import ETFS, STOCKS
    mode = os.getenv("RTSA_OPTIONS_UNIVERSE", "sp500").strip().lower()
    base = (STOCKS if mode == "legacy" else current_stock_symbols())
    extra = [e for e in ETFS if e not in base]
    return list(dict.fromkeys(base + extra))


def snapshot_options(min_days: int = 7, pause: float = 0.2, symbols=None) -> pd.DataFrame | None:
    """One row per name per day, from free yfinance option chains. There is no free options *history*,
    so every missed evening is a day lost for good; that's why this runs first in the evening job.

    Columns: spot, nearest expiry >= 7 days (atm_iv, put/call volume and open interest, as before) plus
    the expiry closest to 30 days: iv_30d (ATM), put_iv_90 / call_iv_110 (IV at 90% / 110% strikes) and
    skew_30d = put_iv_90 - call_iv_110 (how much extra the crowd pays for crash protection).

    Labeled with snapshot_day(), not the runner's date (see session_day / snapshot_day). snapshot_utc keeps the real fetch time.
    Resumable: names already in the session's file are skipped, so a re-run only fills the gaps."""
    paths.ensure_dirs()
    yf = _yf()
    today = datetime.now(timezone.utc).astimezone().date()   # real date: days to expiry
    label = snapshot_day()                                      # the market day this snapshot belongs to
    out_path = paths.options_dir / f"options_{label:%Y%m%d}.csv"
    have = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame()
    # a name only counts as done if its row was fetched after the close: a late run that started after the open
    # filed mid-day chains under today, and tonight's run must still replace them with the finished session
    if not have.empty and "snapshot_utc" in have.columns:
        done = set(have.loc[settled_fetch(have["snapshot_utc"], have["date"]), "ticker"])
    else:
        done = set(have["ticker"]) if not have.empty else set()
    rows, failed = [], 0
    for t in (symbols or options_symbols()):
        if t in done:
            continue
        try:
            tk = yf.Ticker(t)
            near, t30 = _pick_expiries(tk.options, today, min_days)
            if not near:
                continue
            spot = tk.fast_info.get("lastPrice") or tk.history(period="1d")["Close"].iloc[-1]
            ch = tk.option_chain(near)
            calls, puts = ch.calls, ch.puts
            row = {
                "date": label.isoformat(), "ticker": t, "expiry": near, "spot": spot,
                "atm_iv": np.nanmean([_iv_near(calls, spot), _iv_near(puts, spot)]),
                "call_volume": calls["volume"].fillna(0).sum(), "put_volume": puts["volume"].fillna(0).sum(),
                "call_oi": calls["openInterest"].fillna(0).sum(), "put_oi": puts["openInterest"].fillna(0).sum(),
                "expiry_30d": t30,
            }
            ch30 = ch if t30 == near else tk.option_chain(t30)
            row["iv_30d"] = np.nanmean([_iv_near(ch30.calls, spot), _iv_near(ch30.puts, spot)])
            row["put_iv_90"] = _iv_near(ch30.puts, 0.9 * spot)
            row["call_iv_110"] = _iv_near(ch30.calls, 1.1 * spot)
            row["skew_30d"] = row["put_iv_90"] - row["call_iv_110"]
            row["snapshot_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows.append(row)
        except Exception as ex:
            failed += 1
            print(f"  options: {t} failed ({type(ex).__name__}: {str(ex)[:80]})")
        time.sleep(pause)
        if len(rows) and len(rows) % 50 == 0:  # save as we go so a crash keeps what we have
            pd.concat([have, pd.DataFrame(rows)], ignore_index=True).to_csv(out_path, index=False)
    out = pd.concat([have, pd.DataFrame(rows)], ignore_index=True)
    if out.empty:
        return None
    out = best_snapshot_rows(out)
    out.to_csv(out_path, index=False)
    print(f"  options: {len(rows)} new names today ({len(out)} in file, {failed} failed)")
    return out


NASDAQ_EARNINGS_URL = "https://api.nasdaq.com/api/calendar/earnings"
NASDAQ_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                                "Chrome/124.0 Safari/537.36", "Accept": "application/json, text/plain, */*",
                  "Origin": "https://www.nasdaq.com", "Referer": "https://www.nasdaq.com/"}


def _nasdaq_earnings_day(day) -> pd.DataFrame:
    r = requests.get(NASDAQ_EARNINGS_URL, params={"date": f"{day:%Y-%m-%d}"}, headers=NASDAQ_HEADERS, timeout=20)
    r.raise_for_status()
    rows = ((r.json() or {}).get("data") or {}).get("rows") or []
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    keep = {"symbol": "ticker", "time": "time", "epsForecast": "eps_forecast", "noOfEsts": "n_estimates",
            "fiscalQuarterEnding": "fiscal_quarter", "marketCap": "market_cap", "lastYearEPS": "last_year_eps"}
    d = d[[c for c in keep if c in d.columns]].rename(columns=keep)
    d["report_date"] = f"{day:%Y-%m-%d}"
    d["ticker"] = d["ticker"].astype(str).str.strip().str.replace(".", "-", regex=False)
    if "time" in d.columns:  # time-pre-market / time-after-hours / time-not-supplied
        d["time"] = d["time"].astype(str).str.replace("time-", "", regex=False)
    return d


AV_URL = "https://www.alphavantage.co/query"


def _alphavantage_earnings(first, last) -> pd.DataFrame:
    """Alpha Vantage's free EARNINGS_CALENDAR (one request = every US report in the next 3 months, CSV; free key,
    25 requests a day): the backup when Nasdaq's calendar doesn't answer (it has timed out from GitHub's runners
    every night since Dec 17 2026). Columns: symbol, name, reportDate, fiscalDateEnding, estimate, currency, and on
    newer answers timeOfTheDay. Errors never carry the URL (it holds the key)."""
    key = (os.getenv("ALPHA_VANTAGE_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("ALPHA_VANTAGE_API_KEY not set")
    try:
        r = requests.get(AV_URL, params={"function": "EARNINGS_CALENDAR", "horizon": "3month", "apikey": key},
                         timeout=30)
    except requests.RequestException as ex:
        raise RuntimeError(f"alphavantage {type(ex).__name__}") from None
    if r.status_code != 200:
        raise RuntimeError(f"alphavantage HTTP {r.status_code}")
    text = r.text.lstrip("\ufeff")
    if not text.startswith("symbol"):      # over the daily quota / bad key: a short JSON note instead of the CSV
        raise RuntimeError("alphavantage: " + text.replace(key, "***")[:100].replace("\n", " "))
    d = pd.read_csv(io.StringIO(text))
    if d.empty:
        return pd.DataFrame()
    out = pd.DataFrame({"ticker": d["symbol"].astype(str).str.strip().str.replace(".", "-", regex=False),
                        "report_date": pd.to_datetime(d["reportDate"], errors="coerce").dt.strftime("%Y-%m-%d"),
                        "eps_forecast": pd.to_numeric(d.get("estimate"), errors="coerce")})
    if "fiscalDateEnding" in d.columns:
        out["fiscal_quarter"] = d["fiscalDateEnding"].astype(str)
    if "timeOfTheDay" in d.columns:        # pre-market / post-market (same words as Nasdaq's, after-hours for post)
        t = d["timeOfTheDay"].astype(str).str.strip().str.lower()
        out["time"] = t.replace({"post-market": "after-hours", "nan": "not-supplied", "": "not-supplied"})
    else:
        out["time"] = "not-supplied"
    out = out.dropna(subset=["report_date"])
    return out[(out["report_date"] >= f"{first:%Y-%m-%d}") & (out["report_date"] <= f"{last:%Y-%m-%d}")]


def snapshot_earnings_calendar(days_ahead: int = 14) -> pd.DataFrame | None:
    """Point-in-time earnings calendar: the reports scheduled for the next ~2 weeks *as known tonight*.
    Free sources only: Nasdaq's public calendar (one request per day, every US stock, with time of day
    and EPS forecast); if that fails, Alpha Vantage's free calendar (every US stock, EPS forecast, one request);
    if that fails too, the upcoming dates already in earnings_dates.csv (yfinance, our universe only).
    The `source` column says which one tonight's file came from (the nightly health check warns on yfinance).
    Yahoo overwrites past schedules, so this record of when dates were announced or moved can't be
    rebuilt later. Written to data/market/earnings_calendar/earnings_cal_YYYYMMDD.csv."""
    paths.ensure_dirs()
    asof = snapshot_day()   # the market day this calendar is "as known" on (see snapshot_day)
    days = pd.bdate_range(asof + timedelta(days=1), periods=days_ahead)
    frames, src = [], "nasdaq"
    try:
        for d in days:
            frames.append(_nasdaq_earnings_day(d))
            time.sleep(0.5)
    except Exception as ex:
        print(f"  earnings calendar: nasdaq unavailable ({type(ex).__name__}); trying Alpha Vantage")
        frames = []
    frames = [f for f in frames if not f.empty]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if out.empty:
        try:
            out, src = _alphavantage_earnings(days[0].date(), days[-1].date()), "alphavantage"
        except Exception as ex:
            print(f"  earnings calendar: Alpha Vantage unavailable ({str(ex)[:100]}); using yfinance dates on disk")
            out = pd.DataFrame()
    if out.empty and paths.earnings_path.exists():
        from .sources.earnings import load_earnings
        e = load_earnings()
        e = e[(e["ts_ny"].dt.date >= asof) & (e["ts_ny"].dt.date <= days[-1].date())]
        hour = e["ts_ny"].dt.hour
        out = pd.DataFrame({"ticker": e["ticker"], "report_date": e["ts_ny"].dt.strftime("%Y-%m-%d"),
                            "time": np.where(hour < 12, "pre-market", "after-hours"),
                            "eps_forecast": e.get("eps_estimate")})
        src = "yfinance"
    if out.empty:
        return None
    out["asof_date"] = asof.isoformat()
    out["snapshot_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out["source"] = src
    out = out.drop_duplicates(["ticker", "report_date"])
    p = paths.earnings_calendar_dir / f"earnings_cal_{asof:%Y%m%d}.csv"
    out.to_csv(p, index=False)
    print(f"  earnings calendar: {len(out)} scheduled reports in the next {days_ahead} trading days ({src})")
    return out


def relabel_options_snapshots() -> int:
    """One-off repair, safe to run every night: options files written before 2026-12-10 were named after the
    runner's date, so a run GitHub started the next morning filed day X under X+1 (and Friday under Saturday,
    which the input builder then ignored). Each row's snapshot_utc says when it was really fetched; rows are
    moved to the file of the market day they belong to. Rows without snapshot_utc stay put. Returns rows moved."""
    moved = 0
    for f in sorted(paths.options_dir.glob("options_*.csv")):
        d = pd.read_csv(f)
        if d.empty or "snapshot_utc" not in d.columns:
            continue
        ts = pd.to_datetime(d["snapshot_utc"], utc=True, errors="coerce")
        want = ts.map(lambda t: snapshot_day(t.to_pydatetime()).isoformat() if pd.notna(t) else None)
        wrong = want.notna() & (want != d["date"].astype(str).str[:10])
        if not wrong.any():
            continue
        for day, g in d[wrong].assign(date=want[wrong]).groupby("date"):
            tgt = paths.options_dir / f"options_{day.replace('-', '')}.csv"
            both = pd.concat([pd.read_csv(tgt), g] if tgt.exists() else [g], ignore_index=True)
            best_snapshot_rows(both).to_csv(tgt, index=False)   # finished-session fetch first, earliest of those
        moved += int(wrong.sum())
        rest = d[~wrong]
        if rest.empty:
            f.unlink()
        else:
            rest.to_csv(f, index=False)
    if moved:
        print(f"  options: relabeled {moved} snapshot rows to the market day they were taken after")
    return moved


def snapshot_all() -> dict:
    """The daily snapshots that can't be backfilled for free. Each step is independent."""
    status = {}
    try:
        n = relabel_options_snapshots()
        if n:
            status["options_relabel"] = f"ok ({n} rows moved)"
    except Exception as ex:
        status["options_relabel"] = f"failed: {type(ex).__name__}: {str(ex)[:120]}"
    for name, fn in (("options", snapshot_options), ("earnings_calendar", snapshot_earnings_calendar)):
        try:
            res = fn()
            status[name] = f"ok ({0 if res is None else len(res)} rows)"
        except Exception as ex:
            status[name] = f"failed: {type(ex).__name__}: {str(ex)[:120]}"
            print(f"  snapshot {name} failed: {ex}")
    return status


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
        steps += [("options snapshot", snapshot_options), ("earnings calendar snapshot", snapshot_earnings_calendar)]
    for name, fn in steps:
        try:
            fn()
            print(f"  fetched {name}")
        except Exception as ex:
            print(f"  fetch {name} failed: {ex}")


def fetch_alt(verbose: bool = True) -> dict:
    """The free alternative-data feeds (insider Form 4, congress trades, Wikipedia views, FINRA short
    interest). Each is independent and catches its own errors: a site being down only costs that feed
    one evening (all four can be re-fetched later, nothing here is lost for good). The first run downloads
    the history (~10-30 minutes); after that each takes seconds to a few minutes."""
    from .alt import congress, insider, short_interest, wiki
    paths.ensure_dirs()
    status = {}
    for name, fn in (("insider", insider.fetch_insider), ("congress", congress.fetch_congress),
                     ("wiki", wiki.fetch_wiki), ("short_interest", short_interest.fetch_short_interest)):
        try:
            status[name] = fn(verbose=verbose)
        except Exception as ex:
            status[name] = f"failed: {type(ex).__name__}: {str(ex)[:120]}"
            print(f"  alt data {name} failed: {ex}")
    return status
