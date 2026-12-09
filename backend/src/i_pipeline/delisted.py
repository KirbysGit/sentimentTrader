"""Companies that delisted: put them back into the small-cap test universe (survivorship fix, Dec 2026).

Why: the dollar-volume small-cap list (smallcap.py) was built from TODAY's SEC listing, priced by Yahoo, which has
no prices for delisted names, and the Reddit ticker reader only knows today's symbols. So a stock that was hyped and
then went bust, got bought out or was dropped by its exchange simply was not there. Any lead measured on that list
("avoid a small cap at its viral peak") is measured only on the companies that survived.

What this adds, all free:
  1. the list of delisted US stocks with the day each one stopped trading:
       * Tiingo's public ticker file (supported_tickers.zip, no key): ticker, exchange, asset type, first and last
         price date. Delisted = last price date more than STALE_DAYS ago.
       * Alpaca's inactive assets (the paper keys we already have) as a second list, for names Tiingo lacks;
         their last trading day comes from the price bars.
     Symbols that trade today are left out (a symbol reused by a new company can't be told apart in one price file).
  2. their daily prices up to the last day, from Alpaca's free bars. `asof` = a day the symbol was still in use, so
     Alpaca returns THAT company's history (symbols get reused: S was Sprint, now SentinelOne). A name whose bars
     run up to today was renamed, not delisted (e.g. FB -> META): it is dropped, its history is under the new name.
  3. Reddit mentions of those symbols, read again from the stored posts with the same collision gate as the live
     reader (src/utils/ticker_resolver.py), only for posts made while the symbol was still trading.

The rebuilt dollar-volume universe then ranks delisted and surviving names together at every month-end.

Delisting return: after a stock's last bar there is no exit price. Research code (smallcap_eval) holds the last
close flat for the rest of the holding period (what a holder gets from a cash buyout at the last price; a bankruptcy
usually pays less, so the fix is conservative for "avoid" leads and still optimistic for "buy" leads).
"""
from __future__ import annotations

import io
import re
import time
import zipfile
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd

from . import paths

TIINGO_URL = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"
ALPACA_ASSETS_URL = "https://paper-api.alpaca.markets/v2/assets"
STALE_DAYS = 10                 # last price older than this = no longer trading
SYMBOL_RE = re.compile(r"^[A-Z]{1,5}(-[A-Z])?$")
BAD_EXCHANGES = {"OTC", "OTCMKTS", "PINK", "OTCBB", "OTCQB", "OTCQX", "GREY", "EXPM"}
POST_GRACE_DAYS = 5             # posts up to 5 days after the last bar still count (news of the delisting)
LAST_ERROR: Dict[str, str] = {}

delisted_path = paths.market_dir / "smallcap_delisted.csv"
post_tickers_path = paths.data_dir / "nlp" / "post_tickers_delisted.csv.gz"
DELISTED_COLS = ["ticker", "start_date", "end_date", "last_bar", "source"]


def _refresh_paths():
    global delisted_path, post_tickers_path
    delisted_path = paths.market_dir / "smallcap_delisted.csv"
    post_tickers_path = paths.data_dir / "nlp" / "post_tickers_delisted.csv.gz"


def norm(t) -> str:
    return str(t or "").strip().upper().replace(".", "-").replace("/", "-")


# ---- 1. who delisted ------------------------------------------------------------------------------

def parse_tiingo(raw: bytes, since: str, today: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """supported_tickers.zip (or its CSV) -> US stocks whose last price day is between `since` and today - STALE_DAYS."""
    today = pd.Timestamp(today or pd.Timestamp.now().normalize())
    if raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            raw = z.read(name)
    d = pd.read_csv(io.BytesIO(raw), dtype=str)
    d.columns = [c.strip() for c in d.columns]
    d = d[d["assetType"].astype(str).str.strip().str.lower() == "stock"]
    if "priceCurrency" in d.columns:
        d = d[d["priceCurrency"].fillna("USD").str.upper() == "USD"]
    ex = d["exchange"].fillna("").str.strip().str.upper()
    d = d[~ex.isin(BAD_EXCHANGES)]
    d["ticker"] = d["ticker"].map(norm)
    d = d[d["ticker"].str.match(SYMBOL_RE)]
    d["start_date"] = pd.to_datetime(d["startDate"], errors="coerce")
    d["end_date"] = pd.to_datetime(d["endDate"], errors="coerce")
    d = d.dropna(subset=["end_date"])
    d = d[(d["end_date"] >= pd.Timestamp(since)) & (d["end_date"] < today - pd.Timedelta(days=STALE_DAYS))]
    # a symbol listed twice (reused): keep the most recent company that stopped trading.
    d = d.sort_values("end_date").drop_duplicates("ticker", keep="last")
    return d.assign(source="tiingo")[["ticker", "start_date", "end_date", "source"]].reset_index(drop=True)


def tiingo_delisted(since: str, get=None) -> pd.DataFrame:
    import requests
    get = get or (lambda u: requests.get(u, timeout=60, headers={"User-Agent": "rtsa-research"}))
    try:
        r = get(TIINGO_URL)
        if getattr(r, "status_code", 200) != 200:
            LAST_ERROR["tiingo"] = f"HTTP {r.status_code}"
            return pd.DataFrame(columns=["ticker", "start_date", "end_date", "source"])
        return parse_tiingo(r.content, since)
    except Exception as ex:
        LAST_ERROR["tiingo"] = f"{type(ex).__name__}: {str(ex)[:120]}"
        return pd.DataFrame(columns=["ticker", "start_date", "end_date", "source"])


def alpaca_inactive(session=None) -> pd.DataFrame:
    """Inactive US equities on Alpaca's exchanges (no dates: the bars give the last trading day)."""
    import requests
    from .news import alpaca_keys
    h = alpaca_keys()
    if not h:
        LAST_ERROR["alpaca_assets"] = "no Alpaca keys"
        return pd.DataFrame(columns=["ticker", "start_date", "end_date", "source"])
    try:
        r = (session or requests).get(ALPACA_ASSETS_URL, params={"status": "inactive", "asset_class": "us_equity"},
                                      headers=h, timeout=60)
        r.raise_for_status()
        a = pd.DataFrame(r.json())
    except Exception as ex:
        LAST_ERROR["alpaca_assets"] = f"{type(ex).__name__}: {str(ex)[:120]}"
        return pd.DataFrame(columns=["ticker", "start_date", "end_date", "source"])
    if a.empty:
        return pd.DataFrame(columns=["ticker", "start_date", "end_date", "source"])
    a = a[a["exchange"].astype(str).str.upper().isin({"NYSE", "NASDAQ", "AMEX", "ARCA", "BATS"})]
    a["ticker"] = a["symbol"].map(norm)
    a = a[a["ticker"].str.match(SYMBOL_RE)].drop_duplicates("ticker")
    return a.assign(start_date=pd.NaT, end_date=pd.NaT, source="alpaca_inactive")[["ticker", "start_date", "end_date", "source"]]


def candidates(since: str, listed_today: Set[str], tiingo: Optional[pd.DataFrame] = None,
               alpaca: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Union of both lists minus every symbol that trades today."""
    parts = [x for x in (tiingo, alpaca) if x is not None and len(x)]
    if not parts:
        return pd.DataFrame(columns=["ticker", "start_date", "end_date", "source"])
    c = pd.concat(parts, ignore_index=True).drop_duplicates("ticker", keep="first")   # Tiingo (with dates) first
    return c[~c["ticker"].isin(listed_today)].reset_index(drop=True)


# ---- 2. their prices ------------------------------------------------------------------------------

def _asof_groups(c: pd.DataFrame) -> List[tuple]:
    """(asof, [symbols]) batches. A symbol is valid for asof between its first and last day, so all names that
    stopped in the same month share asof = the earliest last day among them, if they had started by then."""
    out = []
    dated = c.dropna(subset=["end_date"])
    for _, g in dated.groupby(dated["end_date"].dt.to_period("M")):
        asof = g["end_date"].min()
        ok = g["start_date"].isna() | (g["start_date"] <= asof)
        out.append((asof.strftime("%Y-%m-%d"), sorted(g.loc[ok, "ticker"])))
        for t, e in zip(g.loc[~ok, "ticker"], g.loc[~ok, "end_date"]):
            out.append((e.strftime("%Y-%m-%d"), [t]))
    undated = sorted(c.loc[c["end_date"].isna(), "ticker"])
    if undated:
        out.append(("-", undated))       # "-" = no symbol mapping: the bars stored under that literal symbol
    return [(a, s) for a, s in out if s]


def fetch_prices(c: pd.DataFrame, start: str, bars=None, budget_s: float = 2400, verbose: bool = True,
                 today: Optional[pd.Timestamp] = None) -> tuple:
    """Daily bars (split-adjusted + dividend-adjusted close) for delisted candidates.
    Returns (prices in smallcap.PRICE_COLS layout, table of delisted names with last_bar)."""
    from .fetch import _alpaca_bars
    from .news import alpaca_keys
    today = pd.Timestamp(today or pd.Timestamp.now().normalize())
    headers = alpaca_keys()
    if bars is None:
        if not headers:
            raise RuntimeError("Alpaca keys are needed for delisted prices (ALPACA_PAPER_API_KEY / SECRET)")
        bars = lambda syms, adj, asof: _alpaca_bars(syms, start, adj, "sip", headers, asof=asof)
    t0 = time.time()
    frames = []
    groups = _asof_groups(c)
    for i, (asof, syms) in enumerate(groups):
        if time.time() - t0 > budget_s:
            print(f"  delisted prices: time budget reached after {i} of {len(groups)} batches")
            break
        try:
            px = bars(syms, "split", asof)
            if px is None or px.empty:
                continue
            adj = bars(syms, "all", asof)[["ticker", "date", "close"]].rename(columns={"close": "adj_close"})
            frames.append(px.merge(adj, on=["ticker", "date"], how="left"))
        except Exception as ex:
            LAST_ERROR["alpaca_bars"] = f"{type(ex).__name__}: {str(ex)[:120]}"
    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "open", "close", "adj_close", "volume"]), \
               pd.DataFrame(columns=DELISTED_COLS)
    p = pd.concat(frames, ignore_index=True)
    p["date"] = pd.to_datetime(p["date"])
    last = p.groupby("ticker")["date"].max()
    # bars up to today = the company still trades under a new symbol (renamed), not a delisting.
    dead = last[last < today - pd.Timedelta(days=STALE_DAYS)].index
    p = p[p["ticker"].isin(dead) & (p["date"] >= pd.Timestamp(start))]
    meta = c.set_index("ticker").reindex(sorted(set(p["ticker"])))
    meta["last_bar"] = last.reindex(meta.index)
    meta = meta.reset_index()[DELISTED_COLS]
    if verbose:
        print(f"  delisted prices: {p['ticker'].nunique()} delisted names priced ({len(c)} candidates, "
              f"{len(last) - len(dead)} were renames or still trade)")
    p["date"] = p["date"].dt.strftime("%Y-%m-%d")
    return p[["date", "ticker", "open", "close", "adj_close", "volume"]], meta


def meta_from_core(c: pd.DataFrame, prices_path, today: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Delisted candidates whose prices already live in the core price file: last bar from that file; kept only if
    it stopped trading (bars older than STALE_DAYS)."""
    today = pd.Timestamp(today or pd.Timestamp.now().normalize())
    want = set(c["ticker"])
    last = {}
    for chunk in pd.read_csv(prices_path, usecols=["date", "ticker"], chunksize=1_000_000):
        chunk = chunk[chunk["ticker"].isin(want)]
        if len(chunk):
            for t, d in pd.to_datetime(chunk["date"]).groupby(chunk["ticker"]).max().items():
                last[t] = max(last.get(t, d), d)
    m = c.set_index("ticker").assign(last_bar=pd.Series(last)).reset_index()
    m = m[m["last_bar"].notna() & (m["last_bar"] < today - pd.Timedelta(days=STALE_DAYS))]
    return m.assign(source=m["source"] + "+core_prices")[DELISTED_COLS].reset_index(drop=True)


def load(path=None) -> pd.DataFrame:
    _refresh_paths()
    p = path or delisted_path
    if not p.exists():
        return pd.DataFrame(columns=DELISTED_COLS)
    d = pd.read_csv(p)
    for c in ("start_date", "end_date", "last_bar"):
        d[c] = pd.to_datetime(d[c], errors="coerce")
    return d


def save(meta: pd.DataFrame) -> None:
    _refresh_paths()
    paths.ensure_dirs()
    m = meta.copy()
    for c in ("start_date", "end_date", "last_bar"):
        m[c] = pd.to_datetime(m[c], errors="coerce").dt.strftime("%Y-%m-%d")
    m.to_csv(delisted_path, index=False)


# ---- 3. their Reddit mentions ---------------------------------------------------------------------

CASH = r"(?<![A-Za-z0-9\$])\$%s(?![A-Za-z0-9])"
RAW = r"(?<![A-Za-z0-9\$/'])%s(?![A-Za-z0-9])"


def extract_mentions(posts: pd.DataFrame, meta: pd.DataFrame, resolver=None) -> pd.DataFrame:
    """(post_id, ticker) for posts that name a delisted symbol while it still traded (+ POST_GRACE_DAYS)."""
    from src.utils.ticker_resolver import TickerResolver
    resolver = resolver or TickerResolver()
    if posts.empty or meta.empty:
        return pd.DataFrame(columns=["post_id", "ticker"])
    created = pd.to_datetime(posts["created_at"], utc=True).dt.tz_convert(None)
    rows = []
    for t, last, first in zip(meta["ticker"], pd.to_datetime(meta["last_bar"]), pd.to_datetime(meta["start_date"])):
        sym = str(t).replace("-", ".")   # BRK-B is written BRK.B in posts; keep plain symbols as they are
        win = created <= last + pd.Timedelta(days=POST_GRACE_DAYS)
        if first == first:
            win &= created >= first
        sub = posts[win.values]
        if sub.empty:
            continue
        pat = re.compile(CASH % re.escape(sym) + "|" + RAW % re.escape(sym))
        hit = sub["text"].astype(str).str.contains(pat, regex=True)
        for pid, txt in zip(sub.loc[hit, "post_id"], sub.loc[hit, "text"]):
            try:
                if resolver.accept(str(t), str(txt)):
                    rows.append((str(pid), str(t)))
            except Exception:
                continue
    return pd.DataFrame(rows, columns=["post_id", "ticker"]).drop_duplicates()


def build_mentions(meta: Optional[pd.DataFrame] = None, verbose: bool = True) -> int:
    from src.l_nlp.texts import load_posts
    _refresh_paths()
    meta = load() if meta is None else meta
    posts = load_posts()
    m = extract_mentions(posts, meta)
    post_tickers_path.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(post_tickers_path, index=False, compression="gzip")
    if verbose:
        print(f"  delisted mentions: {len(m)} post mentions of {m['ticker'].nunique() if len(m) else 0} delisted names")
    return len(m)


def load_mentions() -> pd.DataFrame:
    _refresh_paths()
    if not post_tickers_path.exists():
        return pd.DataFrame(columns=["post_id", "ticker"])
    return pd.read_csv(post_tickers_path, dtype={"post_id": str, "ticker": str})


# ---- research helper: the exit price after the last bar ----------------------------------------------

def hold_last_close(prices: pd.DataFrame, meta: pd.DataFrame, calendar: pd.DatetimeIndex, days: int = 65) -> pd.DataFrame:
    """Rows to append after each delisted name's last bar: open = close = last close, volume 0, `days` trading days.
    A holder is assumed to get the last traded price (see module notes). Marked synthetic=True."""
    if meta.empty or prices.empty:
        return prices.iloc[0:0].assign(synthetic=True)
    dead = set(meta["ticker"])
    p = prices[prices["ticker"].isin(dead)]
    if p.empty:
        return prices.iloc[0:0].assign(synthetic=True)
    lastrow = p.sort_values("date").groupby("ticker").tail(1)
    cal = pd.DatetimeIndex(calendar).sort_values()
    out = []
    for r in lastrow.itertuples(index=False):
        after = cal[cal > pd.Timestamp(r.date)][:days]
        if not len(after):
            continue
        out.append(pd.DataFrame({"date": after, "ticker": r.ticker, "open": r.close, "high": np.nan, "low": np.nan,
                                 "close": r.close, "adj_close": getattr(r, "adj_close", r.close), "volume": 0.0}))
    if not out:
        return prices.iloc[0:0].assign(synthetic=True)
    return pd.concat(out, ignore_index=True).assign(synthetic=True)
