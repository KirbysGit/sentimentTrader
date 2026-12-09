"""Small-cap test universe: point-in-time Russell 2000 members, from the free iShares IWM holdings files.

Why: meme stocks and fast crowd moves mostly happen in small companies, but the core model ranks the
S&P 500, where real meme stocks are rare. This universe lets the crowd/meme inputs (and the other leads)
be tested where they actually happen, without hand-picking names we already know took off.

Source (free, no key): iShares publishes the full IWM holdings file for any past date
(`...ajax?fileType=csv&dataType=fund&asOfDate=YYYYMMDD`). We take one file per month (the last trading day
that has a file), so a stock is in the universe on day D only if it was in IWM at the latest month-end
on or before D. That is point-in-time membership at monthly resolution, which matches how slowly the
Russell 2000 changes (one big rebalance a year, plus IPO additions and removals for deals and delistings).

Fallback: if past files can't be had (iShares changes its site), the CURRENT holdings are stored once, marked
source=current_only. That universe has survivorship bias (today's members, including the winners that grew
into it, and none of the losers that fell out); every report built on it says so in its first line.

Prices for these names (Yahoo, free) live in their own file, data/market/prices_smallcap.csv.gz, so the core
feature store and the S&P 500 tests are untouched. Only names that are not already in the core price file
are downloaded. Remaining bias, as with the S&P 500 file: Yahoo has no prices for companies that were
acquired or delisted, so those member-days drop out (`coverage()` measures how many).

Tradable filter (used by the tests and the leads watchlist): price >= MIN_PRICE and 20-day average dollar
volume >= MIN_DOLLAR_VOL on day D, the same floors as the paper book's discovery sleeve (src/h_trade/config.py).
"""
from __future__ import annotations

import io
import re
import time
from datetime import date, datetime
from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd

from . import paths

IWM_URL = ("https://www.ishares.com/us/products/239710/ishares-russell-2000-etf/1467271812596.ajax"
           "?fileType=csv&fileName=IWM_holdings&dataType=fund")
HISTORY_START = "2020-01-01"     # first month-end we try to fetch
PRICE_START = "2021-01-01"       # small-cap prices from here (keeps the data snapshot small)
MIN_PRICE = 5.0
MIN_DOLLAR_VOL = 2_000_000.0
REFRESH_DAYS = 25                # re-check for a new month-end file after this many days
UA = {"User-Agent": "Mozilla/5.0 (rtsa research script)"}
LAST_ERROR: Dict[str, str] = {}

membership_path = paths.market_dir / "smallcap_membership.csv"
prices_path = paths.market_dir / "prices_smallcap.csv.gz"
PRICE_COLS = ["date", "ticker", "open", "close", "adj_close", "volume"]


def _refresh_paths():
    """Tests point paths.market_dir somewhere else; follow it."""
    global membership_path, prices_path
    membership_path = paths.market_dir / "smallcap_membership.csv"
    prices_path = paths.market_dir / "prices_smallcap.csv.gz"


# ---- membership ---------------------------------------------------------------------------------

def yahoo_symbol(t: str) -> str:
    return re.sub(r"[^A-Z0-9\-]", "", str(t).strip().upper().replace(".", "-").replace("/", "-").replace(" ", "-"))


def parse_holdings(text: str) -> Dict[str, object]:
    """One iShares holdings CSV -> {'as_of': Timestamp or None, 'tickers': [...]} (US equities only)."""
    lines = text.splitlines()
    as_of = None
    for ln in lines[:15]:
        if ln.lower().startswith("fund holdings as of"):
            m = re.search(r'"([^"]+)"', ln) or re.search(r",\s*(.+)$", ln)
            if m:
                try:
                    as_of = pd.Timestamp(m.group(1).strip())
                except Exception:
                    as_of = None
    head = next((i for i, ln in enumerate(lines) if ln.replace('"', '').startswith("Ticker,")), None)
    if head is None:
        return {"as_of": as_of, "tickers": []}
    body = "\n".join(lines[head:])
    df = pd.read_csv(io.StringIO(body), on_bad_lines="skip", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    if "Asset Class" in df.columns:
        df = df[df["Asset Class"].astype(str).str.strip().str.lower() == "equity"]
    if "Location" in df.columns:
        loc = df["Location"].astype(str).str.strip()
        df = df[loc.isin(["United States", "nan", ""])]
    tick = df["Ticker"].dropna().astype(str).str.strip()
    tick = tick[(tick != "-") & (tick.str.len() > 0) & (tick.str.len() <= 7)]
    syms = sorted({yahoo_symbol(t) for t in tick if re.match(r"^[A-Za-z][A-Za-z0-9.\- /]*$", t)})
    return {"as_of": as_of, "tickers": [s for s in syms if s]}


def month_ends(start: str = HISTORY_START, today: Optional[date] = None) -> List[pd.Timestamp]:
    today = pd.Timestamp(today or date.today())
    return [d for d in pd.date_range(start, today, freq="BME") if d <= today]


def _get(url: str, timeout: int = 30):
    import requests
    return requests.get(url, timeout=timeout, headers=UA)


def fetch_holdings(day: Optional[pd.Timestamp], get=None, tries_back: int = 6) -> Optional[Dict[str, object]]:
    """Holdings on `day` (or the nearest earlier business day that has a file); day=None = current file.
    Returns None when nothing usable came back. A file whose as-of date is far from the request (iShares
    answers some bad dates with today's holdings) is rejected, so it can't leak today's list into the past."""
    get = get or _get
    days = [None] if day is None else [day - pd.offsets.BDay(k) for k in range(tries_back)]
    for d in days:
        url = IWM_URL + ("" if d is None else f"&asOfDate={d:%Y%m%d}")
        try:
            r = get(url)
        except Exception as ex:
            LAST_ERROR["ishares"] = f"{type(ex).__name__}: {str(ex)[:120]}"
            continue
        if getattr(r, "status_code", 200) != 200:
            LAST_ERROR["ishares"] = f"HTTP {r.status_code}"
            continue
        h = parse_holdings(r.text)
        if len(h["tickers"]) < 500:          # an empty / error page, or a partial file
            hdr = next((ln[:100] for ln in r.text.splitlines() if "ticker" in ln.lower()), "no line mentions 'ticker'")
            LAST_ERROR["ishares"] = f"{len(h['tickers'])} tickers parsed from a {len(r.text)}-byte answer; header: {hdr!r}"
            continue
        if d is not None and (h["as_of"] is None or abs((h["as_of"] - d).days) > 7):
            continue
        h["as_of"] = h["as_of"] or pd.Timestamp(date.today())
        return h
    return None


def load_membership_raw(path=None) -> pd.DataFrame:
    _refresh_paths()
    p = path or membership_path
    if not p.exists():
        return pd.DataFrame(columns=["date", "tickers", "source"])
    d = pd.read_csv(p, dtype={"tickers": str, "source": str})
    d["date"] = pd.to_datetime(d["date"])
    return d


def download_membership(start: str = HISTORY_START, get=None, pause: float = 0.5, verbose: bool = True,
                        today: Optional[date] = None) -> Dict[str, object]:
    """Fetch every missing month-end file since `start` (incremental) and save smallcap_membership.csv.
    Falls back to the current holdings (source=current_only) if no past file can be had."""
    _refresh_paths()
    paths.ensure_dirs()
    have = load_membership_raw()
    hist = have[have["source"] == "ishares_monthly"] if len(have) else have
    have_months = {d.to_period("M") for d in hist["date"]} if len(hist) else set()
    rows, failed = [], 0
    wanted = [d for d in month_ends(start, today) if d.to_period("M") not in have_months]
    for d in wanted:
        h = fetch_holdings(d, get=get)
        if h is None:
            failed += 1
            if verbose:
                print(f"  smallcap: no IWM file for {d:%Y-%m}")
            # misses at the very start usually mean the site refuses us: stop early instead of asking 70 times.
            refused = LAST_ERROR.get("ishares", "").startswith(("HTTP 4", "ConnectionError", "SSLError"))
            if not rows and not have_months and (failed >= 3 or refused):
                break
            continue
        rows.append({"date": h["as_of"].normalize(), "tickers": ",".join(h["tickers"]), "source": "ishares_monthly"})
        if verbose:
            print(f"  smallcap: IWM {h['as_of']:%Y-%m-%d}: {len(h['tickers'])} names")
        if pause:
            time.sleep(pause)
    out = pd.concat([have, pd.DataFrame(rows)], ignore_index=True) if rows else have
    mode = "ishares_monthly"
    if out.empty or (out["source"] == "ishares_monthly").sum() == 0:
        h = fetch_holdings(None, get=get)
        if h is None:
            raise RuntimeError("could not download IWM holdings (neither past nor current files): "
                               + LAST_ERROR.get("ishares", "no detail"))
        out = pd.DataFrame([{"date": pd.Timestamp(HISTORY_START), "tickers": ",".join(h["tickers"]), "source": "current_only"}])
        mode = "current_only"
        if verbose:
            print(f"  smallcap: past files unavailable; using CURRENT IWM holdings ({len(h['tickers'])} names). "
                  "Survivorship bias: treat results as optimistic.")
    out["date"] = pd.to_datetime(out["date"])
    out = out.drop_duplicates("date", keep="last").sort_values("date")
    out.assign(date=out["date"].dt.strftime("%Y-%m-%d")).to_csv(membership_path, index=False)
    return {"mode": mode, "snapshots": int(len(out)), "new": len(rows), "missing_months": failed}


# ---- fallback: a Russell-2000-like list built from prices (no index provider needed) -----------------

SEC_EXCHANGE_URL = "https://www.sec.gov/files/company_tickers_exchange.json"
DV_TOP_N = 2000
DV_EXCHANGES = {"nasdaq", "nyse", "nyse american", "nyse arca", "cboe", "nyse mkt"}


def sec_listed_symbols(http=None) -> List[str]:
    """Every exchange-listed (not OTC) ticker in SEC's company list, Yahoo style, without obvious warrants/units.
    Uses the same polite SEC client (and contact User-Agent) as the insider feed."""
    import json
    from .alt.insider import _check_block, _http
    http = http or _http()
    r = http.get(SEC_EXCHANGE_URL)
    _check_block(r)
    r.raise_for_status()
    d = json.loads(r.text)
    f = d.get("fields", [])
    out = set()
    for x in (dict(zip(f, row)) for row in d.get("data", [])):
        ex = str(x.get("exchange") or "").strip().lower()
        t = yahoo_symbol(x.get("ticker") or "")
        if ex in DV_EXCHANGES and re.match(r"^[A-Z]{1,4}(-[A-Z])?$", t):
            out.add(t)
    return sorted(out)


def dollar_volume_membership(prices: pd.DataFrame, sp500_mask: Optional[pd.DataFrame] = None, top_n: int = DV_TOP_N,
                             start: str = HISTORY_START) -> pd.DataFrame:
    """One row per month-end: the top_n names by 60-day average dollar volume (price >= $1), leaving out names that
    were S&P 500 members that day. Uses only prices up to each month-end."""
    p = prices[["date", "ticker", "close", "volume"]].copy()
    p["dv"] = p["close"] * p["volume"]
    dv = p.pivot_table(index="date", columns="ticker", values="dv").sort_index().rolling(60, min_periods=40).mean()
    px = p.pivot_table(index="date", columns="ticker", values="close").reindex(dv.index)
    rows = []
    me = dv.index.to_series().groupby(dv.index.to_period("M")).max()
    for d in me[me >= pd.Timestamp(start)]:
        v = dv.loc[d].where(px.loc[d] >= 1.0).dropna()
        if sp500_mask is not None and d in sp500_mask.index:
            members = set(sp500_mask.columns[sp500_mask.loc[d].to_numpy(dtype=bool)])
            v = v[~v.index.isin(members)]
        if len(v) < min(200, top_n):
            continue
        rows.append({"date": d, "tickers": ",".join(sorted(v.nlargest(top_n).index)), "source": "dollar_volume"})
    return pd.DataFrame(rows, columns=["date", "tickers", "source"])


def build_dollar_volume_universe(download=None, symbols: Optional[List[str]] = None, verbose: bool = True,
                                 start: str = PRICE_START, top_n: int = DV_TOP_N, with_delisted: bool = True,
                                 delisted_kw: Optional[dict] = None) -> Dict[str, object]:
    """Fallback when iShares refuses: price every SEC-listed stock, rank monthly by dollar volume, then keep
    prices only for names that were ever in the list (keeps the data snapshot small)."""
    _refresh_paths()
    syms = symbols if symbols is not None else sec_listed_symbols()
    if verbose:
        print(f"  smallcap: building a dollar-volume universe from {len(syms)} listed symbols")
    fetch_prices(start=start, download=download, verbose=verbose, symbols=syms)
    dl_note = "delisted names not added"
    if with_delisted:
        try:
            dl_note = add_delisted(set(syms), start=start, verbose=verbose, **(delisted_kw or {}))
        except Exception as ex:
            dl_note = f"delisted names not added ({type(ex).__name__}: {str(ex)[:150]})"
        if verbose:
            print(f"  smallcap: {dl_note}")
    sc = load_prices()
    sp_mask = None
    try:
        from .membership import membership_mask as mm
        if paths.membership_path.exists():
            dates = pd.DatetimeIndex(sorted(sc["date"].unique()))
            sp_mask = mm(dates, set(sc["ticker"]) | core_price_symbols())
    except Exception as ex:
        if verbose:
            print(f"  smallcap: S&P 500 membership unavailable ({ex}); not excluding members")
    m = dollar_volume_membership(sc, sp_mask, top_n=top_n, start=start)
    if m.empty:
        raise RuntimeError("dollar-volume universe came out empty (no prices?)")
    m.assign(date=m["date"].dt.strftime("%Y-%m-%d")).to_csv(membership_path, index=False)
    keep = set()
    for ts in m["tickers"]:
        keep |= set(ts.split(","))
    raw = pd.read_csv(prices_path)
    raw[raw["ticker"].isin(keep)].to_csv(prices_path, index=False, compression="gzip", float_format="%.6g")
    from . import delisted as DL
    n_dead = len(set(DL.load()["ticker"]) & keep)
    return {"mode": "dollar_volume", "snapshots": int(len(m)), "names_ever": len(keep), "candidates": len(syms),
            "delisted_members": n_dead, "delisted": dl_note}


def add_delisted(listed_today: Set[str], start: str = PRICE_START, verbose: bool = True, tiingo_get=None,
                 bars=None, budget_s: float = 2400, refresh_days: int = REFRESH_DAYS) -> str:
    """Survivorship fix (src/i_pipeline/delisted.py): add stocks that stopped trading since `start` to the price
    file, with their own history up to the last day, and re-read Reddit for their mentions. Incremental: names
    already on file are not fetched again."""
    from . import delisted as DL
    have = DL.load()
    if len(have) and DL.delisted_path.exists() and (time.time() - DL.delisted_path.stat().st_mtime) < refresh_days * 86400:
        return f"{len(have)} delisted names on file (fresh)"
    tg = DL.tiingo_delisted(start, get=tiingo_get)
    al = DL.alpaca_inactive() if bars is None else None
    cand = DL.candidates(start, set(listed_today), tg, al)
    cand = cand[~cand["ticker"].isin(set(have["ticker"]))]
    src = f"Tiingo {len(tg)}" + ("" if al is None else f", Alpaca inactive {len(al)}")
    if verbose:
        print(f"  delisted: {len(cand)} new candidates ({src}); errors: {DL.LAST_ERROR or 'none'}")
    # names whose history is already in the core price file (e.g. former S&P 500 members): no second download,
    # but they still count as delisted (metadata + mentions + last-close exit) when their bars stop.
    core = core_price_symbols()
    in_core = cand[cand["ticker"].isin(core)]
    cand = cand[~cand["ticker"].isin(core)]
    new_meta = DL.meta_from_core(in_core, paths.prices_path) if len(in_core) else pd.DataFrame(columns=DL.DELISTED_COLS)
    if len(cand):
        px, dl_meta = DL.fetch_prices(cand, start, bars=bars, budget_s=budget_s, verbose=verbose)
        new_meta = pd.concat([x for x in (new_meta, dl_meta) if len(x)], ignore_index=True) if (len(new_meta) or len(dl_meta)) \
            else pd.DataFrame(columns=DL.DELISTED_COLS)
        if len(px):
            old = pd.read_csv(prices_path) if prices_path.exists() else pd.DataFrame(columns=PRICE_COLS)
            out = pd.concat([old, px], ignore_index=True)
            out = out[[c for c in PRICE_COLS if c in out.columns]]
            out = out.drop_duplicates(["date", "ticker"], keep="last").sort_values(["ticker", "date"])
            out.to_csv(prices_path, index=False, compression="gzip", float_format="%.6g")
    meta = pd.concat([x for x in (have, new_meta) if len(x)], ignore_index=True) if (len(have) or len(new_meta)) \
        else pd.DataFrame(columns=DL.DELISTED_COLS)
    meta = meta.drop_duplicates("ticker", keep="last")
    if meta.empty:
        return f"no delisted names found (sources: {src}; errors: {DL.LAST_ERROR or 'none'})"
    DL.save(meta)
    try:
        DL.build_mentions(meta, verbose=verbose)
    except Exception as ex:
        if verbose:
            print(f"  delisted mentions failed: {type(ex).__name__}: {str(ex)[:120]}")
    return f"{len(new_meta)} delisted names added ({len(meta)} on file; sources: {src})"


def ensure_universe(verbose: bool = True, **kw) -> Dict[str, object]:
    """iShares point-in-time files first; if they can't be had, the dollar-volume list. (download_membership's own
    last resort, today's holdings, is only used if iShares answers for today but not for the past.)"""
    try:
        r = download_membership(verbose=verbose, **kw)
        if r["mode"] == "ishares_monthly":
            return r
        ishares_note = "iShares: past files refused, only today's list"
    except Exception as ex:
        ishares_note = f"iShares unavailable ({str(ex)[:200]})"
    if verbose:
        print(f"  smallcap: {ishares_note}; building the dollar-volume universe instead")
    r = build_dollar_volume_universe(verbose=verbose)
    r["note"] = ishares_note
    return r


def mode(path=None) -> str:
    """'ishares_monthly' (point-in-time), 'current_only' (survivorship bias) or 'none'."""
    d = load_membership_raw(path)
    if d.empty:
        return "none"
    srcs = set(d["source"].astype(str))
    for m in ("ishares_monthly", "dollar_volume", "current_only"):
        if m in srcs:
            return m
    return "current_only"


def survivorship_note(path=None) -> str:
    m = mode(path)
    if m == "ishares_monthly":
        return "Universe: point-in-time Russell 2000 (iShares IWM month-end holdings). Delisted names without Yahoo prices drop out."
    if m == "dollar_volume":
        from . import delisted as DL
        dead = DL.load()
        base = ("Universe: Russell-2000-LIKE, rebuilt at each month-end from prices: the {n} most traded US-listed stocks "
                "(60-day dollar volume, price >= $1) that were not S&P 500 members that day. ".format(n=DV_TOP_N))
        if len(dead):
            return base + (f"Delisted companies included ({len(dead)} names from Tiingo/Alpaca with their own prices up to "
                           "the last trading day; after it the last close is held as the exit). Remaining bias: names "
                           "neither list knows, and buyouts/bankruptcies both exit at the last trade.")
        return base + ("Survivorship bias: the candidate list is today's SEC listing, so companies that delisted before "
                       "today are missing (results lean optimistic).")
    if m == "current_only":
        return ("WARNING, survivorship bias: universe is TODAY's Russell 2000 applied to the past, so it includes "
                "winners that grew into the index and misses losers that fell out. Results lean optimistic.")
    return "No small-cap universe on disk."


def symbols_since(start: str = PRICE_START, path=None) -> List[str]:
    d = load_membership_raw(path)
    if d.empty:
        return []
    first = max([x for x in d["date"] if x <= pd.Timestamp(start)], default=d["date"].min())
    syms = set()
    for ts in d.loc[d["date"] >= first, "tickers"].dropna():
        syms |= {t for t in str(ts).split(",") if t}
    return sorted(syms)


def current_symbols(path=None) -> List[str]:
    d = load_membership_raw(path)
    if d.empty:
        return []
    return sorted(t for t in str(d.sort_values("date")["tickers"].iloc[-1]).split(",") if t)


def membership_mask(dates: pd.DatetimeIndex, have_prices: Set[str], path=None) -> pd.DataFrame:
    """Wide bool (trading date x symbol): member at the latest month-end on or before the date."""
    from .membership import membership_mask as mm
    _refresh_paths()
    return mm(dates, have_prices, path=path or membership_path)


def fetch_membership(max_age_days: int = REFRESH_DAYS, **kw):
    """Monthly refresh for the evening run (cheap when nothing is new)."""
    _refresh_paths()
    if membership_path.exists() and (time.time() - membership_path.stat().st_mtime) < max_age_days * 86400:
        return "fresh"
    r = download_membership(verbose=False, **kw)
    return f"{r['mode']}, {r['snapshots']} month-ends ({r['new']} new)"


# ---- prices -------------------------------------------------------------------------------------

def core_price_symbols() -> Set[str]:
    if not paths.prices_path.exists():
        return set()
    s = set()
    for chunk in pd.read_csv(paths.prices_path, usecols=["ticker"], chunksize=1_000_000):
        s |= set(chunk["ticker"].unique())
    return s


def load_prices(start: Optional[str] = None, tickers: Optional[Set[str]] = None) -> pd.DataFrame:
    """Small-cap prices in the shape build.load_prices returns (adjusted open/close, NaN high/low)."""
    _refresh_paths()
    if not prices_path.exists():
        return pd.DataFrame(columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"])
    p = pd.read_csv(prices_path)
    p["date"] = pd.to_datetime(p["date"]).dt.normalize()
    if start is not None:
        p = p[p["date"] >= pd.Timestamp(start)]
    if tickers is not None:
        p = p[p["ticker"].isin(tickers)]
    for c in ("open", "close", "adj_close", "volume"):
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p = p.dropna(subset=["close"]).drop_duplicates(["date", "ticker"], keep="last")
    f = (p["adj_close"] / p["close"]).where(p["adj_close"].notna(), 1.0)
    p["open"] = p["open"] * f
    p["close"] = p["adj_close"].fillna(p["close"])
    p["high"] = np.nan
    p["low"] = np.nan
    return p[["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]]


def fetch_prices(start: str = PRICE_START, download=None, verbose: bool = True, symbols: Optional[List[str]] = None) -> str:
    """Incremental Yahoo download: new symbols get history from `start`, known ones the last ~10 days.
    Names already in the core price file are skipped (their prices are there)."""
    _refresh_paths()
    paths.ensure_dirs()
    if download is None:
        from .fetch import _download_prices as download
    want = symbols if symbols is not None else symbols_since(start)
    core = core_price_symbols()
    want = [s for s in want if s not in core]
    if not want:
        return "no symbols"
    old = pd.read_csv(prices_path) if prices_path.exists() else pd.DataFrame(columns=PRICE_COLS)
    have = set(old["ticker"]) if len(old) else set()
    frames = [old] if len(old) else []
    new = [s for s in want if s not in have]
    known = [s for s in want if s in have]
    if known:
        # each symbol from its own last stored day (names not refreshed every night would otherwise get gaps),
        # grouped by week so the number of download calls stays small.
        last = pd.to_datetime(old[old["ticker"].isin(known)].groupby("ticker")["date"].max())
        wk = (last - pd.Timedelta(days=7)).dt.to_period("W").dt.start_time
        for st, g in wk.groupby(wk):
            d = download(sorted(g.index), st.strftime("%Y-%m-%d"))
            if d is not None and len(d):
                frames.append(d)
    if new:
        if verbose:
            print(f"  smallcap prices: {len(new)} new symbols from {start}")
        d = download(new, start)
        if d is not None and len(d):
            frames.append(d)
    if not frames:
        return "nothing downloaded"
    out = pd.concat(frames, ignore_index=True)
    out = out[[c for c in PRICE_COLS if c in out.columns]]
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out = out.drop_duplicates(["date", "ticker"], keep="last").sort_values(["ticker", "date"])
    out.to_csv(prices_path, index=False, compression="gzip", float_format="%.6g")
    got = set(out["ticker"])
    return f"{len(got)} symbols priced, {len([s for s in new if s not in got])} with no Yahoo prices"


def tradable_mask(prices: pd.DataFrame, min_price: float = MIN_PRICE, min_dollar_vol: float = MIN_DOLLAR_VOL) -> pd.DataFrame:
    """Wide bool (date x ticker): price and 20-day average dollar volume over the sleeve's floors on that day
    (adjusted close: dividends make it a little lower than the quoted price, which only makes the floor stricter)."""
    p = prices.assign(px=prices["close"], dv=prices["close"] * prices["volume"])
    c = p.pivot_table(index="date", columns="ticker", values="px")
    dv = p.pivot_table(index="date", columns="ticker", values="dv").rolling(20, min_periods=10).mean()
    return (c >= min_price) & (dv >= min_dollar_vol)


def coverage(dates: pd.DatetimeIndex, have_prices: Set[str], start: str = PRICE_START) -> Dict[str, object]:
    """Share of member-days that have prices (the rest are mostly acquired / delisted names)."""
    from .membership import coverage_report
    _refresh_paths()
    if not membership_path.exists():
        return {"coverage_pct": float("nan")}
    return coverage_report(dates, have_prices, start=start, path=membership_path)


def refresh(verbose: bool = False) -> str:
    """Evening step: monthly membership check + incremental prices for recent members. Never raises past the
    caller's _step (each part catches its own errors)."""
    _refresh_paths()
    parts = []
    m = mode()
    if m == "none":
        return "no universe yet: run Actions > nlp-bakeoff > task smallcap_eval once"
    try:
        if m == "dollar_volume":
            if (time.time() - membership_path.stat().st_mtime) >= REFRESH_DAYS * 86400:
                r = build_dollar_volume_universe(verbose=verbose)
                parts.append(f"members rebuilt ({r['snapshots']} month-ends)")
            else:
                parts.append("members fresh (dollar_volume)")
        else:
            parts.append(f"members {fetch_membership()}")
    except Exception as ex:
        parts.append(f"members failed ({type(ex).__name__}: {str(ex)[:80]})")
    recent = symbols_since(str((pd.Timestamp.today() - pd.Timedelta(days=100)).date()))
    try:
        from . import delisted as DL
        recent = [t for t in recent if t not in set(DL.load()["ticker"])]   # they no longer trade: nothing to fetch
    except Exception:
        pass
    parts.append(f"prices {fetch_prices(verbose=verbose, symbols=recent)}")
    return "; ".join(parts)
