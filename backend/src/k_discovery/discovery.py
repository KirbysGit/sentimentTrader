"""Discovery watchlist: catch lesser-known names *before* they go mainstream, in a sleeve of their own.

The core model only ranks the point-in-time S&P 500 (plus the legacy list). That keeps backtests honest,
but it can never see a small company that the crowd is just starting to notice. This module looks
outside that universe:

  1. attention   every ticker mentioned on Reddit (all subreddits we collect) or tagged in an Alpaca news
                 headline, counted per trading day. News timing follows the news input (a headline counts
                 for the first 6 PM run after it); Reddit rows are keyed by UTC day like the Reddit input.
  2. accelerate  a ticker qualifies on day D when
                   - it is NOT in the core universe (current S&P 500, the legacy list, ETFs)
                   - its baseline was quiet: <= LOW_BASE_MAX mentions/day over the BASE_DAYS before
                   - the last RECENT_DAYS have >= MIN_RECENT mentions, at >= MIN_RATIO x the baseline rate
                   - it was mentioned on >= MIN_ACTIVE_DAYS of those days (one viral post isn't a trend)
                   - at least MIN_SOURCES independent places talk about it (subreddits, + news)
  3. liquidity   real, tradable stock: price >= MIN_PRICE, 20-day average dollar volume >= MIN_DOLLAR_VOL,
                 >= MIN_HISTORY days of prices, and not an ETF/fund when Yahoo says what it is. This also
                 removes most ticker false positives (a word that isn't a listed symbol has no prices).
  4. sleeve      the top MAX_PICKS by score are "bought" at the next open and "sold" at the open 5 trading
                 days later, scored against SPY over the same window (same label as the core model).
                 This research record has its own files under data/discovery/ and never enters the core
                 ledger, so it can't pollute the core results.
  4b. paper      tonight's picks are also appended to tonight's signals file with sleeve="discovery", so
                 the paper book trades them under its discovery-sleeve risk rules (src/h_trade/risk.py:
                 at most 20% of the book, $40 a name, $5 price / $300M cap / spike filters, 25% stop,
                 out before earnings). The core ledger and confidence ignore sleeve="discovery" rows.
                 RTSA_DISCOVERY_PAPER=0 keeps discovery out of the paper book.
  5. follow-up   for every resolved pick we also record whether attention kept growing over the next
                 5 days (attention_followthrough). That tests the actual thesis, "we saw it early", apart
                 from whether the stock went up.

Everything is free: Reddit + Alpaca news we already collect, yfinance prices for the few candidates.
First run replays REPLAY_DAYS of history (origin=replay) using only data available on each day.
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd

from src.i_pipeline import paths
from src.i_pipeline.labels import HORIZON

RULES_VERSION = "1"
BASE_DAYS = 20          # trading days of "normal" attention before the recent window
RECENT_DAYS = 3         # trading days in the recent window
LOW_BASE_MAX = 1.0      # baseline must be at most this many mentions per day (a "low base")
BASE_FLOOR = 0.25       # baseline rate floor so a ticker with zero history doesn't get an infinite ratio
MIN_RECENT = 4          # mentions in the recent window
MIN_RATIO = 3.0         # recent daily rate vs baseline daily rate
MIN_ACTIVE_DAYS = 2     # days with >= 1 mention in the recent window
MIN_SOURCES = 2         # distinct subreddits on the busiest recent day, +1 if any news headline
MIN_PRICE = 3.0
MIN_DOLLAR_VOL = 2_000_000.0
MIN_HISTORY = 20
MAX_PICKS = 5
REPLAY_DAYS = 120
NO_PRICE_RETRY_DAYS = 30

SIGNAL_ID = "discovery.accel"
SYMBOL_RE = re.compile(r"^[A-Z]{1,5}(-[A-Z])?$")
FUND_TYPES = {"ETF", "MUTUALFUND", "CRYPTOCURRENCY", "INDEX", "CURRENCY", "FUTURE"}
ALIASES = {"BRK.B": "BRK-B", "BRK/B": "BRK-B", "BRK.A": "BRK-A", "BRK/A": "BRK-A", "GOOG": "GOOGL", "SQ": "XYZ"}

PICK_COLS = ["date", "ticker", "score", "recent_mentions", "base_rate", "ratio", "sources", "news_recent",
             "price", "dollar_vol_20d", "origin", "rules"]
OUT_COLS = ["date", "ticker", "entry_date", "exit_date", "ret_5d", "spy_5d", "excess_5d", "attention_before",
            "attention_after", "attention_followthrough", "origin", "resolved_on"]


def _p(name: str):
    return paths.discovery_dir / name



def files() -> Dict[str, object]:
    return {"picks": _p("picks.csv"), "outcomes": _p("outcomes.csv"), "candidates": _p("candidates.csv"),
            "prices": _p("prices.csv"), "meta": _p("symbol_meta.csv"), "no_price": _p("no_price.csv"),
            "sleeve": _p("sleeve.csv")}


# ---- core universe -----------------------------------------------------------------------------

def core_symbols() -> Set[str]:
    """The names the core model already covers (never discovery candidates)."""
    from src.i_pipeline.universe import ETFS, STOCKS, current_stock_symbols
    core = set(ETFS) | set(STOCKS)
    try:
        core |= set(current_stock_symbols())
    except Exception:
        pass
    return {s.upper() for s in core}


def blocked_words() -> Set[str]:
    out: Set[str] = set()
    try:
        from src.utils.ticker_collisions import COMMON_WORD_SYMBOLS
        out |= set(COMMON_WORD_SYMBOLS)
    except Exception:
        pass
    try:
        from src.utils.ticker_resolver import ACRONYMS
        out |= set(ACRONYMS)
    except Exception:
        pass
    try:
        from src.i_pipeline.universe import REDDIT_AMBIGUOUS
        out |= set(REDDIT_AMBIGUOUS)
    except Exception:
        pass
    return out


def _norm_symbol(s: str) -> str:
    s = str(s).strip().upper()
    s = ALIASES.get(s, s)
    return s.replace(".", "-").replace("/", "-")


# ---- 1. attention table ------------------------------------------------------------------------

def trading_calendar() -> pd.DatetimeIndex:
    """Trading days from the benchmark's prices (SPY rows of prices_daily.csv)."""
    spy = _spy_prices()
    return pd.DatetimeIndex(sorted(spy["date"].unique()))


_SPY_CACHE: Dict[str, pd.DataFrame] = {}


def _spy_prices() -> pd.DataFrame:
    if "spy" not in _SPY_CACHE:
        rows = []
        for chunk in pd.read_csv(paths.prices_path, usecols=["date", "ticker", "open", "close", "adj_close"], chunksize=500_000):
            rows.append(chunk[chunk["ticker"] == "SPY"])
        spy = pd.concat(rows, ignore_index=True)
        spy["date"] = pd.to_datetime(spy["date"], utc=True).dt.tz_localize(None).dt.normalize()
        _SPY_CACHE["spy"] = _adjust(spy).drop_duplicates("date", keep="last").sort_values("date")
    return _SPY_CACHE["spy"]


def _adjust(p: pd.DataFrame) -> pd.DataFrame:
    """Adjusted open (splits + dividends) like the core feature store."""
    p = p.copy()
    for c in ("open", "close", "adj_close"):
        if c in p.columns:
            p[c] = pd.to_numeric(p[c], errors="coerce")
    if "adj_close" in p.columns:
        f = (p["adj_close"] / p["close"]).where(p["adj_close"].notna(), 1.0)
        p["open"] = p["open"] * f
        p["close"] = p["adj_close"].fillna(p["close"])
    return p


def attention_table(calendar: pd.DatetimeIndex, start: Optional[pd.Timestamp] = None) -> Dict[str, pd.DataFrame]:
    """Wide (trading day x ticker) frames: reddit mentions, reddit breadth (subreddits), news headlines."""
    start = start or calendar[0]
    calendar = calendar[calendar >= start]
    out = {}
    from src.i_pipeline.sources.reddit import map_to_trading_day
    if paths.reddit_daily_path.exists():
        d = pd.read_csv(paths.reddit_daily_path, usecols=["date", "ticker", "mention_count", "subreddit_diversity"])
        d["date"] = pd.to_datetime(d["date"])
        d = d[d["date"] >= start - pd.Timedelta(days=5)]
        d["ticker"] = d["ticker"].map(_norm_symbol)
        d["tday"] = map_to_trading_day(d["date"], calendar)
        d = d.dropna(subset=["tday"])
        for c in ("mention_count", "subreddit_diversity"):
            d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
        g = d.groupby(["tday", "ticker"]).agg(m=("mention_count", "sum"), b=("subreddit_diversity", "max"))
        out["reddit"] = g["m"].unstack("ticker")
        out["breadth"] = g["b"].unstack("ticker")
    try:
        from src.i_pipeline import news as N
        raw = N.load_news(start=str((start - pd.Timedelta(days=5)).date()))
    except Exception:
        raw = pd.DataFrame()
    if not raw.empty:
        n = raw[["id", "created_at", "symbols"]].copy()
        n["sym"] = n["symbols"].str.split("|")
        n["n_syms"] = n["sym"].map(lambda x: len([s for s in x if s]))
        from src.i_pipeline.news import MAX_SYMBOLS_PER_HEADLINE, assign_days
        n = n[(n["n_syms"] >= 1) & (n["n_syms"] <= MAX_SYMBOLS_PER_HEADLINE)]
        n = n.explode("sym")
        n = n[n["sym"].astype(str).str.len() > 0]
        n["ticker"] = n["sym"].map(_norm_symbol)
        days = assign_days(n["created_at"], calendar)
        n["tday"] = days["decision_day"].values
        n = n.dropna(subset=["tday"])
        out["news"] = n.groupby(["tday", "ticker"])["id"].nunique().unstack("ticker")
    cols = sorted(set().union(*[set(w.columns) for w in out.values()])) if out else []
    for k in list(out):
        out[k] = out[k].reindex(index=calendar, columns=cols).fillna(0.0)
    for k in ("reddit", "breadth", "news"):
        if k not in out:
            out[k] = pd.DataFrame(0.0, index=calendar, columns=cols)
    # days before a source's first record are unknown, not zero: blank them so baselines aren't faked.
    for k, raw_first in (("reddit", out["reddit"].sum(axis=1)), ("news", out["news"].sum(axis=1))):
        nz = raw_first[raw_first > 0]
        if not nz.empty:
            out[k].loc[out[k].index < nz.index[0]] = np.nan
    return out


# ---- 2. acceleration ---------------------------------------------------------------------------

def candidates(att: Dict[str, pd.DataFrame], day: pd.Timestamp, core: Set[str], blocked: Set[str]) -> pd.DataFrame:
    """Attention-acceleration candidates for decision day `day`, using only rows up to `day`."""
    cal = att["reddit"].index
    if day not in cal:
        return pd.DataFrame()
    i = cal.get_loc(day)
    if i < BASE_DAYS + RECENT_DAYS - 1:
        return pd.DataFrame()
    rec_idx = cal[i - RECENT_DAYS + 1:i + 1]
    base_idx = cal[i - RECENT_DAYS - BASE_DAYS + 1:i - RECENT_DAYS + 1]
    tot = att["reddit"].fillna(0) + att["news"].fillna(0)
    rec = tot.loc[rec_idx]
    base = tot.loc[base_idx]
    # a source with no data at all in the base window can't vouch for a "quiet" baseline.
    if att["reddit"].loc[base_idx].isna().all().all() and att["news"].loc[base_idx].isna().all().all():
        return pd.DataFrame()
    recent = rec.sum()
    active = (rec > 0).sum()
    base_rate = base.sum() / BASE_DAYS
    ratio = (recent / RECENT_DAYS) / base_rate.clip(lower=BASE_FLOOR)
    news_recent = att["news"].loc[rec_idx].fillna(0).sum()
    sources = att["breadth"].loc[rec_idx].max() + (news_recent > 0).astype(int)
    df = pd.DataFrame({"recent_mentions": recent, "active_days": active, "base_rate": base_rate, "ratio": ratio,
                       "news_recent": news_recent, "sources": sources})
    df.index.name = "ticker"
    df = df[(df["recent_mentions"] >= MIN_RECENT) & (df["base_rate"] <= LOW_BASE_MAX) & (df["ratio"] >= MIN_RATIO)
            & (df["active_days"] >= MIN_ACTIVE_DAYS) & (df["sources"] >= MIN_SOURCES)].reset_index()
    if df.empty:
        return df
    df = df[df["ticker"].map(lambda s: bool(SYMBOL_RE.match(s)) and s not in core and s not in blocked)]
    df["score"] = np.log1p(df["recent_mentions"]) * np.log(df["ratio"])
    df.insert(0, "date", day)
    return df.sort_values("score", ascending=False).reset_index(drop=True)


# ---- 3. liquidity (prices for the few candidates, free from Yahoo) ------------------------------

def load_prices() -> pd.DataFrame:
    f = files()["prices"]
    if not f.exists():
        return pd.DataFrame(columns=["date", "ticker", "open", "close", "volume"])
    p = pd.read_csv(f)
    p["date"] = pd.to_datetime(p["date"])
    return p


def ensure_prices(symbols: List[str], start: pd.Timestamp, today: pd.Timestamp, download=None) -> pd.DataFrame:
    """Download (once) daily prices for discovery symbols; refresh the last ~10 days for ones already on disk.
    Symbols Yahoo has no prices for are remembered for NO_PRICE_RETRY_DAYS (most are false-positive tickers)."""
    paths.ensure_dirs()
    fs = files()
    have = load_prices()
    no = pd.read_csv(fs["no_price"]) if fs["no_price"].exists() else pd.DataFrame(columns=["ticker", "checked_on"])
    fresh_no = set(no.loc[pd.to_datetime(no["checked_on"]) > today - pd.Timedelta(days=NO_PRICE_RETRY_DAYS), "ticker"]) if not no.empty else set()
    on_disk = set(have["ticker"]) if not have.empty else set()
    new = [s for s in sorted(set(symbols)) if s not in on_disk and s not in fresh_no]
    stale = []
    if not have.empty:
        last = have.groupby("ticker")["date"].max()
        stale = [s for s in symbols if s in last.index and last[s] < today - pd.Timedelta(days=1)]
    if download is None:
        from src.i_pipeline.fetch import _download_prices as download
    frames = [have] if not have.empty else []
    got = set()
    if new:
        d = download(new, (start - pd.Timedelta(days=60)).strftime("%Y-%m-%d"))
        if d is not None and not d.empty:
            frames.append(d)
            got |= set(d["ticker"])
        miss = [s for s in new if s not in got]
        if miss:
            no = pd.concat([no[~no["ticker"].isin(miss)], pd.DataFrame({"ticker": miss, "checked_on": today.date().isoformat()})])
            no.to_csv(fs["no_price"], index=False)
    if stale:
        d = download(sorted(set(stale)), (today - pd.Timedelta(days=12)).strftime("%Y-%m-%d"))
        if d is not None and not d.empty:
            frames.append(d)
    if len(frames) <= (1 if not have.empty else 0):
        return have
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"], utc=True).dt.tz_localize(None).dt.normalize()
    keep = [c for c in ("date", "ticker", "open", "high", "low", "close", "adj_close", "volume") if c in out.columns]
    out = out[keep].drop_duplicates(["date", "ticker"], keep="last").sort_values(["ticker", "date"])
    out.assign(date=out["date"].dt.strftime("%Y-%m-%d")).to_csv(fs["prices"], index=False)
    return out


def liquidity(prices: pd.DataFrame, tickers: List[str], day: pd.Timestamp) -> pd.DataFrame:
    """Price and 20-day dollar volume as of `day` (only rows on or before it)."""
    rows = []
    if prices.empty:
        return pd.DataFrame(columns=["ticker", "price", "dollar_vol_20d", "history"])
    p = prices[prices["ticker"].isin(tickers) & (prices["date"] <= day)]
    for t, g in p.groupby("ticker"):
        g = g.sort_values("date").dropna(subset=["close"])
        if g.empty or g["date"].iloc[-1] < day - pd.Timedelta(days=5):
            continue
        tail = g.tail(20)
        dv = float((pd.to_numeric(tail["close"], errors="coerce") * pd.to_numeric(tail["volume"], errors="coerce")).mean())
        rows.append({"ticker": t, "price": float(g["close"].iloc[-1]), "dollar_vol_20d": dv, "history": len(g)})
    return pd.DataFrame(rows, columns=["ticker", "price", "dollar_vol_20d", "history"])


def symbol_meta(symbols: List[str], lookup=None) -> pd.DataFrame:
    """Yahoo quote type / name / sector / market cap for a handful of symbols, cached forever (free)."""
    f = files()["meta"]
    meta = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["ticker", "quote_type", "name", "sector", "market_cap"])
    todo = [s for s in symbols if s not in set(meta["ticker"])]
    if todo:
        rows = []
        for s in todo:
            try:
                info = lookup(s) if lookup else _yf_info(s)
            except Exception:
                info = {}
            rows.append({"ticker": s, "quote_type": str(info.get("quoteType") or ""), "name": str(info.get("shortName") or info.get("longName") or ""),
                         "sector": str(info.get("sector") or ""), "market_cap": info.get("marketCap")})
        meta = pd.concat([meta, pd.DataFrame(rows)], ignore_index=True)
        paths.ensure_dirs()
        meta.to_csv(f, index=False)
    return meta[meta["ticker"].isin(symbols)]


def _yf_info(sym: str) -> dict:
    import yfinance as yf
    return yf.Ticker(sym).info or {}


def select(cands: pd.DataFrame, prices: pd.DataFrame, day: pd.Timestamp, held: Set[str], meta_lookup=None,
           use_meta: bool = True) -> pd.DataFrame:
    if cands.empty:
        return pd.DataFrame(columns=PICK_COLS)
    liq = liquidity(prices, list(cands["ticker"]), day)
    c = cands.merge(liq, on="ticker", how="inner")
    c = c[(c["price"] >= MIN_PRICE) & (c["dollar_vol_20d"] >= MIN_DOLLAR_VOL) & (c["history"] >= MIN_HISTORY)
          & ~c["ticker"].isin(held)]
    if c.empty:
        return pd.DataFrame(columns=PICK_COLS)
    c = c.sort_values("score", ascending=False).head(MAX_PICKS * 3)
    if use_meta:
        try:
            m = symbol_meta(list(c["ticker"]), lookup=meta_lookup)
            funds = set(m.loc[m["quote_type"].str.upper().isin(FUND_TYPES), "ticker"])
            c = c[~c["ticker"].isin(funds)]
        except Exception as ex:
            print(f"  discovery: symbol info unavailable ({ex}); keeping candidates unchecked")
    c = c.head(MAX_PICKS).copy()
    c["rules"] = RULES_VERSION
    return c


# ---- 4. sleeve: record, resolve, score ---------------------------------------------------------

def _read(path, cols) -> pd.DataFrame:
    if path.exists():
        d = pd.read_csv(path)
        if not d.empty:
            d["date"] = pd.to_datetime(d["date"])
            return d
    return pd.DataFrame(columns=cols)


def record(picks: pd.DataFrame, origin: str) -> int:
    if picks.empty:
        return 0
    f = files()["picks"]
    p = picks.assign(origin=origin)[PICK_COLS].copy()
    p["date"] = pd.to_datetime(p["date"])
    old = _read(f, PICK_COLS)
    if not old.empty:
        old = old[~old["date"].isin(set(p["date"]))]
        p = pd.concat([old, p], ignore_index=True)
    p = p.sort_values(["date", "score"], ascending=[True, False])
    p.assign(date=p["date"].dt.strftime("%Y-%m-%d")).to_csv(f, index=False, float_format="%.6g")
    return len(picks)


def held_on(day: pd.Timestamp, calendar: pd.DatetimeIndex) -> Set[str]:
    """Tickers picked in the HORIZON trading days before `day` (still in the sleeve)."""
    p = _read(files()["picks"], PICK_COLS)
    if p.empty:
        return set()
    i = calendar.searchsorted(day)
    lo = calendar[max(0, i - HORIZON)]
    return set(p.loc[(p["date"] >= lo) & (p["date"] < day), "ticker"])


def resolve(prices: pd.DataFrame, calendar: pd.DatetimeIndex, att: Optional[Dict[str, pd.DataFrame]] = None,
            today: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Score picks whose exit open (entry + 5 trading days) is in the data: return - SPY over the same window."""
    fs = files()
    picks = _read(fs["picks"], PICK_COLS)
    if picks.empty:
        return pd.DataFrame(columns=OUT_COLS)
    outs = _read(fs["outcomes"], OUT_COLS)
    done = set(zip(outs["date"], outs["ticker"])) if not outs.empty else set()
    spy = _spy_prices().set_index("date")["open"]
    px = prices.copy()
    px = _adjust(px) if "adj_close" in px.columns else px
    opens = px.pivot_table(index="date", columns="ticker", values="open")
    today = today or calendar[-1]
    tot = None
    if att is not None:
        tot = att["reddit"].fillna(0) + att["news"].fillna(0)
    rows = []
    for r in picks.itertuples():
        if (r.date, r.ticker) in done:
            continue
        i = calendar.searchsorted(r.date)
        if i + 1 + HORIZON >= len(calendar):
            continue
        e, x = calendar[i + 1], calendar[i + 1 + HORIZON]
        if x > today or r.ticker not in opens.columns:
            continue
        o_e = opens[r.ticker].get(e, np.nan)
        o_x = opens[r.ticker].get(x, np.nan)
        if not (o_e == o_e and o_x == o_x) or o_e <= 0:
            continue
        ret = o_x / o_e - 1
        s = spy.get(x, np.nan) / spy.get(e, np.nan) - 1
        before = after = np.nan
        if tot is not None and r.ticker in tot.columns and r.date in tot.index:
            j = tot.index.get_loc(r.date)
            before = float(tot[r.ticker].iloc[max(0, j - RECENT_DAYS + 1):j + 1].sum())
            after = float(tot[r.ticker].iloc[j + 1:j + 1 + HORIZON].sum())
        rows.append({"date": r.date, "ticker": r.ticker, "entry_date": e, "exit_date": x, "ret_5d": ret, "spy_5d": s,
                     "excess_5d": ret - s, "attention_before": before, "attention_after": after,
                     "attention_followthrough": (after / HORIZON) / max(before / RECENT_DAYS, 1e-9) if before == before and before > 0 else np.nan,
                     "origin": r.origin, "resolved_on": today})
    new = pd.DataFrame(rows, columns=OUT_COLS)
    if not new.empty:
        out = pd.concat([outs, new], ignore_index=True) if not outs.empty else new.copy()
        out = out.sort_values(["date", "ticker"])
        for c in ("date", "entry_date", "exit_date", "resolved_on"):
            out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d")
        out.to_csv(fs["outcomes"], index=False, float_format="%.6g")
    return new


def sleeve_summary() -> dict:
    """The sleeve's own record: one basket per pick day, each held 5 days with 1/5 of the sleeve's money."""
    outs = _read(files()["outcomes"], OUT_COLS)
    if outs.empty:
        return {"n_picks": 0, "n_days": 0}
    daily = outs.groupby("date")["excess_5d"].mean().sort_index()
    from src.j_ledger.ledger import _t_stat
    live = outs[outs["origin"] == "live"]
    s = {
        "n_picks": int(len(outs)), "n_days": int(len(daily)), "n_live": int(len(live)),
        "mean_excess_5d_%": 100 * float(outs["excess_5d"].mean()),
        "hit_rate_%": 100 * float((outs["excess_5d"] > 0).mean()),
        "paper_pnl_%": 100 * float(daily.sum() / HORIZON),
        "t_stat": _t_stat(daily),
        "followthrough_%": 100 * float((outs["attention_followthrough"] > 1).mean()) if outs["attention_followthrough"].notna().any() else np.nan,
    }
    eq = (1 + daily / HORIZON).cumprod()
    pd.DataFrame({"date": daily.index.strftime("%Y-%m-%d"), "basket_excess_5d": daily.values,
                  "sleeve_vs_spy_index": eq.values}).to_csv(files()["sleeve"], index=False, float_format="%.6g")
    return s


# ---- hand-off to the paper book -----------------------------------------------------------------

def paper_enabled() -> bool:
    return os.getenv("RTSA_DISCOVERY_PAPER", "1").strip().lower() not in ("0", "false", "no", "off")


def publish_to_signals(tonight: pd.DataFrame, day: pd.Timestamp) -> int:
    """Append tonight's discovery picks to tonight's signals file as sleeve="discovery" rows (ranked after the
    core picks), replacing any discovery rows from an earlier run of the same night. The paper trader's risk
    rules then size them inside the discovery sleeve. Returns the number of rows written."""
    if not paper_enabled():
        return 0
    paths.ensure_dirs()
    f = paths.signals_dir / f"signals_{day:%Y%m%d}.csv"
    sig = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["ticker", "date", "score", "rank", "pick", "inputs_used"])
    if "sleeve" in sig.columns:
        # drop only this rule's own rows: the leads watchlist (leads.py) also writes discovery rows.
        sig = sig[~((sig["sleeve"].fillna("core") == "discovery") & (sig["inputs_used"].astype(str) == SIGNAL_ID))]
    if tonight is None or tonight.empty:
        if f.exists():
            sig.to_csv(f, index=False)
        return 0
    base = int(pd.to_numeric(sig["rank"], errors="coerce").max()) if len(sig) and sig["rank"].notna().any() else 0
    rows = pd.DataFrame({"ticker": tonight["ticker"].values, "date": day.date().isoformat(),
                         "score": tonight["score"].values, "rank": base + np.arange(1, len(tonight) + 1),
                         "pick": True, "inputs_used": SIGNAL_ID, "sleeve": "discovery"})
    if "sleeve" not in sig.columns:
        sig["sleeve"] = "core"
    out = pd.concat([sig, rows], ignore_index=True)
    out.to_csv(f, index=False)
    return len(rows)


def core_only(signals: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Signals without the discovery rows (for the core ledger, confidence and report headline)."""
    if signals is None or signals.empty or "sleeve" not in signals.columns:
        return signals
    return signals[signals["sleeve"].fillna("core") != "discovery"]


# ---- evening entry point -----------------------------------------------------------------------

def update(replay_days: Optional[int] = None, download=None, meta_lookup=None) -> dict:
    """Tonight's discovery picks (+ a first-run replay), resolve old picks, refresh the sleeve record."""
    paths.ensure_dirs()
    fs = files()
    cal = trading_calendar()
    today = cal[-1]
    if replay_days is None:
        replay_days = 0 if fs["picks"].exists() else REPLAY_DAYS
    days = list(cal[-(replay_days + 1):]) if replay_days else [today]
    att = attention_table(cal, start=days[0] - pd.Timedelta(days=60))
    core, blocked = core_symbols(), blocked_words()

    all_c = [candidates(att, d, core, blocked) for d in days]
    all_c = [c for c in all_c if not c.empty]
    cands = pd.concat(all_c, ignore_index=True) if all_c else pd.DataFrame()
    prices = load_prices()
    # refresh prices for tonight's candidates AND every pick still waiting for its exit open, so a pick
    # whose attention faded before it resolved still gets scored (otherwise the record would only keep
    # names with lasting attention).
    old_picks = _read(fs["picks"], PICK_COLS)
    outs = _read(fs["outcomes"], OUT_COLS)
    done = set(zip(outs["date"], outs["ticker"])) if not outs.empty else set()
    pending = {r.ticker for r in old_picks.itertuples() if (r.date, r.ticker) not in done} if not old_picks.empty else set()
    want = (set(cands["ticker"]) if not cands.empty else set()) | pending
    if want:
        prices = ensure_prices(sorted(want), days[0], today, download=download)
    if not cands.empty:
        tc = cands[cands["date"] == today]
        tc.assign(date=pd.to_datetime(tc["date"]).dt.strftime("%Y-%m-%d")).to_csv(fs["candidates"], index=False, float_format="%.4g")
    n_rec = 0
    tonight = pd.DataFrame(columns=PICK_COLS)
    for d in days:
        c = cands[cands["date"] == d] if not cands.empty else pd.DataFrame()
        sel = select(c, prices, d, held_on(d, cal), meta_lookup=meta_lookup)
        n_rec += record(sel, origin="live" if d == today else "replay")
        if d == today:
            tonight = sel
    new = resolve(prices, cal, att, today=today)
    summ = sleeve_summary()
    n_paper = 0
    try:
        n_paper = publish_to_signals(tonight, today)
    except Exception as ex:  # the hand-off must never stop the discovery record itself
        print(f"  discovery: could not add picks to tonight's signals ({ex})")
    n_cand = int((cands["date"] == today).sum()) if not cands.empty else 0
    print(f"  discovery: {n_cand} accelerating names tonight, {len(tonight)} picked "
          f"({', '.join(tonight['ticker']) if len(tonight) else 'none'}); {len(new)} picks resolved")
    return {"as_of": today.date().isoformat(), "candidates": n_cand, "picks": list(tonight["ticker"]) if len(tonight) else [],
            "recorded": n_rec, "resolved": len(new), "sleeve": summ, "to_paper": n_paper}
