"""Point-in-time S&P 500 membership, so backtests only trade stocks that were in the index *on that day*.

Why: the old fixed list was picked in 2026, so it is full of names we already know became winners
(NVDA, PLTR, MSTR ...). Any input that leans toward past winners looked better than it really was.
With point-in-time membership, a stock is only in the universe on dates when it was an S&P 500 member,
and companies that later fell out of the index (or went bust) are in the universe while they were members.

Source (free): github.com/fja05680/sp500, "S&P 500 Historical Components.csv".
One row per change date with the full member list on that date. Between rows the list is carried forward.

Remaining bias we can't remove for free: Yahoo has no prices for companies that were acquired or
delisted (e.g. SIVB, FRC, TWTR, ATVI). Those member-days drop out. `coverage_report()` measures how big
that hole is so the report can say it out loud instead of hiding it.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set

import numpy as np
import pandas as pd

from . import paths

# the repo renamed this file in Dec 2026 (same members on every date since 2018); the older names are tried after it.
SOURCE_URLS = [
    "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Historical%20Components.csv",
    "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv",
    "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Historical%20Components%20%26%20Changes(Updated).csv",
]

# old index symbol -> symbol Yahoo keeps that company's history under today. Only used when the old
# symbol itself has no prices. Pure renames only (same company), never acquisitions.
RENAMES: Dict[str, List[str]] = {
    "FB": ["META"], "ANTM": ["ELV"], "ABC": ["COR"], "PKI": ["RVTY"], "FLT": ["CPAY"], "RE": ["EG"],
    "PEAK": ["DOC"], "COG": ["CTRA"], "HFC": ["DINO"], "NLOK": ["GEN"], "SYMC": ["GEN"], "CDAY": ["DAY"],
    "WLTW": ["WTW"], "JEC": ["J"], "BLL": ["BALL"], "FBHS": ["FBIN"], "TMK": ["GL"], "LB": ["BBWI"],
    "HRS": ["LHX"], "BBT": ["TFC"], "ADS": ["BFH"], "CTL": ["LUMN"], "DISCA": ["WBD"], "DISCK": ["WBD"],
    "UTX": ["RTX"], "DWDP": ["DD"], "KORS": ["CPRI"], "GPS": ["GAP"], "MYL": ["VTRS"], "BHGE": ["BKR"],
    "FI": ["FISV"], "FISV": ["FI"], "VIAC": ["PARA", "PSKY"], "PARA": ["PSKY"], "BRK.B": ["BRK-B"],
    "BF.B": ["BF-B"], "ARNC": ["HWM"], "GOOG": ["GOOGL"], "SQ": ["XYZ"],
}


def yahoo_symbol(sym: str) -> str:
    return sym.strip().upper().replace(".", "-")


def download_membership(path=None, timeout: int = 30) -> pd.DataFrame:
    """Fetch the historical member list and save it as data/market/sp500_membership.csv (date, tickers)."""
    import io
    import requests
    paths.ensure_dirs()
    last_err = None
    for url in SOURCE_URLS:
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0 (rtsa research script)"})
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            if {"date", "tickers"} <= set(df.columns) and len(df) > 100:
                df.to_csv(path or paths.membership_path, index=False)
                return df
        except Exception as ex:  # try the next name
            last_err = ex
    raise RuntimeError(f"could not download S&P 500 membership: {last_err}")


def load_membership(path=None) -> pd.DataFrame:
    """Long table: one row per (change date, member symbol). Symbols in Yahoo style (BRK-B)."""
    raw = pd.read_csv(path or paths.membership_path)
    raw["date"] = pd.to_datetime(raw["date"])
    rows = [(d, yahoo_symbol(t)) for d, ts in zip(raw["date"], raw["tickers"]) for t in str(ts).split(",") if t.strip()]
    return pd.DataFrame(rows, columns=["date", "symbol"]).drop_duplicates()


def symbols_since(start: str = "2017-06-01", path=None) -> List[str]:
    """Every symbol that was a member at any point since `start`, plus rename targets (for price downloads)."""
    m = load_membership(path)
    snap_dates = sorted(m["date"].unique())
    # include the snapshot in force at `start` (it may be dated earlier).
    first = max([d for d in snap_dates if d <= pd.Timestamp(start)], default=snap_dates[0])
    syms = set(m.loc[m["date"] >= first, "symbol"])
    for s in list(syms):
        for alt in RENAMES.get(s.replace("-", "."), []) + RENAMES.get(s, []):
            syms.add(yahoo_symbol(alt))
    return sorted(syms)


def resolve_price_symbols(member_syms: Iterable[str], have_prices: Set[str]) -> Dict[str, str]:
    """member symbol -> symbol whose price history we use (itself, or its rename target)."""
    out = {}
    for s in member_syms:
        if s in have_prices:
            out[s] = s
            continue
        for alt in RENAMES.get(s.replace("-", "."), []) + RENAMES.get(s, []):
            a = yahoo_symbol(alt)
            if a in have_prices:
                out[s] = a
                break
    return out


def membership_mask(dates: pd.DatetimeIndex, have_prices: Set[str], path=None) -> pd.DataFrame:
    """Wide bool frame (trading date x price symbol): True if that stock was an S&P 500 member on that date.

    Each trading date uses the latest membership snapshot dated on or before it (no peeking at later
    additions). A rename maps the old symbol's member-days onto the price symbol.
    """
    m = load_membership(path)
    snaps = m.groupby("date")["symbol"].apply(set).sort_index()
    mapping = resolve_price_symbols(set(m["symbol"]), have_prices)
    cols = sorted(set(mapping.values()))
    mask = pd.DataFrame(False, index=dates, columns=cols)
    snap_dates = snaps.index.values
    pos = np.searchsorted(snap_dates, dates.values, side="right") - 1
    for i in np.unique(pos):
        if i < 0:
            continue
        members = {mapping[s] for s in snaps.iloc[i] if s in mapping}
        rows = dates[pos == i]
        mask.loc[rows, sorted(members)] = True
    return mask


def coverage_report(dates: pd.DatetimeIndex, have_prices: Set[str], start: str = "2020-01-01", path=None) -> Dict[str, object]:
    """How many member-days have no price data (mostly acquired/delisted companies)."""
    m = load_membership(path)
    snaps = m.groupby("date")["symbol"].apply(set).sort_index()
    mapping = resolve_price_symbols(set(m["symbol"]), have_prices)
    d = dates[dates >= pd.Timestamp(start)]
    pos = np.searchsorted(snaps.index.values, d.values, side="right") - 1
    total = covered = 0
    missing: Dict[str, int] = {}
    for i, n in zip(*np.unique(pos, return_counts=True)):
        if i < 0:
            continue
        for s in snaps.iloc[i]:
            total += n
            if s in mapping:
                covered += n
            else:
                missing[s] = missing.get(s, 0) + n
    top_missing = sorted(missing.items(), key=lambda kv: -kv[1])[:25]
    return {"member_days": total, "covered_days": covered,
            "coverage_pct": 100.0 * covered / total if total else float("nan"),
            "n_missing_symbols": len(missing), "top_missing": top_missing}
