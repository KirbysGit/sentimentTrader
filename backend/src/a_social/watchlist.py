"""Which tickers the per-ticker social collectors (Stocktwits, Bluesky) ask about tonight.

Each source has a request budget, so tickers are taken in this order until the budget is used:
    1. trending on the platform itself (when it has a trending list)
    2. most-mentioned on Reddit in the last 3 days (data/processed/reddit/by_day/post_tickers_all.csv)
    3. tonight's small-cap leads watchlist (data/discovery/leads_watchlist.csv)
    4. a rotating slice of the S&P 500 + small-cap universe (the offset is kept per source, so over a few weeks
       every name gets asked about)
Storage only: what is asked about decides what gets archived, never what gets traded.
"""
from __future__ import annotations

from typing import Iterable, List

import pandas as pd

from src.i_pipeline import paths as P

from . import archive as A


def reddit_top(n: int = 40, days: int = 3) -> List[str]:
    p = P.data_dir / "processed" / "reddit" / "by_day" / "post_tickers_all.csv"
    if not p.exists():
        return []
    try:
        d = pd.read_csv(p, usecols=["created_date", "ticker"], dtype=str)
    except Exception:
        return []
    d = d.dropna()
    if d.empty:
        return []
    last = d["created_date"].max()
    first = (pd.Timestamp(last) - pd.Timedelta(days=days - 1)).date().isoformat()
    d = d[d["created_date"] >= first]
    return list(d["ticker"].str.upper().value_counts().head(n).index)


def leads(n: int = 30) -> List[str]:
    p = P.data_dir / "discovery" / "leads_watchlist.csv"
    if not p.exists():
        return []
    try:
        d = pd.read_csv(p)
        col = "ticker" if "ticker" in d.columns else d.columns[0]
        return [str(t).upper() for t in d[col].dropna().head(n)]
    except Exception:
        return []


def universe() -> List[str]:
    out: List[str] = []
    try:
        from src.i_pipeline.universe import current_stock_symbols
        out += current_stock_symbols()
    except Exception:
        pass
    try:
        from src.i_pipeline.smallcap import current_symbols
        out += [s for s in current_symbols() if s not in set(out)]
    except Exception:
        pass
    return [s for s in out if s and s not in ("SPY", "QQQ", "IWM", "DIA")]


def pick(source: str, budget: int, first: Iterable[str] = ()) -> List[str]:
    """Up to `budget` unique tickers for `source`, in priority order (see module doc). Advances the rotation."""
    out: List[str] = []

    def add(xs):
        for x in xs:
            x = str(x).upper().strip().replace(".", "-")
            if x and x not in out and len(out) < budget:
                out.append(x)

    add(first)
    add(reddit_top())
    add(leads())
    rest = [s for s in universe() if s not in set(out)]
    if rest and len(out) < budget:
        st = A.load_state(f"{source}_rotation")
        off = int(st.get("offset", 0)) % len(rest)
        take = budget - len(out)
        rot = (rest[off:] + rest[:off])[:take]
        add(rot)
        st["offset"] = (off + len(rot)) % len(rest)
        A.save_state(f"{source}_rotation", st)
    return out
