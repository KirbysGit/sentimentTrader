"""The paper book next to four yardsticks, so "did it beat SPY?" is never the only question (display only).

  SPY              would doing nothing have been better?            (stays the official bar until the holdout is scored)
  IWM              did we pick well, or were small stocks just up?
  Average stock    equal money in every S&P 500 member on day one   (did picking help at all?)
  Random picks     500 random baskets of 10 members, bought on day one (skill, or a lucky draw?)

All run from the evening the book started to its latest night, at adjusted closes, bought once and held, with no
trading costs (which slightly flatters the yardsticks). Shown on the Paper book page inside the encrypted summary.
Nothing here feeds the model, the paper book or the holdout test, and the daily review never reads it
(docs/review/README.md): results from inside the locked window are for Colin to watch, not for anyone to tune on.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.i_pipeline import paths

N_RANDOM = 500
N_NAMES = 10
SEED = 7
MIN_POOL = 50        # fewer priced members than this -> no pool rows


def _closes(since: pd.Timestamp) -> pd.DataFrame:
    parts = []
    for c in pd.read_csv(paths.prices_path, usecols=["date", "ticker", "close", "adj_close"], chunksize=1_000_000):
        c["date"] = pd.to_datetime(c["date"]).dt.normalize()
        parts.append(c[c["date"] >= since - pd.Timedelta(days=7)])
    p = pd.concat(parts, ignore_index=True)
    p["px"] = pd.to_numeric(p["adj_close"], errors="coerce").fillna(pd.to_numeric(p["close"], errors="coerce"))
    return p.pivot_table(index="date", columns="ticker", values="px", aggfunc="last").sort_index().ffill()


def _held(px: pd.DataFrame, d0: pd.Timestamp, d1: pd.Timestamp) -> pd.Series:
    """% return of each ticker from the last close on or before d0 to the last one on or before d1."""
    a, b = px[px.index <= d0], px[px.index <= d1]
    if a.empty or b.empty:
        return pd.Series(dtype=float)
    return (100 * (b.iloc[-1] / a.iloc[-1] - 1)).replace([np.inf, -np.inf], np.nan).dropna()


def build(equity: pd.DataFrame, strategy: Optional[str] = None) -> Optional[dict]:
    """None until the book has two priced nights."""
    if equity is None or len(equity) < 2 or not paths.prices_path.exists():
        return None
    eq = equity.copy()
    # spy_date is the close each row was priced at; older rows without one use their own date
    day = pd.to_datetime(eq["spy_date"] if "spy_date" in eq.columns else eq["date"], errors="coerce")
    eq["_d"] = day.fillna(pd.to_datetime(eq["date"], errors="coerce"))
    first, last = eq.iloc[0], eq.iloc[-1]
    d0, d1 = first["_d"].normalize(), last["_d"].normalize()
    if pd.isna(d0) or pd.isna(d1) or d1 <= d0:
        return None
    # from the first evening's value, so the book and the yardsticks cover the same days
    book = 100 * (float(last["book_value"]) / float(first["book_value"]) - 1)
    px = _closes(d0)
    ret = _held(px, d0, d1)
    rows = []

    def add(key, name, question, r):
        if r == r:
            rows.append({"key": key, "name": name, "question": question, "return_%": round(float(r), 3),
                         "book_minus_%": round(book - float(r), 3)})

    add("spy", "SPY", "Would doing nothing have been better?", ret.get("SPY", np.nan))
    add("iwm", "IWM (small companies)", "Did we pick well, or were small stocks just up?", ret.get("IWM", np.nan))
    pool = pd.Series(dtype=float)
    if paths.membership_path.exists():
        from src.i_pipeline.membership import membership_mask
        m = membership_mask(pd.DatetimeIndex([d0]), set(px.columns)).iloc[0]
        pool = ret[ret.index.isin(m.index[m.to_numpy(dtype=bool)])]
    out = {"start": d0.date().isoformat(), "as_of": d1.date().isoformat(), "book_%": round(book, 3),
           "strategy": strategy or "", "pool_n": int(len(pool)), "rows": rows}
    if len(pool) >= MIN_POOL:
        add("pool", "Average S&P 500 stock", "Did picking beat buying a bit of everything?", pool.mean())
        rng = np.random.default_rng(SEED)
        v = pool.to_numpy()
        draws = np.array([v[rng.choice(len(v), N_NAMES, replace=False)].mean() for _ in range(N_RANDOM)])
        add("random", f"Random {N_NAMES} stocks (middle of {N_RANDOM} tries)", "Skill, or a lucky draw?", np.median(draws))
        out["random"] = {"low_%": round(float(np.percentile(draws, 10)), 3), "high_%": round(float(np.percentile(draws, 90)), 3),
                         "book_beats_%": round(100 * float((book > draws).mean()), 1)}
    return out if rows else None
