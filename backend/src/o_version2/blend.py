"""Version 2's score: many weak signals added up, by the rules in docs/VERSION2_PREREG.md. Nothing is fitted.

For each day and S&P 500 member:
  measure  rank among that day's stocks, from -0.5 (worst) to +0.5 (best) after its sign; ties share a rank
  group    plain average of the measures the stock has; no measure = no group
  score    sum of the groups / number of groups, a missing group counting 0 (neutral); fewer than MIN_GROUPS = no score

Then `holdings` turns scores into the 50-name portfolio. This module never touches returns: judging the result is the
job of the four planned experiments and the June test, so running it can't leak an answer.
"""
from __future__ import annotations

import warnings
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

# group -> {measure: sign}. Fixed 2026-12-31, before any result. Changing one is a change to the written rules.
GROUPS: Dict[str, Dict[str, int]] = {
    "price_trend": {"price.mom_12_1": 1, "price.ret_20d": -1},
    "earnings_news": {"earnings.drift_signal": 1, "earnings.last_surprise": 1},
    "insider_buying": {"insider.buyers_60d": 1, "insider.buy_pct_adv_30d": 1},
    "short_sellers": {"shorts.days_to_cover": -1, "shorts.short_chg": -1},
    "business_quality": {"gross_profit_assets": 1, "asset_growth": -1, "share_growth": -1},
    "value": {"book_to_market": 1, "earnings_to_market": 1},
}
FINANCIAL_GROUPS = ("business_quality", "value")   # the two that one experiment may drop
MIN_GROUPS = 3
TOP_N = 50
KEEP_FACTOR = 2            # a name is kept until it drops out of the best KEEP_FACTOR x TOP_N
CHECK_EVERY = 5            # trading days


def _rank(w: pd.DataFrame) -> pd.DataFrame:
    """Each day's values as evenly spaced ranks centred on 0. A lone value is neutral."""
    return (w.rank(axis=1) - 0.5).div(w.notna().sum(axis=1).replace(0, np.nan), axis=0) - 0.5


def measures(members: pd.DataFrame, financials: pd.DataFrame, groups: Optional[Iterable[str]] = None) -> Dict[str, pd.DataFrame]:
    """{measure: wide frame}. `members`: version 1's feature store, which already holds only the (date, ticker) rows of
    index members. `financials`: financials.daily(). A financial number for a non-member is dropped, so ranks are
    always among that day's members."""
    wanted = [m for g in (groups or GROUPS) for m in GROUPS[g]]
    base = members[["date", "ticker"] + [m for m in wanted if m in members.columns]]
    fin = [m for m in wanted if m in financials.columns]
    d = base.merge(financials[["date", "ticker"] + fin], on=["date", "ticker"], how="left", validate="one_to_one")
    missing = [m for m in wanted if m not in d.columns]
    if missing:
        raise KeyError(f"no data for {missing}: a signal that isn't there must not quietly count as neutral")
    d = d.replace([np.inf, -np.inf], np.nan).set_index(["date", "ticker"])
    return {m: d[m].astype(float).unstack("ticker").sort_index() for m in wanted}


def group_scores(wide: Dict[str, pd.DataFrame], groups: Optional[Iterable[str]] = None) -> Dict[str, pd.DataFrame]:
    out = {}
    for g in (groups or GROUPS):
        parts = [_rank(sign * wide[m]) for m, sign in GROUPS[g].items()]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # a stock with no measure stays missing
            mean = np.nanmean(np.stack([p.to_numpy() for p in parts]), axis=0)
        out[g] = pd.DataFrame(mean, index=parts[0].index, columns=parts[0].columns)
    return out


def score(groups: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One number per stock and day, missing where the stock has fewer than MIN_GROUPS groups."""
    have = sum(g.notna().astype(int) for g in groups.values())
    return (sum(g.fillna(0.0) for g in groups.values()) / len(groups)).where(have >= MIN_GROUPS)


def holdings(scores: pd.DataFrame, top_n: int = TOP_N, start=None) -> Dict[pd.Timestamp, List[str]]:
    """{check day: names held from the next open, in equal amounts}.

    At each check a held name stays while it is among the best KEEP_FACTOR x top_n; free places go to the best names
    not held. A name without a score (left the index, stopped trading) is sold. Equal scores are ordered by ticker.
    A day with fewer than KEEP_FACTOR x top_n scored names holds nothing: the money sits in SPY."""
    s = scores if start is None else scores[scores.index >= pd.Timestamp(start)]
    held: List[str] = []
    out = {}
    for day in s.index[::CHECK_EVERY]:
        row = s.loc[day].dropna().sort_index().sort_values(ascending=False, kind="stable")
        if len(row) < KEEP_FACTOR * top_n:
            held = []
        else:
            keep = set(held) & set(row.index[:KEEP_FACTOR * top_n])
            new = [t for t in row.index if t not in keep][:top_n - len(keep)]
            held = [t for t in row.index if t in keep or t in set(new)]
        out[day] = held
    return out


def coverage(groups: Dict[str, pd.DataFrame], members: pd.DataFrame) -> pd.DataFrame:
    """Share of member-days with each group and with a score, by year. Says nothing about returns."""
    idx = pd.MultiIndex.from_frame(members[["date", "ticker"]])
    cols = dict(groups, score=score(groups))
    d = pd.DataFrame({k: w.stack().reindex(idx).notna().to_numpy() for k, w in cols.items()}, index=idx.get_level_values(0))
    return d.groupby(d.index.year).mean()
