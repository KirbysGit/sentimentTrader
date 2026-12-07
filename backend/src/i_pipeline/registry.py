"""Source registry: every input plugs in the same way.

A source is a small class with a `name`, a `kind` tag (price / social / macro / earnings / options ...)
and a `build(ctx)` method that returns a long DataFrame with columns
    date (Timestamp, the decision date D), ticker, <feature columns>
Feature columns are prefixed `<source>.<feature>` so every column says where it came from.

Timing contract (the most important rule in this package): a value on row (D, ticker) must be known
by the evening run on trading day D. Trades are assumed to enter at the next open (D+1), see labels.py.

To add a source: write a Source subclass in sources/<name>.py, decorate it with @register, describe
each feature in `features`, and import the module in sources/__init__.py. Nothing else changes: build,
per-input evaluation, combine and the backtest pick it up automatically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Type

import numpy as np
import pandas as pd


@dataclass
class BuildContext:
    """Shared data every source can use. Wide frames are indexed by trading date, columns = ticker."""
    dates: pd.DatetimeIndex                 # trading calendar (from the benchmark's price history)
    tickers: List[str]                      # tradable universe
    open: pd.DataFrame                      # split/dividend adjusted
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame                     # adjusted close
    volume: pd.DataFrame
    benchmark: str = "SPY"
    extras: Dict[str, object] = field(default_factory=dict)

    def to_long(self, wide: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Stack {feature_name: wide frame} into long (date, ticker, features...)."""
        idx = pd.MultiIndex.from_product([self.dates, self.tickers], names=["date", "ticker"])
        cols = {}
        for name, w in wide.items():
            w = w.reindex(index=self.dates, columns=self.tickers)
            cols[name] = w.to_numpy(dtype=float).ravel()  # row-major == product(dates, tickers)
        return pd.DataFrame(cols, index=idx).reset_index()


class Source:
    name: str = ""
    kind: str = ""
    description: str = ""
    # feature -> one-line description. Features listed in not_cross_sectional (e.g. a raw VIX level that
    # is identical for every ticker on a day) are stored but not scored by the cross-sectional evaluator.
    features: Dict[str, str] = {}
    not_cross_sectional: tuple = ()
    # event-style features that are 0 for most stocks on most days (insider buys, congress trades). The
    # ledger only picks stocks that actually have an event (signed value > 0) instead of padding with zeros.
    sparse: tuple = ()
    # how many months of history a feature needs before the evaluator will judge it (per-feature overrides
    # in feature_min_history, e.g. a news-based feature inside an otherwise price-based source).
    min_history_months: int = 3
    feature_min_history: Dict[str, int] = {}
    # for the feature dictionary (docs/FEATURES.md): where the data comes from, how far back it goes,
    # when a value becomes known, and how often it updates.
    data_source: str = ""
    history: str = ""
    timing: str = ""
    cadence: str = "daily"

    def available(self, ctx: BuildContext) -> bool:
        return True

    def build(self, ctx: BuildContext) -> Optional[pd.DataFrame]:
        raise NotImplementedError


SOURCES: Dict[str, Type[Source]] = {}


def register(cls: Type[Source]) -> Type[Source]:
    if not cls.name:
        raise ValueError(f"{cls} needs a name")
    SOURCES[cls.name] = cls
    return cls


def catalog() -> pd.DataFrame:
    rows = []
    for name, cls in SOURCES.items():
        for feat, desc in cls.features.items():
            rows.append({
                "feature": f"{name}.{feat}", "source": name, "kind": cls.kind, "description": desc,
                "cross_sectional": feat not in cls.not_cross_sectional, "sparse": feat in cls.sparse,
                "min_history_months": cls.feature_min_history.get(feat, cls.min_history_months),
                "data_source": cls.data_source, "history": cls.history, "timing": cls.timing, "cadence": cls.cadence,
            })
    return pd.DataFrame(rows)


# ---- small helpers shared by sources -------------------------------------------------------------

def ts_zscore(w: pd.DataFrame, window: int, min_periods: Optional[int] = None) -> pd.DataFrame:
    mp = min_periods or max(5, window // 2)
    m = w.rolling(window, min_periods=mp).mean()
    s = w.rolling(window, min_periods=mp).std()
    return (w - m) / s.replace(0, np.nan)


def known_day(dates: pd.DatetimeIndex, when: pd.Series, lag_days: int = 0) -> pd.Series:
    """Trading day on whose evening an event dated `when` is first usable: the first trading day on or
    after `when` (weekend/holiday filings roll forward), then `lag_days` more trading days."""
    cal = pd.DatetimeIndex(dates).as_unit("ns").asi8
    w = pd.to_datetime(pd.Series(when), errors="coerce")
    w = w.where((w > pd.Timestamp("1990-01-01")) & (w < pd.Timestamp("2200-01-01")))
    w = pd.DatetimeIndex(w).as_unit("ns")
    wi = w.asi8
    pos = np.searchsorted(cal, wi, side="left") + lag_days
    ok = (~w.isna()) & (pos < len(cal))
    res = np.full(len(wi), np.iinfo(np.int64).min, dtype=np.int64)    # NaT
    res[ok] = cal[pos[ok]]
    out = pd.Series(pd.DatetimeIndex(res.view("datetime64[ns]")), index=when.index)
    return out


def event_wide(dates: pd.DatetimeIndex, tickers: List[str], day: pd.Series, ticker: pd.Series,
               value: pd.Series, how: str = "sum") -> pd.DataFrame:
    """Events -> wide (trading date x ticker) frame of the per-day aggregate (0 where no event)."""
    d = pd.DataFrame({"day": day.values, "ticker": ticker.values, "v": value.values}).dropna(subset=["day"])
    d = d[d["ticker"].isin(set(tickers))]
    w = d.groupby(["day", "ticker"])["v"].agg(how).unstack("ticker") if len(d) else pd.DataFrame()
    return w.reindex(index=dates, columns=tickers).fillna(0.0)


def window_sum(w: pd.DataFrame, n: int, first_covered) -> pd.DataFrame:
    """Rolling n-trading-day sum; NaN before the feed's coverage starts (missing, not zero)."""
    s = w.rolling(n, min_periods=1).sum()
    if first_covered is not None:
        s.loc[s.index < pd.Timestamp(first_covered) + pd.Timedelta(days=int(n * 1.5))] = np.nan
    return s


def distinct_in_window(dates: pd.DatetimeIndex, tickers: List[str], day: pd.Series, ticker: pd.Series,
                       who: pd.Series, n: int, first_covered) -> pd.DataFrame:
    """Number of distinct `who` (insiders, members) with an event in the last n trading days."""
    d = pd.DataFrame({"day": day.values, "ticker": ticker.values, "who": who.values}).dropna(subset=["day"])
    d = d[d["ticker"].isin(set(tickers))].drop_duplicates()
    out = pd.DataFrame(0.0, index=dates, columns=tickers)
    if len(d):
        pos = {x: i for i, x in enumerate(dates)}
        d["p"] = d["day"].map(pos)
        arr = np.zeros((len(dates), len(tickers)))
        col = {t: j for j, t in enumerate(tickers)}
        for (t, w), g in d.groupby(["ticker", "who"]):
            j = col[t]
            mark = np.zeros(len(dates) + 1)
            for p in g["p"].astype(int):
                mark[p] += 1; mark[min(p + n, len(dates))] -= 1
            arr[:, j] += (np.cumsum(mark)[:-1] > 0)
        out = pd.DataFrame(arr, index=dates, columns=tickers)
    if first_covered is not None:
        out.loc[out.index < pd.Timestamp(first_covered) + pd.Timedelta(days=int(n * 1.5))] = np.nan
    return out
