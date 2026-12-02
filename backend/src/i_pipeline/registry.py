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
    # how many months of history a feature needs before the evaluator will judge it.
    min_history_months: int = 3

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
                "cross_sectional": feat not in cls.not_cross_sectional,
                "min_history_months": cls.min_history_months,
            })
    return pd.DataFrame(rows)


# ---- small helpers shared by sources -------------------------------------------------------------

def ts_zscore(w: pd.DataFrame, window: int, min_periods: Optional[int] = None) -> pd.DataFrame:
    mp = min_periods or max(5, window // 2)
    m = w.rolling(window, min_periods=mp).mean()
    s = w.rolling(window, min_periods=mp).std()
    return (w - m) / s.replace(0, np.nan)
