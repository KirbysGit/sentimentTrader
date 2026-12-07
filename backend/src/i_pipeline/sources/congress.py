"""Congressional trading inputs (see ../alt/congress.py for the download).

The idea behind the paid "Pelosi tracker" apps: members of Congress may trade on what they hear at work.
The catch those apps gloss over: we only learn about a trade when it is FILED, up to 45 days later
(median ~25-30 days). By then much of any edge may be gone. Every feature here therefore uses the filing
date, so the backtest only sees what a real follower could have seen on that evening.

Timing: a trade is usable from the evening of the first trading day AFTER its filing date.
Missing vs zero: NaN before the first stored filing; after that, no filings = 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import paths
from ..registry import BuildContext, Source, distinct_in_window, event_wide, known_day, register, window_sum


@register
class CongressSource(Source):
    name = "congress"
    kind = "congress"
    description = "Stock trades by members of Congress (STOCK Act reports), keyed on the filing date."
    min_history_months = 12
    sparse = ('buy_members_60d', 'net_value_60d', 'buy_value_120d', 'fresh_buy_10d')
    data_source = "House Clerk periodic transaction reports (Senate eFD optional, off by default)"
    history = "since 2017 (electronic House filings)"
    timing = "filing date + 1 trading day (trades themselves are up to 45 days older)"
    cadence = "daily"
    features = {
        "buy_members_60d": "distinct members whose stock/call purchases were filed in the last 42 trading days",
        "net_value_60d": "filed purchases minus sales over 42 trading days, range midpoints, signed log1p($)",
        "buy_value_120d": "filed purchases over 84 trading days, range midpoints, log1p($) (slower window)",
        "fresh_buy_10d": "purchases filed in the last 10 trading days that were traded <= 20 days before filing (fresher info)",
    }

    def available(self, ctx: BuildContext) -> bool:
        return (paths.congress_dir / "house" / "house_trades.csv.gz").exists() or \
               (paths.congress_dir / "senate" / "senate_trades.csv.gz").exists()

    def build(self, ctx: BuildContext) -> pd.DataFrame:
        from ..alt.congress import load_congress
        return self.build_from(ctx, load_congress())

    def build_from(self, ctx: BuildContext, d: pd.DataFrame) -> pd.DataFrame:
        if d is None or d.empty:
            return None
        dates, tickers = ctx.dates, ctx.tickers
        d = d[d["type"].isin(["buy", "sell"])].copy()
        d["day"] = known_day(dates, d["filed_date"] + pd.Timedelta(days=1))
        first = d["filed_date"].min()
        amt = d["amount_mid"].fillna(d["amount_min"]).fillna(8000.0)
        d["signed"] = np.where(d["type"] == "buy", amt, -amt)
        buys = d[d["type"] == "buy"]
        bamt = amt[buys.index]
        net = window_sum(event_wide(dates, tickers, d["day"], d["ticker"], d["signed"]), 42, first)
        fresh = buys[(buys["filed_date"] - buys["trade_date"]).dt.days <= 20]
        out = {
            "buy_members_60d": distinct_in_window(dates, tickers, buys["day"], buys["ticker"], buys["member"], 42, first),
            "net_value_60d": np.sign(net) * np.log1p(net.abs()),
            "buy_value_120d": np.log1p(window_sum(event_wide(dates, tickers, buys["day"], buys["ticker"], bamt), 84, first)),
            "fresh_buy_10d": window_sum(event_wide(dates, tickers, fresh["day"], fresh["ticker"], pd.Series(1.0, index=fresh.index)), 10, first),
        }
        return ctx.to_long({f"{self.name}.{k}": w for k, w in out.items()})
