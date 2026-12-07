"""Short-interest inputs from FINRA (see ../alt/short_interest.py for the download).

Shares sold short are bets against a stock. A crowded short can mean informed pessimism (bad for the
stock) or fuel for a squeeze when the price starts rising (good). Free data has no share float, so we
use days-to-cover (short shares / average daily volume) as the "how crowded" measure.

Timing: FINRA publishes ~7 business days after each settlement date; a settlement date's numbers are
used only from PUBLISH_LAG trading days later.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import paths
from ..registry import BuildContext, Source, known_day, register

PUBLISH_LAG = 8  # trading days after settlement (FINRA's schedule is 7 business days; +1 to be safe)


@register
class ShortsSource(Source):
    name = "shorts"
    kind = "short_interest"
    description = "FINRA short interest twice a month: crowdedness, its change, and squeeze setups."
    min_history_months = 12
    data_source = "FINRA consolidated short interest API (free, no key)"
    history = "since 2017-12, twice a month"
    timing = f"settlement date + {PUBLISH_LAG} trading days (publication lag)"
    cadence = "twice a month"
    features = {
        "days_to_cover": "short shares / FINRA's average daily volume, log1p (how crowded the short side is)",
        "short_chg": "log change in short shares vs the previous report (shorts piling in or covering)",
        "short_z_1y": "log short shares vs the stock's own last 24 reports, std units",
        "squeeze_setup": "log1p(days to cover) x the stock's 5-day return vs SPY: crowded shorts while the price rises",
    }

    def available(self, ctx: BuildContext) -> bool:
        return paths.short_interest_path.exists()

    def build(self, ctx: BuildContext) -> pd.DataFrame:
        from ..alt.short_interest import load_short_interest
        return self.build_from(ctx, load_short_interest())

    def build_from(self, ctx: BuildContext, d: pd.DataFrame) -> pd.DataFrame:
        if d is None or d.empty:
            return None
        dates, tickers = ctx.dates, ctx.tickers
        d = d[d["ticker"].isin(set(tickers))].sort_values(["ticker", "settlement_date"]).copy()
        d["short_shares"] = pd.to_numeric(d["short_shares"], errors="coerce")
        d["adv"] = pd.to_numeric(d["adv"], errors="coerce")
        ls = np.log(d["short_shares"].where(d["short_shares"] > 0))
        g = ls.groupby(d["ticker"])
        d["dtc"] = np.log1p(d["short_shares"] / d["adv"].where(d["adv"] > 0))
        d["chg"] = g.diff()
        m = g.transform(lambda s: s.shift(1).rolling(24, min_periods=12).mean())
        s = g.transform(lambda s: s.shift(1).rolling(24, min_periods=12).std())
        d["z"] = (ls - m) / s.replace(0, np.nan)
        d["day"] = known_day(dates, d["settlement_date"], lag_days=PUBLISH_LAG)
        d = d.dropna(subset=["day"]).drop_duplicates(["day", "ticker"], keep="last")

        def wide(col):
            w = d.pivot_table(index="day", columns="ticker", values=col).reindex(index=dates, columns=tickers)
            return w.ffill(limit=25)   # a report stays current until the next one (~11 trading days)

        dtc = wide("dtc")
        rel5 = (ctx.close / ctx.close.shift(5) - 1).sub(
            ctx.extras["benchmark_close"] / ctx.extras["benchmark_close"].shift(5) - 1, axis=0).reindex(index=dates, columns=tickers)
        out = {"days_to_cover": dtc, "short_chg": wide("chg"), "short_z_1y": wide("z"), "squeeze_setup": dtc * rel5}
        return ctx.to_long({f"{self.name}.{k}": w for k, w in out.items()})
