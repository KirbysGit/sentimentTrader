"""Insider inputs from SEC Form 4 (see ../alt/insider.py for the download).

Executives and directors buying their own stock on the open market is one of the best-documented
free signals: they sell for many reasons (taxes, houses, diversification) but buy for one.

Timing: every feature is keyed on the FILING date (public by 5:30 PM, before our 6 PM run), never the
trade date. Missing vs zero: before the first stored filing everything is NaN; after it, a stock with
no insider purchases has 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import paths
from ..registry import BuildContext, Source, distinct_in_window, event_wide, known_day, register, window_sum


@register
class InsiderSource(Source):
    name = "insider"
    kind = "insider"
    description = "Open-market insider purchases and discretionary sales from SEC Form 4, by filing date."
    min_history_months = 12
    sparse = ('buy_pct_adv_30d', 'buyers_60d', 'ceo_cfo_buy_60d', 'sell_pct_adv_30d')
    data_source = "SEC EDGAR Form 4 (quarterly insider data sets + nightly daily-index filings)"
    history = "since 2017 (SEC sets go back to 2006)"
    timing = "filing date; EDGAR's filing date means public by 5:30 PM that day"
    cadence = "daily (sets quarterly, filings nightly)"
    features = {
        "buy_pct_adv_30d": "open-market insider purchases filed in the last 21 trading days, as % of one day's dollar volume (log1p)",
        "buyers_60d": "distinct insiders who bought in the last 42 trading days (cluster buying)",
        "ceo_cfo_buy_60d": "1 if the CEO or CFO filed an open-market purchase in the last 42 trading days",
        "sell_pct_adv_30d": "discretionary (non 10b5-1 plan) insider sales in the last 21 trading days, % of daily dollar volume (log1p)",
    }

    def available(self, ctx: BuildContext) -> bool:
        return (paths.insider_dir / "q").exists() and any((paths.insider_dir / "q").glob("*.csv.gz"))

    def build(self, ctx: BuildContext) -> pd.DataFrame:
        from ..alt.insider import load_insider
        return self.build_from(ctx, load_insider())

    def build_from(self, ctx: BuildContext, d: pd.DataFrame) -> pd.DataFrame:
        if d is None or d.empty:
            return None
        dates, tickers = ctx.dates, ctx.tickers
        d = d[d["value"].fillna(0) > 0].copy()
        d["day"] = known_day(dates, d["filing_date"])
        first = d["filing_date"].min()
        buys = d[d["code"] == "P"]
        sells = d[(d["code"] == "S") & (d["plan_10b5_1"].fillna(0) != 1)]
        dv = (ctx.close * ctx.volume).rolling(20, min_periods=10).mean().reindex(index=dates, columns=tickers)

        def pct_adv(ev, n):
            s = window_sum(event_wide(dates, tickers, ev["day"], ev["ticker"], ev["value"]), n, first)
            return np.log1p(100 * s / dv.replace(0, np.nan))

        top = buys[buys["role"].isin(["CEO", "CFO"])]
        ceo = window_sum(event_wide(dates, tickers, top["day"], top["ticker"], pd.Series(1.0, index=top.index)), 42, first)
        out = {
            "buy_pct_adv_30d": pct_adv(buys, 21),
            "buyers_60d": distinct_in_window(dates, tickers, buys["day"], buys["ticker"], buys["owner_cik"].fillna(buys["owner_name"]), 42, first),
            "ceo_cfo_buy_60d": (ceo > 0).astype(float).where(ceo.notna()),
            "sell_pct_adv_30d": pct_adv(sells, 21),
        }
        return ctx.to_long({f"{self.name}.{k}": w for k, w in out.items()})
