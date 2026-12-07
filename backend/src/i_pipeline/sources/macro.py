"""Free macro inputs from FRED (no API key; fredgraph.csv).

A macro value is the same for every ticker on a day, so on its own it can't rank stocks. We store the
raw levels (for a future market-timing model) and score *interactions* with each stock's market beta:
e.g. when VIX jumps, do high-beta names under/over-shoot over the next week?

Timing: FRED daily series are usually posted the next business day, so values are lagged one
trading day before use.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import paths
from ..registry import BuildContext, Source, register, ts_zscore

SERIES = {
    "VIXCLS": "vix",
    "T10Y2Y": "curve_10y2y",
    "BAMLH0A0HYM2": "hy_spread",
    "DTWEXBGS": "dollar",
    "DCOILWTICO": "oil",
    "DGS10": "ust10y",
}


def load_fred(path=None) -> pd.DataFrame:
    f = pd.read_csv(path or paths.fred_path)
    f["date"] = pd.to_datetime(f["date"])
    f["value"] = pd.to_numeric(f["value"], errors="coerce")
    w = f.pivot_table(index="date", columns="series", values="value")
    return w.rename(columns=SERIES)


@register
class MacroSource(Source):
    name = "macro"
    kind = "macro"
    description = "FRED macro levels/changes (lagged 1 day) and their interaction with stock beta."
    min_history_months = 12
    data_source = "FRED (VIX, rates, credit, dollar, oil), Yahoo fallback"
    history = "since 2017"
    timing = "previous day's published value"
    cadence = "daily"
    not_cross_sectional = ("vix", "vix_chg5", "curve_10y2y", "hy_spread_chg5", "dollar_chg20", "oil_chg20", "ust10y_chg20")
    features = {
        "vix": "VIX close (market level)",
        "vix_chg5": "5-day change in VIX (market level)",
        "curve_10y2y": "10y-2y treasury spread (market level)",
        "hy_spread_chg5": "5-day change in high-yield credit spread (market level)",
        "dollar_chg20": "20-day % change in broad dollar index (market level)",
        "oil_chg20": "20-day % change in WTI (market level)",
        "ust10y_chg20": "20-day change in 10y yield (market level)",
        "vix_shock_x_beta": "z-scored 5d VIX change * stock beta",
        "credit_shock_x_beta": "z-scored 5d HY spread change * stock beta",
        "rates_x_beta": "z-scored 20d 10y-yield change * stock beta",
        "oil_x_oilbeta": "z-scored 20d oil change * stock's 120d sensitivity to oil",
    }

    def available(self, ctx: BuildContext) -> bool:
        return paths.fred_path.exists()

    def build(self, ctx: BuildContext) -> pd.DataFrame:
        m = load_fred()
        # align to trading days using values known *before* D's evening (lag 1 trading day).
        m = m.reindex(m.index.union(ctx.dates)).ffill().reindex(ctx.dates).shift(1)
        if "oil" in m:
            m["oil"] = m["oil"].clip(lower=5)  # front-month WTI printed -37 in Apr 2020; keep % changes sane
        lv = pd.DataFrame(index=ctx.dates)
        lv["vix"] = m.get("vix")
        lv["vix_chg5"] = m.get("vix") - m.get("vix").shift(5)
        lv["curve_10y2y"] = m.get("curve_10y2y")
        lv["hy_spread_chg5"] = m.get("hy_spread") - m.get("hy_spread").shift(5)
        lv["dollar_chg20"] = m.get("dollar") / m.get("dollar").shift(20) - 1
        lv["oil_chg20"] = m.get("oil") / m.get("oil").shift(20) - 1
        lv["ust10y_chg20"] = m.get("ust10y") - m.get("ust10y").shift(20)

        beta = ctx.extras["beta_60d"]
        z = ts_zscore(lv, 252, min_periods=120)

        def bcast(series):
            return pd.DataFrame(np.repeat(series.to_numpy()[:, None], len(ctx.tickers), axis=1),
                                index=ctx.dates, columns=ctx.tickers)

        r = ctx.close.pct_change(fill_method=None)
        oil_r = m.get("oil").pct_change(fill_method=None)
        oil_beta = r.rolling(120, min_periods=60).cov(oil_r).div(oil_r.rolling(120, min_periods=60).var(), axis=0)

        wide = {k: bcast(lv[k]) for k in self.not_cross_sectional}
        wide["vix_shock_x_beta"] = beta.mul(z["vix_chg5"], axis=0)
        wide["credit_shock_x_beta"] = beta.mul(z["hy_spread_chg5"], axis=0)
        wide["rates_x_beta"] = beta.mul(z["ust10y_chg20"], axis=0)
        wide["oil_x_oilbeta"] = oil_beta.mul(z["oil_chg20"], axis=0)
        return ctx.to_long({f"{self.name}.{k}": w for k, w in wide.items()})
