"""Price/volume inputs derived from daily OHLCV (free via yfinance)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..registry import BuildContext, Source, register, ts_zscore


@register
class PriceSource(Source):
    name = "price"
    kind = "price"
    description = "Momentum, reversal, volatility and volume features from adjusted daily OHLCV."
    min_history_months = 12
    data_source = "Yahoo Finance daily OHLCV (yfinance)"
    history = "since 2017 for every S&P 500 member"
    timing = "D's close, known by the 6 PM run"
    cadence = "daily"
    features = {
        "ret_1d": "close-to-close return on D (short-term reversal candidate)",
        "ret_5d": "5-day return to D",
        "ret_20d": "20-day return to D",
        "mom_12_1": "return from D-252 to D-21 (classic 12-1 momentum)",
        "rel_ret_5d": "5-day return minus SPY 5-day return",
        "vol_20d": "std of daily returns over 20 days",
        "volume_z20": "log volume on D vs its own 20-day mean, in std units (attention proxy)",
        "dollar_volume_20d": "log of 20-day mean dollar volume (size/liquidity)",
        "dist_52w_high": "close / 252-day high - 1",
        "gap_1d": "open D / close D-1 - 1 (overnight reaction)",
        "rsi_14": "14-day RSI (0-100)",
        "beta_60d": "60-day beta to SPY",
        "idio_ret_5d": "5-day return minus beta * SPY return (move not explained by market)",
    }

    def build(self, ctx: BuildContext) -> pd.DataFrame:
        c, o, v = ctx.close, ctx.open, ctx.volume
        r = c.pct_change(fill_method=None)
        spy = ctx.extras["benchmark_close"]
        spy_r = spy.pct_change(fill_method=None)

        def ret(n):
            return c / c.shift(n) - 1

        logv = np.log(v.where(v > 0))
        gain = r.clip(lower=0).rolling(14, min_periods=10).mean()
        loss = (-r.clip(upper=0)).rolling(14, min_periods=10).mean()
        rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))

        cov = r.rolling(60, min_periods=40).cov(spy_r)
        var = spy_r.rolling(60, min_periods=40).var()
        beta = cov.div(var, axis=0)
        spy5 = spy / spy.shift(5) - 1

        wide = {
            "ret_1d": r,
            "ret_5d": ret(5),
            "ret_20d": ret(20),
            "mom_12_1": c.shift(21) / c.shift(252) - 1,
            "rel_ret_5d": ret(5).sub(spy5, axis=0),
            "vol_20d": r.rolling(20, min_periods=15).std(),
            "volume_z20": ts_zscore(logv, 20),
            "dollar_volume_20d": np.log((c * v).rolling(20, min_periods=15).mean().where(lambda x: x > 0)),
            "dist_52w_high": c / c.rolling(252, min_periods=120).max() - 1,
            "gap_1d": o / c.shift(1) - 1,
            "rsi_14": rsi,
            "beta_60d": beta,
            "idio_ret_5d": ret(5) - beta.mul(spy5, axis=0),
        }
        ctx.extras["beta_60d"] = beta
        ctx.extras["vol_20d"] = wide["vol_20d"]
        return ctx.to_long({f"{self.name}.{k}": w for k, w in wide.items()})
