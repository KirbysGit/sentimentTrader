"""Reaction inputs: how the crowd actually reacted, measured from prices, volume and news attention.

The thesis is "trade the reaction, not the event". These features describe the reaction itself:
was trading volume unusual, how big was the overnight gap compared with the stock's normal moves, did
the day follow the gap or fade it, and did heavy trading or heavy news come with a big move or a shrug?

Timing: everything uses data up to D's close (known by the 6 PM run). News attention uses headlines
known by the run (see sources/news.py). Before news coverage starts the news feature is missing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..registry import BuildContext, Source, register


def _cs_resid(y: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    """Per-day cross-sectional residual of y on x (y - a - b*x), with a and b fitted on that day."""
    m = y.notna() & x.notna()
    yy, xx = y.where(m), x.where(m)
    xm, ym = xx.mean(axis=1), yy.mean(axis=1)
    xd, yd = xx.sub(xm, axis=0), yy.sub(ym, axis=0)
    b = (xd * yd).sum(axis=1) / (xd ** 2).sum(axis=1).replace(0, np.nan)
    return yd.sub(xd.mul(b, axis=0))


@register
class ReactionSource(Source):
    name = "reaction"
    kind = "reaction"
    description = "The crowd's reaction itself: abnormal volume, gap size vs normal moves, follow-through, and shrugs."
    min_history_months = 12
    feature_min_history = {"news_shrug_5d": 3}
    data_source = "Yahoo daily prices + Alpaca news counts (both already collected)"
    history = "prices since 2017; news part since 2026-04"
    timing = "D's close and headlines known by the 6 PM run"
    features = {
        "abn_volume": "log volume on D minus log median volume of the 60 days before D (robust 'unusual trading')",
        "gap_z": "overnight gap (open D / close D-1 - 1) divided by the stock's 20-day daily volatility",
        "gap_follow": "did the day follow the gap (+) or fade it (-)? sign(gap) * (close/open - 1) / 20-day vol",
        "volume_shrug": "moved LESS than its volume implies (+): minus the residual of |move| on abnormal volume, across stocks that day",
        "news_shrug_5d": "unusual news attention with little price move, summed over 5 days (big news that got a shrug)",
    }

    def build(self, ctx: BuildContext) -> pd.DataFrame:
        c, o, v = ctx.close, ctx.open, ctx.volume
        vol = ctx.extras.get("vol_20d")
        if vol is None:
            vol = c.pct_change(fill_method=None).rolling(20, min_periods=15).std()
        vol = vol.replace(0, np.nan)
        logv = np.log(v.where(v > 0))
        abn = logv - logv.shift(1).rolling(60, min_periods=40).median()
        gap = o / c.shift(1) - 1
        intraday = c / o - 1
        r = c.pct_change(fill_method=None)
        beta = ctx.extras.get("beta_60d")
        spy_r = ctx.extras["benchmark_close"].pct_change(fill_method=None)
        idio = r - beta.mul(spy_r, axis=0) if beta is not None else r.sub(spy_r, axis=0)
        move_z = (idio / vol).abs()
        shrug = -_cs_resid(move_z, abn)

        out = {
            "abn_volume": abn,
            "gap_z": gap / vol,
            "gap_follow": np.sign(gap) * intraday / vol,
            "volume_shrug": shrug,
        }
        cz = ctx.extras.get("news_count_z20")
        covered = ctx.extras.get("news_covered")
        if cz is not None and covered is not None:
            cz = cz.reindex(index=c.index, columns=c.columns)
            day = cz.clip(lower=0).fillna(0.0) - move_z.where(cz > 0).fillna(0.0)
            day = day.where(cz > 0, 0.0)              # only days with above-normal news count
            s5 = day.rolling(5, min_periods=1).sum()
            cov = covered.reindex(c.index).fillna(False).to_numpy()
            s5.loc[~cov] = np.nan
            out["news_shrug_5d"] = s5
        else:
            out["news_shrug_5d"] = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
        return ctx.to_long({f"{self.name}.{k}": w for k, w in out.items()})
