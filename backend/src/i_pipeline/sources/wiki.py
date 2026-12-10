"""Wikipedia attention inputs (see ../alt/wiki.py for the download).

Page views are a long, clean record of how many people look a company up: a retail-attention proxy with
ten years of history (Reddit and news give us months).

Timing: views are counted per UTC day and published the next day. On trading day D we only use views
through calendar day D-1. Missing: tickers without a mapped article, and days before July 2015.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import paths
from ..registry import BuildContext, Source, register


@register
class WikiSource(Source):
    name = "wiki"
    kind = "attention"
    description = "Daily Wikipedia page views per company (human traffic only): abnormal and relative attention."
    min_history_months = 12
    data_source = "Wikimedia pageviews API (free, no key)"
    history = "since 2015-07; currently today's S&P 500 names only (former members unmapped)"
    timing = "views through calendar day D-1 (published the next day)"
    cadence = "daily"
    features = {
        "views_z": "last 7 days' views vs the prior 90 days, log scale, in std units (abnormal attention this week)",
        "views_spike_1d": "yesterday's views vs the prior 60 days, log scale, in std units (one-day spike)",
        "views_trend": "log(7-day mean views) minus log(mean of the 28 days before that)",
        "attention_per_dollar": "log(30-day mean views) minus log(20-day dollar volume): how 'retail' a stock's attention is",
    }

    def available(self, ctx: BuildContext) -> bool:
        return paths.wiki_views_path.exists() and paths.wiki_map_path.exists()

    def build(self, ctx: BuildContext) -> pd.DataFrame:
        m = pd.read_csv(paths.wiki_map_path)
        v = pd.read_csv(paths.wiki_views_path, parse_dates=["date"])
        return self.build_from(ctx, m, v)

    def build_from(self, ctx: BuildContext, m: pd.DataFrame, v: pd.DataFrame) -> pd.DataFrame:
        if v.empty:
            return None
        m = m[m["ticker"].isin(set(ctx.tickers))]
        w = v.pivot_table(index="date", columns="title", values="views", aggfunc="sum")
        cal = pd.date_range(w.index.min(), max(w.index.max(), ctx.dates[-1]), freq="D")
        w = w.reindex(cal)
        lw = np.log1p(w)
        v7 = np.log1p(w.rolling(7, min_periods=5).mean())
        base_m = lw.shift(7).rolling(90, min_periods=60).mean()
        base_s = lw.rolling(7, min_periods=5).mean().shift(7).rolling(90, min_periods=60).std()
        feats_cal = {
            "views_z": (v7 - base_m) / base_s.replace(0, np.nan),
            "views_spike_1d": (lw - lw.shift(1).rolling(60, min_periods=40).mean()) / lw.shift(1).rolling(60, min_periods=40).std().replace(0, np.nan),
            "views_trend": v7 - np.log1p(w.shift(7).rolling(28, min_periods=20).mean()),
            "v30": np.log1p(w.rolling(30, min_periods=20).mean()),
        }
        # trading day D uses calendar day D-1.
        prev = ctx.dates - pd.Timedelta(days=1)
        out = {}
        for k, f in feats_cal.items():
            g = f.reindex(prev)
            g.index = ctx.dates
            wide = pd.DataFrame(np.nan, index=ctx.dates, columns=ctx.tickers)
            for t, title in zip(m["ticker"], m["title"]):
                if title in g.columns:
                    wide[t] = g[title].to_numpy()
            out[k] = wide
        dv = np.log((ctx.close * ctx.volume).rolling(20, min_periods=15).mean().where(lambda x: x > 0)).reindex(index=ctx.dates, columns=ctx.tickers)
        out["attention_per_dollar"] = out.pop("v30") - dv
        return ctx.to_long({f"{self.name}.{k}": w for k, w in out.items()})
