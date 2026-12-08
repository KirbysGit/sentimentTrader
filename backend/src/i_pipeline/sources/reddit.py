"""Reddit attention/sentiment inputs from the daily runner's reddit_daily_all.csv.

Timing: rows are keyed by the post's UTC calendar date. A UTC day ends at 7-8 PM New York time, so
everything in it is public before the next morning's open. Each calendar date is mapped to the
*next trading day on or after it* (weekend posts count toward Monday's decision), and trades enter
at the following open. That is slightly conservative and never uses information from after entry.

Known limitation (see the audit): engagement numbers are refreshed for up to 7 days after a post,
so stored engagement is somewhat higher than what was visible on day D. Mention counts and
sentiment are not affected. New runs also write point-in-time snapshots (paths.reddit_snapshots_dir)
so this can be removed once enough snapshots exist.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import paths
from ..registry import BuildContext, Source, register
from ..universe import REDDIT_ALIASES, REDDIT_AMBIGUOUS


def load_reddit_daily(path=None) -> pd.DataFrame:
    path = path or paths.reddit_daily_path
    d = pd.read_csv(path)
    d["ticker"] = d["ticker"].astype(str).str.upper().replace(REDDIT_ALIASES)
    d["date"] = pd.to_datetime(d["date"])
    for c in ("mention_count", "total_engagement", "avg_sentiment", "weighted_sentiment", "subreddit_diversity"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def map_to_trading_day(cal_dates: pd.Series, trading: pd.DatetimeIndex) -> pd.Series:
    pos = trading.searchsorted(cal_dates.values, side="left")
    ok = pos < len(trading)
    out = pd.Series(pd.NaT, index=cal_dates.index, dtype="datetime64[ns]")
    out[ok] = trading[pos[ok]]
    return out


@register
class RedditSource(Source):
    name = "reddit"
    kind = "social"
    description = "Mentions, engagement and sentiment from the PRAW collector (7 finance subreddits)."
    min_history_months = 3
    data_source = "Reddit, 7 finance subreddits (PRAW + Arctic Shift archive)"
    history = "reliable since early 2026"
    timing = "posts made before the 6 PM run"
    cadence = "daily"
    features = {
        "mentions": "posts mentioning the ticker (0 on covered days with no mention)",
        "mentions_z20": "log1p(mentions) vs the ticker's own 20-day mean, std units (abnormal attention)",
        "mention_share": "ticker mentions / all mentions that day",
        "log_engagement": "log1p(score + 3*comments) summed over mentioning posts",
        "sentiment_w": "engagement-weighted sentiment (missing when not mentioned)",
        "sentiment_w_5d": "engagement-weighted sentiment over the last 5 trading days",
        "sentiment_x_attention": "sentiment_w_5d * mentions_z20 (loud AND one-sided)",
        "subreddit_breadth": "number of distinct subreddits mentioning it",
    }

    def available(self, ctx: BuildContext) -> bool:
        return paths.reddit_daily_path.exists()

    def build(self, ctx: BuildContext) -> pd.DataFrame:
        d = load_reddit_daily()
        d["tday"] = map_to_trading_day(d["date"], ctx.dates)
        d = d.dropna(subset=["tday"])

        # days the collector actually ran (any rows at all). On other days reddit is *missing*, not zero.
        covered = pd.DatetimeIndex(sorted(d["tday"].unique()))
        total_by_day = d.groupby("tday")["mention_count"].sum()

        d = d[d["ticker"].isin(ctx.tickers) & ~d["ticker"].isin(REDDIT_AMBIGUOUS)].copy()
        d["eng"] = d["total_engagement"].clip(lower=0)
        d["ws_num"] = d["weighted_sentiment"] * d["eng"]
        g = d.groupby(["tday", "ticker"]).agg(
            mentions=("mention_count", "sum"), eng=("eng", "sum"), ws_num=("ws_num", "sum"),
            breadth=("subreddit_diversity", "max"),
        )

        def wide(col):
            w = g[col].unstack("ticker").reindex(index=ctx.dates, columns=ctx.tickers)
            return w

        mentions = wide("mentions")
        eng = wide("eng")
        ws_num = wide("ws_num")
        breadth = wide("breadth")

        # fill 0 on covered days, NaN on uncovered days and for ambiguous tickers.
        cov_mask = pd.Series(ctx.dates.isin(covered), index=ctx.dates)
        amb_cols = [t for t in ctx.tickers if t in REDDIT_AMBIGUOUS]
        for w in (mentions, eng, ws_num, breadth):
            w.loc[cov_mask.values] = w.loc[cov_mask.values].fillna(0)
            w.loc[~cov_mask.values] = np.nan
            if amb_cols:
                w[amb_cols] = np.nan

        sent = ws_num / eng.replace(0, np.nan)
        sent5 = ws_num.rolling(5, min_periods=1).sum() / eng.rolling(5, min_periods=1).sum().replace(0, np.nan)
        lm = np.log1p(mentions)
        mz = (lm - lm.rolling(20, min_periods=10).mean()) / lm.rolling(20, min_periods=10).std().replace(0, np.nan)
        ctx.extras["reddit_mentions_z20"] = mz   # the graph source averages neighbors' attention
        share = mentions.div(total_by_day.reindex(ctx.dates).replace(0, np.nan), axis=0)

        out = {
            "mentions": mentions,
            "mentions_z20": mz,
            "mention_share": share,
            "log_engagement": np.log1p(eng),
            "sentiment_w": sent,
            "sentiment_w_5d": sent5,
            "sentiment_x_attention": sent5.fillna(0) * mz,
            "subreddit_breadth": breadth,
        }
        return ctx.to_long({f"{self.name}.{k}": w for k, w in out.items()})
