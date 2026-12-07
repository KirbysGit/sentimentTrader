"""News inputs from Alpaca headlines (see ../news.py for download + the reaction model).

Timing: a headline counts for decision day D if it was published before D's 6 PM New York evening run.
Its realized reaction (event-day excess return) only counts from the event day's close, so a headline
at 5 PM feeds `count`/`pred_reaction` on D but its reaction shows up the next day.

Missing vs zero: before the first stored headline everything is NaN. After that, a stock with no news
on a day has count 0 and its 5-day sums are 0 (no news = no push), while the one-day reaction features
stay NaN (there was nothing to react to).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import news as N
from .. import paths
from ..registry import BuildContext, Source, register


@register
class NewsSource(Source):
    name = "news"
    kind = "news"
    description = "Alpaca/Benzinga headlines scored by how the market actually reacted (walk-forward ridge on words, stock and outlet)."
    min_history_months = 3
    data_source = "Alpaca / Benzinga headlines (free with paper keys)"
    history = "since 2026-04-29"
    timing = "headlines published before the 6 PM run"
    cadence = "daily"
    features = {
        "count": "headlines about the stock known by the evening run",
        "count_z20": "log1p(count) vs the stock's own 20-day norm, std units (abnormal news attention)",
        "pred_reaction": "average reaction the model expects from today's headlines (learned from past reactions only)",
        "pred_reaction_5d": "sum of expected reactions over the last 5 trading days",
        "reaction_1d": "realized excess return on today's news-event day (only on days with news)",
        "reaction_5d": "sum of realized news-day excess returns over the last 5 trading days",
        "surprise_5d": "realized minus expected reaction, summed over 5 days: did the crowd over/under-react?",
    }

    def available(self, ctx: BuildContext) -> bool:
        return paths.news_dir.exists() and any(paths.news_dir.glob("news_*.csv.gz"))

    def build(self, ctx: BuildContext) -> pd.DataFrame:
        raw = N.load_news(start=str(ctx.dates[0].date()))
        if raw.empty:
            return None
        return self.build_from(ctx, raw)

    def build_from(self, ctx: BuildContext, raw: pd.DataFrame, save: bool = True) -> pd.DataFrame:
        ex = N.explode_symbols(raw, ctx.tickers)
        ex = N.attach_reactions(ex, ctx.close, ctx.extras["benchmark_close"])
        ex = N.walk_forward_predictions(ex)
        if save:
            N.save_weights(ex.attrs.get("last_model"))

        dates, tickers = ctx.dates, ctx.tickers

        def wide(df, day_col, val, how):
            g = df.groupby([day_col, "ticker"])[val].agg(how)
            return g.unstack("ticker").reindex(index=dates, columns=tickers)

        count = wide(ex, "decision_day", "id", "count")
        pred = wide(ex, "decision_day", "pred_reaction", "mean")
        # one realized reaction per (event day, ticker), known from that day's close.
        ev = ex.drop_duplicates(["event_day", "ticker"])
        realized = wide(ev, "event_day", "reaction", "first")
        exp_by_event = wide(ex, "event_day", "pred_reaction", "mean")

        # coverage: from the first headline on, "no row" means "no news" (0), not missing.
        first = pd.Timestamp(ex["decision_day"].min()) if len(ex) else dates[-1] + pd.Timedelta(days=1)
        covered = pd.Series(dates >= first, index=dates)
        count = count.fillna(0.0)
        count.loc[~covered.values] = np.nan

        def sum5(w):
            s = w.fillna(0.0).rolling(5, min_periods=1).sum()
            s.loc[~covered.values] = np.nan
            return s

        lc = np.log1p(count)
        cz = (lc - lc.rolling(20, min_periods=10).mean()) / lc.rolling(20, min_periods=10).std().replace(0, np.nan)
        surprise = realized - exp_by_event
        # shared with the reaction source (big news that gets a shrug).
        ctx.extras["news_count_z20"] = cz
        ctx.extras["news_covered"] = covered

        out = {
            "count": count,
            "count_z20": cz,
            "pred_reaction": pred,
            "pred_reaction_5d": sum5(pred),
            "reaction_1d": realized,
            "reaction_5d": sum5(realized),
            "surprise_5d": sum5(surprise),
        }
        return ctx.to_long({f"{self.name}.{k}": w for k, w in out.items()})
