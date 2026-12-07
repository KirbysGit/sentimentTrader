"""NLP bake-off inputs: one input source per judge (nlp_vader, nlp_finbert, nlp_llm ...), all built the same
way from that judge's cached scores (src/l_nlp). Because each judge is its own source, the evaluator, the
monthly PASS/PARKED check and the signal ledger score every model separately, against the same 5-day
return vs SPY, on the same texts. That is the bake-off.

Timing: a post or headline counts for decision day D if it was published before D's 6 PM New York evening
run (news.assign_days). A headline's realized reaction only counts from its event day's close.

Features (a judge only gets the ones for the axes it scores):
    reddit_tone_5d          engagement-weighted tone of posts mentioning the stock, last 5 trading days
    reddit_hype_5d          same for hype (0 substance .. 1 pure hype)
    reddit_tone_x_attention reddit_tone_5d * abnormal mention count (loud AND one-sided)
    reddit_hype_x_attention reddit_hype_5d * abnormal mention count (a loud meme pump)
    news_tone_5d            mean tone of the stock's headlines, last 5 trading days
    news_hype_5d            mean hype of the stock's headlines (clickbait vs facts)
    news_reaction_vs_tone_5d  realized news-day excess return minus what the words implied (1% per unit of
                            tone), summed over 5 days: did the crowd react better or worse than the text?
    crowd_minus_news_tone   reddit_tone_5d - news_tone_5d: is the crowd more bullish than the news?
Missing means "this judge read nothing about the stock", never zero.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..registry import BuildContext, Source, register

TONE_TO_RETURN = 0.01      # 1% excess return per unit of tone: the "what the words implied" yardstick
TONE_FEATURES = {
    "reddit_tone_5d": "engagement-weighted tone (-1..+1) of Reddit posts on the stock, last 5 trading days",
    "reddit_tone_x_attention": "reddit_tone_5d x abnormal mention count (loud AND one-sided)",
    "news_tone_5d": "mean tone (-1..+1) of the stock's headlines, last 5 trading days",
    "news_reaction_vs_tone_5d": "news-day excess return minus 1% x headline tone, summed over 5 days (crowd reacted better/worse than the words)",
    "crowd_minus_news_tone": "Reddit tone minus news tone (crowd more bullish than the news?)",
}
HYPE_FEATURES = {
    "reddit_hype_5d": "engagement-weighted hype (0 substance .. 1 pure hype/meme) of Reddit posts, last 5 trading days",
    "reddit_hype_x_attention": "reddit_hype_5d x abnormal mention count (a loud meme pump)",
    "news_hype_5d": "mean hype of the stock's headlines, last 5 trading days (clickbait vs facts)",
}
JUDGE_SOURCES = {}


def _shared(ctx: BuildContext):
    """Texts mapped to (decision day, ticker), loaded once per build for all judges."""
    if "nlp_shared" in ctx.extras:
        return ctx.extras["nlp_shared"]
    from .. import news as N
    from src.l_nlp.texts import load_headlines, load_posts, post_tickers
    from ..universe import REDDIT_ALIASES, REDDIT_AMBIGUOUS
    cal = pd.DatetimeIndex(ctx.dates)
    out = {"reddit": pd.DataFrame(), "news": pd.DataFrame()}
    posts = load_posts()
    if len(posts):
        pt = post_tickers(posts, backfill=False)
        pt["ticker"] = pt["ticker"].replace(REDDIT_ALIASES)
        pt = pt[pt["ticker"].isin(set(ctx.tickers)) & ~pt["ticker"].isin(REDDIT_AMBIGUOUS)]
        r = posts.merge(pt, on="post_id", how="inner")
        if len(r):
            r["decision_day"] = N.assign_days(r["created_at"], cal)["decision_day"].values
            out["reddit"] = r.dropna(subset=["decision_day"])
    heads = load_headlines()
    if len(heads):
        ex = N.explode_symbols(heads, ctx.tickers)
        if len(ex) and "benchmark_close" in ctx.extras:
            ex = N.attach_reactions(ex, ctx.close, ctx.extras["benchmark_close"])
            out["news"] = ex
    ctx.extras["nlp_shared"] = out
    return out


def build_judge_features(ctx: BuildContext, judge: str, axes, scores: pd.DataFrame, shared) -> dict:
    dates, tickers = ctx.dates, ctx.tickers
    sc = scores.set_index("text_id")[["tone", "hype"]]

    def wide(df, day_col, val, how):
        g = df.groupby([day_col, "ticker"])[val].agg(how)
        return g.unstack("ticker").reindex(index=dates, columns=tickers)

    def covered_from(df, day_col):
        if df.empty:
            return pd.Series(False, index=dates)
        return pd.Series(dates >= pd.Timestamp(df[day_col].min()), index=dates)

    def mask(w, cov):
        w = w.copy()
        w.loc[~cov.values] = np.nan
        return w

    feats = {}
    r_all = shared["reddit"]
    rt = r_all[r_all["text_id"].isin(sc.index)] if len(r_all) else r_all
    if len(rt):
        rt = rt.join(sc, on="text_id")
        rt["w"] = np.log1p(rt["engagement"]) + 1.0
        cov = covered_from(rt, "decision_day")
        # attention from every mapped post (judge-independent), like the reddit source's mentions_z20.
        m = wide(r_all.assign(one=1.0), "decision_day", "one", "sum").fillna(0.0)
        m = mask(m, covered_from(r_all, "decision_day"))
        lm = np.log1p(m)
        mz = (lm - lm.rolling(20, min_periods=10).mean()) / lm.rolling(20, min_periods=10).std().replace(0, np.nan)
        for ax in axes:
            v = rt.dropna(subset=[ax]).assign(num=lambda d: d[ax] * d["w"])
            num = wide(v, "decision_day", "num", "sum").fillna(0.0).rolling(5, min_periods=1).sum()
            den = wide(v, "decision_day", "w", "sum").fillna(0.0).rolling(5, min_periods=1).sum()
            val = mask(num / den.replace(0, np.nan), cov)
            feats[f"reddit_{ax}_5d"] = val
            # no opinion stays missing (an unscored stock must not look neutral to the evaluator).
            feats[f"reddit_{ax}_x_attention"] = mask(val * mz, cov)
    n_all = shared["news"]
    nt = n_all[n_all["text_id"].isin(sc.index)] if len(n_all) else n_all
    if len(nt):
        nt = nt.join(sc, on="text_id")
        cov = covered_from(nt, "decision_day")
        for ax in axes:
            v = nt.dropna(subset=[ax])
            s = wide(v, "decision_day", ax, "sum").fillna(0.0).rolling(5, min_periods=1).sum()
            c = wide(v, "decision_day", ax, "count").fillna(0.0).rolling(5, min_periods=1).sum()
            feats[f"news_{ax}_5d"] = mask(s / c.replace(0, np.nan), cov)
        if "tone" in axes:
            ev = nt.dropna(subset=["tone"])
            tone_ev = wide(ev, "event_day", "tone", "mean")
            react = wide(ev.drop_duplicates(["event_day", "ticker"]), "event_day", "reaction", "first")
            gap = (react - TONE_TO_RETURN * tone_ev).fillna(0.0).rolling(5, min_periods=1).sum()
            feats["news_reaction_vs_tone_5d"] = mask(gap, covered_from(ev, "event_day"))
    if "reddit_tone_5d" in feats and "news_tone_5d" in feats:
        feats["crowd_minus_news_tone"] = feats["reddit_tone_5d"] - feats["news_tone_5d"]
    return feats


def make_judge_source(judge: str, axes, model: str):
    feats = {}
    if "tone" in axes:
        feats.update(TONE_FEATURES)
    if "hype" in axes:
        feats.update(HYPE_FEATURES)

    class _JudgeSource(Source):
        name = f"nlp_{judge}"
        kind = "nlp"
        description = f"NLP bake-off judge '{judge}' ({model}) reading Reddit posts and Alpaca headlines."
        min_history_months = 2
        features = feats
        judge_name = judge
        judge_axes = tuple(axes)

        def available(self, ctx):
            # benched judges drop out of the store, so their empty features don't raise everyone's testing bar.
            from src.l_nlp.judges import default_judges
            from src.l_nlp.store import scores_path
            return judge in default_judges() and scores_path(judge).exists()

        def build(self, ctx):
            from src.l_nlp.store import load_scores
            scores = load_scores(judge)
            if scores.empty:
                return None
            w = build_judge_features(ctx, judge, self.judge_axes, scores, _shared(ctx))
            if not w:
                return None
            # always emit every declared feature so the store's columns don't depend on what was scored yet.
            nan = pd.DataFrame(np.nan, index=ctx.dates, columns=ctx.tickers)
            return ctx.to_long({f"{self.name}.{k}": w.get(k, nan) for k in self.features})

    _JudgeSource.__name__ = f"NLP_{judge}_Source"
    return register(_JudgeSource)


def _register_all():
    from src.l_nlp.judges import JUDGES
    for name, cls in JUDGES.items():
        JUDGE_SOURCES[name] = make_judge_source(name, cls.axes, cls.model)


_register_all()
