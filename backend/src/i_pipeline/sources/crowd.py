"""Crowd spread / meme virality inputs, from the stored Reddit posts read through the WSB slang reader.

The reddit source counts mentions and averages sentiment. This one asks how a story is *spreading* and in what
language, because popular memes move the crowd even when they say nothing about the business:

    posts_accel        log(posts/day over the last 2 days + 1) - log(posts/day over the 10 days before + 1):
                       is talk about the stock accelerating right now?
    sub_breadth_3d     distinct subreddits that posted about it in the last 3 trading days
    new_subs_3d        of those, how many had NOT mentioned it in the 20 trading days before (cross-sub spread:
                       a WSB meme reaching r/stocks / r/investing)
    viral_meme_5d      log1p(sum of meme_intensity x engagement), last 5 days: loud AND popular memes
    meme_x_accel       meme intensity (5 days, engagement weighted) x posts_accel: meme talk accelerating
    top_post_5d        log1p(engagement of its single most popular post), last 5 days
    sarcasm_share_5d   share of its posts with sarcasm markers, last 5 days
    dd_share_5d        share of its posts that present themselves as research (DD), last 5 days

Meme intensity and direction themselves are the nlp_meme input (reddit_hype_5d / reddit_tone_5d); they are not
repeated here, because a duplicate feature only raises everyone's multiple-testing bar.

Timing: a post counts for decision day D if it was made before D's 6 PM New York run (news.assign_days), the
same rule as the NLP inputs. Missing means "no Reddit coverage yet"; a covered day with no posts is 0 for counts
and missing for averages.

Known limits (see docs/ARCHITECTURE.md): engagement is the *highest* score/comment count we ever saw for a post,
not what was visible on day D, so top_post_5d / viral_meme_5d lean slightly on the future (same caveat as the
reddit input). Old posts have no comments stored, and the universe is the S&P 500, where real meme stocks are
rare; scripts/eval/meme_eval.py also checks these features on the discovery names outside it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..registry import BuildContext, Source, register

FEATURES = {
    "posts_accel": "log(1 + posts/day, last 2 days) - log(1 + posts/day, 10 days before): talk accelerating?",
    "sub_breadth_3d": "distinct subreddits posting about it, last 3 trading days",
    "new_subs_3d": "subreddits in the last 3 days that hadn't mentioned it in the 20 days before (spread)",
    "viral_meme_5d": "log1p(sum of meme intensity x engagement), last 5 days (loud and popular memes)",
    "meme_x_accel": "meme intensity (5 days) x posts_accel (meme talk that is accelerating)",
    "top_post_5d": "log1p(engagement of its most popular post), last 5 days",
    "sarcasm_share_5d": "share of its posts with sarcasm markers (/s, clown, 'what could go wrong'), last 5 days",
    "dd_share_5d": "share of its posts written as research (DD, thesis, catalyst, float), last 5 days",
}


def post_slang(posts: pd.DataFrame) -> pd.DataFrame:
    """meme_intensity, meme_direction, sarcasm, dd per text_id, cached in data/nlp/slang_posts.csv.gz."""
    from src.l_nlp.slang import LEXICON_VERSION, score_many
    from src.l_nlp.texts import nlp_dir
    cols = ["meme_intensity", "meme_direction", "sarcasm", "dd"]
    path = nlp_dir / "slang_posts.csv.gz"
    have = pd.DataFrame(columns=["text_id", "version"] + cols)
    if path.exists():
        try:
            have = pd.read_csv(path, dtype={"text_id": str, "version": str})
            have = have[have["version"] == LEXICON_VERSION]
        except Exception:
            pass
    u = posts.drop_duplicates("text_id")[["text_id", "text"]]
    todo = u[~u["text_id"].isin(set(have["text_id"]))]
    if len(todo):
        m = score_many(list(todo["text"].astype(str)))
        new = pd.DataFrame(m, columns=cols).assign(text_id=todo["text_id"].values, version=LEXICON_VERSION)
        have = pd.concat([have, new], ignore_index=True).drop_duplicates("text_id", keep="last")
        try:
            nlp_dir.mkdir(parents=True, exist_ok=True)
            have.to_csv(path, index=False, compression="gzip", float_format="%.4f")
        except Exception:
            pass
    return have.set_index("text_id")[cols]


def crowd_features(posts: pd.DataFrame, dates: pd.DatetimeIndex, tickers, extras: bool = False) -> dict:
    """posts: one row per (post, ticker) with decision_day, subreddit, engagement, text_id + slang columns.
    Returns {feature: wide frame (dates x tickers)}. extras=True also returns meme_intensity_5d and
    meme_direction_5d (the nlp_meme input's numbers, for checks on stocks outside the feature store)."""
    dates = pd.DatetimeIndex(dates)
    tickers = list(tickers)
    if posts.empty:
        return {}
    r = posts.copy()
    r["decision_day"] = pd.to_datetime(r["decision_day"])
    r = r[r["decision_day"].isin(dates)]
    if r.empty:
        return {}
    cov = pd.Series(dates >= r["decision_day"].min(), index=dates)

    def wide(df, val, how):
        g = df.groupby(["decision_day", "ticker"])[val].agg(how)
        return g.unstack("ticker").reindex(index=dates, columns=tickers)

    def mask(w):
        w = w.copy()
        w.loc[~cov.values] = np.nan
        return w

    def roll_sum(w, n):
        return w.fillna(0.0).rolling(n, min_periods=1).sum()

    r["eng"] = r["engagement"].clip(lower=0)
    r["w"] = np.log1p(r["eng"]) + 1.0
    n = wide(r.assign(one=1.0), "one", "sum").fillna(0.0)

    recent = roll_sum(n, 2) / 2.0
    before = (roll_sum(n, 12) - roll_sum(n, 2)) / 10.0
    accel = np.log1p(recent) - np.log1p(before)

    # subreddit spread: (ticker, sub) presence per day -> rolling windows.
    pres = r.drop_duplicates(["decision_day", "ticker", "subreddit"]).assign(one=1.0)
    pres = pres.groupby(["decision_day", "ticker", "subreddit"])["one"].max().unstack(["ticker", "subreddit"])
    pres = pres.reindex(index=dates).fillna(0.0)
    in3 = pres.rolling(3, min_periods=1).max()
    in20 = pres.shift(3).rolling(20, min_periods=1).max().fillna(0.0)
    breadth = in3.T.groupby(level="ticker").sum().T.reindex(columns=tickers)
    new = (in3 * (1 - in20)).T.groupby(level="ticker").sum().T.reindex(columns=tickers)
    breadth = breadth.fillna(0.0)
    new = new.fillna(0.0)

    out = {"posts_accel": mask(accel), "sub_breadth_3d": mask(breadth), "new_subs_3d": mask(new)}

    v = r.dropna(subset=["meme_intensity"])
    num = roll_sum(wide(v.assign(x=v["meme_intensity"] * v["w"]), "x", "sum"), 5)
    den = roll_sum(wide(v, "w", "sum"), 5)
    inten = mask(num / den.replace(0, np.nan))
    vir = roll_sum(wide(v.assign(x=v["meme_intensity"] * v["eng"]), "x", "sum"), 5)
    if extras:
        out["meme_intensity_5d"] = inten
        d = r.dropna(subset=["meme_direction"])
        num = roll_sum(wide(d.assign(x=d["meme_direction"] * d["w"]), "x", "sum"), 5)
        den = roll_sum(wide(d, "w", "sum"), 5)
        out["meme_direction_5d"] = mask(num / den.replace(0, np.nan))
    out["viral_meme_5d"] = mask(np.log1p(vir))
    out["meme_x_accel"] = mask(inten * accel)
    top = wide(r, "eng", "max").fillna(0.0).rolling(5, min_periods=1).max()
    out["top_post_5d"] = mask(np.log1p(top))
    cnt5 = roll_sum(n, 5).replace(0, np.nan)
    out["sarcasm_share_5d"] = mask(roll_sum(wide(r, "sarcasm", "sum"), 5) / cnt5)
    out["dd_share_5d"] = mask(roll_sum(wide(r, "dd", "sum"), 5) / cnt5)
    return out


def attach_slang(reddit: pd.DataFrame) -> pd.DataFrame:
    if reddit.empty:
        return reddit
    s = post_slang(reddit)
    return reddit.drop(columns=[c for c in s.columns if c in reddit.columns]).join(s, on="text_id")


@register
class CrowdSource(Source):
    name = "crowd"
    kind = "social"
    description = "How Reddit talk about a stock spreads (acceleration, new subreddits) and in what meme language."
    min_history_months = 2
    data_source = "Reddit posts (same as reddit/nlp inputs) read by the WSB slang reader, src/l_nlp/slang.py"
    history = "reliable since early 2026"
    timing = "posts made before the 6 PM run"
    cadence = "daily"
    features = FEATURES

    def available(self, ctx: BuildContext) -> bool:
        from src.l_nlp.texts import posts_path
        return posts_path.exists()

    def build(self, ctx: BuildContext):
        from .nlp import _shared
        r = _shared(ctx)["reddit"]
        if r is None or r.empty:
            return None
        w = crowd_features(attach_slang(r), ctx.dates, ctx.tickers)
        if not w:
            return None
        nan = pd.DataFrame(np.nan, index=ctx.dates, columns=ctx.tickers)
        return ctx.to_long({f"{self.name}.{k}": w.get(k, nan) for k in self.features})
