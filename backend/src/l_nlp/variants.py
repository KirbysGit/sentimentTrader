"""Social variant bake-off: the same posts, read four different ways early on, then the same funnel after.

Colin's question: is there an underlying FOCUS behind posts (who is paying attention, and is it new attention)
that predicts better than the words themselves? Tone is hard to read person by person (one author is sarcastic
about GameStop, another serious), so the variants step from "count it" to "read it relative to its author":

    mentions      plain ticker mention counts (the baseline every other variant must beat)
    attention     tone-free focus: how many DIFFERENT people, how many of them are new to this stock, how
                  concentrated the talk is (one spammer vs a crowd), how many communities/platforms carry it
    tone          what the words say: average tone (VADER), hype (hype rules), meme intensity, tone x attention
    author        the words relative to the author's own habit: tone and meme intensity minus that author's
                  earlier average (shrunk toward everyone's average when they have few posts), attention from
                  usually-serious authors, tone with habitual jokers down-weighted
    selflabel     Stocktwits' own Bullish/Bearish labels (only once Stocktwits history exists)

Same funnel for every variant: point-in-time decision day (a post counts for day D only if made before D's
6 PM New York run, news.assign_days), the S&P 500 point-in-time universe (or the small-cap universe), whole-sample
rank IC + walk-forward out-of-sample status at 1 / 2 / 5 days vs SPY, ONE pass bar for every feature x horizon
tested, Benjamini-Hochberg q-values (luck.py), and an "adds over mentions" check: the IC of each feature after
removing what mention counts already explain (per-day rank residual).

Author baselines only ever use the author's EARLIER posts (expanding mean, shifted by one), so nothing looks
ahead. Research only: runs on holdout.clip_for_research; never feeds the live model.

Data, in order: stored Reddit posts (posts_all.csv + their ticker mapping) with authors from
src/a_social/reddit_authors.py, then the social archive (data/social_archive: wide Reddit posts + comments,
Stocktwits, Bluesky). Archive rows are mostly after 2026-12-07, i.e. inside the locked holdout: they only count
in research after the final test (June 2027). Until then this measures Reddit history (+ any Bluesky backfill).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from src.i_pipeline import paths as P

out_dir = P.pipeline_dir / "social_variants"
HORIZONS = (1, 2, 5)
WIN = 5            # trading days in the rolling windows
PRIOR_K = 5.0      # author baseline shrinkage: an author with k earlier posts is half their own, half everyone's
MIN_PRIOR = 2      # author-relative features only use authors with at least this many earlier posts

VARIANTS: Dict[str, Dict[str, str]] = {
    "mentions": {
        "mentions_1d": "log1p(posts naming it on day D)",
        "mentions_5d": "log1p(posts naming it, last 5 days)",
        "mentions_accel": "log1p(posts/day, 5 days) - log1p(posts/day, 20 days before): talk accelerating",
    },
    "attention": {
        "authors_5d": "log1p(distinct authors naming it, last 5 days) (posts when the author is unknown)",
        "new_authors_5d": "log1p(authors naming it for the first time ever, last 5 days): attention shifting to it",
        "breadth_5d": "distinct communities (subreddits, Stocktwits, Bluesky) naming it, last 5 days",
        "author_spread_5d": "1 - concentration of its posts among authors (Herfindahl), last 5 days: crowd vs one voice",
    },
    "tone": {
        "tone_5d": "average VADER tone of its posts, last 5 days",
        "hype_5d": "average hype-rules score (hype vs substance), last 5 days",
        "meme_5d": "average meme intensity (WSB slang reader), last 5 days",
        "tone_x_attention": "tone_5d x mentions_accel",
    },
    "author": {
        "tone_dev_5d": "average (post tone - that author's earlier average tone), last 5 days",
        "meme_dev_5d": "average (meme intensity - that author's earlier meme average): unusually meme-y for them",
        "serious_attention_5d": "log1p(sum over posts of 1 - author's meme habit): attention from usually-serious people",
        "sarcasm_adj_tone_5d": "tone with each post weighted by 1 - its author's sarcasm habit",
    },
    "selflabel": {
        "bull_share_5d": "Stocktwits: share of self-labelled messages marked Bullish, last 5 days",
    },
}


def feature_meta() -> pd.DataFrame:
    rows = []
    for v, feats in VARIANTS.items():
        for f, d in feats.items():
            rows.append({"feature": f"var_{v}.{f}", "source": f"var_{v}", "kind": "social_variant",
                         "min_history_months": 2, "cross_sectional": True, "description": d})
    return pd.DataFrame(rows)


# ---- 1. one table of (post, ticker) mentions from every source -------------------------------------------

MENTION_COLS = ["platform", "post_id", "author_id", "created_at", "community", "ticker", "text", "sentiment"]


def reddit_history_mentions(universe: Optional[List[str]] = None) -> pd.DataFrame:
    from src.a_social import reddit_authors
    from .texts import load_posts, post_tickers
    posts = load_posts()
    if posts.empty:
        return pd.DataFrame(columns=MENTION_COLS)
    pt = post_tickers(posts, backfill=False)
    if universe is not None:
        pt = pt[pt["ticker"].isin(set(universe))]
    m = posts.merge(pt, on="post_id", how="inner")
    au = reddit_authors.load()
    if len(au):
        au = au[au["author"] != ""]
        m = m.merge(au[["post_id", "author"]], on="post_id", how="left")
    else:
        m["author"] = ""
    return pd.DataFrame({
        "platform": "reddit", "post_id": "t3_" + m["post_id"].astype(str), "author_id": m["author"].fillna("").astype(str),
        "created_at": m["created_at"], "community": m["subreddit"], "ticker": m["ticker"], "text": m["text"],
        "sentiment": "",
    })


def archive_mentions(skip_ids: Optional[set] = None, universe: Optional[List[str]] = None) -> pd.DataFrame:
    from src.a_social import archive as A
    parts = []
    for kind in ("reddit_posts", "reddit_comments", "stocktwits", "bluesky"):
        d = A.read_kind(kind)
        if d.empty:
            continue
        d = d.copy()
        if skip_ids:
            d = d[~d["id"].isin(skip_ids)]
        # "known at": the text and the choice of which rows we kept are what we saw when WE collected them
        # (posts can be edited; comments are fetched a night later, top-sorted), so collected_utc for Reddit and
        # Stocktwits. Bluesky posts can't be edited, so its index time (created times can be back-dated) is
        # used, which also keeps the history backfill usable.
        if kind == "bluesky":
            t = d["indexed_utc"].where(d["indexed_utc"].fillna("").astype(str) != "", d["created_utc"]) \
                if "indexed_utc" in d.columns else d["created_utc"]
        else:
            t = d["collected_utc"].where(d["collected_utc"].fillna("").astype(str) != "", d["created_utc"])
        d["created_at"] = pd.to_datetime(t, utc=True, errors="coerce", format="mixed")
        d["ticker"] = d["tickers"].fillna("").astype(str).str.split("|")
        d = d.explode("ticker")
        d = d[d["ticker"].fillna("") != ""]
        if universe is not None:
            d = d[d["ticker"].isin(set(universe))]
        if "sentiment" not in d.columns:
            d["sentiment"] = ""
        parts.append(pd.DataFrame({
            "platform": d["platform"], "post_id": d["id"], "author_id": d["author_id"].fillna("").astype(str),
            "created_at": d["created_at"], "community": d["community"].fillna("").astype(str).str.lower(),
            "ticker": d["ticker"], "text": d["text"].fillna("").astype(str), "sentiment": d["sentiment"].fillna(""),
        }))
    if not parts:
        return pd.DataFrame(columns=MENTION_COLS)
    return pd.concat(parts, ignore_index=True)


def load_mentions(universe: Optional[List[str]] = None) -> pd.DataFrame:
    hist = reddit_history_mentions(universe)
    arch = archive_mentions(set(hist["post_id"]), universe)
    m = pd.concat([hist, arch], ignore_index=True)
    # one type for both sources (tz-aware UTC), so sorting and the holdout cutoff can't mix naive and aware times
    m["created_at"] = pd.to_datetime(m["created_at"], utc=True, errors="coerce", format="mixed")
    m = m.dropna(subset=["created_at"])
    return m.drop_duplicates(["post_id", "ticker"]).reset_index(drop=True)


# ---- 2. per-post scores + author habits (strictly earlier posts) ----------------------------------------

def score_posts(m: pd.DataFrame, tone_fn: Optional[Callable[[List[str]], np.ndarray]] = None) -> pd.DataFrame:
    """Adds tone, hype, meme, sarcasm per post (scored once per post, not per ticker)."""
    from .judges import hype_rule_score
    from .slang import score_many
    posts = m.drop_duplicates("post_id")[["post_id", "text"]]
    texts = posts["text"].fillna("").astype(str).tolist()
    if tone_fn is None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            a = SentimentIntensityAnalyzer()
            tone_fn = lambda ts: np.array([a.polarity_scores(t)["compound"] for t in ts])  # noqa: E731
        except Exception:
            tone_fn = None
    sl = score_many(texts) if texts else np.zeros((0, 4))
    tone = tone_fn(texts) if tone_fn is not None else np.nan_to_num(sl[:, 1]) if len(texts) else np.zeros(0)
    sc = pd.DataFrame({"post_id": posts["post_id"].values, "tone": tone,
                       "hype": [hype_rule_score(t) for t in texts], "meme": sl[:, 0] if len(texts) else [],
                       "sarcasm": sl[:, 2] if len(texts) else []})
    return m.merge(sc, on="post_id", how="left")


def author_habits(m: pd.DataFrame) -> pd.DataFrame:
    """Per post: the author's earlier tone / meme / sarcasm averages, shrunk toward everyone's earlier average,
    and how many earlier posts they had. Uses only posts made BEFORE this one (no look-ahead)."""
    posts = m.drop_duplicates("post_id")[["post_id", "author_id", "created_at", "tone", "meme", "sarcasm"]].copy()
    posts = posts.sort_values("created_at").reset_index(drop=True)
    out = posts[["post_id"]].copy()
    known = posts["author_id"].fillna("") != ""
    n_prev = posts.groupby("author_id").cumcount().where(known, 0)
    out["author_n_prior"] = n_prev.values
    for c in ("tone", "meme", "sarcasm"):
        x = posts[c].astype(float)
        filled = x.fillna(0.0)
        # everyone's average of posts strictly before this one
        g_sum = filled.cumsum() - filled
        g_n = x.notna().astype(float).cumsum() - x.notna().astype(float)
        g_mean = (g_sum / g_n.replace(0, np.nan)).fillna(0.0)
        a_sum = filled.groupby(posts["author_id"]).cumsum() - filled
        a_n = x.notna().astype(float).groupby(posts["author_id"]).cumsum() - x.notna().astype(float)
        habit = (a_sum + PRIOR_K * g_mean) / (a_n + PRIOR_K)
        out[f"habit_{c}"] = habit.where(known, np.nan).values
    return m.merge(out, on="post_id", how="left")


def first_mentions(m: pd.DataFrame) -> pd.Series:
    """True where this (author, ticker) pair appears for the first time in the data."""
    known = m["author_id"].fillna("") != ""
    order = m.sort_values("created_at")
    first = ~order.duplicated(["author_id", "ticker"])
    return (first.reindex(m.index) & known)


# ---- 3. daily wide features --------------------------------------------------------------------------------

def _roll_sum(w: pd.DataFrame, n: int) -> pd.DataFrame:
    return w.rolling(n, min_periods=1).sum()


def build_variant_features(m: pd.DataFrame, calendar: pd.DatetimeIndex, tickers: List[str],
                           variants: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
    """{"var_<variant>.<feature>": wide (date x ticker)} from a scored mention table (score_posts +
    author_habits already applied). Days before the first mention are missing (no coverage), covered days
    with no posts are 0 for counts and missing for averages."""
    from src.i_pipeline import news as N
    variants = variants or list(VARIANTS)
    m = m.copy()
    m["decision_day"] = N.assign_days(m["created_at"], calendar)["decision_day"].values
    m = m.dropna(subset=["decision_day"])
    m = m[m["ticker"].isin(set(tickers))]
    out: Dict[str, pd.DataFrame] = {}
    if m.empty:
        return out
    cal = pd.DatetimeIndex(calendar)
    covered = cal >= m["decision_day"].min()
    blank = pd.DataFrame(0.0, index=cal, columns=tickers)

    def wide(values: pd.Series, agg="sum") -> pd.DataFrame:
        d = pd.DataFrame({"date": m["decision_day"], "ticker": m["ticker"], "v": values})
        w = d.pivot_table(index="date", columns="ticker", values="v", aggfunc=agg)
        return w.reindex(index=cal, columns=tickers)

    def counts(values: pd.Series) -> pd.DataFrame:
        return (blank + wide(values).fillna(0.0)).where(pd.Series(covered, index=cal), np.nan, axis=0)

    def avg_5d(values: pd.Series, weights: Optional[pd.Series] = None) -> pd.DataFrame:
        w8 = weights if weights is not None else pd.Series(1.0, index=m.index)
        ok = values.notna() & w8.notna()
        num = _roll_sum(wide((values * w8).where(ok)).fillna(0.0), WIN)
        den = _roll_sum(wide(w8.where(ok)).fillna(0.0), WIN)
        return num / den.replace(0, np.nan)

    ones = pd.Series(1.0, index=m.index)
    n1 = counts(ones)
    n5 = _roll_sum(n1, WIN)
    n20_prev = _roll_sum(n1, 20).shift(WIN)
    accel = np.log1p(n5 / WIN) - np.log1p(n20_prev / 20)
    if "mentions" in variants:
        out["var_mentions.mentions_1d"] = np.log1p(n1)
        out["var_mentions.mentions_5d"] = np.log1p(n5)
        out["var_mentions.mentions_accel"] = accel

    if "attention" in variants:
        known = m["author_id"].fillna("") != ""
        who = m["author_id"].where(known, "post:" + m["post_id"].astype(str))
        day_pos = {d: i for i, d in enumerate(cal)}
        di = m["decision_day"].map(day_pos)
        a5 = pd.DataFrame(np.nan, index=cal, columns=tickers)
        spread = pd.DataFrame(np.nan, index=cal, columns=tickers)
        brd = pd.DataFrame(np.nan, index=cal, columns=tickers)
        base = pd.DataFrame({"i": di.values, "ticker": m["ticker"].values, "who": who.values,
                             "comm": (m["platform"] + ":" + m["community"]).values})
        for i, d in enumerate(cal):
            if not covered[i]:
                continue
            win = base[(base["i"] > i - WIN) & (base["i"] <= i)]
            if win.empty:
                continue
            g = win.groupby("ticker")
            a5.loc[d, g["who"].nunique().index] = g["who"].nunique().values
            brd.loc[d, g["comm"].nunique().index] = g["comm"].nunique().values
            shares = win.groupby(["ticker", "who"]).size()
            tot = shares.groupby(level=0).transform("sum")
            hhi = ((shares / tot) ** 2).groupby(level=0).sum()
            spread.loc[d, hhi.index] = 1.0 - hhi.values
        cov = pd.Series(covered, index=cal)
        out["var_attention.authors_5d"] = np.log1p(a5.fillna(0.0)).where(cov, np.nan, axis=0)
        out["var_attention.breadth_5d"] = brd.fillna(0.0).where(cov, np.nan, axis=0)
        out["var_attention.author_spread_5d"] = spread
        fm = first_mentions(m).astype(float)
        out["var_attention.new_authors_5d"] = np.log1p(_roll_sum(counts(fm), WIN))

    if "tone" in variants:
        t5 = avg_5d(m["tone"])
        out["var_tone.tone_5d"] = t5
        out["var_tone.hype_5d"] = avg_5d(m["hype"])
        out["var_tone.meme_5d"] = avg_5d(m["meme"])
        out["var_tone.tone_x_attention"] = t5 * accel

    if "author" in variants and "habit_tone" in m.columns:
        ok = m["author_n_prior"].fillna(0) >= MIN_PRIOR
        out["var_author.tone_dev_5d"] = avg_5d((m["tone"] - m["habit_tone"]).where(ok))
        out["var_author.meme_dev_5d"] = avg_5d((m["meme"] - m["habit_meme"]).where(ok))
        serious = (1.0 - m["habit_meme"].clip(0, 1)).where(ok)
        out["var_author.serious_attention_5d"] = np.log1p(_roll_sum(counts(serious.fillna(0.0)), WIN))
        out["var_author.sarcasm_adj_tone_5d"] = avg_5d(m["tone"].where(ok), (1.0 - m["habit_sarcasm"].clip(0, 1)).where(ok))

    if "selflabel" in variants:
        lab = m["sentiment"].fillna("").astype(str)
        is_l = lab.isin(["Bullish", "Bearish"])
        if is_l.any():
            out["var_selflabel.bull_share_5d"] = avg_5d((lab == "Bullish").astype(float).where(is_l))
    return out


def to_long(wides: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    parts = []
    for k, w in wides.items():
        s = w.stack()
        parts.append(s[s.notna()].rename(k))
    if not parts:
        return pd.DataFrame(columns=["date", "ticker"])
    df = pd.concat(parts, axis=1)
    df.index.names = ["date", "ticker"]
    return df.reset_index()


# ---- 4. the shared funnel ----------------------------------------------------------------------------------

def residual_ic(feats: pd.DataFrame, f: str, base: str, label: str, h: int) -> Dict[str, float]:
    """IC of feature f after taking out what `base` (mention counts) already explains, per day on ranks."""
    from src.i_pipeline.evaluate import block_stats, daily_rank_ic, to_wide
    if f == base or base not in feats.columns:
        return {"resid_ic": np.nan, "resid_t": np.nan}
    y = to_wide(feats, label)
    x = to_wide(feats, f).reindex(index=y.index, columns=y.columns)
    b = to_wide(feats, base).reindex(index=y.index, columns=y.columns)
    ok = x.notna() & b.notna()
    xr = x.where(ok).rank(axis=1)
    br = b.where(ok).rank(axis=1)
    xd = xr.sub(xr.mean(axis=1), axis=0)
    bd = br.sub(br.mean(axis=1), axis=0)
    beta = (xd * bd).sum(axis=1) / (bd ** 2).sum(axis=1).replace(0, np.nan)
    res = xd.sub(bd.mul(beta, axis=0))
    st = block_stats(daily_rank_ic(res, y), h)
    return {"resid_ic": st["ic_mean"], "resid_t": st["ic_t"]}


def evaluate(feats: pd.DataFrame, features: List[str], verbose: bool = True, family_mult: int = 1) -> pd.DataFrame:
    """Every feature x horizon through the same tests. feats must already be clipped for research.
    family_mult: how many universes are searched in the same study (the bar and the walk-forward count all of them;
    combine_family() redoes the BH q-values over the combined table)."""
    from src.i_pipeline.evaluate import pass_bar, walk_forward_eval
    from src.i_pipeline.luck import add_fdr
    from .meme_eval import horizon_table, label_for
    features = [f for f in features if f in feats.columns and feats[f].notna().any()]
    if not features:
        return pd.DataFrame()
    n_tested = len(features) * len(HORIZONS) * max(int(family_mult), 1)
    meta = feature_meta()
    tables = []
    for h in HORIZONS:
        t = horizon_table(feats, features, h)
        if t.empty:
            continue
        lab = label_for(h)
        rs = [residual_ic(feats, f, "var_mentions.mentions_5d", lab, h) for f in t["feature"]]
        t = pd.concat([t.reset_index(drop=True), pd.DataFrame(rs)], axis=1)
        try:
            first = pd.to_datetime(feats.loc[feats[features].notna().any(axis=1), "date"]).min() + pd.DateOffset(months=2)
            res = walk_forward_eval(feats, features=features, first_test=str(first.date()), verbose=False,
                                    label=lab, horizon=h, n_tested=n_tested, meta=meta)
            s = res.status_now[["feature", "status", "oos_ic_all", "oos_t_all", "oos_blocks_all"]].rename(
                columns={"oos_ic_all": "oos_ic", "oos_t_all": "oos_t", "oos_blocks_all": "oos_blocks"})
            t = t.merge(s, on="feature", how="left")
        except Exception as ex:
            if verbose:
                print(f"  walk-forward h={h} skipped: {type(ex).__name__}: {ex}")
        tables.append(t)
    if not tables:
        return pd.DataFrame()
    table = pd.concat(tables, ignore_index=True)
    table["variant"] = table["feature"].str.extract(r"^var_([a-z]+)\.")[0]
    table = add_fdr(table, t_col="t", two_sided=True)
    table["bar"] = round(pass_bar(n_tested), 2)
    table["n_tested"] = n_tested
    table["clears_bar"] = table["t"].abs() >= table["bar"]
    return table


def combine_family(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One multiple-testing family across universes: BH q-values over every universe's tests together."""
    from src.i_pipeline.luck import add_fdr
    parts = [t.assign(universe=u) for u, t in tables.items() if t is not None and len(t)]
    if not parts:
        return pd.DataFrame()
    allt = pd.concat(parts, ignore_index=True).drop(columns=["p", "q_bh", "bh_pass"], errors="ignore")
    return add_fdr(allt, t_col="t", two_sided=True)


def variant_summary(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return table
    g = table.groupby("variant")
    s = pd.DataFrame({
        "features": g["feature"].nunique(),
        "tests": g.size(),
        "best_abs_t": g["t"].apply(lambda x: x.abs().max()),
        "median_abs_t": g["t"].apply(lambda x: x.abs().median()),
        "best_abs_resid_t": g["resid_t"].apply(lambda x: x.abs().max()) if "resid_t" in table else np.nan,
        "clear_bar": g["clears_bar"].sum(),
        "bh_pass": g["bh_pass"].sum(),
        "names_per_day": g["names_per_day"].median(),
    }).reset_index()
    order = {v: i for i, v in enumerate(VARIANTS)}
    return s.sort_values("variant", key=lambda c: c.map(order)).reset_index(drop=True)


def coverage(m: pd.DataFrame) -> pd.DataFrame:
    """How much of the data each variant can actually use (author-relative needs known authors)."""
    if m.empty:
        return pd.DataFrame()
    known = m["author_id"].fillna("") != ""
    g = m.assign(known=known).groupby("platform")
    return pd.DataFrame({
        "mentions": g.size(), "posts": g["post_id"].nunique(),
        "with_author_%": (g["known"].mean() * 100).round(1),
        "authors": g.apply(lambda d: d.loc[d["known"], "author_id"].nunique()),
        "first": g["created_at"].min().dt.date.astype(str), "last": g["created_at"].max().dt.date.astype(str),
    }).reset_index()


# ---- 5. run + report ---------------------------------------------------------------------------------------

def run(universe: str = "core", feats: Optional[pd.DataFrame] = None, mentions: Optional[pd.DataFrame] = None,
        save: bool = True, verbose: bool = True, start: str = "2025-10-01", family_mult: int = 1) -> Dict:
    from src.i_pipeline import holdout
    from .bakeoff import _md
    if feats is None:
        from src.i_pipeline.build import build_features
        feats = build_features(only=["reddit"], save=False, verbose=verbose, start=start,
                               universe=None if universe == "core" else universe)
    feats = holdout.clip_for_research(feats)
    feats["date"] = pd.to_datetime(feats["date"])
    cal = pd.DatetimeIndex(sorted(feats["date"].unique()))
    tickers = sorted(feats["ticker"].unique())
    if mentions is None:
        mentions = load_mentions(tickers)
    mentions = mentions[mentions["created_at"] < pd.Timestamp(holdout.start()).tz_localize("UTC")]
    cov = coverage(mentions)
    m = author_habits(score_posts(mentions))
    wides = build_variant_features(m, cal, tickers)
    vf = to_long(wides)
    cols = [c for c in vf.columns if c.startswith("var_")]
    feats = feats.drop(columns=[c for c in cols if c in feats.columns]).merge(vf, on=["date", "ticker"], how="left")
    table = evaluate(feats, cols, verbose=verbose, family_mult=family_mult)
    summ = variant_summary(table)
    corr = pd.DataFrame()
    if cols:
        corr = feats[cols].rank(pct=True).corr().round(2)
    lab = feats.dropna(subset=["y_excess_5d"]) if "y_excess_5d" in feats else feats
    period = f"{lab['date'].min().date()} to {lab['date'].max().date()}" if len(lab) else "no labelled days"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    bar = table["bar"].iloc[0] if len(table) else np.nan
    md = [f"# Social variant bake-off ({universe} universe), {now}\n",
          f"Pre-holdout sample: {period}. {len(cols)} features x {len(HORIZONS)} horizons = {len(table)} tests here"
          + (f", {int(table['n_tested'].iloc[0])} across the {family_mult} universes searched" if family_mult > 1 and len(table) else "")
          + f"; one pass bar for all of them: |t| >= {bar}. Benjamini-Hochberg q <= 0.10 shown as bh_pass "
          + ("(this universe only; the script prints q over all universes together). " if family_mult > 1 else ". ") +
          "resid_*: what is left after taking out plain mention counts (does the variant add anything?). "
          "Small sample: leads to watch, not verdicts.\n",
          "## Data each variant can use\n", _md(cov),
          "## By variant\n", _md(summ),
          "## Every feature, every horizon\n",
          _md(table.drop(columns=[c for c in ("description",) if c in table.columns]).sort_values(
              "t", key=lambda s: -s.abs()) if len(table) else table),
          "## How alike the variants are (rank correlation of the features)\n", _md(corr, 2)]
    report = "\n".join(md)
    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        if len(table):
            table.to_csv(out_dir / f"{universe}_features_{now}.csv", index=False)
        (out_dir / f"{universe}_report_{now}.md").write_text(report, encoding="utf-8")
        (out_dir / f"latest_{universe}.md").write_text(report, encoding="utf-8")
    return {"table": table, "summary": summ, "coverage": cov, "report": report, "corr": corr}
