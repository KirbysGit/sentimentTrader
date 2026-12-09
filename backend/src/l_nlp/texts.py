"""The texts every judge reads, with stable ids so a text is only ever scored once per judge.

    reddit:<post_id>   title + body of a post from processed/reddit/by_day/posts_all.csv
    news:<id>          Alpaca headline (+ summary when there is one)

Reddit posts need to know which tickers they talk about. The nightly processor writes that to
post_tickers_all.csv, but only for posts since late Nov 2026. Older posts are re-run through the same
extractor (RedditProcessor, collision gate included, sentiment skipped) once, and the result is cached in
data/nlp/post_tickers_backfill.csv.gz. Comments are not stored for old posts, so their mentions come from
title + body only.
"""
from __future__ import annotations

from typing import List, Optional

import pandas as pd

from src.i_pipeline import paths as P

nlp_dir = P.data_dir / "nlp"
posts_path = P.data_dir / "processed" / "reddit" / "by_day" / "posts_all.csv"
post_tickers_path = P.data_dir / "processed" / "reddit" / "by_day" / "post_tickers_all.csv"
backfill_tickers_path = nlp_dir / "post_tickers_backfill.csv.gz"

REDDIT_CHARS = 1500     # judges see the first ~1500 characters (title + body); models truncate further anyway


def load_posts() -> pd.DataFrame:
    if not posts_path.exists():
        return pd.DataFrame(columns=["text_id", "post_id", "created_at", "subreddit", "engagement", "text"])
    p = pd.read_csv(posts_path, dtype={"post_id": str})
    p = p.drop_duplicates("post_id", keep="last")
    p["created_at"] = pd.to_datetime(p["created_at"], utc=True, errors="coerce", format="mixed")
    p = p.dropna(subset=["created_at"])
    title = p["title"].fillna("").astype(str)
    body = p["text"].fillna("").astype(str)
    p["text"] = (title + "\n" + body).str.strip().str.slice(0, REDDIT_CHARS)
    p["engagement"] = pd.to_numeric(p.get("engagement", 0), errors="coerce").fillna(0).clip(lower=0)
    p["subreddit"] = p["subreddit"].fillna("").astype(str).str.lower()
    p["text_id"] = "reddit:" + p["post_id"]
    return p[["text_id", "post_id", "created_at", "subreddit", "engagement", "text"]].reset_index(drop=True)


def _extract_with_processor(posts: pd.DataFrame) -> pd.DataFrame:
    """Run the live extractor on posts that have no ticker mapping (no sentiment model is loaded)."""
    from src.b_analysis.reddit_processor import RedditProcessor

    class _NoSentiment:
        def score(self, text, subreddit=None):
            return {"score": 0.0, "category": "neutral", "model_used": "none"}

    rp = RedditProcessor.__new__(RedditProcessor)
    real_init = RedditProcessor.__init__
    import src.b_analysis.reddit_processor as rpm
    orig = rpm.SentimentScorer
    rpm.SentimentScorer = _NoSentiment
    try:
        real_init(rp)
    finally:
        rpm.SentimentScorer = orig
    rp.debug_reasonings = lambda *a, **k: None   # don't write the (large) reasoning log for a backfill
    raw = pd.read_csv(posts_path, dtype={"post_id": str}).drop_duplicates("post_id", keep="last")
    raw = raw[raw["post_id"].isin(set(posts["post_id"]))].rename(columns={"post_id": "id"})
    for _, row in raw.iterrows():
        try:
            rp.process_row(row)
        except Exception:
            continue
    rec = pd.DataFrame(rp.records)
    if rec.empty:
        return pd.DataFrame(columns=["post_id", "ticker"])
    rec["post_id"] = rec["post_id"].astype(str)
    return rec[["post_id", "ticker"]].drop_duplicates()


def post_tickers(posts: pd.DataFrame, backfill: bool = True) -> pd.DataFrame:
    """(post_id, ticker) for every post: live mapping first, then the cached backfill, then (optionally)
    run the extractor on whatever is still missing and add it to the cache."""
    parts = []
    if post_tickers_path.exists():
        live = pd.read_csv(post_tickers_path, dtype={"post_id": str}, usecols=["post_id", "ticker"])
        parts.append(live)
    if backfill_tickers_path.exists():
        parts.append(pd.read_csv(backfill_tickers_path, dtype={"post_id": str}))
    have = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["post_id", "ticker"])
    missing = posts[~posts["post_id"].isin(set(have["post_id"]))]
    # a post the extractor already looked at and found nothing in is remembered with ticker "" so it isn't re-run.
    if backfill and len(missing):
        new = _extract_with_processor(missing)
        seen = pd.DataFrame({"post_id": sorted(set(missing["post_id"]) - set(new["post_id"])), "ticker": ""})
        add = pd.concat([new, seen], ignore_index=True)
        nlp_dir.mkdir(parents=True, exist_ok=True)
        old = pd.read_csv(backfill_tickers_path, dtype={"post_id": str}) if backfill_tickers_path.exists() else None
        pd.concat([old, add], ignore_index=True).drop_duplicates().to_csv(backfill_tickers_path, index=False,
                                                                           compression="gzip")
        have = pd.concat([have, add], ignore_index=True)
    # mentions of companies that have since delisted (today's ticker list doesn't know them; src/i_pipeline/delisted.py)
    try:
        from src.i_pipeline.delisted import load_mentions
        dl = load_mentions()
        if len(dl):
            have = pd.concat([have, dl[dl["post_id"].isin(set(posts["post_id"]))]], ignore_index=True)
    except Exception:
        pass
    have["ticker"] = have["ticker"].fillna("").astype(str).str.upper()
    return have[have["ticker"] != ""].drop_duplicates().reset_index(drop=True)


def load_headlines(universe: Optional[List[str]] = None) -> pd.DataFrame:
    """Alpaca headlines that name 1-3 symbols (the same roundup filter as the news source)."""
    from src.i_pipeline import news as N
    raw = N.load_news()
    if raw.empty:
        return pd.DataFrame(columns=["text_id", "id", "created_at", "symbols", "text"])
    syms = raw["symbols"].str.replace(".", "-", regex=False).str.upper().str.split("|")
    n = syms.map(lambda x: len([s for s in x if s]))
    keep = (n >= 1) & (n <= N.MAX_SYMBOLS_PER_HEADLINE)
    if universe is not None:
        uni = set(universe)
        keep &= syms.map(lambda x: any(s in uni for s in x))
    raw = raw[keep].copy()
    summ = raw["summary"].fillna("").astype(str).str.slice(0, 300)
    raw["text"] = (raw["headline"] + ". " + summ).str.strip(" .")
    raw["text_id"] = "news:" + raw["id"].astype(str)
    return raw[["text_id", "id", "created_at", "symbols", "text"]].reset_index(drop=True)


def all_texts(universe: Optional[List[str]] = None) -> pd.DataFrame:
    """text_id, created_at, kind, text for everything a judge should read, newest first."""
    p = load_posts().assign(kind="reddit")
    h = load_headlines(universe).assign(kind="news")
    out = pd.concat([p[["text_id", "created_at", "kind", "text"]], h[["text_id", "created_at", "kind", "text"]]],
                    ignore_index=True)
    out = out[out["text"].str.len() > 0]
    return out.sort_values("created_at", ascending=False).reset_index(drop=True)
