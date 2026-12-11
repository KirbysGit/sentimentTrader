"""Wide Reddit archive (storage only): whole posts AND their comments, with author ids, from more subreddits and
every flair. Separate from the 6 PM collector (src/a_social/reddit_collector.py), which feeds the model and is
not touched: this one only writes to data/social_archive/ (archive kinds reddit_posts and reddit_comments).

Why: the live inputs only keep ticker mentions per post. Later tests ("do GameStop memes spill over to weaker
names?", "is this author usually sarcastic?") need the text, the thread and who wrote it. We store first and
decide later, so nothing is fitted to it now.

Two passes a night, each with its own time budget:
  1. posts    every new post in SUBS since that subreddit's cursor (created time of the newest post we kept),
              any flair, title + body (body capped at BODY_CHARS), author id (t2_...), flair, score / comments /
              upvote ratio as of tonight, link domain.
  2. comments for posts we stored on an EARLIER night (at least COMMENT_DELAY_H old, so the thread has formed),
              up to MAX_COMMENTS per post (top-sorted, replies included), each with its own author id, created
              time, parent id and score. Threads with the most comments first. Every comment keeps its own
              created_utc, so "what was said before day D" stays answerable.

Ticker column: $cashtags only (cheap). The full extractor with the collision gate (RedditProcessor) runs in
research when a test needs it (src/l_nlp/variants.py).
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Dict, List, Optional
from urllib.parse import urlparse

from . import archive as A

CORE = ['wallstreetbets', 'investing', 'stocks', 'securityanalysis', 'valueinvesting', 'etfs', 'financialnews']
# storage-only additions: small-cap / meme / options / day-trading crowds where early attention tends to show up.
EXTRA = ['pennystocks', 'smallstreetbets', 'Shortsqueeze', 'options', 'StockMarket', 'Daytrading',
         'wallstreetbetsELITE', 'Superstonk', 'RobinHoodPennyStocks', 'thetagang', 'dividends', 'Wallstreetbetsnew',
         'biotechplays', 'weedstocks', 'SPACs']
SUBS = CORE + EXTRA
BODY_CHARS = 10000
COMMENT_CHARS = 1500
MAX_COMMENTS = 60
COMMENT_DELAY_H = 18
PENDING_MAX_AGE_H = 96
FIRST_LOOKBACK_H = 24
LISTING_MAX = 1000


def _reddit():
    from praw import Reddit
    from .reddit_collector import _env
    return Reddit(client_id=_env("REDDIT_CLIENT_ID"), client_secret=_env("REDDIT_CLIENT_SECRET"),
                  refresh_token=_env("REFRESH_TOKEN"), user_agent="script:MarketSentiment:v1 (archive)")


def _author(obj):
    a = getattr(obj, "author", None)
    name = getattr(a, "name", None) if a is not None else None
    fid = getattr(obj, "author_fullname", None) or ""
    return str(fid or ""), str(name or "[deleted]")


def post_row(p, sub: str) -> Dict:
    aid, aname = _author(p)
    title = getattr(p, "title", "") or ""
    body = (getattr(p, "selftext", "") or "")[:BODY_CHARS]
    url = getattr(p, "url", "") or ""
    return {
        "platform": "reddit", "id": f"t3_{p.id}", "author_id": aid, "author_name": aname,
        "created_utc": A.iso(float(getattr(p, "created_utc", 0) or 0)), "community": sub.lower(),
        "text": (title + "\n" + body).strip(), "tickers": "|".join(A.cashtags(title + " " + body)),
        "title": title, "flair": (getattr(p, "link_flair_text", "") or "").strip(),
        "score": int(getattr(p, "score", 0) or 0), "upvote_ratio": float(getattr(p, "upvote_ratio", 0) or 0),
        "num_comments": int(getattr(p, "num_comments", 0) or 0), "is_self": bool(getattr(p, "is_self", False)),
        "domain": urlparse(url).netloc if url and not getattr(p, "is_self", False) else "",
        "over_18": bool(getattr(p, "over_18", False)), "stickied": bool(getattr(p, "stickied", False)),
        "permalink": getattr(p, "permalink", "") or "",
    }


def comment_row(c, sub: str, post_id: str) -> Optional[Dict]:
    body = getattr(c, "body", "") or ""
    if body.strip().lower() in ("[deleted]", "[removed]", ""):
        return None
    aid, aname = _author(c)
    return {
        "platform": "reddit", "id": f"t1_{c.id}", "author_id": aid, "author_name": aname,
        "created_utc": A.iso(float(getattr(c, "created_utc", 0) or 0)), "community": sub.lower(),
        "text": body[:COMMENT_CHARS], "tickers": "|".join(A.cashtags(body)),
        "post_id": post_id, "parent_id": getattr(c, "parent_id", "") or "",
        "score": int(getattr(c, "score", 0) or 0), "depth": int(getattr(c, "depth", 0) or 0),
    }


def collect_posts(reddit, budget_s: float, st: dict, subs: List[str] = SUBS) -> Dict:
    t0 = time.time()
    cursor: Dict[str, float] = st.setdefault("cursor", {})
    pending: Dict[str, list] = st.setdefault("pending", {})
    floor = time.time() - FIRST_LOOKBACK_H * 3600
    rows, failed = [], []
    for sub in subs:
        if time.time() - t0 > budget_s:
            failed.append(f"{sub} (budget)")
            continue
        since = float(cursor.get(sub) or floor)
        newest = since
        try:
            for p in reddit.subreddit(sub).new(limit=LISTING_MAX):
                cu = float(getattr(p, "created_utc", 0) or 0)
                if cu <= since:
                    break
                rows.append(post_row(p, sub))
                newest = max(newest, cu)
                # [stored at, subreddit, comment count] -> the comment pass picks it up on a later night
                pending[f"t3_{p.id}"] = [time.time(), sub, int(getattr(p, "num_comments", 0) or 0)]
            cursor[sub] = newest
        except Exception as ex:
            failed.append(f"{sub} ({type(ex).__name__})")
    n = A.write_rows("reddit_posts", rows) if rows else 0
    return {"rows": n, "failed": failed}


def collect_comments(reddit, budget_s: float, st: dict) -> Dict:
    t0 = time.time()
    pending: Dict[str, list] = st.setdefault("pending", {})
    now = time.time()
    # drop posts that waited too long (a missed week shouldn't turn into a backlog that never ends)
    for k in [k for k, v in pending.items() if now - float(v[0]) > PENDING_MAX_AGE_H * 3600]:
        pending.pop(k, None)
    ready = [(k, v) for k, v in pending.items() if now - float(v[0]) >= COMMENT_DELAY_H * 3600]
    ready.sort(key=lambda kv: -int(kv[1][2] if len(kv[1]) > 2 else 0))
    rows, done, errors = [], 0, 0
    for pid, (stored, sub, *_rest) in ready:
        if time.time() - t0 > budget_s:
            break
        try:
            if len(_rest) and int(_rest[0]) == 0:
                pending.pop(pid, None)   # no comments when we saw it; skip the request
                continue
            s = reddit.submission(id=pid[3:])
            s.comment_sort = "top"
            s.comments.replace_more(limit=0)
            for c in s.comments.list()[:MAX_COMMENTS]:
                r = comment_row(c, sub, pid)
                if r:
                    rows.append(r)
            done += 1
            pending.pop(pid, None)
        except Exception:
            errors += 1
            if errors > 20:
                break
    n = A.write_rows("reddit_comments", rows) if rows else 0
    return {"rows": n, "threads": done, "left": len(pending), "errors": errors}


def collect(posts_budget_s: float = 300, comments_budget_s: float = 900, reddit=None) -> Dict:
    t0 = time.time()
    st = A.load_state("reddit_archive")
    status, detail = "ok", ""
    out = {"rows": 0}
    try:
        reddit = reddit or _reddit()
        p = collect_posts(reddit, posts_budget_s, st)
        A.save_state("reddit_archive", st)
        c = collect_comments(reddit, comments_budget_s, st)
        out = {"rows": p["rows"] + c["rows"], "posts": p["rows"], "comments": c["rows"]}
        detail = (f"{p['rows']} posts, {c['rows']} comments from {c['threads']} threads, {c['left']} threads waiting"
                  + (f"; failed: {', '.join(p['failed'][:5])}" if p["failed"] else ""))
        if p["failed"] and len(p["failed"]) == len(SUBS):
            status = "failed"
        elif p["failed"]:
            status = "partial"
    except Exception as ex:
        status, detail = "failed", f"{type(ex).__name__}: {str(ex)[:150]}"
    A.save_state("reddit_archive", st)
    A.log_run("reddit_archive", out.get("rows", 0), status, time.time() - t0, detail)
    return {**out, "status": status, "detail": detail}
