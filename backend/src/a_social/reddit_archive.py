"""Wide Reddit archive (storage only): whole posts AND their comments, with author ids, from more subreddits and
every flair. Separate from the 6 PM collector (src/a_social/reddit_collector.py), which feeds the model and is
not touched: this one only writes to data/social_archive/ (archive kinds reddit_posts and reddit_comments).

Why: the live inputs only keep ticker mentions per post. Later tests ("do GameStop memes spill over to weaker
names?", "is this author usually sarcastic?") need the text, the thread and who wrote it. We store first and
decide later, so nothing is fitted to it now.

Two passes a night, each with its own time budget:
  1. posts    every new post in SUBS since that subreddit's cursor (created time of the newest post we kept),
              any flair, title + whole body, author id (t2_...), flair, score / comments /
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
BODY_CHARS = 40000       # Reddit's own limit for a self post: whole posts are kept
COMMENT_CHARS = 10000    # Reddit's own limit for a comment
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


MAX_IMAGES = 10   # gallery images kept per post (links only: the pictures themselves are never stored)


def _loaded(p, name: str, default=None):
    """An attribute only if the listing already carried it. getattr() on a missing PRAW attribute fetches the whole
    submission (one extra API call per post), which would eat the collector's time budget."""
    d = getattr(p, "__dict__", {}) or {}
    return d.get(name, default)


def image_urls(p) -> List[str]:
    """Full-size image links of an image or gallery post (i.redd.it / preview links), in gallery order; [] otherwise.
    Only links are stored: an image reader can fetch, read and drop them later (no screenshots in our storage)."""
    import html
    out: List[str] = []
    try:
        if _loaded(p, "is_gallery", False):
            meta = _loaded(p, "media_metadata") or {}
            items = (_loaded(p, "gallery_data") or {}).get("items", []) or []
            for it in items:
                m = meta.get(it.get("media_id"), {}) or {}
                u = (m.get("s") or {}).get("u") or (m.get("s") or {}).get("gif")
                if m.get("status", "valid") == "valid" and u:
                    out.append(html.unescape(u))
        else:
            url = getattr(p, "url", "") or ""
            dom = urlparse(url).netloc.lower() if url else ""
            if str(_loaded(p, "post_hint", "")).lower() == "image" or dom in ("i.redd.it", "i.imgur.com"):
                out.append(url)
    except Exception:
        return out
    return out[:MAX_IMAGES]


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
        # added 2026-12-14 (older rows don't have them): what the post is and its image links, for reading images later
        "post_hint": str(_loaded(p, "post_hint", "") or ""), "is_gallery": bool(_loaded(p, "is_gallery", False)),
        "is_video": bool(_loaded(p, "is_video", False)), "image_urls": "|".join(image_urls(p)),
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
    """New posts per subreddit since its cursor. Cursors and the comment queue only move after the rows are written
    (a failed write leaves tonight to be redone). If a listing runs out (Reddit returns at most ~1000) before reaching
    the cursor, the hole is recorded in st["gaps"] and reported: the listing can't reach it later either."""
    t0 = time.time()
    cursor: Dict[str, float] = dict(st.get("cursor", {}))
    pending: Dict[str, list] = dict(st.get("pending", {}))
    gaps = list(st.get("gaps", []))
    floor = time.time() - FIRST_LOOKBACK_H * 3600
    rows, failed, holes = [], [], []
    for sub in subs:
        if time.time() - t0 > budget_s:
            failed.append(f"{sub} (budget)")
            continue
        since = float(cursor.get(sub) or floor)
        newest, oldest, reached, n = since, None, False, 0
        got, got_pending = [], {}
        late = False
        try:
            for p in reddit.subreddit(sub).new(limit=LISTING_MAX):
                if time.time() - t0 > budget_s:      # deadline inside the listing too (it pages 100 at a time)
                    late = True
                    break
                n += 1
                cu = float(getattr(p, "created_utc", 0) or 0)
                if cu <= since:
                    reached = True
                    break
                got.append(post_row(p, sub))
                newest = max(newest, cu)
                oldest = cu if oldest is None else min(oldest, cu)
                # [stored at, subreddit, comment count] -> the comment pass picks it up on a later night
                got_pending[f"t3_{p.id}"] = [time.time(), sub, int(getattr(p, "num_comments", 0) or 0)]
        except Exception as ex:
            failed.append(f"{sub} ({type(ex).__name__})")
            continue
        if late:
            # cut off mid-listing: keep nothing from this sub tonight so its cursor doesn't jump over the unread part
            failed.append(f"{sub} (budget)")
            continue
        if not reached and n >= LISTING_MAX and oldest is not None:
            holes.append(sub)
            gaps.append({"subreddit": sub, "from_utc": since, "to_utc": oldest, "noted_utc": time.time()})
        rows += got
        pending.update(got_pending)
        cursor[sub] = newest
    n = A.write_rows("reddit_posts", rows) if rows else 0      # raises on a write failure: nothing below happens
    st["cursor"], st["pending"], st["gaps"] = cursor, pending, gaps[-200:]
    return {"rows": n, "failed": failed, "holes": holes}


def collect_comments(reddit, budget_s: float, st: dict) -> Dict:
    t0 = time.time()
    pending: Dict[str, list] = st.setdefault("pending", {})
    now = time.time()
    # drop posts that waited too long (a missed week shouldn't turn into a backlog that never ends)
    for k in [k for k, v in pending.items() if now - float(v[0]) > PENDING_MAX_AGE_H * 3600]:
        pending.pop(k, None)
    ready = [(k, v) for k, v in pending.items() if now - float(v[0]) >= COMMENT_DELAY_H * 3600]
    ready.sort(key=lambda kv: -int(kv[1][2] if len(kv[1]) > 2 else 0))
    rows, done, errors, finished = [], 0, 0, []
    for pid, (stored, sub, *_rest) in ready:
        if time.time() - t0 > budget_s:
            break
        try:
            # threads that had 0 comments when first seen are still checked (they come last: sorted by count)
            s = reddit.submission(id=pid[3:])
            s.comment_sort = "top"
            s.comments.replace_more(limit=0)
            # list() flattens the tree in tree order, so rank by score ourselves before keeping the top 60
            flat = [c for c in s.comments.list() if hasattr(c, "body")]
            flat.sort(key=lambda c: -int(getattr(c, "score", 0) or 0))
            for c in flat[:MAX_COMMENTS]:
                r = comment_row(c, sub, pid)
                if r:
                    rows.append(r)
            done += 1
            finished.append(pid)
        except Exception:
            errors += 1
            if errors > 20:
                break
    n = A.write_rows("reddit_comments", rows) if rows else 0   # raises on a write failure: queue left as it was
    for pid in finished:
        pending.pop(pid, None)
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
                  + (f"; listing ran out before the cursor (hole recorded): {', '.join(p['holes'])}" if p["holes"] else "")
                  + (f"; failed: {', '.join(p['failed'][:5])}" if p["failed"] else ""))
        if p["failed"] and len(p["failed"]) == len(SUBS):
            status = "failed"
        elif p["failed"]:
            status = "partial"
    except Exception as ex:
        status, detail = "failed", f"{type(ex).__name__}: {str(ex)[:150]}"
    A.save_state("reddit_archive", st)    # st only holds progress whose rows were written (see collect_posts)
    A.log_run("reddit_archive", out.get("rows", 0), status, time.time() - t0, detail)
    return {**out, "status": status, "detail": detail}
