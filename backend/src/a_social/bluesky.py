"""Bluesky collector (storage only): the free, open AT Protocol search (app.bsky.feed.searchPosts).

No key is needed in principle. Bluesky has at times answered 403 to logged-out search on its public endpoint to
shed load; if that happens and the optional BSKY_HANDLE + BSKY_APP_PASSWORD secrets are set (a free account and
an app password from Settings > App passwords), the same search goes through the account's server instead. Without
them a 403 is logged as "blocked" and the night carries on.

Two kinds of query each night:
    cashtags   "$AAPL" for the tickers src/a_social/watchlist.py picks (kept only if the post really carries
               that cashtag, so "$A" doesn't match every post with an "a")
    themes     a few broad market phrases (THEMES), to catch talk that names companies without a cashtag

Kept per post (archive kind "bluesky"): id (at:// uri), author_id (DID, permanent even if the handle changes),
author_name (handle), created_utc (the client's claimed time, can be back-dated), indexed_utc (when Bluesky's
index saw it: the honest "known at" time), collected_utc, text, tickers (cashtags), likes / reposts / replies /
quotes as of collection, langs, query, reply_to (uri of the parent, '' for a top-level post).

backfill() walks history (since/until windows) for research on the pre-holdout period. Backfilled rows are
marked backfill=True: their engagement numbers are as of today (later than the post), so research must not
use engagement on them.
"""
from __future__ import annotations

import os
import time
from datetime import timedelta
from typing import Dict, List, Optional

import requests

from . import archive as A

PUBLIC = "https://public.api.bsky.app/xrpc"
PDS = "https://bsky.social/xrpc"
UA = {"User-Agent": "rtsa-research/1.0 (+https://github.com/KirbysGit/sentimentTrader)", "Accept": "application/json"}
THEMES = ["stocks", "stock market", "wallstreetbets", "short squeeze", "earnings call", "options trading",
          "meme stock", "penny stocks"]
MAX_PAGES = 3
PAGE = 100
FIRST_LOOKBACK_DAYS = 2


class Blocked(Exception):
    pass


class Client:
    """searchPosts with the public endpoint first, then (on 403) the logged-in route if credentials exist."""

    def __init__(self, session=None):
        self.s = session or requests.Session()
        self.base = PUBLIC
        self.headers = dict(UA)
        self.mode = "public"

    def _login(self) -> bool:
        handle, pw = os.getenv("BSKY_HANDLE", "").strip(), os.getenv("BSKY_APP_PASSWORD", "").strip()
        if not handle or not pw:
            return False
        r = self.s.post(f"{PDS}/com.atproto.server.createSession", json={"identifier": handle, "password": pw},
                        headers=UA, timeout=20)
        if not r.ok:
            raise Blocked(f"login failed HTTP {r.status_code}")
        self.headers = dict(UA, Authorization=f"Bearer {r.json()['accessJwt']}")
        self.base, self.mode = PDS, "account"
        return True

    def search(self, q: str, since: Optional[str] = None, until: Optional[str] = None, cursor: Optional[str] = None,
               limit: int = PAGE, deadline: Optional[float] = None) -> dict:
        params = {"q": q, "sort": "latest", "limit": limit}
        if since:
            params["since"] = since
        if until:
            params["until"] = until
        if cursor:
            params["cursor"] = cursor
        for attempt in range(3):
            if deadline is not None and attempt and time.time() > deadline:
                raise Blocked("deadline reached while retrying")
            r = self.s.get(f"{self.base}/app.bsky.feed.searchPosts", params=params, headers=self.headers, timeout=30)
            if r.status_code in (401, 403) and self.mode == "public":
                if self._login():
                    continue
                raise Blocked(f"HTTP {r.status_code} on public search (set BSKY_HANDLE + BSKY_APP_PASSWORD)")
            # the account's access token lasts ~2 hours (a long backfill outlives it: HTTP 400 ExpiredToken): log in again
            if self.mode == "account" and (r.status_code == 401 or (r.status_code == 400 and "xpired" in r.text)):
                self._login()
                continue
            if r.status_code == 429:
                time.sleep(10 * (attempt + 1))
                continue
            if r.status_code >= 500:
                time.sleep(3 * (attempt + 1))
                continue
            if not r.ok:
                raise Blocked(f"HTTP {r.status_code}")
            return r.json() or {}
        raise Blocked("rate limited / server errors")


def probe() -> str:
    """Reachability check for scripts/ci/check_sources.py; says whether it needed the account route."""
    cl = Client()
    d = cl.search("$AAPL", limit=10)
    posts = d.get("posts") or []
    if not posts:
        return None
    return f"{len(posts)} posts for $AAPL via {cl.mode}"


def post_row(p: dict, query: str, backfill: bool = False) -> Dict:
    rec = p.get("record") or {}
    au = p.get("author") or {}
    text = rec.get("text") or ""
    return {
        "platform": "bluesky", "id": p.get("uri") or "", "author_id": au.get("did") or "",
        "author_name": au.get("handle") or "", "created_utc": A.iso(rec.get("createdAt")),
        "indexed_utc": A.iso(p.get("indexedAt")), "community": "bluesky", "text": text,
        "tickers": "|".join(A.cashtags(text)), "likes": int(p.get("likeCount") or 0),
        "reposts": int(p.get("repostCount") or 0), "replies": int(p.get("replyCount") or 0),
        "quotes": int(p.get("quoteCount") or 0), "langs": "|".join(rec.get("langs") or []),
        "query": query, "reply_to": ((rec.get("reply") or {}).get("parent") or {}).get("uri", ""),
        "backfill": bool(backfill),
    }


def _keep(row: Dict, query: str) -> bool:
    if query.startswith("$"):
        return query[1:].upper() in row["tickers"].split("|")
    return True


def _run_query(cl: Client, q: str, since: str, until: Optional[str], max_pages: int, backfill: bool = False,
               deadline: Optional[float] = None):
    """-> rows, newest time seen, and the oldest time seen IF the page cap or the deadline stopped us early (else
    None): the window [since, that time) is still unread."""
    rows, newest, oldest, cursor = [], None, None, None
    for i in range(max_pages):
        if i and deadline is not None and time.time() > deadline:
            break
        d = cl.search(q, since=since, until=until, cursor=cursor, deadline=deadline)
        posts = d.get("posts") or []
        for p in posts:
            r = post_row(p, q, backfill)
            if _keep(r, q):
                rows.append(r)
            ix = r["indexed_utc"] or r["created_utc"]
            if ix and (newest is None or ix > newest):
                newest = ix
            if ix and (oldest is None or ix < oldest):
                oldest = ix
        cursor = d.get("cursor")
        if not cursor or not posts:       # a short page with a cursor can still have more behind it: follow it
            return rows, newest, None
    return rows, newest, (oldest if cursor else None)


def collect(budget_s: float = 600, max_tickers: int = 120, session=None, pause: float = 0.3) -> Dict:
    """One night's pass: cashtags for the watchlist, then the theme phrases. Returns {"rows","status","detail"}."""
    t0 = time.time()
    st = A.load_state("bluesky")
    since_map: Dict[str, str] = dict(st.get("since", {}))
    gaps: Dict[str, list] = dict(st.get("gaps", {}))      # query -> [since, until]: a window the page cap left unread
    default_since = (A.now_utc() - timedelta(days=FIRST_LOOKBACK_DAYS)).isoformat()
    rows: List[Dict] = []
    status, detail, n_q = "ok", "", 0
    cl = Client(session)
    try:
        # first, windows a page cap left unread on earlier nights (oldest debt first, so none is skipped forever)
        for q, (g_since, g_until) in sorted(gaps.items(), key=lambda kv: kv[1][0]):
            if time.time() - t0 > budget_s / 3:
                break
            got, _, still = _run_query(cl, q, g_since, g_until, MAX_PAGES, deadline=t0 + budget_s)
            n_q += 1
            rows += got
            if still:
                gaps[q] = [g_since, still]
            else:
                gaps.pop(q, None)
            time.sleep(pause)
        from .watchlist import pick
        queries = [f"${t}" for t in pick("bluesky", budget=max_tickers)] + THEMES
        for q in queries:
            if time.time() - t0 > budget_s:
                detail = "budget used"
                break
            since = since_map.get(q, default_since)
            got, newest, unread_until = _run_query(cl, q, since, None, MAX_PAGES, deadline=t0 + budget_s)
            n_q += 1
            rows += got
            if newest:
                since_map[q] = newest
            if unread_until:
                prev = gaps.get(q)
                # one window per query: an older debt keeps its start and grows to cover tonight's unread part too
                gaps[q] = [min(prev[0], since), max(prev[1], unread_until)] if prev else [since, unread_until]
            time.sleep(pause)
    except Blocked as ex:
        status, detail = ("blocked" if not rows else "partial"), str(ex)
    except Exception as ex:
        status, detail = ("failed" if not rows else "partial"), f"{type(ex).__name__}: {str(ex)[:150]}"
    n = A.write_rows("bluesky", rows) if rows else 0      # raises on a write failure: cursors below don't move
    st["since"], st["gaps"] = since_map, gaps
    A.save_state("bluesky", st)
    gap_note = f"{len(gaps)} queries with an unread window queued" if gaps else ""
    detail = "; ".join(x for x in (detail, gap_note) if x)
    A.log_run("bluesky", n, status, time.time() - t0, f"{n_q} queries via {cl.mode}; {detail}".strip("; "))
    return {"rows": n, "status": status, "detail": f"{n_q} queries via {cl.mode}" + (f", {detail}" if detail else "")}


def backfill(start: str, end: str, tickers: List[str], budget_s: float = 3600, pages_per_week: int = 5,
             session=None) -> Dict:
    """Research history: for each ticker, week by week from start to end, up to pages_per_week pages a run.
    Resumable (data/social_state/bluesky_backfill.json): finished ticker-weeks are in "done"; a week the page cap
    or the budget cut short is in "partial" with the time down to which it was read, and the next run reads the
    rest of it (newest-first search, so the unread part is [week start, that time)). Rows are marked backfill=True."""
    import pandas as pd
    t0 = time.time()
    st = A.load_state("bluesky_backfill")
    done = set(st.get("done", []))
    partial: Dict[str, str] = dict(st.get("partial", {}))
    cl = Client(session)
    rows: List[Dict] = []
    status, detail, n_w = "ok", "", 0
    weeks = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="7D")
    try:
        for t in tickers:
            for w0 in weeks:
                key = f"{t}:{w0.date()}"
                if key in done:
                    continue
                if time.time() - t0 > budget_s:
                    raise TimeoutError
                w1 = min(w0 + pd.Timedelta(days=7), pd.Timestamp(end) + pd.Timedelta(days=1))
                upper = partial.get(key) or w1.strftime("%Y-%m-%dT00:00:00Z")
                got, _, unread = _run_query(cl, f"${t}", w0.strftime("%Y-%m-%dT00:00:00Z"), upper,
                                            pages_per_week, backfill=True, deadline=t0 + budget_s)
                rows += got
                if unread and unread < upper:
                    partial[key] = unread          # resume this week below `unread` next run
                else:
                    partial.pop(key, None)
                    done.add(key)
                n_w += 1
                if len(rows) > 20000:     # write in chunks so a crash loses little
                    A.write_rows("bluesky", rows)
                    rows = []
                    st["done"], st["partial"] = sorted(done), partial
                    A.save_state("bluesky_backfill", st)
    except TimeoutError:
        detail = "budget used (resume next run)"
    except Blocked as ex:
        status, detail = "blocked", str(ex)
    n = A.write_rows("bluesky", rows) if rows else 0
    st["done"], st["partial"] = sorted(done), partial
    A.save_state("bluesky_backfill", st)
    left = len(tickers) * len(weeks) - len(done)
    A.log_run("bluesky_backfill", n, status, time.time() - t0, f"{n_w} ticker-weeks, {left} left; {detail}")
    return {"rows": n, "status": status, "ticker_weeks": n_w, "left": left, "detail": detail}
