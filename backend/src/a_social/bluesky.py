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
GAP_PAGES = 1            # pages per unread window paid back a night (Dec 2026: a growing debt of 3-page catch-ups
GAP_QUERIES = 20         # ran into the rate limit first, and nightly rows fell from ~1,700 to under 100)
MAX_TICKERS = 60         # cashtag queries a night (was 120): fewer requests, so the night stays under the limit
PAUSE = 1.0              # seconds between queries (was 0.3)
PAGE = 100
FIRST_LOOKBACK_DAYS = 2


RATE_LIMIT_TRIES = 6     # 429s in a row on one request before the run stops (and resumes next run)
MAX_RATE_WAIT = 900      # never wait longer than 15 min for a rate-limit window
PACE_BELOW = 3           # requests left in the window at which we wait for the reset


class Blocked(Exception):
    pass


class RateLimited(Blocked):
    """Bluesky's rate limit outlasted what this run may wait: not broken, just stop and resume next run."""


class ServerError(Blocked):
    """Bluesky kept answering 5xx (502s from its search service were seen Dec 14 2026): its side, usually passing."""


SERVER_WAITS = (5, 15, 45)     # seconds between retries of a 5xx answer
SKIP_STREAK = 5               # backfill: this many ticker-weeks in a row failing with 5xx -> stop (paused)


_sleep = time.sleep      # tests replace this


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
        relogins, n_429, n_5xx = 0, 0, 0
        while True:
            r = self.s.get(f"{self.base}/app.bsky.feed.searchPosts", params=params, headers=self.headers, timeout=30)
            if r.status_code in (401, 403) and self.mode == "public":
                if self._login():
                    continue
                raise Blocked(f"HTTP {r.status_code} on public search (set BSKY_HANDLE + BSKY_APP_PASSWORD)")
            # the account's access token lasts ~2 hours (a long backfill outlives it: HTTP 400 ExpiredToken): log in again
            if self.mode == "account" and (r.status_code == 401 or (r.status_code == 400 and "xpired" in r.text)):
                relogins += 1
                if relogins > 2:
                    raise Blocked(f"HTTP {r.status_code} after logging in again: {r.text[:80]}")
                self._login()
                continue
            if r.status_code == 429:
                # Bluesky says when its rate-limit window resets (ratelimit-reset, unix seconds; or Retry-After):
                # wait for it, as long as the run's deadline allows. Dec 11 2026: the backfill gave up after ~30 s of
                # 429s ("rate limited / server errors") and the digest reported it as blocked.
                n_429 += 1
                wait = _reset_wait(r.headers, fallback=15 * n_429)
                if n_429 > RATE_LIMIT_TRIES or wait > MAX_RATE_WAIT or (deadline is not None and time.time() + wait > deadline):
                    lim, pol = _header(r.headers, "ratelimit-limit"), _header(r.headers, "ratelimit-policy")
                    raise RateLimited(f"rate limited (window resets in {wait:.0f}s"
                                      + (f"; limit {lim}" if lim else "") + (f", policy {pol}" if pol else "") + ")")
                _sleep(wait)
                continue
            if r.status_code >= 500:
                n_5xx += 1
                if n_5xx > len(SERVER_WAITS) or (deadline is not None and time.time() + SERVER_WAITS[n_5xx - 1] > deadline):
                    raise ServerError(f"server errors (HTTP {r.status_code})")
                _sleep(SERVER_WAITS[n_5xx - 1])
                continue
            if not r.ok:
                raise Blocked(f"HTTP {r.status_code}: {r.text[:80]}")
            _pace(r.headers, deadline)
            return r.json() or {}


def _header(h, name: str) -> Optional[str]:
    for k, v in (h or {}).items():
        if str(k).lower() == name:
            return v
    return None


def _reset_wait(h, fallback: float) -> float:
    """Seconds until the rate-limit window resets, from ratelimit-reset (unix time) or Retry-After."""
    try:
        reset = _header(h, "ratelimit-reset")
        if reset is not None:
            return max(1.0, float(reset) - time.time() + 1)
        ra = _header(h, "retry-after")
        if ra is not None:
            return max(1.0, float(ra))
    except (TypeError, ValueError):
        pass
    return float(fallback)


def _pace(h, deadline: Optional[float]) -> None:
    """Nearly out of requests in this window: wait for the reset instead of running into 429s."""
    try:
        left = _header(h, "ratelimit-remaining")
        if left is None or int(float(left)) > PACE_BELOW:
            return
    except (TypeError, ValueError):
        return
    wait = _reset_wait(h, fallback=0)
    if 0 < wait <= MAX_RATE_WAIT and (deadline is None or time.time() + wait < deadline):
        _sleep(wait)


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


def collect(budget_s: float = 600, max_tickers: int = MAX_TICKERS, session=None, pause: float = PAUSE) -> Dict:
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
        for k, (q, (g_since, g_until)) in enumerate(sorted(gaps.items(), key=lambda kv: kv[1][0])):
            if time.time() - t0 > budget_s / 3 or k >= GAP_QUERIES:
                break
            got, _, still = _run_query(cl, q, g_since, g_until, GAP_PAGES, deadline=t0 + budget_s)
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
    except (RateLimited, ServerError) as ex:
        status, detail = ("paused" if not rows else "partial"), str(ex)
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
    status, detail, n_w, skipped, streak = "ok", "", 0, 0, 0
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
                try:
                    got, _, unread = _run_query(cl, f"${t}", w0.strftime("%Y-%m-%dT00:00:00Z"), upper,
                                                pages_per_week, backfill=True, deadline=t0 + budget_s)
                except ServerError:
                    # one query Bluesky can't answer right now: leave this week for a later run and move on
                    skipped, streak = skipped + 1, streak + 1
                    if streak >= SKIP_STREAK:
                        raise
                    continue
                streak = 0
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
    except (RateLimited, ServerError) as ex:
        status, detail = "paused", f"{ex}; resume next run"
    except Blocked as ex:
        status, detail = "blocked", str(ex)
    if skipped:
        detail = "; ".join(x for x in (detail, f"{skipped} ticker-weeks skipped on server errors (retried next run)") if x)
    n = A.write_rows("bluesky", rows) if rows else 0
    st["done"], st["partial"] = sorted(done), partial
    A.save_state("bluesky_backfill", st)
    left = len(tickers) * len(weeks) - len(done)
    A.log_run("bluesky_backfill", n, status, time.time() - t0, f"{n_w} ticker-weeks, {left} left; {detail}")
    return {"rows": n, "status": status, "ticker_weeks": n_w, "left": left, "detail": detail}
