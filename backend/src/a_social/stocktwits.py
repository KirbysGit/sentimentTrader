"""Stocktwits collector (storage only): free public stream endpoints, no key.

Terms as of Dec 2026: Stocktwits' developer portal is not taking new registrations and sells full streams and
its sentiment series through enterprise contracts. The old public v2 endpoints (no key) still answer for light
use, about 200 requests an hour per IP. If they stop answering (Cloudflare block, 403), this collector records
"blocked" in the collection log and the night carries on; nothing else depends on it.

What we keep per message (one row, archive kind "stocktwits"):
    id, author_id (Stocktwits user id), author_name, created_utc, collected_utc, text, tickers (every $symbol
    tagged on the message), sentiment (the author's own Bullish/Bearish label, or ''), likes, reshares,
    followers, author_ideas (lifetime message count), author_join_date, author_official, query_symbol

Each symbol stream returns the newest 30 messages; we read back to the last message id we already have
(`since`), up to PAGES_PER_SYMBOL pages. Very busy names (TSLA, NVDA) therefore get a sample, not every
message: use them as "who is talking" more than "how many".
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import requests

from . import archive as A

API = "https://api.stocktwits.com/api/2"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
      "Accept": "application/json"}
MAX_REQUESTS = 170          # stay under the ~200/hour public limit
PAGES_PER_SYMBOL = 2
PAUSE_S = 1.0


class Blocked(Exception):
    pass


def _get(path: str, params: Optional[dict] = None, session=None, timeout: int = 20) -> dict:
    s = session or requests
    r = s.get(f"{API}/{path}", params=params or {}, headers=UA, timeout=timeout)
    if r.status_code in (403, 401) or "text/html" in r.headers.get("Content-Type", ""):
        raise Blocked(f"HTTP {r.status_code} ({r.headers.get('Content-Type', '?').split(';')[0]})")
    if r.status_code == 429:
        raise Blocked("HTTP 429 rate limited")
    if r.status_code == 404:
        return {}
    r.raise_for_status()
    return r.json() or {}


def trending(session=None) -> List[str]:
    d = _get("trending/symbols.json", session=session)
    return [str(s.get("symbol", "")).upper() for s in d.get("symbols") or [] if s.get("symbol")]


def probe() -> str:
    """Reachability check for scripts/ci/check_sources.py (raises with the HTTP status when blocked)."""
    d = _get("streams/symbol/AAPL.json")
    msgs = d.get("messages") or []
    if not msgs:
        return None
    has_user = sum(1 for m in msgs if (m.get("user") or {}).get("id"))
    labelled = sum(1 for m in msgs if ((m.get("entities") or {}).get("sentiment") or {}).get("basic"))
    return f"{len(msgs)} messages, {has_user} with author id, {labelled} self-labelled"


def message_row(m: dict, query_symbol: str) -> Dict:
    u = m.get("user") or {}
    sent = ((m.get("entities") or {}).get("sentiment") or {}).get("basic") or ""
    syms = [str(s.get("symbol", "")).upper().replace(".", "-") for s in m.get("symbols") or [] if s.get("symbol")]
    return {
        "platform": "stocktwits", "id": f"st:{m.get('id')}", "author_id": str(u.get("id") or ""),
        "author_name": u.get("username") or "", "created_utc": A.iso(m.get("created_at")),
        "community": "stocktwits", "text": m.get("body") or "", "tickers": "|".join(syms),
        "sentiment": sent, "likes": int((m.get("likes") or {}).get("total") or 0),
        "reshares": int((m.get("reshares") or {}).get("reshared_count") or 0),
        "followers": int(u.get("followers") or 0), "author_ideas": int(u.get("ideas") or 0),
        "author_join_date": u.get("join_date") or "", "author_official": bool(u.get("official")),
        "query_symbol": query_symbol,
    }


def collect(budget_s: float = 600, max_requests: int = MAX_REQUESTS, session=None, pause: float = PAUSE_S) -> Dict:
    """One night's pass. Returns {"rows", "status", "detail"}; never raises."""
    t0 = time.time()
    st = A.load_state("stocktwits")
    since: Dict[str, int] = dict(st.get("since", {}))
    rows: List[Dict] = []
    n_req, status, detail, capped = 0, "ok", "", 0
    try:
        trend = trending(session=session)
        n_req += 1
        from .watchlist import pick
        symbols = pick("stocktwits", budget=max(max_requests // PAGES_PER_SYMBOL, 1), first=trend)
        for sym in symbols:
            if n_req >= max_requests or time.time() - t0 > budget_s:
                detail = "budget used"
                break
            newest = since.get(sym)
            max_id = None
            for _page in range(PAGES_PER_SYMBOL):
                params = {"limit": 30}
                if newest:
                    params["since"] = newest
                if max_id:
                    params["max"] = max_id
                d = _get(f"streams/symbol/{sym}.json", params, session=session)
                n_req += 1
                msgs = d.get("messages") or []
                rows += [message_row(m, sym) for m in msgs]
                if msgs:
                    since[sym] = max(int(since.get(sym) or 0), max(int(m.get("id") or 0) for m in msgs))
                    max_id = min(int(m.get("id") or 0) for m in msgs) - 1
                more = bool((d.get("cursor") or {}).get("more"))
                if not more or not msgs:
                    break
                if _page == PAGES_PER_SYMBOL - 1 or n_req >= max_requests:
                    capped += 1      # more messages than we read: a sample for this name tonight (reported)
                    break
                time.sleep(pause)
            time.sleep(pause)
    except Blocked as ex:
        status, detail = ("blocked" if not rows else "partial"), str(ex)
    except Exception as ex:
        status, detail = ("failed" if not rows else "partial"), f"{type(ex).__name__}: {str(ex)[:150]}"
    if capped:
        detail = "; ".join(x for x in (detail, f"{capped} busy symbols sampled (page cap)") if x)
    n = A.write_rows("stocktwits", rows) if rows else 0   # raises on a write failure: cursors below don't move
    st["since"] = since
    A.save_state("stocktwits", st)
    secs = time.time() - t0
    A.log_run("stocktwits", n, status, secs, f"{n_req} requests; {detail}".strip("; "))
    return {"rows": n, "status": status, "detail": f"{n_req} requests" + (f", {detail}" if detail else "")}
