"""Company logos for the dashboard, fetched at build time and shipped INSIDE the encrypted summary.

Why build time and not the browser: the site decrypts your holdings in the browser. If the page asked a logo
service for "AAPL.png, VOO.png, ...", that service (and anyone watching) would learn what you own. Here the
GitHub Actions runner fetches the logos (an anonymous runner, the same as any other public download), shrinks
them to 48 px WebP, and they ride inside data.enc.json like every other number. Publishing them as separate
files would leak the ticker list from the file names, so they never become files on the site.

Source (free, no key): nvstly/icons on GitHub, transparent 250x250 PNGs for most NYSE / NASDAQ companies, made
for dark screens (dark logos were turned white). Funds, ETFs and anything missing get a monogram in the browser.
Each logo is checked for being "light" (mostly white) so the light theme can put it on a dark tile.

Cache: data/private/logos.json (inside the data snapshot, which data_store.py only ever pushes encrypted), {ticker: {"src": data-URI or null, "light": bool, "as_of": date}}. A found logo
is kept 60 days, a miss is retried after 14. Lookups run only when RTSA_LOGOS=1 (set on nightly.yml's dashboard build,
the one job that pushes the data and so keeps the cache); everywhere else, the read-only dashboard.yml rebuild and
tests included, only the cache is read. Index funds and ETFs are never looked up: they keep the monogram.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from datetime import date
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

from src.i_pipeline import paths

SOURCES = ["https://raw.githubusercontent.com/nvstly/icons/main/ticker_icons/{t}.png"]
SIZE = 48                 # shown at 20-24 px, so 48 px covers 2x screens
MAX_LOGOS = 160           # cap on what one summary carries (about 1.5 KB each)
HIT_DAYS, MISS_DAYS = 60, 14
FETCH_BUDGET_S = 90       # never let logos hold up the build
TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
# index funds and ETFs always show the monogram (the icon set has few, and a fund's "logo" is its issuer's)
FUNDS = {"SPY", "VOO", "IVV", "VTI", "QQQ", "QQQM", "IWM", "DIA", "SCHD", "VXUS", "VEA", "VWO", "BND", "AGG", "TLT",
         "GLD", "SLV", "VUG", "VTV", "VIG", "VYM", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB", "XLRE",
         "XLC", "SMH", "SOXX", "ARKK", "FXAIX", "FSKAX", "FZROX", "FTIHX", "SPLG", "RSP", "IJH", "IJR", "VNQ", "VGT"}


def cache_path() -> Path:
    return paths.data_dir / "private" / "logos.json"


def wanted(d: dict) -> List[str]:
    """Tickers the site shows with a logo, most important first: your holdings, the paper book, tonight's picks,
    leads, then the research tables. The graph's hundreds of nodes don't get one."""
    def rows(sec, key):
        v = (d.get(sec) or {}).get(key) if isinstance(d.get(sec), dict) else None
        return [r for r in v if isinstance(r, dict)] if isinstance(v, list) else []   # a malformed row is skipped, not fatal

    held_funds = {str(r.get("ticker", "")).upper() for r in rows("holdings", "positions") if r.get("is_fund")}
    groups = [rows("holdings", "positions"), rows("holdings", "by_name"), rows("paper", "decisions"), rows("picks", "picks"),
              rows("leads", "watchlist"), rows("leads", "viral_peaks"), rows("discovery", "candidates"),
              rows("discovery", "picks"), rows("voice", "attention"), rows("voice", "movers"),
              [t for st in rows("voice", "stories") for t in st.get("tickers") or [] if isinstance(t, dict)],
              rows("hype", "reddit"), rows("hype", "news")]
    out, seen = [], set()
    for g in groups:
        for r in g:
            t = str(r.get("ticker") or "").strip().upper()
            if t and t not in seen and t not in FUNDS and t not in held_funds and TICKER_RE.match(t):
                seen.add(t)
                out.append(t)
    return out[:MAX_LOGOS]


MAX_BYTES = 1_000_000


def fetch(ticker: str, timeout: float = 6.0) -> Optional[bytes]:
    """One logo, or None. `timeout` is a wall-clock limit for the whole download (Requests' own timeout is per
    connect / per read, so a slow trickle could outlast it): the body is read in chunks against a deadline."""
    import requests
    deadline = time.monotonic() + max(0.5, timeout)
    for url in SOURCES:
        left = deadline - time.monotonic()
        if left <= 0:
            break
        try:
            with requests.get(url.format(t=ticker), timeout=(min(3.0, left), min(3.0, left)), stream=True) as r:
                if r.status_code != 200:
                    continue
                buf = bytearray()
                for chunk in r.iter_content(16384):
                    buf += chunk
                    if time.monotonic() > deadline or len(buf) > MAX_BYTES:
                        buf = bytearray()
                        break
                if bytes(buf[:8]) == b"\x89PNG\r\n\x1a\n":
                    return bytes(buf)
        except Exception:
            continue
    return None


def encode(png: bytes) -> Optional[dict]:
    """PNG -> {"src": 48 px WebP data URI, "light": True when the visible pixels are mostly white}."""
    try:
        return _encode(png)
    except Exception:   # no Pillow, no WebP codec, an odd image: this one logo falls back to the monogram
        return None


def _encode(png: bytes) -> Optional[dict]:
    from PIL import Image
    im = Image.open(io.BytesIO(png)).convert("RGBA")
    bbox = im.getchannel("A").getbbox()   # trim empty transparent margins so every logo fills its tile alike
    if not bbox:
        return None
    im = im.crop(bbox)
    w, h = im.size
    side = max(w, h)
    sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    sq.paste(im, ((side - w) // 2, (side - h) // 2))
    sq = sq.resize((SIZE, SIZE), Image.LANCZOS)
    px = [p for p in sq.getdata() if p[3] > 128]
    lum = sum(0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b, _ in px) / (255 * len(px)) if px else 0.0
    # an opaque square (logo with its own background) looks fine on any theme
    opaque = len(px) > 0.9 * SIZE * SIZE
    buf = io.BytesIO()
    sq.save(buf, "WEBP", quality=82, method=6)
    return {"src": "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode(), "light": bool(lum > 0.82 and not opaque)}


def _load() -> dict:
    try:
        p = cache_path()
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        return {}


def _stale(c: Optional[dict], today: date) -> bool:
    if not c:
        return True
    try:
        age = (today - date.fromisoformat(c.get("as_of", "2000-01-01"))).days
    except ValueError:
        return True
    return age > (HIT_DAYS if c.get("src") else MISS_DAYS)


def logos_section(d: dict, lookup: Optional[bool] = None, fetcher: Callable[[str], Optional[bytes]] = None) -> Dict[str, dict]:
    """{ticker: {"src", "light"}} for the tickers on the site that have a logo. Missing ones are left out: the
    browser draws a monogram."""
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
    if lookup is None:
        lookup = os.getenv("RTSA_LOGOS") == "1"
    fetcher = fetcher or (lambda t: fetch(t, timeout=min(6.0, FETCH_BUDGET_S - (time.monotonic() - t0))))
    # each download runs in a worker the build stops waiting for at the deadline, so even a read stuck in the
    # socket can't hold the build past FETCH_BUDGET_S (the abandoned worker ends on its own read timeout)
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="logo")
    t0 = time.monotonic()
    tickers = wanted(d)
    cache, today, changed = _load(), date.today(), False
    for t in tickers:
        if not lookup or not _stale(cache.get(t), today):
            continue
        left = FETCH_BUDGET_S - (time.monotonic() - t0)
        if left <= 1:
            break
        try:
            png = pool.submit(fetcher, t).result(timeout=left)
        except FutureTimeout:
            break
        except Exception:
            png = None
        enc = encode(png) if png else None
        cache[t] = {**(enc or {"src": None, "light": False}), "as_of": today.isoformat()}
        changed = True
    pool.shutdown(wait=False)
    if changed:
        try:
            cache_path().parent.mkdir(parents=True, exist_ok=True)
            cache_path().write_text(json.dumps(cache, separators=(",", ":")), encoding="utf-8")
        except Exception:
            pass
    return {t: {"src": cache[t]["src"], "light": bool(cache[t].get("light"))} for t in tickers if (cache.get(t) or {}).get("src")}
