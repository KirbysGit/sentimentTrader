"""Read the pictures in Reddit posts (gain and loss screenshots, position screens, charts, memes) into plain text and a
few fields, so the crowd's images count, not only its words. Storage only, feeds nothing live (feature freeze).

How: each night, image posts archived in the last few days (their links are in `image_urls`) are fetched one by one
into memory, shrunk, read by RapidOCR (free, Apache-2.0, PaddleOCR models on onnxruntime, ~0.5-1.5 s an image on a
CPU runner) and dropped. Only what was read is kept, in the social archive kind `reddit_images` (one row per image,
id `t3_xxx#img0`): the text (cut), what kind of image it looks like, the P&L it shows, option contracts and $tickers
on it, a hash to spot reposts. The pictures themselves are never stored.

Rules for what an image is are cheap and fixed (READER_VERSION); numbers in screenshots can be edited or misread,
so everything here is "what the picture says", not a fact. A small vision model for images OCR can't place is a
later option (see docs/ARCHITECTURE.md, Reddit beyond tickers).

Switches: RTSA_IMAGES=0 turns it off. Without rapidocr installed it reports "skipped" and does nothing.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import time
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

READER_VERSION = "img-v1"
MAX_PER_NIGHT = 150      # images read a night (the step's time budget usually stops it first)
MAX_PER_POST = 3         # first images of a gallery only
LOOKBACK_DAYS = 3        # image posts collected in the last 3 days that haven't been read yet
MAX_BYTES = 8_000_000
MAX_SIDE = 1600          # shrink before reading: phone screenshots are ~1170 x 2532
TEXT_CHARS = 1500
ALLOWED_HOSTS = ("i.redd.it", "preview.redd.it", "i.imgur.com", "external-preview.redd.it")

_MONEY = re.compile(r"([+\-−])?\s?\$\s?(\d[\d,]*(?:\.\d+)?)\s?([kKmM])?")
_PCT = re.compile(r"([+\-−])\s?(\d[\d,]*(?:\.\d+)?)\s?%")
_CASHTAG = re.compile(r"\$([A-Z]{1,5})\b")
_OPTION = re.compile(r"\b([A-Z]{1,5})\s+\$?(\d+(?:\.\d+)?)\s*(Calls?|Puts?|C|P)\b(?:[^\n|]{0,24}?(\d{1,2}/\d{1,2}(?:/\d{2,4})?))?",
                     re.I)
_BROKER = re.compile(r"\b(robinhood|webull|fidelity|schwab|e\*?trade|moomoo|tastytrade|thinkorswim|interactive brokers|"
                     r"public\.com|total return|today'?s return|market value|buying power|avg(\.|erage)? cost|"
                     r"contracts?|equity|portfolio value|unrealized|realized p&?l|p&l|cost basis)\b", re.I)
_PNL_NEAR = re.compile(r"(total return|today'?s return|return|p&?l|gain|profit|loss|unrealized|realized)", re.I)
_CHART = re.compile(r"\b(rsi|macd|vwap|volume|ema|sma|1d|5d|1m|3m|6m|ytd|1y|candles?|bollinger)\b", re.I)


def enabled() -> bool:
    return os.getenv("RTSA_IMAGES", "1").strip().lower() not in ("0", "false", "no", "off")


def _sign(s: Optional[str]) -> float:
    return -1.0 if s in ("-", "−") else 1.0


def _num(n: str, unit: Optional[str] = None) -> float:
    return float(n.replace(",", "")) * {"k": 1e3, "m": 1e6}.get((unit or "").lower(), 1.0)


def parse(lines: List[str]) -> Dict:
    """Fields from the text read off one image: its kind, the P&L it shows ($ and %), option contracts and
    $tickers. `lines` are OCR text lines, top to bottom."""
    text = " | ".join(x.strip() for x in lines if x and x.strip())
    pnl_pct = pnl_usd = None
    # a signed number on (or right after) a line that says return / P&L / gain is the screenshot's result
    for i, ln in enumerate(lines):
        if _PNL_NEAR.search(ln or ""):
            window = " ".join(lines[i:i + 2])
            m = _PCT.search(window)
            if m and pnl_pct is None:
                pnl_pct = _sign(m.group(1)) * _num(m.group(2))
            mm = [x for x in _MONEY.finditer(window) if x.group(1)]
            if mm and pnl_usd is None:
                pnl_usd = _sign(mm[0].group(1)) * _num(mm[0].group(2), mm[0].group(3))
    if pnl_pct is None:     # else the first signed percent on the picture
        m = _PCT.search(text)
        pnl_pct = _sign(m.group(1)) * _num(m.group(2)) if m else None
    if pnl_usd is None:
        mm = [x for x in _MONEY.finditer(text) if x.group(1)]
        pnl_usd = _sign(mm[0].group(1)) * _num(mm[0].group(2), mm[0].group(3)) if mm else None
    options = []
    for m in _OPTION.finditer(text):
        side = "C" if m.group(3).lower().startswith("c") else "P"
        if m.group(1).upper() in ("USD", "AVG", "THE", "AND", "TOTAL"):
            continue
        options.append(f"{m.group(1).upper()} {m.group(2)}{side}" + (f" {m.group(4)}" if m.group(4) else ""))
    tickers = list(dict.fromkeys([t for t in _CASHTAG.findall(text)] + [o.split()[0] for o in options]))
    broker = bool(_BROKER.search(text))
    words = len(re.findall(r"[A-Za-z]{2,}", text))
    if broker and pnl_pct is not None and pnl_pct > 0 or broker and pnl_pct is None and (pnl_usd or 0) > 0:
        kind = "gain_screenshot"
    elif broker and (pnl_pct is not None and pnl_pct < 0 or pnl_pct is None and (pnl_usd or 0) < 0):
        kind = "loss_screenshot"
    elif broker or options:
        kind = "position"
    elif len(_CHART.findall(text)) >= 2:
        kind = "chart"
    elif words < 4:
        kind = "picture"            # little or no text: a meme or a photo
    else:
        kind = "text_image"         # a meme with a caption, a tweet screenshot, a news clipping...
    return {"text": text[:TEXT_CHARS], "image_kind": kind, "pnl_pct": pnl_pct, "pnl_usd": pnl_usd,
            "options": "|".join(options[:6]), "tickers": "|".join(tickers[:6]), "brokerage": broker}


_ENGINE = None


def _ocr(img_bytes: bytes) -> Tuple[List[str], Optional[float]]:
    """Text lines read off the image (top to bottom) and their mean confidence."""
    global _ENGINE
    from PIL import Image
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE))
    if _ENGINE is None:
        import logging
        from rapidocr import RapidOCR
        logging.getLogger("RapidOCR").setLevel(logging.WARNING)
        _ENGINE = RapidOCR()
    import numpy as np
    r = _ENGINE(np.asarray(im))
    txts = list(getattr(r, "txts", None) or [])
    scores = list(getattr(r, "scores", None) or [])
    boxes = getattr(r, "boxes", None)
    if boxes is not None and len(boxes) == len(txts):     # top to bottom, then left to right
        order = sorted(range(len(txts)), key=lambda i: (round(float(boxes[i][0][1]) / 12), float(boxes[i][0][0])))
        txts = [txts[i] for i in order]
    return txts, (round(sum(scores) / len(scores), 3) if scores else None)


def _fetch(url: str) -> bytes:
    import requests
    host = urlparse(url).netloc.lower()
    if host not in ALLOWED_HOSTS:
        raise ValueError(f"host {host} not allowed")
    with requests.get(url, timeout=20, stream=True, headers={"User-Agent": "Mozilla/5.0 (research archive)"}) as r:
        r.raise_for_status()
        buf = io.BytesIO()
        for chunk in r.iter_content(65536):
            buf.write(chunk)
            if buf.tell() > MAX_BYTES:
                raise ValueError("image too large")
        return buf.getvalue()


def candidates(days: int = LOOKBACK_DAYS) -> List[Dict]:
    """Image posts archived in the last `days` days whose images haven't been read yet, most-engaged first."""
    from datetime import timedelta
    from . import archive as A
    start = (A.now_utc() - timedelta(days=days)).date().isoformat()
    cols = ["id", "author_id", "created_utc", "community", "score", "num_comments", "image_urls"]
    try:
        posts = A.read_kind("reddit_posts", start=start, columns=None)
    except Exception:
        return []
    if posts.empty or "image_urls" not in posts.columns:
        return []
    posts = posts[[c for c in cols if c in posts.columns]]
    posts = posts[posts["image_urls"].fillna("").astype(str).str.len() > 0]
    done = A.known_ids("reddit_images") if "reddit_images" in A.KINDS else set()
    import pandas as pd
    eng = pd.to_numeric(posts["score"], errors="coerce").fillna(0) + 2 * pd.to_numeric(posts["num_comments"], errors="coerce").fillna(0)
    out = []
    for _, p in posts.assign(eng=eng).sort_values("eng", ascending=False).iterrows():
        for i, u in enumerate(str(p["image_urls"]).split("|")[:MAX_PER_POST]):
            iid = f"{p['id']}#img{i}"
            if u and iid not in done:
                out.append({"id": iid, "post_id": str(p["id"]), "index": i, "url": u, "author_id": p.get("author_id", ""),
                            "created_utc": p.get("created_utc", ""), "community": p.get("community", "")})
    return out


def collect(budget_s: float = 150, ocr=None, fetch=None) -> Dict:
    """Read up to MAX_PER_NIGHT unread images within `budget_s` seconds and store what they say."""
    from . import archive as A
    t0 = time.time()
    if not enabled():
        return {"rows": 0, "status": "skipped", "detail": "RTSA_IMAGES=0"}
    if ocr is None:
        try:
            import rapidocr  # noqa: F401
        except Exception:
            out = {"rows": 0, "status": "skipped", "detail": "rapidocr not installed"}
            A.log_run("reddit_images", 0, "skipped", 0, out["detail"])
            return out
    ocr, fetch = ocr or _ocr, fetch or _fetch
    todo = candidates()[:MAX_PER_NIGHT]
    rows, failed, ocr_failed, ocr_err, kinds = [], 0, 0, "", {}
    for c in todo:
        if time.time() - t0 > budget_s:
            break
        try:
            blob = fetch(c["url"])
        except Exception:            # host refused, timed out, too large: the image host's side
            failed += 1
            continue
        try:
            lines, conf = ocr(blob)
        except Exception as ex:      # our side: a broken OCR engine must show as a failure, not as "blocked"
            ocr_failed += 1
            ocr_err = ocr_err or f"{type(ex).__name__}: {str(ex)[:120]}"
            if ocr_failed >= 5 and not rows:
                break                # the engine is broken; don't spend the budget fetching more
            continue
        f = parse(lines)
        kinds[f["image_kind"]] = kinds.get(f["image_kind"], 0) + 1
        rows.append({"platform": "reddit", "id": c["id"], "post_id": c["post_id"], "image_index": c["index"],
                     "author_id": c["author_id"], "author_name": "", "created_utc": c["created_utc"],
                     "community": c["community"], "text": f["text"], "tickers": f["tickers"],
                     "image_kind": f["image_kind"], "pnl_pct": f["pnl_pct"], "pnl_usd": f["pnl_usd"],
                     "options": f["options"], "brokerage": f["brokerage"], "ocr_conf": conf, "ocr_lines": len(lines),
                     "sha1": hashlib.sha1(blob).hexdigest()[:16], "host": urlparse(c["url"]).netloc,
                     "reader_version": READER_VERSION})
    n = A.write_rows("reddit_images", rows, tag=False) if rows else 0
    left = max(0, len(todo) - len(rows) - failed - ocr_failed)
    # an image host refusing the runner is "blocked" (shown in the weekly digest); an OCR engine that fails on every
    # image it got is "failed" (a health-check warning), so a broken reader can't hide behind "blocked"
    if ocr_failed and not rows:
        status = "failed"
    elif ocr_failed:
        status = "partial"
    else:
        status = "ok" if rows or not failed else "blocked"
    detail = (f"{n} images read of {len(todo)} waiting" + (f", {failed} could not be fetched" if failed else "")
              + (f", {ocr_failed} could not be read ({ocr_err})" if ocr_failed else "")
              + (f", {left} left for next run" if left else "")
              + ("; " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) if kinds else ""))
    A.log_run("reddit_images", n, status, time.time() - t0, detail)
    return {"rows": n, "status": status, "detail": detail}
