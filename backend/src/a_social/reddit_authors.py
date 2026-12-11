"""Who wrote each stored Reddit post: author ids for the history we already have, from the free Arctic Shift
archive (arctic-shift.photon-reddit.com, no key; up to 500 ids per request).

The live collector never kept authors, so the ~10 months of stored posts have none. The author-history variants
in src/l_nlp/variants.py ("is this person usually sarcastic / meme-y?") need them to be testable on the
pre-holdout period instead of waiting a year. New posts get their author from the wide archive
(src/a_social/reddit_archive.py) directly.

Output: data/nlp/reddit_post_authors.csv.gz with post_id (no t3_ prefix), author, author_id (t2_...).
A post the archive does not know is stored with author '' so it is not asked again. Resumable with a time
budget; research only (the evening run does not call it).
"""
from __future__ import annotations

import time
from typing import Dict, Optional

import pandas as pd
import requests

from src.i_pipeline import paths as P

API = "https://arctic-shift.photon-reddit.com/api/posts/ids"
UA = {"User-Agent": "rtsa-research/1.0 (author backfill)"}
BATCH = 500
path = P.data_dir / "nlp" / "reddit_post_authors.csv.gz"
COLS = ["post_id", "author", "author_id"]


def load() -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLS)
    try:
        return pd.read_csv(path, dtype=str).fillna("")
    except Exception:
        return pd.DataFrame(columns=COLS)


def _fetch(ids, session=None) -> list:
    s = session or requests
    for i in range(6):
        r = s.get(API, params={"ids": ",".join(ids), "fields": "id,author,author_fullname"}, headers=UA, timeout=60)
        if r.status_code == 429:
            wait = float(r.headers.get("X-RateLimit-Reset", 5 * (i + 1)) or 5)
            time.sleep(min(max(wait, 1.0), 60.0))
            continue
        if r.status_code >= 500:
            time.sleep(3 * (i + 1))
            continue
        r.raise_for_status()
        return (r.json() or {}).get("data") or []
    raise RuntimeError("archive kept refusing (rate limit / server errors)")


def backfill(budget_s: float = 1200, session=None, post_ids: Optional[list] = None) -> Dict:
    t0 = time.time()
    if post_ids is None:
        from src.l_nlp.texts import load_posts
        post_ids = load_posts()["post_id"].astype(str).tolist()
    have = load()
    todo = [p for p in dict.fromkeys(post_ids) if p and p not in set(have["post_id"])]
    new_rows, calls = [], 0
    try:
        for i in range(0, len(todo), BATCH):
            if time.time() - t0 > budget_s:
                break
            chunk = todo[i:i + BATCH]
            got = {str(d.get("id")): d for d in _fetch(chunk, session)}
            calls += 1
            for pid in chunk:
                d = got.get(pid) or {}
                a = str(d.get("author") or "")
                new_rows.append({"post_id": pid, "author": "" if a in ("[deleted]", "None") else a,
                                 "author_id": str(d.get("author_fullname") or "")})
    finally:
        if new_rows:
            path.parent.mkdir(parents=True, exist_ok=True)
            out = pd.concat([have, pd.DataFrame(new_rows)], ignore_index=True).drop_duplicates("post_id", keep="last")
            out.to_csv(path, index=False, compression="gzip")
    found = sum(1 for r in new_rows if r["author"])
    return {"asked": len(new_rows), "found": found, "calls": calls,
            "left": max(len(todo) - len(new_rows), 0), "seconds": round(time.time() - t0)}
