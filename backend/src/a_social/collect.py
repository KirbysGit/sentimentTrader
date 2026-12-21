"""Evening step `social`: run the storage-only social collectors, each in its own try, each with a time budget.

    reddit_archive   wide Reddit archive: whole posts + comments with author ids, more subreddits, every flair
    stocktwits       public symbol streams (may be blocked; see stocktwits.py)
    bluesky          cashtag + theme search

Nothing here feeds the model, the ledger or the paper book (feature freeze until the locked holdout ends). It
only fills data/social_archive/ for research and logs one row per collector to
data/social_state/collection_log.csv (read by the weekly digest).

Switches (env): RTSA_SOCIAL=0 turns the whole step off; RTSA_SOCIAL_SOURCES=reddit_archive,bluesky runs only
those; RTSA_SOCIAL_BUDGET_MIN (default 25) is the total minutes for the step.
"""
from __future__ import annotations

import os
import time
from typing import Dict

SOURCES = ("reddit_archive", "stocktwits", "bluesky", "reddit_images")
# share of the total budget each collector may use (reddit: 1/5 posts + 3/5 comments of its share)
# reddit_images (reading screenshots, image_reader.py) runs last on a small share; RTSA_IMAGES=0 turns it off
SHARES = {"reddit_archive": 0.52, "stocktwits": 0.15, "bluesky": 0.23, "reddit_images": 0.10}


def enabled() -> bool:
    return os.getenv("RTSA_SOCIAL", "1").strip().lower() not in ("0", "false", "no", "off")


def selected():
    raw = os.getenv("RTSA_SOCIAL_SOURCES", "").strip()
    if not raw:
        return list(SOURCES)
    return [s for s in (x.strip() for x in raw.split(",")) if s in SOURCES]


def run(budget_min: float = None) -> Dict[str, Dict]:
    budget_s = 60.0 * float(budget_min if budget_min is not None else os.getenv("RTSA_SOCIAL_BUDGET_MIN", "25"))
    out: Dict[str, Dict] = {}
    start = time.time()
    for name in selected():
        left = budget_s - (time.time() - start)      # one shared deadline: a slow collector shortens the next ones
        if left <= 30:
            out[name] = {"rows": 0, "status": "skipped", "detail": "step budget used"}
            continue
        b = min(budget_s * SHARES[name], left)
        t0 = time.time()
        try:
            if name == "reddit_archive":
                if not os.getenv("REDDIT_CLIENT_ID"):
                    out[name] = {"rows": 0, "status": "skipped", "detail": "no Reddit credentials"}
                    continue
                from .reddit_archive import collect
                out[name] = collect(posts_budget_s=b / 4, comments_budget_s=3 * b / 4)
            elif name == "stocktwits":
                from .stocktwits import collect
                out[name] = collect(budget_s=b)
            elif name == "bluesky":
                from .bluesky import collect
                out[name] = collect(budget_s=b)
            elif name == "reddit_images":
                from .image_reader import collect
                out[name] = collect(budget_s=b)
        except Exception as ex:   # collectors already catch their own errors; this is the last net
            out[name] = {"rows": 0, "status": "failed", "detail": f"{type(ex).__name__}: {str(ex)[:150]}"}
        out[name]["seconds"] = round(time.time() - t0)
    return out


def summary(res: Dict[str, Dict]) -> str:
    return "; ".join(f"{k}: {v.get('rows', 0)} rows {v.get('status', '?')}" for k, v in res.items())
