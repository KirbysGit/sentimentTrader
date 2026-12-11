"""Quick reachability check of every free source the nightly job uses. Never fails the job: it only prints a
table (and adds it to the GitHub job summary), so a blocked source is visible at a glance.

From backend/:  python scripts/ci/check_sources.py
"""
from __future__ import annotations

import os
import time
from datetime import date, timedelta

import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}


def _yahoo():
    import yfinance as yf
    df = yf.download("SPY", period="5d", progress=False, auto_adjust=False)
    return f"{len(df)} rows" if len(df) else None


def _yahoo_options():
    import yfinance as yf
    exp = yf.Ticker("AAPL").options
    return f"{len(exp)} expiries" if exp else None


def _nasdaq():
    d = date.today() + timedelta(days=1)
    h = dict(UA, Accept="application/json", Origin="https://www.nasdaq.com", Referer="https://www.nasdaq.com/")
    r = requests.get("https://api.nasdaq.com/api/calendar/earnings", params={"date": d.isoformat()}, headers=h, timeout=20)
    return f"HTTP {r.status_code}" if r.ok else None


def _fred():
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10", headers=UA, timeout=20)
    return f"{len(r.text.splitlines())} rows" if r.ok else None


def _wikipedia():
    r = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=UA, timeout=20)
    return f"HTTP {r.status_code}" if r.ok else None


def _reddit():
    if not os.getenv("REDDIT_CLIENT_ID"):
        return "skipped (no REDDIT_CLIENT_ID secret)"
    import praw
    from src.a_social.reddit_collector import _env
    r = praw.Reddit(client_id=_env("REDDIT_CLIENT_ID"), client_secret=_env("REDDIT_CLIENT_SECRET"),
                    refresh_token=_env("REFRESH_TOKEN"), user_agent="script:MarketSentiment:v1 (healthcheck)")
    n = sum(1 for _ in r.subreddit("stocks").new(limit=5))
    return f"{n} posts" if n else None


def _alpaca():
    key = os.getenv("ALPACA_PAPER_API_KEY")
    if not key:
        return "skipped (no ALPACA_PAPER_API_KEY secret)"
    h = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": os.getenv("ALPACA_PAPER_SECRET_KEY", "")}
    r = requests.get("https://paper-api.alpaca.markets/v2/clock", headers=h, timeout=20)
    return f"HTTP {r.status_code}" if r.ok else None


def _sec():
    from src.i_pipeline.alt.http import Polite
    if not os.getenv("RTSA_SEC_USER_AGENT"):
        return "skipped (no RTSA_SEC_USER_AGENT secret: SEC needs a contact address)"
    r = Polite().get("https://www.sec.gov/Archives/edgar/daily-index/")
    if r.status_code == 403 and b"Rate Threshold" in r.content:
        return None
    return f"HTTP {r.status_code}" if r.ok else None


def _finra():
    r = requests.post("https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest",
                      json={"limit": 1}, headers={"Accept": "application/json"}, timeout=20)
    return f"HTTP {r.status_code}" if r.ok else None


def _house():
    r = requests.get(f"https://disclosures-clerk.house.gov/public_disc/financial-pdfs/{date.today().year}FD.zip", timeout=30)
    return f"{len(r.content) // 1024} KB" if r.ok else None


def _pageviews():
    from src.i_pipeline.alt.http import Polite
    r = Polite().get("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
                     f"Apple_Inc./daily/{date.today() - timedelta(days=5):%Y%m%d}/{date.today() - timedelta(days=1):%Y%m%d}")
    return f"HTTP {r.status_code}" if r.ok else None


def _stocktwits():
    # free public endpoint, no key; Stocktwits closed new developer sign-ups, so this may be blocked (Cloudflare).
    from src.a_social.stocktwits import probe
    return probe()


def _bluesky():
    from src.a_social.bluesky import probe
    return probe()


def _arctic_shift():
    # Reddit author backfill (src/a_social/reddit_authors.py) asks posts/ids; the gap backfill asks posts/search
    h = {"User-Agent": "rtsa-research/1.0"}
    r = requests.get("https://arctic-shift.photon-reddit.com/api/posts/ids", params={"ids": "1h1a8bq,1h1a7xx",
                     "fields": "id,author,author_fullname"}, headers=h, timeout=30)
    r2 = requests.get("https://arctic-shift.photon-reddit.com/api/posts/search",
                      params={"subreddit": "stocks", "after": "2026-11-01", "before": "2026-11-02", "limit": 5},
                      headers=h, timeout=30)
    detail = f"ids HTTP {r.status_code}, search HTTP {r2.status_code}"
    if not (r.ok and r2.ok):
        raise RuntimeError(detail + f" ({r2.text[:80]!r})")
    return f"{detail}, {len((r2.json() or {}).get('data') or [])} posts"


CHECKS = [("Yahoo prices", _yahoo), ("Yahoo options", _yahoo_options), ("Nasdaq earnings", _nasdaq),
          ("FRED", _fred), ("Wikipedia S&P list", _wikipedia), ("Reddit API", _reddit), ("Alpaca paper", _alpaca),
          ("SEC EDGAR (insider)", _sec), ("FINRA short interest", _finra), ("House disclosures (congress)", _house),
          ("Wikipedia page views", _pageviews),
          ("Stocktwits (public)", _stocktwits), ("Bluesky search", _bluesky), ("Arctic Shift (Reddit archive)", _arctic_shift)]


def main() -> None:
    rows = []
    for name, fn in CHECKS:
        t0 = time.time()
        try:
            res = fn()
            ok = res is not None
            detail = res or "no data"
        except Exception as ex:
            ok, detail = False, f"{type(ex).__name__}: {str(ex)[:120]}"
        rows.append((name, "ok" if ok else "BLOCKED/FAILED", detail, f"{time.time() - t0:.1f}s"))
    lines = ["| source | status | detail | time |", "|---|---|---|---|"] + [f"| {' | '.join(r)} |" for r in rows]
    print("\n".join(lines))
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("### Data sources\n\n" + "\n".join(lines) + "\n\n")


if __name__ == "__main__":
    main()
