"""Quick reachability check of every free source the nightly job uses. Never fails the job: it only prints a
table (and adds it to the GitHub job summary), so a blocked source is visible at a glance.

From backend/:  python scripts/ci/check_sources.py
"""
from __future__ import annotations

import os
import time
from datetime import date, timedelta

import requests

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
    r = praw.Reddit(client_id=os.getenv("REDDIT_CLIENT_ID"), client_secret=os.getenv("REDDIT_CLIENT_SECRET"),
                    refresh_token=os.getenv("REFRESH_TOKEN"), user_agent="script:MarketSentiment:v1 (healthcheck)")
    n = sum(1 for _ in r.subreddit("stocks").new(limit=5))
    return f"{n} posts" if n else None


def _alpaca():
    key = os.getenv("ALPACA_PAPER_API_KEY")
    if not key:
        return "skipped (no ALPACA_PAPER_API_KEY secret)"
    h = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": os.getenv("ALPACA_PAPER_SECRET_KEY", "")}
    r = requests.get("https://paper-api.alpaca.markets/v2/clock", headers=h, timeout=20)
    return f"HTTP {r.status_code}" if r.ok else None


CHECKS = [("Yahoo prices", _yahoo), ("Yahoo options", _yahoo_options), ("Nasdaq earnings", _nasdaq),
          ("FRED", _fred), ("Wikipedia S&P list", _wikipedia), ("Reddit API", _reddit), ("Alpaca paper", _alpaca)]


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
