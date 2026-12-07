"""Wikipedia page views per company (free, Wikimedia REST API, daily since July 2015).

Why: how many people look a company up is a clean, long stand-in for retail attention. Reddit and news
give us months of history; page views give us ten years.

1. Map ticker -> English Wikipedia article: today's S&P 500 table on Wikipedia, plus (for former members
   and anything else we price) SEC's company name -> Wikipedia search. Redirects are resolved.
2. Download daily human ("user" agent) views per article, the whole history in one request each.

Timing: a day's views are counted in UTC and published the next day, so day D's evening run only uses
views through D-1 (see sources/wiki.py).
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Dict, List, Optional
from urllib.parse import quote

import pandas as pd

from .. import paths
from .http import Polite

API = "https://en.wikipedia.org/w/api.php"
PV = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
      "{title}/daily/{start}/{end}")
FIRST_DAY = "20150701"


def _http() -> Polite:
    # one request at a time (Wikimedia policy); busy shared addresses get 429 + Retry-After, which we honour.
    return Polite(min_gap=0.5, retries=10)


def sp500_table(http: Optional[Polite] = None) -> pd.DataFrame:
    http = http or _http()
    r = http.get(API, params={"action": "parse", "page": "List of S&P 500 companies", "prop": "wikitext",
                              "format": "json", "formatversion": 2})
    text = r.json()["parse"]["wikitext"]
    rows = []
    for m in re.finditer(r"\{\{(?:NyseSymbol|NasdaqSymbol|BZX link|Cboe link)\|([A-Za-z.\-]+)\}\}\s*\n\|\|\s*\[\[([^\]|]+)", text):
        rows.append({"ticker": m.group(1).upper().replace(".", "-"), "title": m.group(2).strip(), "how": "sp500_table"})
    return pd.DataFrame(rows).drop_duplicates("ticker")


def search_title(name: str, http: Polite) -> Optional[str]:
    """Best Wikipedia article for a company name (first search hit), or None."""
    clean = re.sub(r"\b(inc|corp|corporation|co|ltd|plc|holdings?|group|company|class [a-c])\b\.?", " ", name, flags=re.I)
    clean = re.sub(r"[^\w&' ]", " ", clean).strip()
    if not clean:
        return None
    r = http.get(API, params={"action": "query", "list": "search", "srsearch": f"{clean} company",
                              "srlimit": 1, "format": "json", "formatversion": 2})
    hits = r.json().get("query", {}).get("search", []) if r.status_code == 200 else []
    return hits[0]["title"] if hits else None


def resolve_redirects(titles: List[str], http: Polite) -> Dict[str, str]:
    out = {}
    for i in range(0, len(titles), 50):
        chunk = titles[i:i + 50]
        r = http.get(API, params={"action": "query", "titles": "|".join(chunk), "redirects": 1, "format": "json",
                                  "formatversion": 2})
        q = r.json().get("query", {})
        norm = {n["from"]: n["to"] for n in q.get("normalized", [])}
        red = {n["from"]: n["to"] for n in q.get("redirects", [])}
        for t in chunk:
            u = norm.get(t, t)
            out[t] = red.get(u, u)
    return out


def build_map(tickers: List[str], names: Optional[Dict[str, str]] = None, verbose: bool = True) -> pd.DataFrame:
    """ticker -> article. Keeps rows already on disk (so a manual fix in wiki_articles.csv sticks)."""
    http = _http()
    paths.ensure_dirs()
    old = pd.read_csv(paths.wiki_map_path) if paths.wiki_map_path.exists() else pd.DataFrame(columns=["ticker", "title", "how"])
    have = set(old["ticker"])
    new = []
    try:
        sp = sp500_table(http)
        new.append(sp[~sp["ticker"].isin(have)])
        have |= set(sp["ticker"])
    except Exception as ex:
        print(f"  wiki: S&P 500 table unavailable ({ex})")
    for t in tickers:
        if t in have or not names or not names.get(t):
            continue
        title = search_title(names[t], http)
        if title:
            new.append(pd.DataFrame([{"ticker": t, "title": title, "how": f"search:{names[t]}"}]))
            have.add(t)
    m = pd.concat([old] + new, ignore_index=True).drop_duplicates("ticker", keep="first")
    red = resolve_redirects(sorted(set(m["title"])), http)
    m["title"] = m["title"].map(lambda x: red.get(x, x))
    m.to_csv(paths.wiki_map_path, index=False)
    if verbose:
        print(f"  wiki: {len(m)} tickers mapped to articles")
    return m


def fetch_views(titles: List[str], start: str = FIRST_DAY, end: Optional[str] = None, http: Optional[Polite] = None,
                verbose: bool = False) -> pd.DataFrame:
    http = http or _http()
    end = end or (date.today() - timedelta(days=1)).strftime("%Y%m%d")
    frames = []
    for i, t in enumerate(titles):
        r = http.get(PV.format(title=quote(t.replace(" ", "_"), safe=""), start=start, end=end))
        if r.status_code == 200:
            items = r.json().get("items", [])
            frames.append(pd.DataFrame({"title": t, "date": [x["timestamp"][:8] for x in items],
                                        "views": [x["views"] for x in items]}))
        if verbose and (i + 1) % 100 == 0:
            print(f"    wiki views: {i + 1}/{len(titles)} articles")
    d = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["title", "date", "views"])
    d["date"] = pd.to_datetime(d["date"], format="%Y%m%d")
    return d


MAX_NEW_PER_RUN = 150   # full histories for new articles; the first-time backfill is spread over a few nights


def fetch_wiki(tickers: Optional[List[str]] = None, names: Optional[Dict[str, str]] = None, verbose: bool = True,
               max_new: int = MAX_NEW_PER_RUN) -> str:
    """Nightly: refresh the map weekly-ish, add new days for every article (full history for new ones)."""
    paths.ensure_dirs()
    if tickers is None:
        from ..universe import price_symbols
        tickers = price_symbols()
    m = build_map(tickers, names, verbose=verbose) if not paths.wiki_map_path.exists() or names else pd.read_csv(paths.wiki_map_path)
    titles = sorted(set(m["title"]))
    old = pd.read_csv(paths.wiki_views_path, parse_dates=["date"]) if paths.wiki_views_path.exists() else pd.DataFrame(columns=["title", "date", "views"])
    http = _http()
    have = set(old["title"])
    frames = [old]
    new_titles = [t for t in titles if t not in have][:max_new]
    if new_titles:
        if verbose:
            print(f"  wiki: full history for {len(new_titles)} articles")
        frames.append(fetch_views(new_titles, http=http, verbose=verbose))
    if have:
        start = (old["date"].max() - pd.Timedelta(days=3)).strftime("%Y%m%d")
        frames.append(fetch_views(sorted(have & set(titles)), start=start, http=http))
    d = pd.concat([f for f in frames if len(f)], ignore_index=True).drop_duplicates(["title", "date"], keep="last")
    d.to_csv(paths.wiki_views_path, index=False)
    return f"{d['title'].nunique()} articles, through {d['date'].max():%Y-%m-%d}" if len(d) else "no views"
