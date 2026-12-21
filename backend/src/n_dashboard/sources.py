"""Source views: one deep page per input source (Research > Sources on Cense), Reddit first.

Colin (Dec 14 2026): "say you click on Reddit ... what subreddits are we pulling from? What is the hype per subreddit?
... what's the voice out of this subreddit? What's popular in this subreddit? What are some less confident things that
are kind of appearing across every subreddit that might have some sort of news for us to consider?" And the standard
behind it: **be preventative, not responsive.** A news story is a reaction; what we want to see is the talk that
builds up *before* the story. So every view here says, for each name, whether the talk came before the news or after.

    reddit      every subreddit we pull (7 that feed the Reddit input + 15 stored for research), each with its activity
                against its own normal, its voice (meme, research, questions, news links; bullish or bearish lean),
                its top flairs, what it is talking about and its most-engaged posts; plus "early spread": names that
                are not loud anywhere yet but are quietly turning up in several subreddits at once, with whether the
                news has caught up and how many different people are doing the talking
    stocktwits  what we pull (symbol streams for the names on tonight's watch list), the loudest and fastest-rising
                names by unique authors, and the self-labelled bullish share
    bluesky     cashtag search for the watch list plus broad theme phrases; names found only by the theme search
                (nobody asked about them) are the discovery part
    news        what the free feed covers (publishers, roundups vs real stories) and, for names in the news, whether
                the crowd was already talking before the first headline ("crowd first") or only after

Sources: the social archive (data/social_archive: all 22 subreddits with author ids and flairs since Dec 11 2026,
Stocktwits, Bluesky), the processed Reddit posts of the 7 core subreddits (data/processed/reddit: 70+ days, the
baseline for "normal" before the archive started), Alpaca news and daily prices.

**Display only.** Nothing here feeds the feature store, the model, the ledger or the paper book. The feature freeze is
on and the locked holdout (2026-12-07 .. 2027-06-07) must not be used to tune anything, so every rule below is a
hand-set display rule, not a fitted one. The per-subreddit and early-spread *features* this page suggests are research
candidates for after the holdout (docs/ARCHITECTURE.md, "Research candidates from the source views"), tested only on
pre-holdout Reddit history.

Like the Market page, the archive is only on disk during the nightly, so the nightly saves the section to
data/reports/sources.json and a site-only rebuild reuses it when it is for the same prices date.
"""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.i_pipeline import paths
from src.a_social import post_kinds as PK
from src.a_social import themes as TH

# ---- fixed display rules (hand-set, never fitted) ----------------------------------------------------------
RECENT_DAYS = 3            # "now" = the last 3 days
BASE_DAYS = 28             # "normal" = the 28 days before that
MIN_BASE_DAYS = 7          # fewer days of history than this: no "normal" yet
VOICE_DAYS = 7             # voice, flairs and top posts use a week (a 3-day voice is too jumpy)
VOICE_MAX_POSTS = 400      # newest posts per subreddit read for the voice (keeps the nightly fast)
VOICE_MIN_POSTS = 15       # below this a subreddit's voice is "too few posts"
LEAN_MIN = 10              # posts with a clear direction needed before calling a lean
LEAN_CUT = 0.15            # average meme direction beyond +/- this = leans bullish / bearish
POPULAR_TOP = 5            # names per subreddit
TOP_POSTS = 3              # posts per subreddit
RISING_RATIO = 2.0         # at least 2x its normal = rising (same as the Market page)
MIN_FOR_RATIO = 5          # fewer posts than this in 3 days: a "x normal" would be noise, so none is shown
MOVED = 10.0               # % vs SPY over 5 days: the price has already moved (the talk may be late)
SPREAD_MIN_SUBS = 3        # early spread: in at least this many subreddits in the last 3 days ...
LOUD_TOP = 15              # ... while NOT among the 15 most-posted-about names overall (quiet, not loud)
SPREAD_TOP = 15
MOOD_MIN_POSTS = 15        # crowd mood: a subreddit needs this many posts in the last 3 days to show its mix ...
MOOD_MIN_BASE = 40         # ... and this many in its normal window to compare against
RESULTS_TOP = 8            # result posts (gains, losses, YOLOs) listed, by engagement
NEWCOMER_MIN_DAYS = 7      # days of author history before "new faces" means anything
NEWS_LOOKBACK_DAYS = 7     # headlines this long before the first talk count as "the news came first"
CROWD_FIRST_DAYS = 5       # news view: Reddit posts in the 5 days before a first headline
CROWD_FIRST_POSTS = 3      # ... at least this many posts ...
CROWD_FIRST_SUBS = 2       # ... in at least this many subreddits = "crowd first"
TEXT_CHARS = 3000          # characters of a post read for tickers
FUNDS = {"SPY", "QQQ", "IWM", "DIA", "VOO", "VTI", "SMH", "GLD", "SLV", "TLT", "HYG", "SQQQ", "TQQQ", "UVXY", "VIX",
         "SPX", "NDX", "ARKK", "SCHD", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLC", "XLRE"}
_MINOR = re.compile(r"(?:stocks? (?:moving|to watch|making)|top (?:gainers|losers)|\bmovers\b|price target|maintains|"
                    r"reiterates|initiates coverage|options activity|unusual options|earnings scheduled|mid-?day|"
                    r"pre-?market|after-?hours)", re.I)

STANDARD = ("Preventative, not responsive. A headline is the market reacting; we want the talk that builds before it. "
            "Each name here says whether the crowd got there before the news or after it.")


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


_CUTOFF: Optional[pd.Timestamp] = None


def _cutoff() -> pd.Timestamp:
    """The report's "as of": 6 PM New York on the last priced session (when the nightly is meant to run). GitHub often
    starts the run the next morning, so anything posted or published after this belongs to the next night's report,
    not this one. Falls back to now when there are no prices."""
    return _CUTOFF if _CUTOFF is not None else _now()


def report_cutoff(prices_through: Optional[str]) -> pd.Timestamp:
    from src.i_pipeline.news import EVENING_RUN_HOUR
    now = _now()
    if not prices_through:
        return now
    c = (pd.Timestamp(prices_through) + pd.Timedelta(hours=EVENING_RUN_HOUR)).tz_localize("America/New_York").tz_convert("UTC")
    return min(c, now)


def sources_path():
    return paths.reports_dir / "sources.json"


def _archive_dir():
    return paths.data_dir / "social_archive"


def _num(v, d: int = 3):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, d)


def _pct(part, whole):
    return _num(100.0 * part / whole, 1) if whole else None


def _ny_day(t: pd.Series) -> pd.Series:
    return t.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()


# ---- reading ---------------------------------------------------------------------------------------------------

def _read_archive(kind: str, days: int, columns: List[str]) -> pd.DataFrame:
    """Rows of one archive kind from the last `days` collected days (only the columns asked for that exist)."""
    root = _archive_dir()
    if not root.exists():
        return pd.DataFrame(columns=columns)
    files = sorted(root.glob(f"*/{kind}/*.csv.gz"))[-(days + 2):]
    parts = []
    for f in files:
        try:
            parts.append(pd.read_csv(f, dtype=str, usecols=lambda c: c in columns))
        except Exception:
            continue
    if not parts:
        return pd.DataFrame(columns=columns)
    d = pd.concat(parts, ignore_index=True)
    for c in columns:
        if c not in d.columns:
            d[c] = np.nan
    return d.drop_duplicates("id", keep="first") if "id" in d.columns else d


@lru_cache(maxsize=1)
def _known_symbols() -> frozenset:
    """Every listed equity and ETF symbol (backend/tickers), for the light ticker reader."""
    out = set()
    try:
        from src.utils.path_config import tickers_dir
        for f in ("equities.csv", "etfs.csv"):
            p = tickers_dir / f
            if p.exists():
                out |= set(pd.read_csv(p, usecols=["symbol"])["symbol"].dropna().astype(str).str.upper())
    except Exception:
        pass
    return frozenset(s for s in out if re.fullmatch(r"[A-Z]{1,5}(?:-[A-Z])?", s))


_UPPER = re.compile(r"(?<![A-Za-z0-9$/'])([A-Z]{2,5})(?![A-Za-z0-9])")


def read_tickers(text: str, resolver=None) -> List[str]:
    """Light ticker reader for archived posts: $cashtags always; plain upper-case symbols (2-5 letters) only if they
    are listed AND pass the same collision gate as the live extractor (src/utils/ticker_resolver.py), so "IMO", "CEO",
    "DD" or an everyday word in capitals doesn't count. Company names are not matched here (the live 6 PM extractor
    does that for the 7 core subreddits)."""
    from src.a_social.archive import cashtags
    from src.i_pipeline.universe import REDDIT_ALIASES, REDDIT_AMBIGUOUS
    t = str(text or "")[:TEXT_CHARS]
    if resolver is None:
        resolver = _resolver()
    known = _known_symbols()
    tags = set(cashtags(t))
    out = [s for s in tags]
    for m in _UPPER.findall(t):
        if m in tags or m in out or m not in known or m in REDDIT_AMBIGUOUS:
            continue
        if resolver.accept(m, t):
            out.append(m)
    return list(dict.fromkeys(REDDIT_ALIASES.get(s, s) for s in out))


@lru_cache(maxsize=1)
def _resolver():
    from src.utils.ticker_resolver import TickerResolver
    return TickerResolver()


def reddit_posts(days: int) -> pd.DataFrame:
    """Reddit posts from the last `days` days: the wide archive (all 22 subreddits, author ids, flairs, tags) first,
    then the processed posts of the 7 core subreddits for days before the archive started (resolved tickers, no
    authors). Columns: id, sub, created (UTC), day (New York date), author, title, text, flair, score, comments,
    permalink, tags, tickers (list)."""
    from src.a_social.reddit_archive import SUBS
    cols = ["id", "author_id", "created_utc", "collected_utc", "community", "text", "title", "flair", "score",
            "num_comments", "permalink", "tags", "stickied", "domain", "post_hint", "is_gallery", "image_urls"]
    a = _read_archive("reddit_posts", days + 2, cols)
    parts = []
    if len(a):
        a = a.copy()
        t = pd.to_datetime(a["created_utc"], utc=True, errors="coerce", format="mixed")
        a["created"] = t.fillna(pd.to_datetime(a["collected_utc"], utc=True, errors="coerce", format="mixed"))
        a = a[a["stickied"].astype(str).str.lower() != "true"]          # mod pins (daily threads) aren't the crowd
        res = _resolver()
        a["tickers"] = [read_tickers(x, res) for x in a["text"].fillna("")]
        parts.append(pd.DataFrame({
            "id": a["id"].astype(str), "sub": a["community"].fillna("").str.lower(), "created": a["created"],
            "author": a["author_id"].fillna(""), "title": a["title"].fillna(""), "text": a["text"].fillna(""),
            "flair": a["flair"].fillna(""), "score": pd.to_numeric(a["score"], errors="coerce").fillna(0),
            "comments": pd.to_numeric(a["num_comments"], errors="coerce").fillna(0),
            "permalink": a["permalink"].fillna(""), "tags": a["tags"], "tickers": a["tickers"], "src": "archive",
            "image": [PK.is_image(d, h, g) for d, h, g in zip(a["domain"].fillna(""), a["post_hint"].fillna(""),
                                                               a["is_gallery"].fillna(""))],
            "n_images": a["image_urls"].fillna("").map(lambda u: len([x for x in str(u).split("|") if x]))}))
    try:
        from src.l_nlp.texts import load_posts, post_tickers
        p = load_posts()
    except Exception:
        p = pd.DataFrame()
    if len(p):
        lo = _cutoff() - pd.Timedelta(days=days + 2)
        p = p[(p["created_at"] >= lo) & (p["created_at"] <= _cutoff())]
        if len(p):
            try:
                pt = post_tickers(p, backfill=False)
                from src.i_pipeline.universe import REDDIT_ALIASES, REDDIT_AMBIGUOUS
                pt["ticker"] = pt["ticker"].replace(REDDIT_ALIASES)
                pt = pt[~pt["ticker"].isin(REDDIT_AMBIGUOUS)]
                tk = pt.groupby("post_id")["ticker"].agg(lambda s: list(dict.fromkeys(s)))
            except Exception:
                tk = pd.Series(dtype=object)
            title = _core_titles().reindex(p["post_id"].astype(str)).fillna("").values
            parts.append(pd.DataFrame({
                "id": "t3_" + p["post_id"].astype(str), "sub": p["subreddit"], "created": p["created_at"], "author": "",
                "title": title, "text": p["text"], "flair": "", "score": p["engagement"], "comments": 0.0,
                "permalink": "", "tags": np.nan, "tickers": p["post_id"].map(tk).map(lambda x: x if isinstance(x, list) else []),
                "src": "core", "image": False, "n_images": 0}))
    if not parts:
        return pd.DataFrame(columns=["id", "sub", "created", "day", "author", "title", "text", "flair", "score",
                                     "comments", "permalink", "tags", "tickers", "src", "image", "n_images", "kind",
                                     "themes"])
    d = pd.concat(parts, ignore_index=True).drop_duplicates("id", keep="first")   # archive row wins (it has the author)
    d = d.dropna(subset=["created"])
    d = d[d["created"] <= _cutoff()]
    d = d[d["sub"].isin({s.lower() for s in SUBS})]
    d["day"] = _ny_day(d["created"])
    # unknown author (core posts from before the archive, deleted accounts) stays unknown: it never counts as a person
    d["author"] = d["author"].fillna("").astype(str).replace("", np.nan)
    # what kind of post it is and which themes it touches, without needing a ticker (src/a_social/post_kinds.py,
    # themes.py: cheap fixed rules, display only)
    d["image"] = d["image"].fillna(False).astype(bool)
    d["kind"] = [PK.kind(t, x, f, i) for t, x, f, i in zip(d["title"].astype(str), d["text"].astype(str),
                                                           d["flair"].fillna("").astype(str), d["image"])]
    d["themes"] = [TH.themes(f"{t}\n{str(x)[:1500]}") for t, x in zip(d["title"].astype(str), d["text"].astype(str))]
    return d.reset_index(drop=True)


def _core_titles() -> pd.Series:
    """post_id -> title, read from the processed posts' own title column (never the first line of the body)."""
    try:
        from src.l_nlp.texts import posts_path
        t = pd.read_csv(posts_path, usecols=["post_id", "title"], dtype={"post_id": str})
        return t.drop_duplicates("post_id", keep="last").set_index("post_id")["title"].fillna("").astype(str)
    except Exception:
        return pd.Series(dtype=str)


def _news(days: int) -> pd.DataFrame:
    try:
        from src.i_pipeline.news import load_news
        n = load_news(start=(_cutoff() - pd.Timedelta(days=days)).isoformat())
        n = n[n["created_at"] <= _cutoff()]
    except Exception:
        return pd.DataFrame()
    if n.empty:
        return n
    n = n.copy()
    n["syms"] = (n["symbols"].fillna("").astype(str).str.upper().str.replace(".", "-", regex=False).str.split("|")
                 .map(lambda x: [s for s in x if s and s != "NAN"]))
    return n


def _closes_all() -> pd.DataFrame:
    """Last 8 sessions of closes for every priced name (prices_daily + the small-cap file)."""
    files = [p for p in (paths.prices_path, paths.market_dir / "prices_smallcap.csv.gz") if p.exists()]
    spy_days = set()
    for f in files:          # pass 1: SPY's sessions (date + ticker columns only)
        try:
            for ch in pd.read_csv(f, usecols=["date", "ticker"], chunksize=500_000):
                spy_days |= set(ch.loc[ch["ticker"] == "SPY", "date"].astype(str).str[:10])
        except Exception:
            continue
    last = set(sorted(spy_days)[-8:])
    if not last:
        return pd.DataFrame()
    parts = []
    for f in files:          # pass 2: keep only those 8 sessions, chunk by chunk
        try:
            for ch in pd.read_csv(f, usecols=lambda c: c in ("date", "ticker", "close", "adj_close"), chunksize=500_000):
                ch = ch.assign(date=ch["date"].astype(str).str[:10])
                parts.append(ch[ch["date"].isin(last)])
        except Exception:
            continue
    if not parts:
        return pd.DataFrame()
    p = pd.concat(parts)
    px = p["adj_close"].fillna(p["close"]) if "adj_close" in p.columns else p["close"]
    wide = (p.assign(px=pd.to_numeric(px, errors="coerce"), date=pd.to_datetime(p["date"]))
            .pivot_table(index="date", columns="ticker", values="px", aggfunc="last").sort_index())
    return wide


# ---- Reddit -----------------------------------------------------------------------------------------------------

def _windows(d: pd.DataFrame, last: pd.Timestamp):
    recent = d[d["day"] > last - pd.Timedelta(days=RECENT_DAYS)]
    base = d[(d["day"] <= last - pd.Timedelta(days=RECENT_DAYS)) & (d["day"] > last - pd.Timedelta(days=RECENT_DAYS + BASE_DAYS))]
    return recent, base


def _lean(directions: List[float]) -> Optional[str]:
    v = [x for x in directions if x and abs(x) > 0]
    if len(v) < LEAN_MIN:
        return None
    m = float(np.mean(v))
    return "bullish" if m > LEAN_CUT else "bearish" if m < -LEAN_CUT else "mixed"


def _voice(posts: pd.DataFrame) -> dict:
    """What a subreddit sounds like over the last week: share of posts tagged meme / research (dd) / hype / question /
    news / gain-loss screenshots / sarcasm (src/a_social/tags.py, cheap rules), and the bullish/bearish lean of its
    meme language (src/l_nlp/slang.py). One plain sentence on top."""
    n = len(posts)
    if n < VOICE_MIN_POSTS:
        return {"posts": n, "sentence": "Too few posts this week to describe.", "shares": {}, "lean": None}
    posts = posts.sort_values("created").tail(VOICE_MAX_POSTS)
    n = len(posts)
    tags = posts["tags"]
    if tags.isna().any():
        from src.a_social.tags import tag_text
        tags = tags.where(tags.notna(), posts["text"].map(lambda t: tag_text(str(t))))
    split = tags.fillna("").astype(str).str.split("|")
    count = lambda k: int(split.map(lambda x: k in x).sum())
    shares = {k: _pct(count(k), n) for k in ("meme", "dd", "hype", "question", "news", "sarcasm")}
    shares["gain_loss"] = _pct(int(split.map(lambda x: "gain" in x or "loss" in x).sum()), n)
    try:
        from src.l_nlp.slang import score
        lean = _lean([score(str(t))["meme_direction"] for t in posts["text"]])
    except Exception:
        lean = None
    bits = []
    if (shares["meme"] or 0) >= 25:
        bits.append("meme-heavy")
    elif (shares["meme"] or 0) <= 5:
        bits.append("plain-spoken")
    if (shares["dd"] or 0) >= 15:
        bits.append("research-minded")
    if (shares["question"] or 0) >= 35:
        bits.append("mostly questions")
    if (shares["news"] or 0) >= 25:
        bits.append("news-driven")
    if (shares["gain_loss"] or 0) >= 10:
        bits.append("lots of gain and loss screenshots")
    if (shares["hype"] or 0) >= 30:
        bits.append("hype over substance")
    s = ", ".join(bits) if bits else "a mix of styles"
    s = s[0].upper() + s[1:]
    s += f"; {'leans ' + lean if lean in ('bullish', 'bearish') else 'no clear lean' if lean == 'mixed' else 'too little meme talk to call a lean'}."
    return {"posts": n, "sentence": s, "shares": shares, "lean": lean}


def _explode(d: pd.DataFrame) -> pd.DataFrame:
    e = d[["id", "sub", "created", "day", "author", "tickers"]].explode("tickers").rename(columns={"tickers": "ticker"})
    return e[e["ticker"].fillna("").astype(str) != ""]


def _news_timing(tk: str, first_talk: pd.Timestamp, news: pd.DataFrame) -> dict:
    """Did the news come before the talk (responsive) or has the talk got there first (preventative)?"""
    if news.empty:
        return {"timing": "no news feed", "first_headline": None, "headline": None, "lead_h": None}
    n = news[news["syms"].map(lambda x: tk in x and len(x) <= 3)]
    n = n[n["created_at"] >= first_talk - pd.Timedelta(days=NEWS_LOOKBACK_DAYS)].sort_values("created_at")
    if n.empty:
        return {"timing": "no news yet", "first_headline": None, "headline": None, "lead_h": None}
    real = n[~n["headline"].str.contains(_MINOR, na=False)]      # roundups and analyst notes aren't "the news"
    if real.empty:
        return {"timing": "no news yet", "first_headline": None, "headline": None, "lead_h": None}
    first = real.iloc[0]
    lead = (first["created_at"] - first_talk).total_seconds() / 3600.0
    return {"timing": "talk came first" if lead > 0 else "after news", "first_headline": first["created_at"].isoformat()[:19] + "Z",
            "headline": str(first["headline"])[:200], "lead_h": _num(lead, 1)}


def reddit_section(posts: pd.DataFrame, news: pd.DataFrame, moves: pd.DataFrame,
                   images: Optional[pd.DataFrame] = None) -> dict:
    from src.a_social.reddit_archive import CORE, EXTRA
    images = images if images is not None else pd.DataFrame()
    if posts.empty:
        return {"subs": [], "spread": [], "as_of": None}
    last = posts["day"].max()
    recent, base = _windows(posts, last)
    week = posts[posts["day"] > last - pd.Timedelta(days=VOICE_DAYS)]
    ex = _explode(posts)
    ex_recent, ex_base = _windows(ex, last)
    base_days = base.groupby("sub")["day"].nunique()
    headlines_3d = {}
    if not news.empty:
        n3 = news[news["created_at"] > news["created_at"].max() - pd.Timedelta(days=RECENT_DAYS)]
        n3 = n3[n3["syms"].map(len).between(1, 3)].explode("syms")
        headlines_3d = n3.groupby("syms")["id"].nunique().to_dict()

    subs = []
    for name in CORE + EXTRA:
        s = name.lower()
        r, b, w = recent[recent["sub"] == s], base[base["sub"] == s], week[week["sub"] == s]
        bd = int(base_days.get(s, 0))
        normal = (len(b) / bd * RECENT_DAYS) if bd >= MIN_BASE_DAYS else None
        kb_all = b[b["author"].notna()]
        people_normal = None
        if kb_all["day"].nunique() >= MIN_BASE_DAYS:   # distinct known authors per 3-day block, averaged
            blk = (last - kb_all["day"]).dt.days // RECENT_DAYS
            people_normal = float(kb_all.assign(blk=blk).groupby("blk")["author"].nunique().sum()) / blk.nunique()
        er, eb = ex_recent[ex_recent["sub"] == s], ex_base[ex_base["sub"] == s]
        pop = []
        if len(er):
            g = er.groupby("ticker").agg(posts=("id", "nunique"), authors=("author", "nunique")).reset_index()
            g = g.sort_values(["authors", "posts", "ticker"], ascending=[False, False, True]).set_index("ticker")
            g = g[~g.index.isin(FUNDS)].head(POPULAR_TOP)
            bc = eb.groupby("ticker")["id"].nunique()
            # people baseline: distinct known authors per 3-day block, only where the subreddit has author history
            kb = eb[eb["author"].notna()]
            people_base = None
            if kb["day"].nunique() >= MIN_BASE_DAYS:
                blk = (last - kb["day"]).dt.days // RECENT_DAYS
                people_base = kb.assign(blk=blk).groupby(["blk", "ticker"])["author"].nunique().groupby("ticker").sum() / blk.nunique()
            for tk, row in g.iterrows():
                bn = float(bc.get(tk, 0)) / bd * RECENT_DAYS if bd >= MIN_BASE_DAYS else None
                m = moves.loc[tk] if tk in moves.index else None
                pop.append({"ticker": tk, "posts": int(row["posts"]), "authors": int(row["authors"]),
                            "vs_normal": _num((row["posts"] + 1) / (bn + 1), 2) if bn is not None and row["posts"] >= MIN_FOR_RATIO else None,
                            "people_vs_normal": _num((row["authors"] + 1) / (float(people_base.get(tk, 0)) + 1), 2)
                                                if people_base is not None and row["authors"] >= MIN_FOR_RATIO else None,
                            "new_here": bool(bd >= MIN_BASE_DAYS and tk not in bc.index),
                            "headlines_3d": int(headlines_3d.get(tk, 0)),
                            "vs_spy_5d": _num(m.get("vs_spy_5d"), 2) if m is not None else None})
        top = []
        if len(w):
            tw = w.assign(eng=w["score"] + 2 * w["comments"]).sort_values("eng", ascending=False).head(TOP_POSTS)
            for p in tw.itertuples(index=False):
                top.append({"title": str(p.title)[:200], "score": int(p.score), "comments": int(p.comments),
                            "flair": str(p.flair)[:40], "tickers": list(p.tickers)[:3],
                            "url": f"https://www.reddit.com{p.permalink}" if str(p.permalink).startswith("/r/") else None,
                            "at": p.created.isoformat()[:19] + "Z"})
        flairs = []
        if len(w) and (w["flair"] != "").any():
            fc = w.loc[w["flair"] != "", "flair"].value_counts()
            flairs = [{"flair": str(f)[:40], "share": _pct(c, len(w))} for f, c in fc.head(3).items()]
        mood_s = mood(r, b, posts[posts["sub"] == s], last)
        subs.append({"name": name, "key": s, "tier": "core" if name in CORE else "archive", "mood": mood_s,
                     "posts_3d": int(len(r)), "authors_3d": int(r["author"].nunique()),
                     "authors_unknown_3d": int(r["author"].isna().sum()),
                     "people_normal_3d": _num(people_normal, 1),
                     "people_vs_normal": _num((r["author"].nunique() + 1) / (people_normal + 1), 2) if people_normal is not None else None,
                     "normal_3d": _num(normal, 1), "vs_normal": _num((len(r) + 1) / (normal + 1), 2) if normal is not None else None,
                     "history_days": bd, "voice": _voice(w), "flairs": flairs, "popular": pop, "top_posts": top,
                     "names_3d": int(er["ticker"].nunique()) if len(er) else 0})

    return {"as_of": last.date().isoformat(), "window_days": RECENT_DAYS, "base_days": BASE_DAYS, "voice_days": VOICE_DAYS,
            "news_lookback_days": NEWS_LOOKBACK_DAYS,
            "posts_3d": int(len(recent)), "authors_3d": int(recent["author"].nunique()),
            "authors_unknown_3d": int(recent["author"].isna().sum()),
            "archive_from": _archive_start(posts), "subs": subs,
            "mood": mood(recent, base, posts, last), "results": results_posts(recent, images),
            "screenshots": screenshots(images),
            "themes": themes_section(recent, base, int(base["day"].nunique())),
            "kinds_version": PK.KIND_VERSION, "themes_version": TH.THEMES_VERSION,
            "spread": early_spread(ex_recent, ex_base, base_days, posts, news, moves)}


def _shares(kinds: pd.Series) -> dict:
    n = len(kinds)
    vc = kinds.value_counts()
    return {k: _pct(int(vc.get(k, 0)), n) for k in PK.KIND_ORDER}


def _euphoria(sh: dict) -> Optional[float]:
    """Share points of results and bets (gains + YOLOs) minus worry (losses + questions). Display only."""
    if not sh:
        return None
    g = lambda k: sh.get(k) or 0.0
    return _num(g("gain") + g("yolo") - g("loss") - g("question"), 1)


def mood(recent: pd.DataFrame, base: pd.DataFrame, all_posts: pd.DataFrame, last) -> dict:
    """The crowd's mood from the KIND of posts, not their tickers: the mix of gains, losses, YOLOs, research,
    questions, memes... in the last 3 days against the normal window, the share of image posts, and how many of the
    people posting are new faces (no post from them in the archive before the last 3 days). Archive posts only, on
    both sides: the core subreddits' older processed posts carry no flair and no image flag, so mixing them in would
    make the mix look like it changed when only the source did."""
    recent, base = recent[recent["src"] == "archive"], base[base["src"] == "archive"]
    out = {"posts_3d": int(len(recent)), "kinds": None, "kinds_normal": None, "euphoria": None,
           "euphoria_normal": None, "image_%": None, "image_normal_%": None, "newcomers_%": None, "big_wins_3d": 0}
    if len(recent) >= MOOD_MIN_POSTS:
        out["kinds"] = _shares(recent["kind"])
        out["euphoria"] = _euphoria(out["kinds"])
        out["image_%"] = _pct(int(recent["image"].sum()), len(recent))
    if len(base) >= MOOD_MIN_BASE and base["day"].nunique() >= MIN_BASE_DAYS:
        out["kinds_normal"] = _shares(base["kind"])
        out["euphoria_normal"] = _euphoria(out["kinds_normal"])
        out["image_normal_%"] = _pct(int(base["image"].sum()), len(base))
    known = recent[recent["author"].notna()]
    before = all_posts[(all_posts["day"] <= last - pd.Timedelta(days=RECENT_DAYS)) & all_posts["author"].notna()]
    if len(known) >= MOOD_MIN_POSTS and before["day"].nunique() >= NEWCOMER_MIN_DAYS:
        seen = set(before["author"])
        authors = known["author"].unique()
        out["newcomers_%"] = _pct(sum(1 for a in authors if a not in seen), len(authors))
    gains = recent[recent["kind"] == "gain"]
    out["big_wins_3d"] = int(sum(1 for t in gains["title"] if (PK.from_to(str(t)) or 0) >= 10))
    out["history_days"] = int(base["day"].nunique())
    return out


def results_posts(recent: pd.DataFrame, images: Optional[pd.DataFrame] = None) -> List[dict]:
    """The most-engaged result posts of the last 3 days (gains, losses, YOLOs): other people's wins and blow-ups are
    what pulls a crowd in. The multiple ('$300 to 13k' = 43x) is read from the title; what the first screenshot says
    (P&L, option contracts) comes from the image reader when it has read the post's picture."""
    r = recent[recent["kind"].isin(["gain", "loss", "yolo"])]
    if r.empty:
        return []
    r = r.assign(eng=r["score"] + 2 * r["comments"]).sort_values(["eng", "id"], ascending=[False, True]).head(RESULTS_TOP)
    shot = {}
    if images is not None and len(images):
        for pid, g in images.sort_values("id").groupby("post_id"):
            x = g.iloc[0]
            shot[pid] = {"image_kind": x["image_kind"], "pnl_pct": _num(x["pnl_pct"], 1), "pnl_usd": _num(x["pnl_usd"], 0),
                         "options": [o for o in str(x["options"] or "").split("|") if o and o != "nan"][:2]}
    out = []
    for p in r.itertuples(index=False):
        out.append({"screenshot": shot.get(p.id), "kind": p.kind, "sub": p.sub, "title": str(p.title)[:200], "score": int(p.score),
                    "comments": int(p.comments), "multiple": PK.from_to(str(p.title)), "image": bool(p.image),
                    "images": int(p.n_images or 0), "tickers": list(p.tickers)[:3],
                    "url": f"https://www.reddit.com{p.permalink}" if str(p.permalink).startswith("/r/") else None,
                    "at": p.created.isoformat()[:19] + "Z"})
    return out


def themes_section(recent: pd.DataFrame, base: pd.DataFrame, base_days: int) -> List[dict]:
    """Talk about a theme with or without a ticker (src/a_social/themes.py, frozen list), with the fund it lines up
    with: people and posts in the last 3 days against the normal, and how many subreddits carry it."""
    out = []
    ex_r = recent[["id", "sub", "author", "title", "themes", "score", "comments"]].explode("themes").dropna(subset=["themes"])
    ex_b = base[["id", "themes"]].explode("themes").dropna(subset=["themes"])
    bc = ex_b.groupby("themes")["id"].nunique()
    for key, g in ex_r.groupby("themes"):
        label, fund, _ = TH.THEMES[key]
        normal = float(bc.get(key, 0)) / base_days * RECENT_DAYS if base_days >= MIN_BASE_DAYS else None
        top = g.assign(eng=g["score"] + 2 * g["comments"]).sort_values(["eng", "id"], ascending=[False, True]).iloc[0]
        out.append({"key": key, "label": label, "fund": fund, "posts_3d": int(g["id"].nunique()),
                    "authors_3d": int(g["author"].nunique()), "subs_3d": int(g["sub"].nunique()),
                    "normal_3d": _num(normal, 1),
                    "vs_normal": _num((g["id"].nunique() + 1) / (normal + 1), 2) if normal is not None else None,
                    "example": {"title": str(top["title"])[:160], "sub": top["sub"]}})
    return sorted(out, key=lambda x: (-x["posts_3d"], x["key"]))


def read_images(days: int) -> pd.DataFrame:
    """What the image reader (src/a_social/image_reader.py) read off post images in the last `days` days, up to the
    report cutoff: one row per image (post_id, sub, author, image_kind, pnl_pct, pnl_usd, options, tickers)."""
    cols = ["id", "post_id", "author_id", "created_utc", "collected_utc", "community", "image_kind", "pnl_pct",
            "pnl_usd", "options", "tickers", "ocr_conf"]
    d = _read_archive("reddit_images", days + 2, cols)
    if d.empty or "image_kind" not in d.columns:
        return pd.DataFrame(columns=cols + ["created"])
    d = d.copy()
    d["created"] = pd.to_datetime(d["created_utc"], utc=True, errors="coerce", format="mixed")
    d = d.dropna(subset=["created"])
    d = d[(d["created"] <= _cutoff()) & (d["created"] > _cutoff() - pd.Timedelta(days=days))]
    for c in ("pnl_pct", "pnl_usd", "ocr_conf"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["author"] = d["author_id"].fillna("").astype(str).replace("", np.nan)
    d["tk"] = d["tickers"].fillna("").astype(str).map(lambda x: [t for t in x.split("|") if t])
    return d


def screenshots(images: pd.DataFrame) -> dict:
    """What the crowd's pictures say over the last 3 days: how many were read, of what kind, and what people show
    they are holding ("riding"): tickers on position, gain and loss screenshots, by how many different people."""
    if images.empty:
        return {"read_3d": 0, "kinds": {}, "riding": []}
    kinds = images["image_kind"].fillna("").value_counts().to_dict()
    held = images[images["image_kind"].isin(["gain_screenshot", "loss_screenshot", "position"])].explode("tk")
    held = held.dropna(subset=["tk"])
    riding = []
    if len(held):
        g = held.groupby("tk").agg(people=("author", "nunique"), images=("id", "nunique"),
                                   gains=("image_kind", lambda x: int((x == "gain_screenshot").sum())),
                                   losses=("image_kind", lambda x: int((x == "loss_screenshot").sum())),
                                   median_pnl=("pnl_pct", "median"))
        g = g.reset_index().sort_values(["people", "images", "tk"], ascending=[False, False, True]).head(10)
        riding = [{"ticker": r.tk, "people": int(r.people), "images": int(r.images), "gains": int(r.gains),
                   "losses": int(r.losses), "median_pnl_%": _num(r.median_pnl, 0)} for r in g.itertuples(index=False)]
    return {"read_3d": int(len(images)), "kinds": {str(k): int(v) for k, v in kinds.items() if k}, "riding": riding}


def _archive_start(posts: pd.DataFrame) -> Optional[str]:
    a = posts[posts["src"] == "archive"]
    return a["day"].min().date().isoformat() if len(a) else None


def early_spread(ex_recent: pd.DataFrame, ex_base: pd.DataFrame, base_days: pd.Series, posts: pd.DataFrame,
                 news: pd.DataFrame, moves: pd.DataFrame) -> List[dict]:
    """Names that are NOT loud yet but are turning up in several subreddits in the last 3 days: the cross-community
    spread that tends to come before a story, not after it. Low confidence by design: each row says how many
    different people are talking (one account cross-posting everywhere is not a crowd), which subreddits are new
    to the name, and whether the news has caught up."""
    if ex_recent.empty:
        return []
    er = ex_recent[~ex_recent["ticker"].isin(FUNDS)]
    tot = er.groupby("ticker")["id"].nunique()
    ranked = sorted(tot.index, key=lambda t: (-tot[t], t))
    loud = set(ranked[:LOUD_TOP])                          # the 15 most-posted-about names are loud, however few names there are
    nsubs = er.groupby("ticker")["sub"].nunique()
    cand = sorted(t for t in nsubs[nsubs >= SPREAD_MIN_SUBS].index if t not in loud)
    if not len(cand):
        return []
    seen_base = set(zip(ex_base["ticker"], ex_base["sub"]))
    has_base = {s for s, n in base_days.items() if n >= MIN_BASE_DAYS}
    titles = posts.set_index("id")[["title", "sub"]]
    out = []
    for tk in cand:
        rows = er[er["ticker"] == tk].sort_values("created")
        order = list(dict.fromkeys(rows["sub"]))
        new = [s for s in order if s in has_base and (tk, s) not in seen_base]
        authors = int(rows["author"].nunique())           # known people only; posts without an author id don't count
        unknown = int(rows.loc[rows["author"].isna(), "id"].nunique())
        first = rows["created"].iloc[0]
        nt = _news_timing(tk, first, news)
        m = moves.loc[tk] if tk in moves.index else None
        ex_ids = list(dict.fromkeys(rows["id"]))[:2]
        examples = [{"sub": str(titles.loc[i, "sub"]), "title": str(titles.loc[i, "title"])[:160]} for i in ex_ids if i in titles.index]
        who = ("authors unknown" if authors == 0 else "one account" if authors == 1 and not unknown
               else "a few people" if authors <= 3 else "several people")
        out.append({"ticker": tk, "subs": order, "new_subs": new, "n_subs": len(order), "posts": int(rows["id"].nunique()),
                    "authors": authors, "authors_unknown_posts": unknown, "who": who, "first_seen": first.isoformat()[:19] + "Z", "first_sub": order[0],
                    **nt, "vs_spy_1d": _num(m.get("vs_spy_1d"), 2) if m is not None else None,
                    "vs_spy_5d": _num(m.get("vs_spy_5d"), 2) if m is not None else None, "examples": examples,
                    "already_moved": bool(m is not None and _num(m.get("vs_spy_5d")) is not None and abs(float(m.get("vs_spy_5d"))) >= MOVED),
                    "_rank": (who != "one account", nt["timing"] != "after news", len(new), len(order), authors)})
    out.sort(key=lambda r: r["ticker"])                      # ties break by ticker, so the order never wobbles
    out.sort(key=lambda r: r["_rank"], reverse=True)
    for r in out:
        r.pop("_rank")
    return out[:SPREAD_TOP]


# ---- Stocktwits and Bluesky ----------------------------------------------------------------------------------------

def _platform_counts(d: pd.DataFrame, time_col: str) -> pd.DataFrame:
    t = pd.to_datetime(d[time_col], utc=True, errors="coerce", format="mixed")
    if "collected_utc" in d.columns:
        t = t.fillna(pd.to_datetime(d["collected_utc"], utc=True, errors="coerce", format="mixed"))
    d = d.assign(created=t).dropna(subset=["created"])
    d = d[d["created"] <= _cutoff()]
    d["day"] = _ny_day(d["created"])
    d["author"] = d["author_id"].fillna("").astype(str).replace("", np.nan)   # a missing author id stays unknown
    d["ticker"] = d["tickers"].fillna("").astype(str).str.upper().str.split("|")
    return d


def _attention(d: pd.DataFrame, last: pd.Timestamp, extra: Optional[callable] = None) -> List[dict]:
    e = d.explode("ticker")
    e = e[e["ticker"].str.match(r"^[A-Z][A-Z0-9\-]{0,5}$", na=False) & ~e["ticker"].isin(FUNDS)]
    rec, base = _windows(e, last)
    if rec.empty:
        return []
    bd = base["day"].nunique()
    a = rec.groupby("ticker")["author"].nunique()
    a = a.loc[sorted(a.index, key=lambda t: (-a[t], t))]
    b = None
    if bd >= MIN_BASE_DAYS:
        # normal = unique authors per 3-day block, averaged over the base blocks (the same unit as "now"): a deduplicated
        # 28-day total prorated to 3 days would understate a steady crowd that posts every day
        blk = ((last - base["day"]).dt.days // RECENT_DAYS)
        per = base.assign(blk=blk).groupby(["blk", "ticker"])["author"].nunique()
        b = per.groupby("ticker").sum() / blk.nunique()
    rows = []
    for tk, n in a.items():
        ratio = _num((n + 1) / (float(b.get(tk, 0)) + 1), 2) if b is not None else None
        row = {"ticker": tk, "authors_3d": int(n), "vs_normal": ratio}
        if extra:
            row.update(extra(rec[rec["ticker"] == tk]))
        rows.append(row)
    return rows


def stocktwits_section() -> dict:
    d = _read_archive("stocktwits", RECENT_DAYS + BASE_DAYS + 2, ["id", "author_id", "created_utc", "collected_utc", "tickers", "sentiment"])
    if d.empty:
        return {"as_of": None}
    d = _platform_counts(d, "created_utc")
    if d.empty:            # everything was after the cutoff or had no usable time
        return {"as_of": None}
    last = d["day"].max()
    rec, base = _windows(d, last)
    lab = rec["sentiment"].fillna("").str.lower()

    def bull(g):
        s = g["sentiment"].fillna("").str.lower()
        n = int(s.isin(["bullish", "bearish"]).sum())
        return {"bull_%": _pct(int((s == "bullish").sum()), n) if n >= 5 else None, "labelled": n}

    rows = _attention(d, last)                           # every name, so a quiet riser isn't cut before the rising test
    loud = rows[:10]
    rising = sorted([r for r in rows if (r["vs_normal"] or 0) >= RISING_RATIO and r["authors_3d"] >= 5],
                    key=lambda r: (-r["vs_normal"], r["ticker"]))[:8]
    ex = rec.explode("ticker")
    for r in {id(x): x for x in loud + rising}.values():   # a name in both lists is the same dict: compute once
        r.update(bull(ex[ex["ticker"] == r["ticker"]]))
    n_lab = int(lab.isin(["bullish", "bearish"]).sum())
    return {"as_of": last.date().isoformat(), "messages_3d": int(len(rec)), "authors_3d": int(rec["author"].nunique()),
            "names_3d": int(rec.explode("ticker")["ticker"].nunique()), "history_days": int(d["day"].nunique()),
            "labelled_%": _pct(n_lab, len(rec)), "bull_%": _pct(int((lab == "bullish").sum()), n_lab) if n_lab else None,
            "loud": loud, "rising": rising}


def bluesky_section() -> dict:
    d = _read_archive("bluesky", RECENT_DAYS + BASE_DAYS + 2,
                      ["id", "author_id", "created_utc", "indexed_utc", "collected_utc", "tickers", "query", "likes", "backfill"])
    if d.empty:
        return {"as_of": None}
    d = d[d["backfill"].astype(str).str.lower() != "true"] if "backfill" in d.columns else d
    if d.empty:
        return {"as_of": None}
    d = _platform_counts(d, "indexed_utc" if d["indexed_utc"].notna().any() else "created_utc")
    if d.empty:
        return {"as_of": None}
    last = d["day"].max()
    rec, _ = _windows(d, last)
    q = rec["query"].fillna("").astype(str)
    rows = _attention(d, last)
    asked = {x[1:].upper() for x in q if x.startswith("$")}
    tonight = len(asked)
    try:   # every cashtag the collector has searched (its per-query cursors), including ones that returned nothing
        from src.a_social import archive as A
        asked |= {k[1:].upper() for k in (A.load_state("bluesky").get("since") or {}) if str(k).startswith("$")}
    except Exception:
        pass
    # the discovery part: names that only turned up through the broad theme search, i.e. nobody asked about them
    # only posts with a recorded broad phrase, and not a name the cashtag searches also turned up in the same window
    cash_found = set(rec[q.str.startswith("$")].explode("ticker")["ticker"].dropna())
    theme = rec[(q != "") & ~q.str.startswith("$")].explode("ticker")
    theme = theme[theme["ticker"].str.match(r"^[A-Z][A-Z0-9\-]{0,5}$", na=False) & ~theme["ticker"].isin(FUNDS | asked | cash_found)]
    found = []
    if len(theme):
        g = theme.groupby("ticker").agg(authors=("author", "nunique"), posts=("id", "nunique")).sort_values(
            ["authors", "posts"], ascending=False).head(10)
        for tk, r in g.iterrows():   # counts only: Bluesky post text stays in the archive (not a public title)
            qs = theme[theme["ticker"] == tk]["query"].dropna().astype(str).value_counts()
            found.append({"ticker": tk, "authors_3d": int(r["authors"]), "posts_3d": int(r["posts"]),
                          "phrase": str(qs.index[0]) if len(qs) else None})
    return {"as_of": last.date().isoformat(), "posts_3d": int(len(rec)), "authors_3d": int(rec["author"].nunique()),
            "asked_about": tonight, "theme_posts_3d": int((~q.str.startswith("$")).sum()),
            "history_days": int(d["day"].nunique()), "loud": rows[:10],
            "rising": sorted([r for r in rows if (r["vs_normal"] or 0) >= RISING_RATIO and r["authors_3d"] >= 3],
                             key=lambda r: (-r["vs_normal"], r["ticker"]))[:8], "theme_found": found}


# ---- News ------------------------------------------------------------------------------------------------------

def news_section(news: pd.DataFrame, posts: pd.DataFrame) -> dict:
    """What the feed covers, and for the names in the news whether the crowd was talking before the first headline."""
    if news.empty:
        return {"as_of": None}
    last = news["created_at"].max()
    rec = news[news["created_at"] > last - pd.Timedelta(days=RECENT_DAYS)]
    n = len(rec)
    single = rec[rec["syms"].map(len).between(1, 3)]
    minor = rec["headline"].str.contains(_MINOR, na=False) | (rec["syms"].map(len) > 3)
    pubs = rec["source"].fillna("").replace("", "unknown").value_counts()
    ex = _explode(posts) if len(posts) else pd.DataFrame(columns=["ticker", "created", "sub", "id"])
    lead = []
    real = single[~single["headline"].str.contains(_MINOR, na=False)].explode("syms")
    # the first real headline is looked up in the 7 days before the window too: a follow-up story in the last 3 days
    # must not count as "first" when the news actually broke earlier
    hist = news[news["syms"].map(len).between(1, 3) & ~news["headline"].str.contains(_MINOR, na=False)].explode("syms")
    earliest = hist.sort_values("created_at").groupby("syms").first()[["created_at", "headline"]]
    for tk, g in real.groupby("syms"):
        if tk in FUNDS:
            continue
        g = g.sort_values("created_at")
        first, head = g["created_at"].iloc[0], str(g["headline"].iloc[0])
        if tk in earliest.index and earliest.loc[tk, "created_at"] < first:
            first, head = earliest.loc[tk, "created_at"], str(earliest.loc[tk, "headline"])
        before = ex[(ex["ticker"] == tk) & (ex["created"] < first) & (ex["created"] >= first - pd.Timedelta(days=CROWD_FIRST_DAYS))]
        nposts, nsubs = int(before["id"].nunique()), int(before["sub"].nunique())
        crowd_first = nposts >= CROWD_FIRST_POSTS and nsubs >= CROWD_FIRST_SUBS
        lead.append({"ticker": tk, "headlines_3d": int(g["id"].nunique()), "first_headline": first.isoformat()[:19] + "Z",
                     "headline": head[:200], "posts_before": nposts, "subs_before": nsubs,
                     "crowd_first": crowd_first,
                     "lead_h": _num((first - before["created"].min()).total_seconds() / 3600.0, 1) if nposts else None})
    lead.sort(key=lambda r: (-int(r["crowd_first"]), -r["posts_before"], -r["headlines_3d"]))
    first_list = [r for r in lead if r["crowd_first"]]
    covered = sorted(lead, key=lambda r: -r["headlines_3d"])[:10]
    span = int((last - news["created_at"].min()).days) + 1   # "first headline" = first in what we have loaded
    return {"as_of": last.isoformat()[:19] + "Z", "headlines_3d": n, "first_lookback_days": span, "names_3d": int(single.explode("syms")["syms"].nunique()),
            "minor_%": _pct(int(minor.sum()), n), "publishers": [{"source": str(k), "share": _pct(v, n)} for k, v in pubs.head(6).items()],
            "crowd_first": first_list[:12], "crowd_first_n": len(first_list), "names_with_story": len(lead),
            "most_covered": covered}


# ---- assemble ----------------------------------------------------------------------------------------------------

def build_section() -> dict:
    global _CUTOFF
    wide = _closes_all()
    _CUTOFF = report_cutoff(wide.index[-1].date().isoformat() if not wide.empty else None)
    try:
        return _build(wide)
    finally:
        _CUTOFF = None


def _build(wide: pd.DataFrame) -> dict:
    news = _news(RECENT_DAYS + BASE_DAYS + NEWS_LOOKBACK_DAYS)
    posts = reddit_posts(RECENT_DAYS + BASE_DAYS + 1)
    try:
        from src.n_dashboard.voice import _moves as vm
        moves = vm(wide) if not wide.empty else pd.DataFrame()
    except Exception:
        moves = pd.DataFrame()
    out: Dict[str, object] = {"display_only": True, "standard": STANDARD, "cutoff": _cutoff().isoformat()[:19] + "Z",
                              "prices_through": wide.index[-1].date().isoformat() if not wide.empty else None}

    def part(name, fn, empty):
        try:
            out[name] = fn()
        except Exception as ex:
            out[name] = dict(empty, error=f"{type(ex).__name__}: {str(ex)[:120]}")

    part("reddit", lambda: reddit_section(posts, news, moves, read_images(RECENT_DAYS)), {"subs": [], "spread": []})
    part("stocktwits", stocktwits_section, {"as_of": None})
    part("bluesky", bluesky_section, {"as_of": None})
    part("news", lambda: news_section(news, posts), {"as_of": None})
    # System > Pipeline, "Look inside" a source: newest posts/comments/headlines and real posts traced through the
    # reading steps (src/n_dashboard/inside.py); cached with this section because it needs the same archive
    from src.n_dashboard import inside
    part("inside", lambda: inside.build(posts, news), {})
    return out


def _prices_through() -> Optional[str]:
    try:
        if paths.prices_path.exists():
            return pd.read_csv(paths.prices_path, usecols=["date"])["date"].astype(str).str[:10].max()
    except Exception:
        pass
    return None


def section() -> dict:
    """The dashboard's `sources` section. Saved when the social archive is on disk (the nightly); a rebuild without
    it (dashboard.yml) reuses the saved one for the same prices date, else builds what it can and says so."""
    root = _archive_dir()
    has_archive = root.exists() and any(root.glob("*/reddit_posts/*.csv.gz"))
    p = sources_path()
    if not has_archive:
        try:
            saved = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        except Exception:
            saved = None
        trusted = _prices_through()
        if saved and trusted and saved.get("prices_through") == trusted:
            saved["reused"] = True
            return saved
        out = build_section()
        out["archive_missing"] = True
        if isinstance(out.get("reddit"), dict):   # the page says which numbers are partial, not "0 people"
            out["reddit"]["archive_missing"] = True
        return out
    out = build_section()
    try:   # write a temp file, then swap it in: an interrupted build can't leave a broken cache for site-only rebuilds
        import os
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, default=str), encoding="utf-8")
        os.replace(tmp, p)
    except Exception:
        pass
    return out
