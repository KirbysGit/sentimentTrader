"""Market voice: one page for "where is the market, what is it talking about, and what is worth my attention".

Colin (Dec 14 2026): "i don't want to have all of these social media headers so far apart, i still want to be in the
know, but only of what we can pay attention to and what's apparent with the news, like top 10 stories, and then
pairing that with the moves." So instead of one table per platform, this folds every source into a few answers:

    market     SPY today / 5 days / 20 days, and the sub-markets against it: small caps (IWM), Nasdaq 100 (QQQ),
               chips (SMH), the 11 sector funds, and the crowd's favorites (the 10 most-talked-about names)
    attention  "worth attention": names the crowd is loudest about or that are suddenly talked about far more than
               normal, with how many platforms agree and what the price did
    stories    the top 10 news stories since the previous close: headlines about the same thing are grouped, and
               each story is paired with how its stocks traded (the market's reaction, not the headline's tone)
    movers     the biggest moves of the session and what came with them: news, crowd talk, both, or neither

Sources: Reddit mention counts (data/processed/reddit, 70+ days of history, tickers resolved properly), Stocktwits
and Bluesky from the social archive (data/social_archive, unique authors per ticker per day; history only from
Dec 11 2026), Alpaca news (headline + Alpaca's short summary; we don't download article bodies), and daily prices.

**Display only.** Nothing here feeds the feature store, the model, the ledger or the paper book (feature freeze; the
locked holdout 2026-12-07 .. 2027-06-07 must not be used to tune anything). The rules below are fixed by hand for
readability, not fitted to returns. Every threshold is a constant at the top of this file.

The social archive is only on disk in the nightly (it pulls this month's encrypted asset before the dashboard
build). The nightly therefore saves the section to data/reports/market_voice.json, and a site-only rebuild
(dashboard.yml, no archive) reuses that file when it is for the same prices date.
"""
from __future__ import annotations

import json
import math
import re
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from src.i_pipeline import paths

# ---- fixed display rules (hand-set, never fitted) ----------------------------------------------------------
RECENT_DAYS = 3            # "now" = the last 3 days of talk
BASE_DAYS = 28             # "normal" = the 28 days before that
MIN_BASE_DAYS = 7          # fewer days of history than this: the platform has no "normal" yet
RISING_RATIO = 2.0         # talked about at least 2x normal = "rising"
MIN_RECENT = {"reddit": 10, "stocktwits": 5, "bluesky": 3}   # below this a ratio is noise
ATTENTION_TOP = 12
STORIES_TOP = 10
AFTER_CLOSE_TOP = 5
MOVERS_TOP = 8
BIG_MOVE = 3.0             # % vs SPY in one session that counts as a real move
STORY_JACCARD = 0.3        # headlines sharing this much wording (and a ticker) are the same story
MAX_STORY_SYMBOLS = 3      # roundups ("10 stocks moving premarket") are not stories
FAVORITES_N = 10

ETF_GROUPS = [  # key, label, fund, kind
    ("smallcap", "Small caps", "IWM", "size"), ("nasdaq", "Nasdaq 100", "QQQ", "size"), ("chips", "Semiconductors", "SMH", "theme"),
    ("Information Technology", "Technology", "XLK", "sector"), ("Communication Services", "Communication", "XLC", "sector"),
    ("Consumer Discretionary", "Consumer discretionary", "XLY", "sector"), ("Consumer Staples", "Consumer staples", "XLP", "sector"),
    ("Financials", "Financials", "XLF", "sector"), ("Health Care", "Health care", "XLV", "sector"),
    ("Industrials", "Industrials", "XLI", "sector"), ("Energy", "Energy", "XLE", "sector"),
    ("Materials", "Materials", "XLB", "sector"), ("Utilities", "Utilities", "XLU", "sector"),
    ("Real Estate", "Real estate", "XLRE", "sector"),
]
FUNDS = {"SPY", "QQQ", "IWM", "DIA", "SMH", "GLD", "SLV", "TLT", "HYG"} | {g[2] for g in ETF_GROUPS}
PLATFORMS = ("reddit", "stocktwits", "bluesky")

_ROUNDUP = re.compile(r"(?:stocks? (?:moving|to watch|making)|top (?:gainers|losers)|\bmovers\b|biggest (?:gainers|losers)|"
                      r"earnings scheduled|mid-?day|pre-?market (?:session|movers)|after-?hours movers)", re.I)
_MINOR = re.compile(r"\b(price target|maintains|reiterates|initiates coverage|raises pt|lowers pt|options activity|"
                    r"unusual options|whale)\b", re.I)
_STOP = set("the a an and or of to in on for with at by from as is are was be its it this that after before into over "
            "than amid says said will new inc corp co ltd plc shares stock stocks report reports q1 q2 q3 q4 vs".split())


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def voice_path():
    return paths.reports_dir / "market_voice.json"


def _archive_dir():
    return paths.data_dir / "social_archive"


def _finite(v) -> bool:
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _num(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, 3)


# ---- prices --------------------------------------------------------------------------------------------------

def _closes(tickers: Iterable[str], rows: int = 30) -> pd.DataFrame:
    """Wide adjusted closes (date x ticker) for the last `rows` sessions, from prices_daily.csv plus the small-cap
    price file. Read in chunks so a big file costs little memory."""
    want = set(tickers) | {"SPY"}
    parts = []
    srcs = [paths.prices_path, paths.market_dir / "prices_smallcap.csv.gz"]
    for p in srcs:
        if not p.exists():
            continue
        try:
            for ch in pd.read_csv(p, usecols=lambda c: c in ("date", "ticker", "close", "adj_close"), chunksize=500_000):
                parts.append(ch[ch["ticker"].isin(want)])
        except Exception:
            continue
    if not parts:
        return pd.DataFrame()
    p = pd.concat(parts)
    p["date"] = pd.to_datetime(p["date"].astype(str).str[:10], errors="coerce")
    px = p["adj_close"].fillna(p["close"]) if "adj_close" in p.columns else p["close"]
    wide = (p.assign(px=pd.to_numeric(px, errors="coerce")).dropna(subset=["date"])
            .pivot_table(index="date", columns="ticker", values="px", aggfunc="last").sort_index())
    if "SPY" in wide.columns:   # sessions = days SPY traded (a stale small-cap row can't add a fake session)
        wide = wide[wide["SPY"].notna()]
    return wide.iloc[-rows:]


def _moves(wide: pd.DataFrame) -> pd.DataFrame:
    """Per ticker: return over the last 1 / 5 / 20 sessions and the same minus SPY (percent)."""
    if wide.empty or len(wide) < 2:
        return pd.DataFrame()
    out = {}
    for n in (1, 5, 20):
        if len(wide) > n:
            r = 100 * (wide.iloc[-1] / wide.iloc[-1 - n] - 1)
            out[f"ret_{n}d"] = r
            out[f"vs_spy_{n}d"] = r - r.get("SPY", np.nan)
    m = pd.DataFrame(out)
    last_seen = wide.apply(lambda s: s.last_valid_index())
    m = m[last_seen == wide.index[-1]]     # a name that didn't trade in the last session has no "today"
    return m


# ---- social attention ----------------------------------------------------------------------------------------

def _reddit_counts() -> pd.DataFrame:
    """date x ticker mention counts from the resolved Reddit daily file."""
    p = paths.reddit_daily_path
    if not p.exists():
        return pd.DataFrame()
    try:
        d = pd.read_csv(p, usecols=lambda c: c in ("date", "ticker", "mention_count"))
    except Exception:
        return pd.DataFrame()
    d["ticker"] = d["ticker"].astype(str).str.upper()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d["mention_count"] = pd.to_numeric(d["mention_count"], errors="coerce").fillna(0)
    d = d.dropna(subset=["date"])
    return d.groupby(["date", "ticker"])["mention_count"].sum().unstack("ticker").fillna(0).sort_index()


def _archive_counts(kind: str, days: int = RECENT_DAYS + BASE_DAYS + 3) -> pd.DataFrame:
    """date x ticker unique authors from the social archive (one loud account counts once a day). Dated by when the
    platform says it was posted (created_utc), falling back to when we collected it."""
    root = _archive_dir()
    if not root.exists():
        return pd.DataFrame()
    files = sorted(root.glob(f"*/{kind}/*.csv.gz"))[-(days + 2):]
    parts = []
    for f in files:
        try:
            parts.append(pd.read_csv(f, dtype=str, usecols=lambda c: c in ("id", "author_id", "created_utc", "collected_utc", "tickers")))
        except Exception:
            continue
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True).drop_duplicates("id", keep="first")
    t = pd.to_datetime(d.get("created_utc"), utc=True, errors="coerce")
    t = t.fillna(pd.to_datetime(d.get("collected_utc"), utc=True, errors="coerce"))
    d = d.assign(date=t.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize(),
                 author=d.get("author_id", pd.Series(index=d.index, dtype=str)).fillna(d["id"]),
                 sym=d["tickers"].fillna("").str.upper().str.split("|"))
    d = d.dropna(subset=["date"]).explode("sym")
    d = d[d["sym"].str.match(r"^[A-Z][A-Z0-9.\-]{0,5}$", na=False)]
    if d.empty:
        return pd.DataFrame()
    return d.groupby(["date", "sym"])["author"].nunique().unstack("sym").fillna(0).sort_index()


def _window(counts: pd.DataFrame) -> Optional[dict]:
    """Recent total, normal (same-length) total and share of voice per ticker for one platform."""
    if counts is None or counts.empty:
        return None
    last = counts.index.max()
    recent = counts[counts.index > last - pd.Timedelta(days=RECENT_DAYS)].sum()
    base_rows = counts[(counts.index <= last - pd.Timedelta(days=RECENT_DAYS)) &
                       (counts.index > last - pd.Timedelta(days=RECENT_DAYS + BASE_DAYS))]
    n_base = base_rows.index.nunique()
    total = float(recent.sum())
    if total <= 0:
        return None
    base = base_rows.sum() / n_base * RECENT_DAYS if n_base >= MIN_BASE_DAYS else None
    return {"last": last, "recent": recent, "base": base, "share": 100 * recent / total, "total": total, "base_days": int(n_base)}


def attention_table():
    """One row per ticker: per-platform recent counts, ratio to normal, share of voice; plus coverage per platform."""
    win = {"reddit": _window(_reddit_counts()),
           "stocktwits": _window(_archive_counts("stocktwits")),
           "bluesky": _window(_archive_counts("bluesky"))}
    cover = {k: ({"as_of": w["last"].date().isoformat(), "mentions": int(w["total"]), "has_normal": w["base"] is not None,
                  "history_days": w["base_days"]} if w else None) for k, w in win.items()}
    cols = {}
    for k, w in win.items():
        if not w:
            continue
        cols[f"{k}_n"] = w["recent"]
        cols[f"{k}_share"] = w["share"]
        if w["base"] is not None:
            b = w["base"].reindex(w["recent"].index).fillna(0)
            cols[f"{k}_base"] = b
            cols[f"{k}_ratio"] = (w["recent"] + 1) / (b + 1)       # +1: a name going 0 -> 1 isn't "infinitely" up
    if not cols:
        return pd.DataFrame(), cover
    t = pd.DataFrame(cols).fillna({c: 0 for c in cols if c.endswith(("_n", "_share", "_base"))})
    for k in PLATFORMS:   # a name absent from the "normal" window had a normal of 0
        if f"{k}_ratio" in t.columns:
            t[f"{k}_ratio"] = (t[f"{k}_n"] + 1) / (t[f"{k}_base"] + 1)
    live = [k for k in PLATFORMS if f"{k}_share" in t.columns]
    t["voice_%"] = t[[f"{k}_share" for k in live]].sum(axis=1) / len(live)     # each platform gets an equal vote
    loud_cut = {k: t[f"{k}_n"].nlargest(15).min() for k in live}
    for k in live:   # a platform "agrees" when the name is among its 15 loudest, or at 2x+ its normal there
        rising = (t[f"{k}_ratio"] >= RISING_RATIO) if f"{k}_ratio" in t.columns else False
        t[f"{k}_agrees"] = (t[f"{k}_n"] >= MIN_RECENT[k]) & ((t[f"{k}_n"] >= loud_cut[k]) | rising)
    t["n_platforms"] = sum(t[f"{k}_agrees"].astype(int) for k in live)
    rr = [f"{k}_ratio" for k in live if f"{k}_ratio" in t.columns]
    if rr:
        ok = pd.concat([(t[f"{k}_ratio"].where(t[f"{k}_n"] >= MIN_RECENT[k])) for k in live if f"{k}_ratio" in t.columns], axis=1)
        t["ratio"] = ok.max(axis=1)
    else:
        t["ratio"] = np.nan
    return t, cover


# ---- news ------------------------------------------------------------------------------------------------------

def _tokens(s: str) -> set:
    return {w for w in re.findall(r"[a-z][a-z0-9'\-]{2,}", str(s).lower()) if w not in _STOP}


def _news(start: pd.Timestamp) -> pd.DataFrame:
    try:
        from src.i_pipeline.news import load_news
        n = load_news(start=start.isoformat())
    except Exception:
        return pd.DataFrame()
    if n.empty:
        return n
    n = n.copy()
    n["syms"] = n["symbols"].fillna("").astype(str).str.upper().str.split("|").map(lambda x: [s for s in x if s and s != "NAN"])
    return n


def _early_close(day: pd.Timestamp) -> bool:
    """NYSE's regular 1 PM closes: the day after Thanksgiving, Christmas Eve and July 3 (when they are trading days;
    July 3 only when July 4 falls on a weekday). Fixed exchange rules, so no calendar package is needed."""
    d = pd.Timestamp(day).normalize()
    if d.month == 11 and d.weekday() == 4:
        first_thu = pd.Timestamp(d.year, 11, 1) + pd.Timedelta(days=(3 - pd.Timestamp(d.year, 11, 1).weekday()) % 7)
        return d == first_thu + pd.Timedelta(days=22)
    if d.month == 12 and d.day == 24:
        return True
    if d.month == 7 and d.day == 3:
        return pd.Timestamp(d.year, 7, 4).weekday() < 5
    return False


def _session_close(day: pd.Timestamp) -> pd.Timestamp:
    """The session's close (4 PM New York, or 1 PM on an early-close day) as a New York-time timestamp."""
    hours = 13 if _early_close(day) else 16
    return pd.Timestamp(day.date()).tz_localize("America/New_York") + pd.Timedelta(hours=hours)


def stories(news: pd.DataFrame, sessions: pd.DatetimeIndex, moves: pd.DataFrame, att: pd.DataFrame,
            known: set, after_close: bool = False) -> List[dict]:
    """Top stories of the last session: headlines from the close before it up to its close. Headlines that share a
    ticker and most of their wording are one story (the first one published is shown, the rest counted). Ranked by
    how much coverage it got, how hard its stocks moved and how much the crowd talks about them: a press release
    nobody reads ranks low. With after_close=True: the headlines since that close instead, which the market hasn't
    traded yet; ranked by coverage and crowd talk only, never paired with the finished session's move."""
    if news.empty or len(sessions) < 2:
        return []
    last, prev = sessions[-1], sessions[-2]
    start, close = _session_close(prev), _session_close(last)
    n = news[news["created_at"] >= close] if after_close else news[(news["created_at"] > start) & (news["created_at"] < close)]
    n = n.sort_values("created_at")
    n = n[n["syms"].map(len) <= MAX_STORY_SYMBOLS]
    n = n[~n["headline"].str.contains(_ROUNDUP, na=False)]
    clusters: List[dict] = []
    for r in n.itertuples(index=False):
        tok, syms = _tokens(r.headline), set(r.syms)
        hit = None
        for c in clusters:
            if (syms & c["syms"]) or (not syms and not c["syms"]):
                j = len(tok & c["tok"]) / max(1, len(tok | c["tok"]))
                if j >= (STORY_JACCARD if syms else 0.5):
                    hit = c
                    break
        if hit:
            hit["n"] += 1
            hit["tok"] |= tok
            hit["sources"].add(r.source)
            continue
        clusters.append({"rep": r, "tok": tok, "syms": syms, "n": 1, "sources": {r.source}})
    out = []
    voice = att["voice_%"] if not att.empty and "voice_%" in att.columns else pd.Series(dtype=float)
    spy = _num(moves.loc["SPY"].get("ret_1d")) if "SPY" in moves.index else None
    for c in clusters:
        r = c["rep"]
        syms = [s for s in r.syms if s in known or s in moves.index][:3]
        if r.syms and not syms:
            continue        # only names we price: an unknown micro-cap press release can't be paired with a move
        tick = []
        for s in syms:
            m = moves.loc[s] if s in moves.index else None
            tick.append({"ticker": s, "vs_spy_1d": None if after_close or m is None else _num(m.get("vs_spy_1d")),
                         "vs_spy_5d": None if m is None else _num(m.get("vs_spy_5d")), "voice_%": _num(voice.get(s))})
        big = max([abs(t["vs_spy_1d"]) for t in tick if t["vs_spy_1d"] is not None] or [0.0])
        score = (math.log2(1 + c["n"]) + min(big / 2.0, 3.0) + min(sum(t["voice_%"] or 0 for t in tick) / 2.0, 2.0)
                 + (0.5 + (0.0 if after_close else min(abs(spy or 0), 2.0)) if not syms else 0.0)
                 - (1.0 if _MINOR.search(r.headline) else 0.0))
        lead = next((t for t in tick if t["vs_spy_1d"] is not None), None)
        out.append({"headline": str(r.headline)[:220], "summary": str(r.summary or "")[:420], "source": r.source,
                    "at": pd.Timestamp(r.created_at).isoformat()[:19] + "Z", "articles": int(c["n"]),
                    "tickers": tick, "pending": bool(after_close), "macro": not syms,
                    "spy_1d": None if after_close or syms else spy,
                    "reaction": "next session" if after_close else (_reaction(lead["vs_spy_1d"]) if lead else None),
                    "_score": score})
    out.sort(key=lambda x: (-x["_score"], x["at"]))
    for x in out:
        x.pop("_score")
    return out[:AFTER_CLOSE_TOP if after_close else STORIES_TOP]


def _reaction(v) -> Optional[str]:
    if v is None:
        return None
    if v >= BIG_MOVE:
        return "jumped"
    if v >= 1.0:
        return "rose"
    if v <= -BIG_MOVE:
        return "dropped"
    if v <= -1.0:
        return "fell"
    return "barely moved"


# ---- sections ----------------------------------------------------------------------------------------------

def _sector_map() -> Dict[str, str]:
    m: Dict[str, str] = {}
    try:
        p = paths.sectors_path
        if p.exists():
            s = pd.read_csv(p)
            m.update(dict(zip(s["ticker"].astype(str).str.upper(), s["sector"].astype(str))))
    except Exception:
        pass
    try:
        from src.m_graph import industry
        ind = industry.load()
        if not ind.empty:
            m.update(dict(zip(ind["ticker"].astype(str).str.upper(), ind["sector"].astype(str))))
    except Exception:
        pass
    return m


def _smallcaps() -> set:
    try:
        from src.i_pipeline import smallcap
        smallcap._refresh_paths()
        return set(smallcap.current_symbols())
    except Exception:
        return set()


CHIP_SUBS = ("Semiconductor",)


def build_section() -> dict:
    sec = _sector_map()
    small = _smallcaps()
    att, cover = attention_table()
    top_talk = list(att.sort_values("voice_%", ascending=False).index[:60]) if not att.empty else []
    favorites = []
    if not att.empty and "reddit_n" in att.columns:
        favorites = [t for t in att.sort_values("reddit_n", ascending=False).index if t not in FUNDS][:FAVORITES_N * 2]
    universe = set(sec) | set(FUNDS) | set(top_talk) | set(favorites) | small   # small caps priced too (stories)
    wide = _closes(universe, rows=25)
    moves = _moves(wide)
    sessions = wide.index if not wide.empty else pd.DatetimeIndex([])
    favorites = [t for t in favorites if t in moves.index][:FAVORITES_N]
    out: Dict[str, object] = {"prices_through": sessions[-1].date().isoformat() if len(sessions) else None,
                              "coverage": cover, "display_only": True}

    # the market and its sub-markets
    spy = moves.loc["SPY"] if "SPY" in moves.index else None
    out["spy"] = {k: _num(spy.get(k)) for k in ("ret_1d", "ret_5d", "ret_20d")} if spy is not None else None
    news_all = _news(_now() - pd.Timedelta(days=12))   # stories() cuts at the previous close itself (a weekend spans >3 days)
    news3 = news_all
    if not news3.empty:
        news3 = news3[news3["created_at"] > news3["created_at"].max() - pd.Timedelta(days=RECENT_DAYS)]
    hl = {}
    if not news3.empty:
        ex = news3[news3["syms"].map(len).between(1, MAX_STORY_SYMBOLS)].explode("syms")
        hl = ex.groupby("syms")["id"].nunique().to_dict()
    voice = att["voice_%"] if not att.empty else pd.Series(dtype=float)
    base_voice = {k: att[f"{k}_base"] for k in PLATFORMS if not att.empty and f"{k}_base" in att.columns}

    def members(key: str, kind: str) -> List[str]:
        if kind == "sector":
            return [t for t, s in sec.items() if s == key]
        if key == "smallcap":
            return sorted(small)
        if key == "chips":
            try:
                from src.m_graph import industry
                ind = industry.load()
                return list(ind[ind["sub_industry"].astype(str).str.contains("|".join(CHIP_SUBS), na=False)]["ticker"])
            except Exception:
                return []
        if key == "nasdaq":
            return []
        if key == "favorites":
            return favorites
        return []

    def talk(names: List[str]):
        if voice.empty or not names:
            return None, None, []
        v = voice.reindex(names).dropna()
        share = float(v.sum()) if len(v) else 0.0
        top = [t for t in v.sort_values(ascending=False).index[:3] if v[t] > 0.05]
        chg = None
        if base_voice:
            now, then = 0.0, 0.0
            for k, b in base_voice.items():
                now += float(att[f"{k}_n"].reindex(names).fillna(0).sum())
                then += float(b.reindex(names).fillna(0).sum())
            chg = (now + 1) / (then + 1) if then > 0 else None
        return round(share, 2), (round(chg, 2) if chg else None), top

    groups = []
    for key, label, fund, kind in ETF_GROUPS + [("favorites", "Crowd favorites", None, "crowd")]:
        if fund:
            m = moves.loc[fund] if fund in moves.index else None
            if m is None:
                continue
            row = {k: _num(m.get(k)) for k in ("vs_spy_1d", "vs_spy_5d", "vs_spy_20d")}
        else:
            if not favorites:
                continue
            mm = moves.reindex(favorites)
            row = {k: _num(mm[k].mean()) for k in ("vs_spy_1d", "vs_spy_5d", "vs_spy_20d") if k in mm.columns}
        names = members(key, kind)
        share, chg, top = talk(names)
        groups.append({"key": key, "name": label, "fund": fund, "kind": kind, **row, "voice_%": share,
                       "talk_vs_normal": chg, "loudest": top,
                       "headlines_3d": int(sum(hl.get(t, 0) for t in names)) if names else None})
    out["groups"] = groups

    # worth attention: loudest and fastest-rising, then how the price and the news line up with the talk
    rows = []
    if not att.empty:
        cand = att[~att.index.isin(FUNDS)]
        loud = list(cand.sort_values("voice_%", ascending=False).index[:8])
        rising = list(cand[(cand["ratio"] >= RISING_RATIO)].sort_values("ratio", ascending=False).index[:8])
        for t in list(dict.fromkeys(loud + rising))[:ATTENTION_TOP + 4]:
            a, m = att.loc[t], (moves.loc[t] if t in moves.index else None)
            plats = [k for k in PLATFORMS if bool(a.get(f"{k}_agrees", False))]
            why = []
            if t in loud:
                why.append("loud")
            if _finite(a.get("ratio")) and a["ratio"] >= RISING_RATIO:
                why.append("rising")
            rows.append({"ticker": t, "sector": sec.get(t) or ("Small cap" if t in small else None),
                         "voice_%": _num(a["voice_%"]), "ratio": _num(a.get("ratio")), "why": why, "platforms": plats,
                         "counts": {k: int(a.get(f"{k}_n", 0)) for k in PLATFORMS if f"{k}_n" in att.columns},
                         "vs_spy_1d": _num(m.get("vs_spy_1d")) if m is not None else None,
                         "vs_spy_5d": _num(m.get("vs_spy_5d")) if m is not None else None,
                         "headlines_3d": int(hl.get(t, 0)), "small": t in small})
        rows.sort(key=lambda r: (-(len(r["platforms"])), -(r["voice_%"] or 0)))
    out["attention"] = rows[:ATTENTION_TOP]

    # top stories, each paired with its stocks' moves
    known = set(sec) | small | set(FUNDS)
    ok = len(sessions) >= 2 and not news_all.empty
    out["stories"] = stories(news_all, sessions, moves, att, known) if ok else []
    out["after_close"] = stories(news_all, sessions, moves, att, known, after_close=True) if ok else []

    # biggest moves of the session, and what came with them
    mv = []
    if not moves.empty and "vs_spy_1d" in moves.columns:
        # large names we follow plus anything the crowd talks about; a small cap nobody mentions doesn't take a slot
        pool = moves[~moves.index.isin(FUNDS) & moves.index.isin(set(sec) | set(top_talk))]
        big = pool.reindex(pool["vs_spy_1d"].abs().sort_values(ascending=False).index).head(MOVERS_TOP)
        latest = {}
        if not news3.empty:
            ex = news3[news3["syms"].map(len).between(1, MAX_STORY_SYMBOLS)].explode("syms").sort_values("created_at")
            latest = ex.groupby("syms")["headline"].last().to_dict()
        for t, m in big.iterrows():
            nh = int(hl.get(t, 0))
            r = att.loc[t] if not att.empty and t in att.index else None
            loud = r is not None and ((r.get("voice_%") or 0) >= 0.5 or (_finite(r.get("ratio")) and r["ratio"] >= RISING_RATIO))
            mv.append({"ticker": t, "vs_spy_1d": _num(m["vs_spy_1d"]), "vs_spy_5d": _num(m.get("vs_spy_5d")),
                       "headlines_3d": nh, "latest": str(latest.get(t, ""))[:180] or None,
                       "voice_%": _num(r["voice_%"]) if r is not None else None,
                       "came_with": "news and crowd" if nh and loud else "news" if nh else "crowd" if loud else "no story found",
                       "small": t in small})
    out["movers"] = mv
    out["summary"] = _summary(out)
    return out


def _fmt(v, d=1):
    return "–" if v is None else f"{'+' if v > 0 else '−' if v < 0 else ''}{abs(v):.{d}f}%"


def _summary(o: dict) -> List[str]:
    """Two or three plain sentences for the top of the page (and one for the Overview)."""
    s = []
    spy = o.get("spy") or {}
    if spy.get("ret_1d") is not None:
        s.append(f"SPY {_fmt(spy['ret_1d'])} on the day, {_fmt(spy.get('ret_5d'))} over 5 days.")
    sectors = [g for g in o.get("groups", []) if g["kind"] == "sector" and g.get("vs_spy_5d") is not None]
    if len(sectors) >= 2:
        sectors.sort(key=lambda g: g["vs_spy_5d"])
        sm = next((g for g in o["groups"] if g["key"] == "smallcap" and g.get("vs_spy_5d") is not None), None)
        line = f"Over 5 days {sectors[-1]['name'].lower()} led ({_fmt(sectors[-1]['vs_spy_5d'])} vs SPY) and {sectors[0]['name'].lower()} lagged ({_fmt(sectors[0]['vs_spy_5d'])})"
        if sm:
            line += f"; small caps {'beat' if sm['vs_spy_5d'] > 0 else 'trailed'} SPY by {abs(sm['vs_spy_5d']):.1f} points"
        s.append(line + ".")
    att = o.get("attention") or []
    if att:
        loud = [a["ticker"] for a in att if "loud" in a["why"]][:3]
        rise = sorted([a for a in att if "rising" in a["why"] and a.get("ratio")], key=lambda a: -a["ratio"])[:1]
        bits = []
        if loud:
            bits.append("the crowd is loudest about " + ", ".join(loud))
        if rise:
            bits.append(f"{rise[0]['ticker']} is talked about {rise[0]['ratio']:.0f}x more than normal")
        if bits:
            t = "; ".join(bits)
            s.append(t[0].upper() + t[1:] + ".")
    return s


def _prices_through() -> Optional[str]:
    """The last date in prices_daily.csv (only the date column is read): the trusted date a saved section must match."""
    try:
        if paths.prices_path.exists():
            d = pd.read_csv(paths.prices_path, usecols=["date"])["date"].astype(str).str[:10]
            return d.max()
    except Exception:
        pass
    return None


def section() -> dict:
    """The dashboard's `voice` section. Saves it when the social archive is on disk (the nightly). A rebuild without
    the archive (dashboard.yml) reuses the saved one only when it is for the same prices date as prices_daily.csv;
    otherwise it builds a fresh one and says that Stocktwits and Bluesky aren't in it."""
    root = _archive_dir()
    has_archive = root.exists() and any(any(root.glob(f"*/{k}/*.csv.gz")) for k in ("stocktwits", "bluesky"))
    p = voice_path()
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
        out["social_missing"] = True
        return out
    out = build_section()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, default=str), encoding="utf-8")
    except Exception:
        pass
    return out
