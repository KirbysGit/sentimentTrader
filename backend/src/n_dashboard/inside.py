"""Inside a source: what a pipeline source holds, its newest examples, and a step-by-step trace of how real posts are
read (System > Pipeline, "Look inside" on Reddit, Alpaca news or the social archive).

Colin (Dec 14 2026): "say I see Reddit, it says 7 finance subreddits. What are the 7 finance subreddits? ... I would
love to see the way you analyze a post, because I don't understand that right now." So this module ships three things
inside the encrypted summary (section `sources.inside`, built and cached together with the Sources page):

    recent      the newest posts and comments per subreddit, the newest headlines, Stocktwits messages and Bluesky
                posts: what is actually coming in, not only the numbers taken from it
    trace       up to three real posts from the last few days (a meme post, a research post, one where a word only
                looked like a ticker), each run through the *same code* the nightly uses: the live ticker extractor
                (RedditProcessor: find, stop list, boost, keep the strong ones, collision check), the old per-subreddit
                sentiment score as stored for that post, the hype rules and slang reader recomputed (they are plain
                rules, so recomputing gives the stored answer), the model readers looked up in their score files,
                and the archive's theme tags
    (counts)    how many rows each part holds, for the sub-map's labels

**Display only.** Nothing here feeds the feature store, the model, the ledger or the paper book. A trace re-runs the
reading steps on a post that was already read; it changes no stored score. No author names or ids are shipped.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# ---- fixed display rules (hand-set, never fitted) ----------------------------------------------------------
RECENT_POSTS = 3          # newest posts per subreddit
RECENT_COMMENTS = 3       # newest comments per subreddit
RECENT_OTHER = 6          # newest headlines / Stocktwits messages / Bluesky posts
EXCERPT = 280             # characters of a post or comment shown in a list
TRACE_BODY = 900          # characters of the traced post's body shown
TRACE_DAYS = 3            # traced posts come from the last 3 days ...
TRACE_POOL = 150          # ... the most-engaged this many core-subreddit posts are run through the extractor
TRACE_MAX = 3
MEME_MIN = 0.4            # "a meme post": meme intensity at least this
STRAWS = 12               # at most this many items in any list inside a trace step

REASON = {   # TickerResolver.reason codes in plain words
    "cashtag": "written as a $cashtag",
    "symbol": "written in capitals, and not an everyday word",
    "name": "the company's name is in the post",
    "symbol+context": "an everyday word, but written in capitals next to stock words (shares, calls, earnings ...)",
    "reject:acronym": "a common acronym (IMO, DD, CEO ...), not a stock",
    "reject:common_word": "an everyday word, with no stock words around it",
    "reject:no_evidence": "only matched through a vague company name",
}
READERS = [   # (judge, plain name, axis shown) in the order the walkthrough shows them
    ("vader", "VADER word list", "tone"),
    ("hype_rules", "Hype rules", "hype"),
    ("meme", "Slang reader", "tone+hype"),
    ("finbert", "FinBERT", "tone"),
    ("wsb", "WSB model", "tone"),
]


def _iso(t) -> Optional[str]:
    try:
        return pd.Timestamp(t).tz_convert("UTC").isoformat()[:19] + "Z"
    except Exception:
        try:
            return pd.Timestamp(t).isoformat()[:19] + "Z"
        except Exception:
            return None


def _num(v, d: int = 3):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f or f in (float("inf"), float("-inf")) else round(f, d)


_HANDLE_RX = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email]"),                              # emails first
    (re.compile(r"(?<![A-Za-z0-9])(?:u|user)/[A-Za-z0-9_-]{2,30}", re.I), "u/[user]"),  # u/name, /u/name, reddit.com/user/name
    (re.compile(r"(?<![\w.@])@[A-Za-z0-9_][A-Za-z0-9_.-]{0,60}[A-Za-z0-9_]?"), "@[user]"),  # @name, @name.bsky.social
]


def redact(s: str) -> str:
    """Replace user handles and emails written inside text (u/name, @name, a@b.com) so none leaves the snapshot."""
    for rx, rep in _HANDLE_RX:
        s = rx.sub(rep, s)
    return s


def _clip(s, n: int = EXCERPT) -> str:
    """Every piece of shown text goes through here: whitespace squashed, handles redacted, cut to n characters."""
    s = redact(re.sub(r"\s+", " ", str(s or "")).strip())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _body(row) -> str:
    """The post's body without its title (archive rows store title + newline + body)."""
    text, title = str(row.get("text") or ""), str(row.get("title") or "")
    if title and text.startswith(title):
        text = text[len(title):]
    return text.strip()


_POST_LINK = re.compile(r"^/r/[A-Za-z0-9_]{2,40}/comments/[a-z0-9]{3,12}(?:/[A-Za-z0-9_%-]{0,120})?/?$")


def _url(permalink) -> Optional[str]:
    """Only a canonical post link (/r/<sub>/comments/<id>/<slug>/) leaves the snapshot; anything else (profile
    links, odd suffixes, query strings) is dropped."""
    p = str(permalink or "").strip()
    return f"https://www.reddit.com{p}" if _POST_LINK.match(p) else None


def _int(v) -> int:
    """Engagement counts as whole numbers; anything malformed (text, None, NaN) counts as 0."""
    n = pd.to_numeric(pd.Series([v]), errors="coerce").iloc[0]
    return int(n) if pd.notna(n) else 0


# ---- newest examples ---------------------------------------------------------------------------------------------

def _until_cutoff(posts: pd.DataFrame) -> pd.DataFrame:
    """Only posts up to the report's 6 PM cutoff (a run GitHub starts next morning must not show next-morning posts)."""
    from src.n_dashboard.sources import _cutoff
    if posts is None or posts.empty or "created" not in posts:
        return pd.DataFrame() if posts is None else posts
    # one clock for filtering, sorting and the 3-day window: UTC timestamps, whatever form they arrived in
    posts = posts.assign(created=pd.to_datetime(posts["created"], utc=True, errors="coerce", format="mixed"))
    return posts[posts["created"].notna() & (posts["created"] <= _cutoff())]


def recent_posts(posts: pd.DataFrame) -> Dict[str, List[dict]]:
    """sub key -> its newest posts (title, excerpt, time, engagement, flair, tickers, link)."""
    posts = _until_cutoff(posts)
    if posts.empty:
        return {}
    out = {}
    for sub, g in posts.sort_values("created", ascending=False).groupby("sub", sort=False):
        rows = []
        for _, r in g.head(RECENT_POSTS).iterrows():
            rows.append({"title": _clip(r.get("title"), 200), "excerpt": _clip(_body(r)), "at": _iso(r["created"]),
                         "score": _int(r.get("score")), "comments": _int(r.get("comments")),
                         "flair": _clip(r.get("flair"), 40), "tickers": list(r.get("tickers") or [])[:4],
                         "url": _url(r.get("permalink"))})
        out[str(sub)] = rows
    return out


def recent_comments(days: int = 3) -> Dict[str, List[dict]]:
    """sub key -> its newest stored comments (the archive fetches comments one night after the post)."""
    from src.n_dashboard.sources import _read_archive, _cutoff
    c = _read_archive("reddit_comments", days, ["id", "created_utc", "community", "text", "score", "post_id"])
    if c.empty:
        return {}
    c = c.copy()
    c["created"] = pd.to_datetime(c["created_utc"], utc=True, errors="coerce", format="mixed")
    c = c.dropna(subset=["created"])
    c = c[c["created"] <= _cutoff()]
    c = c[~c["text"].fillna("").str.strip().str.lower().isin(["", "[deleted]", "[removed]"])]
    out = {}
    for sub, g in c.sort_values("created", ascending=False).groupby(c["community"].fillna("").str.lower(), sort=False):
        out[str(sub)] = [{"text": _clip(r["text"]), "at": _iso(r["created"]), "score": int(_num(r["score"], 0) or 0)}
                         for _, r in g.head(RECENT_COMMENTS).iterrows()]
    return out


def recent_headlines(news: pd.DataFrame) -> List[dict]:
    if news is None or news.empty:
        return []
    n = news.sort_values("created_at", ascending=False).head(RECENT_OTHER)
    return [{"headline": _clip(r.get("headline"), 200), "at": _iso(r["created_at"]),
             "source": str(r.get("source") or "") or None, "tickers": list(r.get("syms") or [])[:4]}
            for _, r in n.iterrows()]


def recent_platform(kind: str) -> List[dict]:
    """Newest Stocktwits messages or Bluesky posts: text and tickers only (no handles, no author ids)."""
    from src.n_dashboard.sources import _read_archive, _cutoff
    cols = ["id", "created_utc", "indexed_utc", "text", "tickers", "sentiment", "backfill"]
    d = _read_archive(kind, 2, cols)
    if d.empty:
        return []
    d = d[d["backfill"].astype(str).str.lower() != "true"]
    when = d["indexed_utc"].where(d["indexed_utc"].notna(), d["created_utc"]) if kind == "bluesky" else d["created_utc"]
    d = d.assign(created=pd.to_datetime(when, utc=True, errors="coerce", format="mixed")).dropna(subset=["created"])
    d = d[(d["created"] <= _cutoff()) & d["text"].fillna("").str.strip().ne("")]
    rows = []
    for _, r in d.sort_values("created", ascending=False).head(RECENT_OTHER).iterrows():
        lab = str(r.get("sentiment") or "")
        rows.append({"text": _clip(r["text"]), "at": _iso(r["created"]),
                     "tickers": [t for t in str(r.get("tickers") or "").split("|") if t][:4],
                     "label": lab if lab in ("Bullish", "Bearish") else None})
    return rows


# ---- tracing one post through the reading steps ------------------------------------------------------------------

_PROC_ERROR: Optional[str] = None
TRACE_STATS: Dict[str, object] = {}


def _processor():
    """The live extractor (RedditProcessor), given a no-op sentiment scorer: the trace reads the post's stored
    sentiment instead of loading a 500 MB model. None when the ticker lists aren't on disk (tests, a bare checkout);
    the reason is kept in _PROC_ERROR and reported in the section's errors."""
    global _PROC_ERROR

    class _NoSentiment:
        def score(self, text, subreddit=None):
            return {"score": 0.0, "category": "neutral", "model_used": "none"}

    try:
        from src.b_analysis.reddit_processor import RedditProcessor
        _PROC_ERROR = None
        return RedditProcessor(sentiment_scorer=_NoSentiment())
    except Exception as ex:
        _PROC_ERROR = f"{type(ex).__name__}: {str(ex)[:120]}"
        return None


def find_tickers(title: str, body: str, proc=None) -> dict:
    """Run one post through the live extractor's steps and keep what each step found or dropped.

    Same order as RedditProcessor.process_row: candidates (capitals, $cashtags, company names) -> stop list -> boost
    (how strongly the post is about each one) -> keep the strong ones -> collision check. With no processor (no ticker
    lists on disk) the light reader of the Sources page is used and the result says so."""
    text = f"{title}\n{body}".strip()
    if proc is None:
        from src.n_dashboard.sources import read_tickers, _resolver
        from src.a_social.archive import cashtags
        kept = read_tickers(text)
        res = _resolver()
        upper = set(re.findall(r"(?<![A-Za-z0-9$/'])([A-Z]{2,5})(?![A-Za-z0-9])", text))
        gate = [{"sym": s, "kept": s in kept, "why": REASON.get(res.reason(s, text), res.reason(s, text))}
                for s in sorted(upper | set(cashtags(text)))][:STRAWS]
        return {"method": "light", "found": [{"sym": g["sym"], "how": "capitals or $cashtag"} for g in gate],
                "stopped": [], "boost": {}, "weak": [], "gate": gate, "kept": kept}
    sym_hits = proc.extract_tickers(text)
    name_hits = proc.company_names(text)
    found = [{"sym": s.lstrip("$"), "how": "$cashtag" if s.startswith("$") else "written in capitals"} for s in sorted(sym_hits)]
    found += [{"sym": s.lstrip("$"), "how": "company name"} for s in sorted(name_hits - sym_hits)]
    cands = sym_hits | name_hits
    no_stops = proc.stop_words(cands)
    stopped = sorted({s.lstrip("$") for s in cands - set(no_stops)})
    boosted, _ = proc.boost_tickers(no_stops, title, body)
    strong = proc.clean_boosted(boosted, abs_floor=2, rel_pct=0.7)
    weak = sorted({s.lstrip("$") for s in boosted if s not in strong})
    gate = []
    for s in sorted(strong):
        r = proc.ticker_resolver.reason(s, text)
        gate.append({"sym": s.lstrip("$"), "kept": not r.startswith("reject"), "why": REASON.get(r, r)})
    return {"method": "live", "found": found[:STRAWS], "stopped": stopped[:STRAWS],
            "boost": {k.lstrip("$"): _num(v, 1) for k, v in sorted(boosted.items(), key=lambda kv: -kv[1])[:STRAWS]},
            "weak": weak[:STRAWS], "gate": gate[:STRAWS], "kept": [g["sym"] for g in gate if g["kept"]]}


def read_slang(text: str) -> dict:
    """The slang reader's working: the normalized text it actually reads, which lexicon phrases fired, and its scores."""
    from src.l_nlp import slang as S
    norm = S.normalize(text)
    fired: Dict[str, List[str]] = {}
    for cat, rxs in S._CAT_RX.items():
        for _, rx in rxs:
            for m in rx.finditer(norm):
                w = m.group(0).strip()[:30]
                if w and w not in fired.get(cat, []):
                    fired.setdefault(cat, []).append(w)
    sc = S.score(text)
    shown = S.normalize(redact(text))   # handles out before normalizing ("u/name" would become "you name")
    return {"normalized": _clip(shown, 240), "fired": {k: v[:8] for k, v in fired.items()},
            "intensity": _num(sc["meme_intensity"]), "direction": _num(sc["meme_direction"]),
            "sarcasm": bool(sc["sarcasm"]), "dd": bool(sc["dd"])}


def read_hype(text: str) -> dict:
    """Hype rules with the words that counted on each side."""
    from src.l_nlp import judges as J
    hype = sorted({m.group(0).strip().lower()[:24] for rx in J._HYPE for m in rx.finditer(text or "")})
    sub = sorted({m.group(0).strip().lower()[:24] for rx in J._SUB for m in rx.finditer(text or "")})
    return {"hype": _num(J.hype_rule_score(text)), "hype_words": hype[:STRAWS], "substance_words": sub[:STRAWS]}


_VADER = None


def _vader(text: str) -> Optional[float]:
    global _VADER
    try:
        if _VADER is None:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            _VADER = SentimentIntensityAnalyzer()
        return _num(_VADER.polarity_scores(text)["compound"])
    except Exception:
        return None


CHUNK = 200_000   # rows per read: the score and post-ticker files only grow, so never load them whole


def _lookup(path, cols, key: str, want: set) -> pd.DataFrame:
    """Rows of a (possibly large, possibly gzipped) CSV whose `key` is in `want`, read in chunks."""
    parts = [ch[ch[key].isin(want)] for ch in pd.read_csv(path, usecols=cols, dtype={key: str}, chunksize=CHUNK)]
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def stored_scores(text_ids: List[str]) -> Dict[str, Dict[str, dict]]:
    """judge -> text_id -> {tone, hype} from the nightly score files (data/nlp/scores_<judge>.csv.gz)."""
    out: Dict[str, Dict[str, dict]] = {}
    want = set(text_ids)
    for judge, _, _ in READERS:
        try:
            from src.l_nlp.store import scores_path
            p = scores_path(judge)
            if not p.exists():
                continue
            d = _lookup(p, ["text_id", "tone", "hype"], "text_id", want).drop_duplicates("text_id", keep="last")
            out[judge] = {r.text_id: {"tone": _num(r.tone), "hype": _num(r.hype)} for r in d.itertuples(index=False)}
        except Exception:
            continue
    return out


def stored_sentiment(post_ids: List[str]) -> Dict[str, Dict[str, float]]:
    """post id -> ticker -> the old per-subreddit model's score, as the nightly stored it (post_tickers_all.csv). The keys
    are the tickers the nightly actually kept for that post (it also read the top comments collected with it)."""
    try:
        from src.utils.path_config import processed_reddit_by_day_dir
        p = processed_reddit_by_day_dir / "post_tickers_all.csv"
        if not p.exists():
            return {}
        d = _lookup(p, ["post_id", "ticker", "post_sentiment"], "post_id", set(post_ids))
        out: Dict[str, Dict[str, float]] = {}
        for r in d.itertuples(index=False):   # every ticker the nightly kept for the post; None = no score stored
            out.setdefault(str(r.post_id), {})[str(r.ticker)] = _num(r.post_sentiment)
        return out
    except Exception:
        return {}


def _old_model(sub: str) -> str:
    try:
        from src.utils.config import subreddit_to_model_map, default_model
        m = subreddit_to_model_map.get(sub, default_model)
    except Exception:
        return ""
    return {"cardiffnlp/twitter-roberta-base-sentiment-latest": "Twitter RoBERTa (trained on tweets)",
            "ProsusAI/finbert": "FinBERT (trained on financial news)"}.get(m, m)


def trace_post(row: dict, proc=None, scores=None, sentiment=None) -> dict:
    """One post, step by step. `row` has id (t3_...), sub, created, title, text, flair, score, comments, permalink."""
    from src.a_social.reddit_archive import CORE
    from src.a_social.tags import tag_text
    from src.l_nlp.texts import REDDIT_CHARS
    title = str(row.get("title") or "")
    body = _body(row)
    sub = str(row.get("sub") or "").lower()
    pid = str(row.get("id") or "").replace("t3_", "")
    judged = f"{title}\n{body}".strip()[:REDDIT_CHARS]     # what every reader sees: title + body, first 1,500 chars
    tk = find_tickers(title, body, proc)
    scores = scores or {}
    readers = []
    for judge, label, axis in READERS:
        live = None
        got = (scores.get(judge) or {}).get("reddit:" + pid)
        if got:
            pass                                   # stored score wins; nothing to recompute
        elif judge == "hype_rules":
            live = {"hype": read_hype(judged)["hype"]}
        elif judge == "meme":
            s = read_slang(judged)
            live = {"tone": s["direction"], "hype": s["intensity"]}
        elif judge == "vader":
            v = _vader(judged)
            live = {"tone": v} if v is not None else None
        val = got or live
        readers.append({"judge": judge, "name": label, "axis": axis,
                        "tone": (val or {}).get("tone"), "hype": (val or {}).get("hype"),
                        "state": "stored" if got else "recomputed" if live else "not read yet"})
    stored = (sentiment or {}).get(pid)
    old = stored or {}
    # The walk reads title + body; the nightly also read the top comments collected with the post, so its kept list
    # (when stored) is the post's real contribution and is shown next to the walk's.
    tk["scope"] = "title and body"
    tk["nightly"] = sorted(old) if stored is not None else None
    core = {s.lower() for s in CORE}
    return {
        "id": "t3_" + pid, "sub": sub, "tier": "core" if sub in core else "archive",
        "at": _iso(row.get("created")), "title": _clip(title, 300), "body": _clip(body, TRACE_BODY),
        "body_chars": len(body), "read_chars": len(judged), "flair": _clip(row.get("flair"), 40),
        "score": _int(row.get("score")), "comments": _int(row.get("comments")), "url": _url(row.get("permalink")),
        "tickers": tk,
        "old_sentiment": {"model": _old_model(sub), "per_ticker": {t: v for t, v in old.items() if v is not None}},
        "readers": readers,
        "hype_rules": read_hype(judged),
        "slang": read_slang(judged),
        "tags": [t for t in tag_text(judged).split("|") if t],
    }


def trace_examples(posts: pd.DataFrame, proc=None, scores=None, sentiment=None, use_processor: bool = True) -> List[dict]:
    """Up to three recent core-subreddit posts with a label: a meme post, a research post, and one where the collision
    check dropped a word that only looked like a ticker. The most-engaged posts of the last 3 days are tried first."""
    posts = _until_cutoff(posts)
    if posts.empty:
        return []
    from src.a_social.reddit_archive import CORE
    core = {s.lower() for s in CORE}
    p = posts[posts["sub"].isin(core) & posts["title"].fillna("").str.strip().ne("")].copy()
    if p.empty:
        return []
    p = p[p["created"] > p["created"].max() - pd.Timedelta(days=TRACE_DAYS)]
    num = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0) if c in p else 0
    p = p.assign(_eng=num("score") + 2 * num("comments")).sort_values("_eng", ascending=False).head(TRACE_POOL)
    if proc is None and use_processor:
        proc = _processor()
    ids = [str(i).replace("t3_", "") for i in p["id"]]
    if scores is None:
        scores = stored_scores(["reddit:" + i for i in ids])
    if sentiment is None:
        sentiment = stored_sentiment(ids)
    traced, failed = [], 0
    for _, r in p.iterrows():
        try:
            traced.append(trace_post(r.to_dict(), proc, scores, sentiment))
        except Exception:
            failed += 1
    TRACE_STATS.update(tried=len(p), failed=failed, light=proc is None)
    with_tk = [t for t in traced if t["tickers"]["kept"]]
    out, used = [], set()

    def take(label: str, why: str, pool: List[dict], key=None):
        pool = [t for t in pool if t["id"] not in used]
        if key:
            pool = sorted(pool, key=key)
        if pool:
            t = dict(pool[0], label=label, why=why)
            used.add(t["id"])
            out.append(t)

    take("A meme post", "The most-engaged post of the last 3 days written mostly in crowd slang.",
         [t for t in with_tk if (t["slang"]["intensity"] or 0) >= MEME_MIN])
    take("A research post", "The most-engaged post of the last 3 days that reads as research (numbers, filings, earnings).",
         [t for t in with_tk if t["slang"]["dd"] or (t["hype_rules"]["hype"] is not None and t["hype_rules"]["hype"] <= 0.3)])
    take("A word that looked like a ticker", "A post where the collision check threw out a word that only looked like a stock symbol.",
         [t for t in traced if any(not g["kept"] for g in t["tickers"]["gate"])])
    if not out and with_tk:
        take("A recent post", "The most-engaged post of the last 3 days that names a stock.", with_tk)
    return out[:TRACE_MAX]


# ---- the section ---------------------------------------------------------------------------------------------------

def build(posts: pd.DataFrame, news: pd.DataFrame) -> dict:
    out: Dict[str, object] = {"display_only": True}

    def part(name, fn, empty):
        try:
            out[name] = fn()
        except Exception as ex:
            out[name] = empty
            out.setdefault("errors", {})[name] = f"{type(ex).__name__}: {str(ex)[:120]}"

    part("reddit_posts", lambda: recent_posts(posts), {})
    part("reddit_comments", recent_comments, {})
    part("headlines", lambda: recent_headlines(news), [])
    part("stocktwits", lambda: recent_platform("stocktwits"), [])
    part("bluesky", lambda: recent_platform("bluesky"), [])
    TRACE_STATS.clear()
    part("trace", lambda: trace_examples(posts), [])
    # say when the walk ran degraded (no live extractor, posts that failed) so it isn't mistaken for a quiet night
    if TRACE_STATS.get("light") and _PROC_ERROR:
        out.setdefault("errors", {})["trace_extractor"] = _PROC_ERROR
    if TRACE_STATS.get("failed"):
        out.setdefault("errors", {})["trace_posts"] = f"{TRACE_STATS['failed']} of {TRACE_STATS['tried']} posts failed to trace"
    return out
