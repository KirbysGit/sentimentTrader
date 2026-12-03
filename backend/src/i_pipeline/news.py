"""Alpaca news: download free headlines (Benzinga feed) and learn how the crowd *reacts* to them.

The idea (Colin's thesis): don't trade the headline's tone, trade the market's reaction to it. So every
headline gets a label that is the stock's actual move that day, in excess of SPY:

    event day E   = first trading day whose 4 PM close comes after the headline
    reaction      = close(E) / close(E-1) - 1  -  same for SPY        (winsorized at +-15%)

A ridge regression learns which words, which stocks (entities) and which news sources tend to come
with big up or down reactions. It is re-fit every month on the past 24 months only, so a headline in
month M is always scored by a model that never saw month M (walk-forward, like everything else here).
The learned weights are saved so you can read them: data/pipeline/news_term_weights.csv.

From that, per (decision day D, ticker) the news source builds attention features, the model's
expected reaction, the realized reaction, and the *surprise* (realized minus expected): did the crowd
over- or under-react compared with what headlines like these usually cause? The evaluator then decides,
out of sample, whether any of that predicts the next 5 days, the same way it judges every other input.

Keys: put ALPACA_PAPER_API_KEY and ALPACA_PAPER_SECRET_KEY in the repo's .env (the free paper keys
work for news). Without keys the fetch step just says so and everything else keeps running.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import paths

NEWS_URL = "https://data.alpaca.markets/v1beta1/news"
NY = "America/New_York"
EVENING_RUN_HOUR = 18          # the daily job runs ~6 PM New York time
MAX_SYMBOLS_PER_HEADLINE = 3   # roundups ("10 stocks moving premarket") say little about any one name
REACTION_CLIP = 0.15
TRAIN_MONTHS = 24
MIN_TRAIN_ROWS = 2000
RIDGE_ALPHA = 30.0
NEWS_COLS = ["id", "created_at", "headline", "summary", "symbols", "source", "author"]


# ---- download ----------------------------------------------------------------------------------

def alpaca_keys() -> Optional[Dict[str, str]]:
    try:
        from dotenv import load_dotenv
        load_dotenv(paths.backend_dir.parent / ".env")
        load_dotenv(paths.backend_dir / ".env")
    except Exception:
        pass
    key = (os.getenv("ALPACA_PAPER_API_KEY") or os.getenv("APCA_API_KEY_ID") or "").strip()
    secret = (os.getenv("ALPACA_PAPER_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY") or "").strip()
    if not key or not secret:
        return None
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def _month_file(ts: pd.Timestamp):
    return paths.news_dir / f"news_{ts:%Y%m}.csv.gz"


def _rows(items: List[dict]) -> List[dict]:
    out = []
    for n in items:
        out.append({
            "id": n.get("id"), "created_at": n.get("created_at"), "headline": n.get("headline") or "",
            "summary": n.get("summary") or "", "symbols": "|".join(n.get("symbols") or []),
            "source": n.get("source") or "", "author": n.get("author") or "",
        })
    return out


def fetch_news_range(start: datetime, end: datetime, symbols: Optional[List[str]] = None, session=None,
                     headers=None, pause: float = 0.35, max_pages: int = 100000) -> pd.DataFrame:
    """All headlines between start and end (UTC). Free plan allows ~200 requests/minute; `pause` keeps
    us under it. Without `symbols` you get every headline Alpaca has."""
    import requests
    session = session or requests.Session()
    headers = headers or alpaca_keys()
    if headers is None:
        raise RuntimeError("no Alpaca keys in .env (ALPACA_PAPER_API_KEY / ALPACA_PAPER_SECRET_KEY)")
    params = {"start": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
              "limit": 50, "sort": "asc", "include_content": "false"}
    if symbols:
        params["symbols"] = ",".join(symbols)
    rows, token, pages = [], None, 0
    while pages < max_pages:
        if token:
            params["page_token"] = token
        r = session.get(NEWS_URL, params=params, headers=headers, timeout=30)
        if r.status_code == 429:          # rate limited: back off and retry the same page
            time.sleep(10)
            continue
        r.raise_for_status()
        js = r.json()
        rows.extend(_rows(js.get("news", [])))
        token = js.get("next_page_token")
        pages += 1
        if not token:
            break
        time.sleep(pause)
    return pd.DataFrame(rows, columns=NEWS_COLS)


def save_news(df: pd.DataFrame) -> int:
    """Merge into monthly files (dedupe by id). Returns number of new headlines."""
    if df is None or df.empty:
        return 0
    paths.ensure_dirs()
    df = df.copy()
    ts = pd.to_datetime(df["created_at"], utc=True)
    added = 0
    for month, g in df.groupby(ts.dt.strftime("%Y-%m")):
        f = _month_file(pd.Timestamp(month + "-01"))
        old = pd.read_csv(f, dtype={"id": str}) if f.exists() else pd.DataFrame(columns=NEWS_COLS)
        g = g.astype({"id": str})
        both = pd.concat([old, g], ignore_index=True).drop_duplicates("id", keep="last")
        added += len(both) - len(old)
        both.sort_values("created_at").to_csv(f, index=False, compression="gzip")
    return added


def _utc(t) -> pd.Timestamp:
    """'2025-01-01', '2025-01-01T00:00:00Z' or a Timestamp -> tz-aware UTC Timestamp."""
    ts = pd.Timestamp(t)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def has_news() -> bool:
    return paths.news_dir.exists() and any(paths.news_dir.glob("news_*.csv.gz"))


def fetch_news(start: str = "2020-01-01", symbols: Optional[List[str]] = None, verbose: bool = True,
               only_recent: bool = False) -> int:
    """Incremental + resumable download. First run back-fills month by month from `start` (a few hours
    for several years at the free rate limit; safe to stop and re-run, finished months are skipped).
    Later runs only fetch since the newest stored headline."""
    headers = alpaca_keys()
    if headers is None:
        if verbose:
            print("  news: no Alpaca keys in .env yet (ALPACA_PAPER_API_KEY / ALPACA_PAPER_SECRET_KEY), skipping")
        return 0
    paths.ensure_dirs()
    now = datetime.now(timezone.utc)
    start_ts = _utc(start)
    months = pd.date_range(start_ts.replace(day=1, hour=0, minute=0, second=0), pd.Timestamp(now), freq="MS")
    if only_recent:  # daily top-up: just the current and previous month
        months = months[-2:]
    added = 0
    for i, m in enumerate(months):
        f = _month_file(m)
        m_end = months[i + 1] if i + 1 < len(months) else pd.Timestamp(now)
        is_current = i + 1 >= len(months) - 1   # current and previous month are always refreshed
        if f.exists() and not is_current:
            continue
        s = max(m, start_ts).to_pydatetime()
        if f.exists():
            last = pd.to_datetime(pd.read_csv(f, usecols=["created_at"])["created_at"], utc=True).max()
            s = max(s, (last - pd.Timedelta(hours=6)).to_pydatetime())
        df = fetch_news_range(s, m_end.to_pydatetime(), symbols=symbols, headers=headers)
        n = save_news(df)
        added += n
        if verbose:
            print(f"  news {m:%Y-%m}: +{n} headlines")
    return added


def load_news(start: Optional[str] = None) -> pd.DataFrame:
    files = sorted(paths.news_dir.glob("news_*.csv.gz")) if paths.news_dir.exists() else []
    if not files:
        return pd.DataFrame(columns=NEWS_COLS)
    df = pd.concat([pd.read_csv(f, dtype={"id": str}) for f in files], ignore_index=True)
    df = df.drop_duplicates("id", keep="last")
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    if start is not None:
        df = df[df["created_at"] >= _utc(start)]
    for c in ("headline", "summary", "symbols", "source", "author"):
        df[c] = df[c].fillna("").astype(str)
    return df.reset_index(drop=True)


# ---- timing ------------------------------------------------------------------------------------

def _next_trading_day_at_or_after(days: pd.DatetimeIndex, cal: pd.DatetimeIndex) -> np.ndarray:
    pos = cal.searchsorted(days.values, side="left")
    out = np.full(len(days), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    ok = pos < len(cal)
    out[ok] = cal.values[pos[ok]]
    return out


def assign_days(ts_utc: pd.Series, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """For each headline time: decision day D (first evening run after it) and event day E (first 4 PM
    close after it). Both are trading days from `calendar` (normalized, tz-naive)."""
    ny = pd.to_datetime(ts_utc, utc=True).dt.tz_convert(NY)
    local_day = ny.dt.tz_localize(None).dt.normalize()
    hour = ny.dt.hour + ny.dt.minute / 60.0
    # event day: same day if before the 4 PM close (and that day trades), else the next trading day.
    e_day = local_day.where(hour < 16, local_day + pd.Timedelta(days=1))
    d_day = local_day.where(hour < EVENING_RUN_HOUR, local_day + pd.Timedelta(days=1))
    return pd.DataFrame({
        "event_day": _next_trading_day_at_or_after(pd.DatetimeIndex(e_day), calendar),
        "decision_day": _next_trading_day_at_or_after(pd.DatetimeIndex(d_day), calendar),
    }, index=ts_utc.index)


def explode_symbols(news: pd.DataFrame, universe: List[str]) -> pd.DataFrame:
    """One row per (headline, symbol) for symbols in our universe; drops roundup headlines."""
    n = news.copy()
    n["sym_list"] = n["symbols"].str.replace(".", "-", regex=False).str.upper().str.split("|")
    n["n_syms"] = n["sym_list"].map(lambda x: len([s for s in x if s]))
    n = n[(n["n_syms"] >= 1) & (n["n_syms"] <= MAX_SYMBOLS_PER_HEADLINE)]
    ex = n.explode("sym_list").rename(columns={"sym_list": "ticker"})
    uni = set(universe)
    return ex[ex["ticker"].isin(uni)].reset_index(drop=True)


def attach_reactions(ex: pd.DataFrame, close: pd.DataFrame, bench_close: pd.Series) -> pd.DataFrame:
    """Add event/decision days and the realized excess reaction on the event day."""
    cal = pd.DatetimeIndex(close.index)
    days = assign_days(ex["created_at"], cal)
    ex = ex.assign(event_day=days["event_day"].values, decision_day=days["decision_day"].values)
    # keep headlines whose reaction day isn't in the price calendar yet (4-6 PM on the latest day): they
    # count toward today's features now; their realized reaction stays missing until that close exists.
    ex = ex.dropna(subset=["decision_day"])
    ret = close.pct_change(fill_method=None)
    bret = bench_close.pct_change(fill_method=None)
    exc = ret.sub(bret, axis=0)
    stacked = exc.stack()
    key = pd.MultiIndex.from_arrays([pd.DatetimeIndex(ex["event_day"]), ex["ticker"]])
    ex["reaction"] = stacked.reindex(key).to_numpy()
    ex["reaction"] = ex["reaction"].clip(-REACTION_CLIP, REACTION_CLIP)
    return ex.reset_index(drop=True)


# ---- the reaction model ------------------------------------------------------------------------

def _docs(ex: pd.DataFrame) -> List[str]:
    """Headline words (unigrams + bigrams)."""
    return list(ex["headline"].str.lower())


def _meta_docs(ex: pd.DataFrame) -> List[str]:
    """One entity token + one source token per row, vectorized separately so they never form bigrams with
    headline words. These are how the model learns per-stock and per-outlet tendencies."""
    src = ex["source"].str.lower().str.replace(r"\W+", "", regex=True)
    return list("zzent" + ex["ticker"].str.lower().str.replace("-", "") + " zzsrc" + src)


def _vectorizers():
    from sklearn.feature_extraction.text import CountVectorizer
    # min_df=20 keeps a single company's one-off earnings headline ("acme reports q3") out of the vocabulary.
    words = CountVectorizer(ngram_range=(1, 2), min_df=20, max_features=50000, binary=True,
                            token_pattern=r"(?u)\b[a-z][a-z0-9\-]+\b", stop_words="english")
    meta = CountVectorizer(min_df=5, binary=True, token_pattern=r"\S+", lowercase=False)
    return words, meta


def _matrix(model, rows, fit=False):
    from scipy.sparse import hstack
    if fit:
        return hstack([model["words"].fit_transform(_docs(rows)), model["meta"].fit_transform(_meta_docs(rows))]).tocsr()
    return hstack([model["words"].transform(_docs(rows)), model["meta"].transform(_meta_docs(rows))]).tocsr()


def fit_reaction_model(train: pd.DataFrame, alpha: float = RIDGE_ALPHA):
    from sklearn.linear_model import Ridge
    t = train.dropna(subset=["reaction"])
    if len(t) < MIN_TRAIN_ROWS:
        return None
    words, meta = _vectorizers()
    model = {"words": words, "meta": meta, "n": len(t)}
    X = _matrix(model, t, fit=True)
    y = t["reaction"].to_numpy()
    model["ridge"] = Ridge(alpha=alpha, solver="sparse_cg").fit(X, y - y.mean())
    model["mean"] = float(y.mean())
    return model


def predict_reaction(model, rows: pd.DataFrame) -> np.ndarray:
    if model is None or rows.empty:
        return np.full(len(rows), np.nan)
    return model["ridge"].predict(_matrix(model, rows)) + model["mean"]


def term_weights(model, top: int = 200) -> pd.DataFrame:
    """Readable weights: positive = headlines with this term/entity/source tend to see the stock beat SPY
    that day. 'zzent<ticker>' rows are per-stock weights, 'zzsrc<source>' rows per-outlet weights."""
    if model is None:
        return pd.DataFrame(columns=["term", "weight_bps", "kind"])
    names = np.concatenate([model["words"].get_feature_names_out(), model["meta"].get_feature_names_out()])
    w = model["ridge"].coef_ * 1e4
    df = pd.DataFrame({"term": names, "weight_bps": w})
    df["kind"] = np.where(df["term"].str.startswith("zzent"), "entity",
                          np.where(df["term"].str.startswith("zzsrc"), "source", "term"))
    df["term"] = df["term"].str.replace("^zzent|^zzsrc", "", regex=True)
    df = df.reindex(df["weight_bps"].abs().sort_values(ascending=False).index)
    return df.groupby("kind").head(top).reset_index(drop=True)


def walk_forward_predictions(ex: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Expected reaction for every (headline, ticker), from a model fit only on months before it.
    Training rows must have their reaction known before the month starts (event day < month start)."""
    ex = ex.copy()
    ex["pred_reaction"] = np.nan
    if ex.empty:
        return ex
    month = pd.DatetimeIndex(ex["decision_day"]).to_period("M")
    last_model = None
    for m in sorted(month.unique()):
        ms = m.to_timestamp()
        tr = ex[(ex["event_day"] < ms) & (ex["event_day"] >= ms - pd.DateOffset(months=TRAIN_MONTHS))]
        model = fit_reaction_model(tr)
        sel = month == m
        ex.loc[sel, "pred_reaction"] = predict_reaction(model, ex[sel])
        if model is not None:
            last_model = model
        if verbose and model is not None and m.month == 1:
            print(f"  news model {m}: trained on {model['n']:,} headlines")
    ex.attrs["last_model"] = last_model
    return ex


def save_weights(model) -> None:
    if model is None:
        return
    paths.ensure_dirs()
    term_weights(model).to_csv(paths.pipeline_dir / "news_term_weights.csv", index=False)
