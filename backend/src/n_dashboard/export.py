"""Build the dashboard's data: one small JSON summary of what the system did, from files the evening steps
already wrote. The static site in /dashboard (repo root) reads it.

    build()        -> dict with: meta, runs, checks, paper, shadow, ledger, inputs, confidence, picks, hype,
                      discovery, leads, graph
    encrypt(d, pw) -> the same dict, encrypted for the public site (AES-256-GCM, key = PBKDF2-SHA256(pw)),
                      decrypted in the browser with the Web Crypto API after you type the passphrase once.

Only summaries leave the snapshot: no keys, no account numbers, no raw posts, no logs. The repo and its
Pages site are public, so the site only ever gets the encrypted form (scripts/ci/build_dashboard.py).
Every section is built on its own: a missing or broken file leaves that section empty, never the whole page.
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from src.i_pipeline import paths

SCHEMA = 1
PBKDF2_ITER = 310_000
RUNS_KEPT = 21
EQUITY_DAYS = 400
HYPE_TOP = 25
GRAPH_MAX_EDGES_PER_NODE = 4
CORR_WINDOW = 126
CORR_MIN_RHO = 0.5


# ---- helpers --------------------------------------------------------------------------------------

def _read(p, **kw) -> pd.DataFrame:
    try:
        return pd.read_csv(p, **kw) if p is not None and p.exists() else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def _clean(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else round(f, 4)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.isoformat()[:19]
    if v is None or (isinstance(v, str) and v == ""):
        return v
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def _rows(df: pd.DataFrame, cols: Optional[List[str]] = None, n: Optional[int] = None) -> List[dict]:
    if df is None or df.empty:
        return []
    keep = [c for c in (cols or list(df.columns)) if c in df.columns]
    d = df[keep] if n is None else df[keep].head(n)
    return [{k: _clean(v) for k, v in r.items()} for r in d.to_dict("records")]


_STEP = re.compile(r"^(ok|FAILED)(?::\s*|\s*\()?(.*?)\)?\s*\[(\d+)s\]\s*$", re.S)


def parse_step(v) -> dict:
    """'ok (3 picks) [12s]' / 'FAILED: ValueError: x [3s]' -> {status, detail, secs}."""
    s = "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)
    m = _STEP.match(s.strip())
    if not m:
        return {"status": "FAILED" if s.startswith("FAILED") else ("ok" if s.startswith("ok") else "skipped"),
                "detail": s[:240], "secs": None}
    return {"status": m.group(1), "detail": m.group(2).strip()[:240], "secs": int(m.group(3))}


# ---- sections -------------------------------------------------------------------------------------

def runs_section() -> dict:
    log = _read(paths.reports_dir / "evening_runs.csv")
    out = []
    for r in _rows(log.tail(RUNS_KEPT).iloc[::-1] if not log.empty else log):
        rid = str(r.pop("run_id", "") or "")
        steps = {k: parse_step(v) for k, v in r.items() if v is not None}
        n_fail = sum(s["status"] == "FAILED" for s in steps.values())
        out.append({"run_id": rid, "when": _run_time(rid), "steps": steps, "failed": n_fail,
                    "secs": sum(s["secs"] or 0 for s in steps.values())})
    coll = None
    logs = sorted((paths.data_dir / "logs").glob("nightly_*.log")) if (paths.data_dir / "logs").exists() else []
    if logs:
        txt = logs[-1].read_text(encoding="utf-8", errors="replace")
        coll = {"log": logs[-1].stem.replace("nightly_", ""),
                "status": "FAILED" if ("collection crashed" in txt or "FAIL stage" in txt) else "ok"}
    return {"recent": out, "collection": coll}


def _run_time(rid: str) -> Optional[str]:
    try:
        return datetime.strptime(rid[:15], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).isoformat()
    except Exception:
        return None


def health_section() -> Optional[dict]:
    """Tonight's health check (src/n_dashboard/health.py): level + the rows that are not OK, for the site banner."""
    from . import health
    h = health.load_latest()
    if not h:
        return None
    return {"level": h.get("level"), "generated_at": h.get("generated_at"), "posts": h.get("posts"),
            "problems": h.get("problems", [])[:12]}


def checks_section() -> List[dict]:
    from src.i_pipeline import checks
    return _rows(_read(checks.latest_path), ["check", "level", "detail"])


def paper_section() -> dict:
    eq = _read(paths.trading_dir / "paper_equity.csv")
    runs = _read(paths.trading_dir / "paper_runs.csv")
    dec = _read(paths.trading_dir / "paper_decisions.csv")
    last_run = _rows(runs.tail(1))[0] if not runs.empty else None
    decisions = []
    if last_run and not dec.empty and "run_id" in dec.columns:
        decisions = _rows(dec[dec["run_id"] == last_run.get("run_id")], ["ticker", "action", "side", "usd", "target_usd", "reason"])
    return {"equity": _rows(eq.tail(EQUITY_DAYS), ["date", "book_value", "book_return_%", "spy_return_%", "book_vs_spy_%"]),
            "last_run": {k: last_run.get(k) for k in ("run_id", "status", "mode", "orders", "book_value") if k in last_run} if last_run else None,
            "decisions": decisions}


def shadow_section() -> List[dict]:
    sh = _read(paths.trading_dir / "shadow_equity.csv")
    return _rows(sh, ["date", "variant", "value", "return_%", "spy_return_%", "vs_spy_%", "mode", "names"])


def ledger_section() -> dict:
    from src.j_ledger import ledger as L
    card = L.current_card(_read(L.scorecard_path))
    ev = _read(L.events_path)
    counts = card["status"].value_counts().to_dict() if not card.empty and "status" in card.columns else {}
    if not card.empty and "t_recent" in card.columns:
        card = card.sort_values("t_recent", ascending=False)
    return {"counts": {k: int(v) for k, v in counts.items()},
            "signals": _rows(card, ["signal_id", "version", "status", "weight_mult", "n_resolved", "mean_excess_5d_%",
                                    "hit_rate_%", "paper_pnl_%", "t_recent"], 80),
            "events": _rows(ev.tail(30).iloc[::-1] if not ev.empty else ev, ["date", "signal_id", "from", "to", "reason"])}


def inputs_section() -> dict:
    st = _read(paths.input_status_path)
    out: Dict[str, Any] = {"counts": {}, "top": [], "luck": [], "family_spa_p": None, "luck_as_of": None, "pass_bar": None}
    if not st.empty:
        out["counts"] = {k: int(v) for k, v in st["status"].value_counts().items()} if "status" in st.columns else {}
        if "oos_t_12m" in st.columns:
            st = st.assign(_a=pd.to_numeric(st["oos_t_12m"], errors="coerce").abs()).sort_values("_a", ascending=False)
        out["top"] = _rows(st, ["feature", "status", "sign", "oos_ic_12m", "oos_t_12m", "oos_t_all", "pass_bar"], 30)
        if "pass_bar" in st.columns and st["pass_bar"].notna().any():
            out["pass_bar"] = _clean(st["pass_bar"].dropna().iloc[0])
    try:
        from src.i_pipeline.luck import load_inputs_luck
        t = load_inputs_luck()
        if not t.empty:
            out["luck"] = _rows(t, ["feature", "status", "oos_t_12m", "p", "q_bh", "bh_pass", "stepm_keep"], 15)
            out["family_spa_p"] = _clean(t["family_spa_p"].iloc[0]) if "family_spa_p" in t.columns else None
            out["luck_as_of"] = _clean(t["as_of"].iloc[0]) if "as_of" in t.columns else None
    except Exception:
        pass
    return out


def confidence_section() -> dict:
    from src.j_ledger import confidence as C
    hist = _read(C.hist_path)
    if hist.empty:
        return {}
    snap = hist[hist["date"] == hist["date"].max()].sort_values("confidence", ascending=False)
    picks = _read(C.picks_path)
    if not picks.empty:
        picks = picks[picks["date"].astype(str) == picks["date"].astype(str).max()]
    return {"date": _clean(snap["date"].iloc[0]), "bar_t": _clean(snap["bar_t"].iloc[0]),
            "n_tested": _clean(snap["n_tested"].iloc[0]),
            "signals": _rows(snap, ["subject", "n_results", "confidence", "band", "edge_mid_%", "edge_low_%", "edge_high_%"], 20),
            "picks": _rows(picks, ["source", "ticker", "confidence", "band", "edge_mid_%", "edge_low_%", "edge_high_%"], 30)}


def picks_section() -> dict:
    files = sorted(paths.signals_dir.glob("signals_*.csv")) if paths.signals_dir.exists() else []
    if not files:
        return {}
    sig = _read(files[-1])
    if sig.empty:
        return {}
    date = files[-1].stem.replace("signals_", "")
    picked = sig[sig["pick"].astype(bool)] if "pick" in sig.columns else sig.iloc[0:0]
    return {"date": date, "n_scored": int(len(sig)),
            "picks": _rows(picked, ["ticker", "score", "sleeve", "inputs_used"], 30),
            "holding_spy": bool(picked.empty)}


def _reddit_daily() -> pd.DataFrame:
    d = _read(paths.reddit_daily_path)
    if d.empty:
        return d
    d["ticker"] = d["ticker"].astype(str).str.upper()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    for c in ("mention_count", "total_engagement", "weighted_sentiment", "subreddit_diversity"):
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        else:
            d[c] = np.nan
    return d.dropna(subset=["date"])


def hype_section(reddit: Optional[pd.DataFrame] = None) -> dict:
    out: Dict[str, Any] = {"reddit": [], "reddit_series": {}, "reddit_as_of": None, "news": [], "news_as_of": None}
    d = _reddit_daily() if reddit is None else reddit
    if not d.empty:
        last = d["date"].max()
        w7 = d[d["date"] > last - pd.Timedelta(days=7)]
        p7 = d[(d["date"] <= last - pd.Timedelta(days=7)) & (d["date"] > last - pd.Timedelta(days=14))]
        g = w7.groupby("ticker").agg(mentions_7d=("mention_count", "sum"), engagement_7d=("total_engagement", "sum"),
                                     subs=("subreddit_diversity", "max"), sentiment=("weighted_sentiment", "mean"))
        g["mentions_1d"] = d[d["date"] == last].groupby("ticker")["mention_count"].sum()
        g["prev_7d"] = p7.groupby("ticker")["mention_count"].sum()
        g = g.fillna({"mentions_1d": 0, "prev_7d": 0})
        g["change_%"] = np.where(g["prev_7d"] > 0, 100 * (g["mentions_7d"] / g["prev_7d"].replace(0, np.nan) - 1), np.nan)
        g = g.sort_values("mentions_7d", ascending=False).head(HYPE_TOP).reset_index()
        out["reddit"] = _rows(g, ["ticker", "mentions_1d", "mentions_7d", "prev_7d", "change_%", "engagement_7d", "subs", "sentiment"])
        out["reddit_as_of"] = last.date().isoformat()
        top = list(g["ticker"])
        s = d[(d["ticker"].isin(top)) & (d["date"] > last - pd.Timedelta(days=30))]
        piv = s.groupby(["date", "ticker"])["mention_count"].sum().unstack("ticker").reindex(
            pd.date_range(last - pd.Timedelta(days=29), last, freq="D")).fillna(0)
        out["reddit_series"] = {"dates": [x.date().isoformat() for x in piv.index],
                                "series": {t: [int(v) for v in piv[t]] for t in top if t in piv.columns}}
    try:
        from src.i_pipeline.news import load_news
        n = load_news(start=(pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=10)).isoformat())
        if not n.empty:
            last = n["created_at"].max()
            n = n[n["created_at"] > last - pd.Timedelta(days=3)].copy()
            n["sym"] = n["symbols"].str.upper().str.split("|")
            n["n_syms"] = n["sym"].map(lambda x: len([s for s in x if s]))
            ex = n[n["n_syms"].between(1, 3)].explode("sym")
            ex = ex[ex["sym"] != ""].sort_values("created_at", ascending=False)
            g = ex.groupby("sym").agg(headlines=("id", "nunique"), latest=("headline", "first"),
                                      latest_at=("created_at", "first"), source=("source", "first"))
            g = g.sort_values("headlines", ascending=False).head(HYPE_TOP).reset_index().rename(columns={"sym": "ticker"})
            g["latest"] = g["latest"].str.slice(0, 160)
            out["news"] = _rows(g, ["ticker", "headlines", "latest", "latest_at", "source"])
            out["news_as_of"] = _clean(last)
    except Exception:
        pass
    return out


def discovery_section() -> dict:
    from src.k_discovery import discovery as D
    fs = D.files()
    picks = _read(fs["picks"])
    cand = _read(fs["candidates"])
    out: Dict[str, Any] = {"picks": [], "candidates": [], "sleeve": {}}
    if not picks.empty:
        out["picks"] = _rows(picks[picks["date"] == picks["date"].max()],
                             ["date", "ticker", "recent_mentions", "base_rate", "ratio", "sources", "news_recent", "price"], 15)
    if not cand.empty:
        if "date" in cand.columns:
            cand = cand[cand["date"] == cand["date"].max()]
        if "ratio" in cand.columns:
            cand = cand.sort_values("ratio", ascending=False)
        out["candidates"] = _rows(cand, ["date", "ticker", "recent_mentions", "base_rate", "ratio", "sources", "news_recent"], 20)
    try:
        out["sleeve"] = {k: _clean(v) for k, v in D.sleeve_summary().items()}
    except Exception:
        pass
    return out


def leads_section() -> dict:
    from src.k_discovery import leads as LD
    fs = LD.files()
    wl = _read(fs["watchlist"])
    flags = _read(fs["flags"])
    viral = []
    if not flags.empty and "lead" in flags.columns:
        v = flags[flags["lead"] == "viral_top"]
        if not v.empty:
            v = v[v["date"] == v["date"].max()].sort_values("value", ascending=False)
            viral = _rows(v, ["date", "ticker", "value"], 15)
    return {"date": _clean(wl["date"].iloc[0]) if not wl.empty and "date" in wl.columns else None,
            "watchlist": _rows(wl, ["ticker", "leads", "expected_excess_5d_%", "confidence", "band", "status"], 25),
            "viral_peaks": viral,
            "weights": _rows(_read(fs["weights"]), ["lead", "horizon", "status", "prior_mean_%", "n_live", "live_mean_%", "live_t", "est_mean_%"]),
            "adjustments": _rows(_read(fs["adjustments"]).tail(8), ["date", "lead", "old_status", "new_status", "reason"])}


def _recent_returns(tickers: List[str]) -> pd.DataFrame:
    """Last ~CORR_WINDOW+5 days of daily returns (wide, tickers + SPY) from prices_daily.csv, read in chunks."""
    if not paths.prices_path.exists():
        return pd.DataFrame()
    want = set(tickers) | {"SPY"}
    parts = []
    for ch in pd.read_csv(paths.prices_path, usecols=lambda c: c in ("date", "ticker", "close", "adj_close"), chunksize=500_000):
        parts.append(ch[ch["ticker"].isin(want)])
    if not parts:
        return pd.DataFrame()
    p = pd.concat(parts)
    p["date"] = pd.to_datetime(p["date"].astype(str).str[:10], errors="coerce")
    px = p["adj_close"].fillna(p["close"]) if "adj_close" in p.columns else p["close"]
    wide = p.assign(px=pd.to_numeric(px, errors="coerce")).pivot_table(index="date", columns="ticker", values="px").sort_index()
    wide = wide.iloc[-(CORR_WINDOW + 6):]
    return wide.pct_change(fill_method=None).iloc[1:]


def graph_section(hype: Optional[dict] = None, picks: Optional[dict] = None, leads: Optional[dict] = None) -> dict:
    """Nodes = companies with a GICS sector/sub-industry; edges = the strongest stock-to-stock links per layer
    as of today (supply/competitor/mention from 10-Ks, shared directors, 6-month co-movement)."""
    from src.m_graph import industry, store
    ind = _read(industry.industries_path)
    if ind.empty:
        return {"nodes": [], "edges": [], "layers": []}
    ind = ind.drop_duplicates("ticker", keep="last")
    tickers = list(ind["ticker"].astype(str))
    nodes = ind[["ticker", "name", "sector", "sub_industry"]].copy()

    rets = pd.DataFrame()
    try:
        rets = _recent_returns(tickers)
    except Exception:
        pass
    if not rets.empty and "SPY" in rets.columns:
        r5 = (1 + rets.iloc[-5:]).prod() - 1
        nodes["ret_5d_vs_spy_%"] = nodes["ticker"].map(100 * (r5 - r5.get("SPY", 0.0)))
    mentions = {r["ticker"]: r["mentions_7d"] for r in (hype or {}).get("reddit", [])}
    nodes["mentions_7d"] = nodes["ticker"].map(mentions)
    picked = {r["ticker"] for r in (picks or {}).get("picks", [])}
    nodes["pick"] = nodes["ticker"].isin(picked)

    today = pd.Timestamp.now().normalize()
    edges, layers = [], []
    try:
        e = store.load_edges(["supply", "competitor", "mention", "people"])
    except Exception:
        e = store.empty_edges()
    for layer in ("supply", "competitor", "mention", "people"):
        try:
            p = store.links_as_of(e, today, layer, tickers)
        except Exception:
            continue
        if p.empty:
            continue
        p = p[p["a"] < p["b"]].sort_values("weight", ascending=False)
        p = _cap_per_node(p, GRAPH_MAX_EDGES_PER_NODE)
        layers.append({"layer": layer, "links": int(len(p))})
        edges += [{"a": a, "b": b, "layer": layer, "w": _clean(w)} for a, b, w in zip(p["a"], p["b"], p["weight"])]
    if not rets.empty:
        try:
            from src.m_graph.correlation import corr_matrix
            cols = [t for t in tickers if t in rets.columns]
            idio = rets[cols].sub(rets["SPY"], axis=0) if "SPY" in rets.columns else rets[cols]
            c = corr_matrix(idio.to_numpy(dtype=float), min_obs=min(90, max(20, len(idio) - 10)))
            iu = np.argwhere(np.triu(c >= CORR_MIN_RHO, 1))
            p = pd.DataFrame({"a": [cols[i] for i, _ in iu], "b": [cols[j] for _, j in iu], "weight": [c[i, j] for i, j in iu]})
            if not p.empty:
                p = _cap_per_node(p.sort_values("weight", ascending=False), 3)
                layers.append({"layer": "corr", "links": int(len(p))})
                edges += [{"a": a, "b": b, "layer": "corr", "w": _clean(w)} for a, b, w in zip(p["a"], p["b"], p["weight"])]
        except Exception:
            pass
    return {"as_of": today.date().isoformat(), "nodes": _rows(nodes), "edges": edges, "layers": layers}


def _cap_per_node(p: pd.DataFrame, k: int) -> pd.DataFrame:
    """Keep an edge (sorted strongest first) while both ends have fewer than k kept edges."""
    deg: Dict[str, int] = {}
    keep = []
    for i, a, b in zip(p.index, p["a"], p["b"]):
        if deg.get(a, 0) < k and deg.get(b, 0) < k:
            keep.append(i)
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
    return p.loc[keep]


def holdings_section(out: dict, lookup: bool = True) -> dict:
    """Your own holdings (watch only), from the HOLDINGS_CSV secret: exposure + heads-ups. Held names the graph
    doesn't have (ADRs, small caps) are added to it as nodes so they show on the ticker graph."""
    from . import holdings
    reddit = _reddit_daily()
    h = holdings.build_section(out.get("graph") or {}, reddit, lookup=lookup and os.getenv("RTSA_HOLDINGS_LOOKUP", "1") != "0")
    try:   # Coinbase balances, watch only (src/n_dashboard/coinbase.py); never part of signals or trading
        from . import coinbase
        c = coinbase.fetch()
    except Exception as ex:
        c = {"error": f"{type(ex).__name__}: {str(ex)[:160]}"}
    if c:
        h = {**(h or {}), "crypto": c}
    g = out.get("graph") or {}
    if h and h.get("positions") and g.get("nodes") is not None:
        have = {n["ticker"]: n for n in g["nodes"]}
        mentions = {r["ticker"]: r["mentions_7d"] for r in (out.get("hype") or {}).get("reddit", [])}
        for p in h["positions"]:
            if p.get("is_fund"):
                continue
            n = have.get(p["ticker"])
            if n is None:
                n = {"ticker": p["ticker"], "name": (p.get("description") or "")[:40].title(), "sector": p.get("sector"),
                     "sub_industry": p.get("sub_industry"), "ret_5d_vs_spy_%": p.get("ret_5d_vs_spy_%"),
                     "mentions_7d": mentions.get(p["ticker"]), "pick": False, "extra": True}
                g["nodes"].append(n)
            n["held_%"] = p.get("weight_%")
    return h


# ---- assemble -------------------------------------------------------------------------------------

def build() -> dict:
    out: Dict[str, Any] = {"meta": {"schema": SCHEMA, "generated_at": datetime.now(timezone.utc).isoformat()[:19] + "Z",
                                    "runner": os.getenv("RTSA_RUNNER", "local"), "errors": {}}}

    def sec(name: str, fn: Callable[[], Any], empty: Any):
        try:
            out[name] = fn()
        except Exception as ex:
            out[name] = empty
            out["meta"]["errors"][name] = f"{type(ex).__name__}: {str(ex)[:160]}"

    sec("health", health_section, None)
    sec("runs", runs_section, {"recent": [], "collection": None})
    sec("checks", checks_section, [])
    sec("paper", paper_section, {"equity": [], "last_run": None, "decisions": []})
    sec("shadow", shadow_section, [])
    sec("ledger", ledger_section, {"counts": {}, "signals": [], "events": []})
    sec("inputs", inputs_section, {"counts": {}, "top": [], "luck": []})
    sec("confidence", confidence_section, {})
    sec("picks", picks_section, {})
    sec("hype", hype_section, {"reddit": [], "news": []})
    sec("discovery", discovery_section, {"picks": [], "candidates": [], "sleeve": {}})
    sec("leads", leads_section, {"watchlist": [], "viral_peaks": [], "weights": [], "adjustments": []})
    sec("graph", lambda: graph_section(out.get("hype"), out.get("picks"), out.get("leads")), {"nodes": [], "edges": [], "layers": []})
    sec("holdings", lambda: holdings_section(out), {})
    try:
        if paths.prices_path.exists():
            out["meta"]["prices_through"] = pd.read_csv(paths.prices_path, usecols=["date"])["date"].astype(str).str[:10].max()
    except Exception:
        pass
    return out


def to_json(d: dict) -> str:
    return json.dumps(d, separators=(",", ":"), allow_nan=False, default=str)


def encrypt(d: dict, passphrase: str) -> dict:
    """AES-256-GCM, key = PBKDF2-HMAC-SHA256(passphrase, salt, PBKDF2_ITER): what the browser's Web Crypto can undo."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    salt, iv = os.urandom(16), os.urandom(12)
    key = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=PBKDF2_ITER).derive(passphrase.encode())
    ct = AESGCM(key).encrypt(iv, to_json(d).encode(), None)
    b = lambda x: base64.b64encode(x).decode()
    return {"v": 1, "kdf": "PBKDF2-SHA256", "iter": PBKDF2_ITER, "salt": b(salt), "iv": b(iv), "ct": b(ct),
            "generated_at": d.get("meta", {}).get("generated_at")}


def decrypt(blob: dict, passphrase: str) -> dict:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    u = base64.b64decode
    key = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=u(blob["salt"]), iterations=int(blob["iter"])).derive(passphrase.encode())
    return json.loads(AESGCM(key).decrypt(u(blob["iv"]), u(blob["ct"]), None))
