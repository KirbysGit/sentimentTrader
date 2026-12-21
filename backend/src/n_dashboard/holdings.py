"""Your own long-term holdings (watch only: nothing here ever trades): exposure by sector and nightly heads-ups.

Where the holdings come from (the repo is public, so never a committed file):
    HOLDINGS_CSV         environment variable holding the whole Fidelity "Portfolio Positions" CSV export
                         (the HOLDINGS_CSV Actions secret: paste the file's contents; re-paste after a re-export)
    data/private/holdings.csv   the same file inside the encrypted data snapshot (local runs)

Only symbol, description, quantity, value and cost basis are kept. Account numbers and names are dropped when
the file is read; cash (SPAXX, USD) and crypto (ETH/USD) are skipped. Positions in several accounts are summed.

Heads-ups (one row per holding per reason, computed from data the evening already has):
    reddit_spike     today's Reddit mentions >= 3x its own 30-day average (and >= 10 mentions)
    viral_peak       its most popular post is in the day's top 10% (leads flag viral_top: a short-term-top warning)
    news_burst       >= 8 headlines in the last 3 days
    big_move         last 5 days >= 10% above or below SPY
    sector_swing     its sector moved >= 4% vs SPY over the last 5 days (average of the sector's names)
    earnings_soon    reports within the next 5 days (earnings calendar snapshot)
    concentration    one sector or one theme (sub-industry) is >= 40% of the account, funds looked through (ticker ACCOUNT)

Fund look-through (free, Yahoo funds data, cached a week in data/private/fund_lookthrough.json): a fund's value is
spread over its sector weights (whole fund) and its top ~10 holdings, so the NVDA inside QQQ and VOO counts toward
your NVDA exposure. Funds Yahoo has no breakdown for (gold, bitcoin ETFs) stay in their own bucket.
Email (Dec 14 2026: only what needs Colin): send_email() mails only the big ones, concentration and a holding
>= BIG_MOVE_EMAIL_PCT vs SPY in 5 days (EMAIL_KINDS), at most EMAIL_MAX_LINES lines, and not if already sent in the
last 5 days (data/private/alerts_sent.csv; concentration 30). Every heads-up, emailed or not, goes to the agent log
(src/n_dashboard/agent_log.py) and the Portfolio page. SMTP: ALERT_SMTP_USER / ALERT_SMTP_PASS / ALERT_EMAIL_TO.
"""
from __future__ import annotations

import csv
import io
import os
import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.i_pipeline import paths



def _private() -> Path:
    return paths.data_dir / "private"


import re as _re
# account names that read as retirement / tax-advantaged (whole words): a sale there usually isn't taxed
TAX_FREE_RE = _re.compile(r"(?<![A-Z0-9])(IRA|ROTH|401\(?K\)?|403\(?B\)?|HSA|529|BROKERAGELINK|SEP)(?![A-Z0-9])")
SKIP_PREFIX = ("SPAXX", "FDRXX", "CORE", "USD", "ETH", "BTC/")
FUND_HINTS = ("ETF", " TR UNIT", "INDEX FUNDS", "EXCHANGE TRADED", "SPDR", "ISHARES", "TRUST ETF", "PROSHARES")
YAHOO_TO_GICS = {
    "Technology": "Information Technology", "Financial Services": "Financials", "Healthcare": "Health Care",
    "Consumer Cyclical": "Consumer Discretionary", "Consumer Defensive": "Consumer Staples",
    "Basic Materials": "Materials", "Communication Services": "Communication Services", "Energy": "Energy",
    "Industrials": "Industrials", "Utilities": "Utilities", "Real Estate": "Real Estate",
}
SPIKE_X, SPIKE_MIN, NEWS_MIN, MOVE_PCT, SECTOR_PCT, EARN_DAYS = 3.0, 10, 8, 10.0, 4.0, 5
CONCENTRATION_PCT = 40.0          # one sector or one theme (sub-industry) above this share of the account, funds looked through
RESEND_DAYS = 5
BIG_MOVE_EMAIL_PCT = 15.0         # a holding this far from SPY in 5 days is emailed; 10-15% only shows on the dashboard
EMAIL_KINDS = {"concentration", "big_move"}
EMAIL_MAX_LINES = 6
RESEND_DAYS_BY_KIND = {"concentration": 30}
LOOKTHROUGH_MAX_AGE_DAYS = 7
YAHOO_FUND_SECTORS = {
    "technology": "Information Technology", "financial_services": "Financials", "healthcare": "Health Care",
    "consumer_cyclical": "Consumer Discretionary", "consumer_defensive": "Consumer Staples", "basic_materials": "Materials",
    "communication_services": "Communication Services", "energy": "Energy", "industrials": "Industrials",
    "utilities": "Utilities", "realestate": "Real Estate",
}
OTHER_FUNDS = "Other funds (gold, bitcoin, ...)"
FUND_NON_EQUITY = "Bonds and cash (inside funds)"


def _money(s) -> float:
    s = str(s or "").replace("$", "").replace(",", "").replace("+", "").strip()
    try:
        return float(s)
    except ValueError:
        return float("nan")


def parse_fidelity(text: str) -> pd.DataFrame:
    """Fidelity positions CSV -> one row per symbol: ticker, description, quantity, value, cost, is_fund."""
    rows = list(csv.reader(io.StringIO(text.lstrip("﻿"))))
    if not rows:
        return pd.DataFrame(columns=["ticker", "description", "quantity", "value", "cost", "is_fund"])
    head = [h.strip().lower() for h in rows[0]]
    col = lambda *names: next((head.index(n) for n in names if n in head), None)
    i_sym, i_desc, i_qty = col("symbol"), col("description"), col("quantity")
    i_val, i_cost = col("current value"), col("cost basis total")
    i_acct = col("account name", "account name/number")
    i_px = col("last price")
    if i_sym is None or i_val is None:
        raise ValueError("not a Fidelity positions export (no Symbol / Current value columns)")
    out = []
    for r in rows[1:]:
        if len(r) <= max(i_sym, i_val):
            continue
        sym = r[i_sym].strip().upper()
        if not sym or sym.startswith(SKIP_PREFIX) or "/" in sym or "*" in sym:
            continue
        desc = r[i_desc].strip() if i_desc is not None else ""
        acct = r[i_acct].upper().strip() if i_acct is not None and len(r) > i_acct else ""
        out.append({"ticker": sym.replace(".", "-"), "description": desc,
                    # True / False only when the account name says so; unknown stays unknown (NaN share)
                    "taxable": (np.nan if not acct else 0.0 if TAX_FREE_RE.search(acct) else 1.0),
                    "price": _money(r[i_px]) if i_px is not None and len(r) > i_px else np.nan,
                    "quantity": _money(r[i_qty]) if i_qty is not None else np.nan,
                    "value": _money(r[i_val]), "cost": _money(r[i_cost]) if i_cost is not None else np.nan,
                    "is_fund": any(h in desc.upper() for h in FUND_HINTS)})
    d = pd.DataFrame(out)
    if d.empty:
        return pd.DataFrame(columns=["ticker", "description", "quantity", "value", "cost", "is_fund"])
    d["taxable_value"] = d["value"] * d["taxable"]      # NaN when the account type is unknown
    g = d.groupby("ticker").agg(description=("description", "first"), quantity=("quantity", lambda s: s.sum(min_count=1)),
                                value=("value", "sum"), cost=("cost", lambda s: s.sum(min_count=1)), is_fund=("is_fund", "max"),
                                taxable_value=("taxable_value", lambda s: s.sum(min_count=len(s))),
                                export_price=("price", "first"))
    # share held outside IRAs / 401(k)s (selling there is taxed); the account names themselves are dropped here
    g["taxable_%"] = np.where(g["value"] > 0, 100 * g["taxable_value"] / g["value"].where(g["value"] > 0, 1), np.nan)
    g = g.drop(columns="taxable_value")
    return g.reset_index().sort_values("value", ascending=False).reset_index(drop=True)


def load() -> pd.DataFrame:
    text = os.getenv("HOLDINGS_CSV", "")
    if not text.strip():
        p = _private() / "holdings.csv"
        text = p.read_text(encoding="utf-8-sig") if p.exists() else ""
    return parse_fidelity(text) if text.strip() else pd.DataFrame()


def sectors(h: pd.DataFrame, known: pd.DataFrame, lookup: bool = True) -> pd.DataFrame:
    """Sector + sub-industry per holding: GICS list first, then Yahoo (cached in data/private), funds as 'Funds'."""
    k = known.drop_duplicates("ticker").set_index("ticker") if known is not None and not known.empty else pd.DataFrame()
    cache_p = _private() / "holding_sectors.csv"
    cache = pd.read_csv(cache_p).set_index("ticker") if cache_p.exists() else pd.DataFrame(columns=["sector", "sub_industry"])
    sec, sub, new = [], [], []
    for t, fund in zip(h["ticker"], h["is_fund"]):
        if fund:
            s, u = "Funds", "ETF / index fund"
        elif t in k.index:
            s, u = k.at[t, "sector"], k.at[t, "sub_industry"]
        elif t in cache.index:
            s, u = cache.at[t, "sector"], cache.at[t, "sub_industry"]
        else:
            s, u = _yahoo_sector(t) if lookup else (None, None)
            if s:
                new.append({"ticker": t, "sector": s, "sub_industry": u})
        sec.append(s or "Other")
        sub.append(u or "Other")
    if new:
        try:
            _private().mkdir(parents=True, exist_ok=True)
            pd.concat([cache.reset_index(), pd.DataFrame(new)], ignore_index=True).drop_duplicates("ticker", keep="last").to_csv(cache_p, index=False)
        except Exception:
            pass
    # a fund the description didn't give away (e.g. "FIDELITY 500 INDEX FUND") is caught by the lookup: mark it too
    return h.assign(sector=sec, sub_industry=sub, is_fund=h["is_fund"].astype(bool) | (pd.Series(sec, index=h.index) == "Funds"))


def _yahoo_sector(t: str):
    try:
        import yfinance as yf
        info = yf.Ticker(t).info or {}
        if str(info.get("quoteType", "")).upper() in ("ETF", "MUTUALFUND"):
            return "Funds", "ETF / index fund"
        s = info.get("sector")
        return (YAHOO_TO_GICS.get(s, s), info.get("industry")) if s else (None, None)
    except Exception:
        return None, None


def _yahoo_returns(tickers: List[str]) -> pd.Series:
    """5-day return vs SPY for holdings the price file doesn't cover (free Yahoo daily closes)."""
    if not tickers:
        return pd.Series(dtype=float)
    try:
        import yfinance as yf
        px = yf.download(tickers + ["SPY"], period="1mo", auto_adjust=True, progress=False)["Close"]
        r5 = px.iloc[-1] / px.iloc[-6] - 1
        return 100 * (r5 - r5["SPY"]).drop("SPY")
    except Exception:
        return pd.Series(dtype=float)


# ---- fund look-through ----------------------------------------------------------------------------

def _yahoo_fund(t: str) -> Optional[dict]:
    """A fund's sector weights (whole fund) and top holdings (usually 10) from Yahoo, free."""
    try:
        import yfinance as yf
        fd = yf.Ticker(t).funds_data
        sw = {YAHOO_FUND_SECTORS.get(k, k): float(v) for k, v in (fd.sector_weightings or {}).items() if v}
        top = fd.top_holdings
        hold = {}
        if top is not None and len(top):
            col = next((c for c in top.columns if "percent" in c.lower() or "weight" in c.lower()), top.columns[-1])
            hold = {str(i).upper().replace(".", "-"): float(w) for i, w in top[col].items() if w == w}
            if sum(hold.values()) > 1.5:      # given in percent, not fractions
                hold = {k: v / 100 for k, v in hold.items()}
        eq = None
        try:   # share of the fund in stocks; sector weights only describe that part
            ac = fd.asset_classes or {}
            if ac.get("stockPosition") is not None:
                eq = float(ac["stockPosition"])
        except Exception:
            eq = None
        return {"sectors": sw, "top": hold, "equity": eq} if (sw or hold) else None
    except Exception:
        return None


def fund_lookthrough(funds: List[str], lookup: bool = True) -> Dict[str, dict]:
    """{fund: {"sectors": {sector: weight}, "top": {ticker: weight}}}, cached a week in data/private."""
    import json
    p = _private() / "fund_lookthrough.json"
    cache = {}
    try:
        cache = json.loads(p.read_text()) if p.exists() else {}
    except Exception:
        cache = {}
    now = pd.Timestamp.now()
    changed = False
    for f in funds:
        c = cache.get(f)
        stale = c is None or now - pd.Timestamp(c.get("as_of", "2000-01-01")) > pd.Timedelta(days=LOOKTHROUGH_MAX_AGE_DAYS)
        if stale and lookup:
            got = _yahoo_fund(f)
            if got:
                cache[f] = {**got, "as_of": now.date().isoformat()}
                changed = True
    if changed:
        try:
            _private().mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(cache))
        except Exception:
            pass
    return {f: cache[f] for f in funds if f in cache}


def exposures(h: pd.DataFrame, lt: Dict[str, dict], sub_of: Dict[str, str]) -> Dict[str, pd.DataFrame]:
    """Look through funds: each fund's value is spread over its sectors (whole fund) and its top holdings
    (named stocks). Returns by_sector (direct + via funds), by_name (stocks you hold directly or through funds)
    and by_theme (sub-industry, direct + top fund holdings)."""
    total = float(h["value"].sum()) or 1.0
    sec = {}
    names: Dict[str, List[float]] = {}
    theme: Dict[str, float] = {}
    for r in h.itertuples():
        if not r.is_fund:
            sec[r.sector] = sec.get(r.sector, [0.0, 0.0])
            sec[r.sector][0] += r.value
            names.setdefault(r.ticker, [0.0, 0.0])[0] += r.value
            theme[r.sub_industry] = theme.get(r.sub_industry, 0.0) + r.value
            continue
        f = lt.get(r.ticker) or {}
        sw = f.get("sectors") or {}
        tot_w = sum(sw.values())
        if tot_w > 0:
            eq = f.get("equity")
            eq = 1.0 if eq is None else min(max(float(eq), 0.0), 1.0)
            for s_, w in sw.items():
                sec.setdefault(s_, [0.0, 0.0])[1] += r.value * eq * w / tot_w
            if eq < 0.999:   # bond/cash part of balanced or income funds stays out of the stock sectors
                sec.setdefault(FUND_NON_EQUITY, [0.0, 0.0])[1] += r.value * (1 - eq)
        else:
            sec.setdefault(OTHER_FUNDS, [0.0, 0.0])[1] += r.value
        for t, w in (f.get("top") or {}).items():
            names.setdefault(t, [0.0, 0.0])[1] += r.value * w
            u = sub_of.get(t)
            if u:
                theme[u] = theme.get(u, 0.0) + r.value * w
    by_sector = pd.DataFrame([{"sector": k, "direct": v[0], "via_funds": v[1]} for k, v in sec.items()])
    by_name = pd.DataFrame([{"ticker": k, "direct": v[0], "via_funds": v[1]} for k, v in names.items()])
    by_theme = pd.DataFrame([{"sub_industry": k, "value": v} for k, v in theme.items() if k and k != "Other"])
    for d in (by_sector, by_name):
        if not d.empty:
            d["value"] = d["direct"] + d["via_funds"]
    for d in (by_sector, by_name, by_theme):
        if not d.empty:
            d["weight_%"] = 100 * d["value"] / total
            d.sort_values("value", ascending=False, inplace=True)
            d.reset_index(drop=True, inplace=True)
    return {"by_sector": by_sector, "by_name": by_name, "by_theme": by_theme}


def concentration_alerts(ex: Dict[str, pd.DataFrame], limit: float = CONCENTRATION_PCT) -> List[dict]:
    out = []
    for key, col, what in (("by_sector", "sector", "sector"), ("by_theme", "sub_industry", "theme")):
        d = ex.get(key)
        if d is None or d.empty:
            continue
        for r in d[d["weight_%"] >= limit].to_dict("records"):
            name = r[col]
            if name in ("Funds", OTHER_FUNDS, FUND_NON_EQUITY):
                continue
            out.append({"ticker": "ACCOUNT", "kind": "concentration", "level": "WARN",
                        "detail": f"{what} {name} is {r['weight_%']:.0f}% of the account (funds looked through), above {limit:.0f}%"})
    return out


def build_section(graph: dict, reddit: Optional[pd.DataFrame] = None, lookup: bool = True) -> dict:
    """The dashboard's 'holdings' section: positions, exposure by sector, and tonight's heads-ups."""
    h = load()
    if h.empty:
        return {}
    nodes = pd.DataFrame((graph or {}).get("nodes", []))
    known = nodes[["ticker", "sector", "sub_industry"]] if not nodes.empty else pd.DataFrame()
    h = sectors(h, known, lookup=lookup)
    total = float(h["value"].sum())
    h["weight_%"] = 100 * h["value"] / total if total else np.nan
    h["gain_%"] = np.where(h["cost"] > 0, 100 * (h["value"] / h["cost"] - 1), np.nan)
    ret = nodes.set_index("ticker")["ret_5d_vs_spy_%"] if not nodes.empty and "ret_5d_vs_spy_%" in nodes.columns else pd.Series(dtype=float)
    h["ret_5d_vs_spy_%"] = h["ticker"].map(ret)
    if lookup:
        missing = [t for t, v in zip(h["ticker"], h["ret_5d_vs_spy_%"]) if not (v == v)]
        h["ret_5d_vs_spy_%"] = h["ret_5d_vs_spy_%"].fillna(h["ticker"].map(_yahoo_returns(missing)))
    sector_move = nodes.groupby("sector")["ret_5d_vs_spy_%"].mean() if not nodes.empty and "ret_5d_vs_spy_%" in nodes.columns else pd.Series(dtype=float)

    funds = list(h.loc[h["is_fund"].astype(bool), "ticker"])
    lt = fund_lookthrough(funds, lookup=lookup)
    sub_of = dict(zip(known["ticker"], known["sub_industry"])) if not known.empty else {}
    sub_of.update({t: u for t, u, f in zip(h["ticker"], h["sub_industry"], h["is_fund"]) if not f})
    ex = exposures(h, lt, sub_of)

    alerts = heads_ups(h, reddit, sector_move)
    conc = concentration_alerts(ex)
    if conc:
        alerts = pd.concat([pd.DataFrame(conc), alerts], ignore_index=True)
    by_sec = ex["by_sector"].copy()
    if not by_sec.empty:
        n_names = h[~h["is_fund"].astype(bool)].groupby("sector")["ticker"].count()
        by_sec["names"] = by_sec["sector"].map(n_names).fillna(0).astype(int)
        by_sec["move_5d_vs_spy_%"] = by_sec["sector"].map(sector_move)
    n_alert = alerts.groupby("ticker").size() if not alerts.empty else pd.Series(dtype=int)
    h["alerts"] = h["ticker"].map(n_alert).fillna(0).astype(int)
    by_name = ex["by_name"]
    if not by_name.empty:
        name_of = dict(zip(nodes["ticker"], nodes.get("name", nodes["ticker"]))) if not nodes.empty else {}
        name_of.update(dict(zip(h["ticker"], h["description"])))
        by_name["name"] = by_name["ticker"].map(name_of)
    from .export import _rows
    sec = {"total_value": round(total, 2), "n_positions": int(len(h)),
            "positions": _rows(h, ["ticker", "description", "sector", "sub_industry", "value", "weight_%", "gain_%",
                                   "ret_5d_vs_spy_%", "is_fund", "alerts", "taxable_%", "quantity", "export_price"]),
            "by_sector": _rows(by_sec), "by_sub_industry": _rows(ex["by_theme"].head(12)),
            "by_name": _rows(by_name.head(25)), "funds_looked_through": sorted(lt), "funds_not_looked_through": sorted(set(funds) - set(lt)),
            "concentration_limit_%": CONCENTRATION_PCT, "alerts": _rows(alerts)}
    try:   # the coach (src/n_dashboard/coach.py): suggestions and pre-set plan levels; display only, never fatal here
        from . import coach
        sec["coach"] = coach.build(sec, reddit, lookup=lookup, lookthrough=lt)
    except Exception as ex:
        sec["coach"] = {"error": f"{type(ex).__name__}: {str(ex)[:160]}"}
    return sec


def heads_ups(h: pd.DataFrame, reddit: Optional[pd.DataFrame], sector_move: pd.Series) -> pd.DataFrame:
    held = set(h["ticker"])
    out: List[Dict] = []
    if reddit is not None and not reddit.empty:
        last = reddit["date"].max()
        r = reddit[reddit["ticker"].isin(held) & (reddit["date"] > last - pd.Timedelta(days=31))]
        for t, g in r.groupby("ticker"):
            today = g.loc[g["date"] == last, "mention_count"].sum()
            base = g.loc[g["date"] < last].groupby("date")["mention_count"].sum().reindex(
                pd.date_range(last - pd.Timedelta(days=30), last - pd.Timedelta(days=1)), fill_value=0).mean()
            if today >= SPIKE_MIN and today >= SPIKE_X * max(base, 1.0):
                out.append({"ticker": t, "kind": "reddit_spike", "level": "WARN",
                            "detail": f"{int(today)} Reddit mentions today vs {base:.1f}/day over the last month"})
    try:
        from src.k_discovery import leads as LD
        f = LD.files()["flags"]
        if f.exists():
            fl = pd.read_csv(f)
            fl = fl[fl["lead"] == "viral_top"]
            if not fl.empty:   # tonight's flags only: the file keeps history, so pick the newest date over all names first
                last = fl["date"].max()
                fresh = pd.Timestamp(last) >= pd.Timestamp.now().normalize() - pd.Timedelta(days=4)
                fl = fl[(fl["date"] == last) & fl["ticker"].isin(held)] if fresh else fl.iloc[0:0]
            out += [{"ticker": t, "kind": "viral_peak", "level": "WARN",
                     "detail": "most popular Reddit post is in the top 10% today: in research this marked short-term tops"} for t in fl["ticker"].unique()]
    except Exception:
        pass
    try:
        from src.i_pipeline.news import load_news
        n = load_news(start=(pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=4)).isoformat())
        if not n.empty:
            n = n[n["created_at"] > n["created_at"].max() - pd.Timedelta(days=3)]
            ex = n.assign(sym=n["symbols"].str.upper().str.split("|")).explode("sym")
            cnt = ex[ex["sym"].isin(held)].groupby("sym")["id"].nunique()
            out += [{"ticker": t, "kind": "news_burst", "level": "INFO", "detail": f"{int(c)} headlines in 3 days"}
                    for t, c in cnt.items() if c >= NEWS_MIN]
    except Exception:
        pass
    for t, v in zip(h["ticker"], h["ret_5d_vs_spy_%"]):
        if v == v and abs(v) >= MOVE_PCT:
            out.append({"ticker": t, "kind": "big_move", "level": "WARN", "detail": f"{v:+.1f}% vs SPY over 5 days"})
    for t, s, fund in zip(h["ticker"], h["sector"], h["is_fund"]):
        m = sector_move.get(s, np.nan) if not fund else np.nan
        if m == m and abs(m) >= SECTOR_PCT:
            out.append({"ticker": t, "kind": "sector_swing", "level": "INFO", "detail": f"{s} {m:+.1f}% vs SPY over 5 days"})
    try:
        files = sorted(paths.earnings_calendar_dir.glob("earnings_cal_*.csv"))
        if files:
            e = pd.read_csv(files[-1])
            today = pd.Timestamp.now().normalize()
            e["report_date"] = pd.to_datetime(e["report_date"], errors="coerce")
            e = e[e["ticker"].isin(held) & (e["report_date"] >= today) & (e["report_date"] <= today + pd.Timedelta(days=EARN_DAYS + 2))]
            out += [{"ticker": t, "kind": "earnings_soon", "level": "INFO", "detail": f"reports {d:%a %b %d}"}
                    for t, d in zip(e["ticker"], e["report_date"])]
    except Exception:
        pass
    d = pd.DataFrame(out, columns=["ticker", "kind", "level", "detail"])
    return d.drop_duplicates(["ticker", "kind"]).sort_values(["level", "ticker"], ascending=[False, True]).reset_index(drop=True)


# ---- email ----------------------------------------------------------------------------------------

def email_config() -> Optional[dict]:
    c = {k: (os.getenv(k) or "").strip() for k in ("ALERT_SMTP_USER", "ALERT_SMTP_PASS", "ALERT_EMAIL_TO")}
    if not all(c.values()):
        return None
    c["host"] = (os.getenv("ALERT_SMTP_HOST") or "smtp.gmail.com").strip()
    c["port"] = int(os.getenv("ALERT_SMTP_PORT") or 465)
    return c


def new_alerts(alerts: List[dict], today: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Heads-ups not already sent for the same ticker + reason in the last RESEND_DAYS days."""
    today = (today or pd.Timestamp.now()).normalize()
    a = pd.DataFrame(alerts, columns=["ticker", "kind", "level", "detail"])
    p = _private() / "alerts_sent.csv"
    sent = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["date", "ticker", "kind"])
    if not sent.empty:
        age = (today - pd.to_datetime(sent["date"])).dt.days
        window = sent["kind"].map(RESEND_DAYS_BY_KIND).fillna(RESEND_DAYS)
        recent = sent[age < window]
        a = a[~a.set_index(["ticker", "kind"]).index.isin(recent.set_index(["ticker", "kind"]).index)]
    return a.reset_index(drop=True)


def _move_pct(detail: str) -> float:
    try:
        return abs(float(str(detail).split("%")[0]))
    except ValueError:
        return float("nan")


def email_worthy(alerts: pd.DataFrame) -> pd.DataFrame:
    """Only what needs Colin: concentration, and big moves >= BIG_MOVE_EMAIL_PCT (big_move details start '+13.7% vs SPY')."""
    if alerts.empty:
        return alerts
    keep = alerts["kind"].isin(EMAIL_KINDS)
    big = alerts["kind"] != "big_move"
    big |= alerts["detail"].map(_move_pct) >= BIG_MOVE_EMAIL_PCT
    return alerts[keep & big].reset_index(drop=True)


CONC = __import__("re").compile(r"^(sector|theme) (.+) is (\d+)% of the account.*above (\d+)%")


def email_model(a: pd.DataFrame, site_url: str = "", today: Optional[pd.Timestamp] = None, coach: Optional[dict] = None) -> dict:
    """The Cense email (src/n_dashboard/email_html.py) for the heads-ups that need Colin. With the coach's cards
    (src/n_dashboard/coach.py) each line says what to do, not only what happened."""
    today = (today or pd.Timestamp.now()).normalize()
    do = {}
    for it in (coach or {}).get("items") or []:
        if it.get("do") and it.get("kind") == "big_move":
            do.setdefault((it["ticker"], "big_move"), it["do"])
        elif it.get("do") and it.get("kind") == "concentration":     # one card per sector: key by the sector's name
            do.setdefault((str(it.get("id", ""))[len("conc:"):], "concentration"), it["do"])
    conc, moves = [], []
    for r in a.itertuples():
        if r.kind == "concentration":
            m = CONC.match(str(r.detail))
            row = ({"key": m.group(2), "value": f"{m.group(3)}%", "note": f"{m.group(1)}, above your {m.group(4)}% limit, funds looked through"}
                   if m else {"key": "Your account", "value": "", "note": r.detail})
            # only the card for this same sector; a theme alert (or an unmatched one) gets no instruction
            d_ = do.get((m.group(2), "concentration")) if m and m.group(1) == "sector" else None
            if d_:
                row["note"] += ". " + d_
            conc.append(row)
        else:
            pct = str(r.detail).split(" ")[0]
            d_ = do.get((r.ticker, "big_move"))
            moves.append({"key": r.ticker, "value": pct, "tone": "neg" if pct.startswith("-") else "pos", "mono": True,
                          "note": "vs SPY over 5 days" + (f". {d_}" if d_ else "")})
    shown = (conc + moves)[:EMAIL_MAX_LINES]
    sections = []
    if [x for x in shown if x in conc]:
        sections.append({"label": "Concentration", "rows": [x for x in shown if x in conc]})
    if [x for x in shown if x in moves]:
        sections.append({"label": f"Big moves, {BIG_MOVE_EMAIL_PCT:.0f}%+ vs SPY", "rows": [x for x in shown if x in moves]})
    n_more = len(conc) + len(moves) - len(shown)
    bits = ([f"{len(conc)} concentration"] if conc else []) + ([f"{len(moves)} big move{'s' if len(moves) != 1 else ''}"] if moves else [])
    return {"status": "warning", "eyebrow": f"Your holdings, {today:%b %d}",
            "title": "Your holdings need a look",
            "lead": " and ".join(bits) + " since the last email." + (f" {n_more} more on the dashboard." if n_more > 0 else "")
                    + (f" Today: {coach['today']}" if (coach or {}).get("today") else ""),
            "sections": sections, "links": [("Open Portfolio", f"{site_url}#holdings" if site_url else "")],
            "footer": "Watch only, nothing was traded. Smaller heads-ups (news, earnings dates, sector swings) are on the "
                      "Portfolio page, not in email."}


last_emailed: List[tuple] = []     # (ticker, kind) of the last send_email() call, for the agent log


def send_email(alerts: List[dict], site_url: str = "", today: Optional[pd.Timestamp] = None, smtp_cls=None,
               coach: Optional[dict] = None) -> str:
    global last_emailed
    last_emailed = []
    cfg = email_config()
    if not cfg:
        return "email off (ALERT_SMTP_USER / ALERT_SMTP_PASS / ALERT_EMAIL_TO not set)"
    a = email_worthy(new_alerts(alerts, today))
    if a.empty:
        return "nothing on your holdings needs an email (all heads-ups are on the dashboard and in the agent log)"
    today = (today or pd.Timestamp.now()).normalize()
    a = a.sort_values("kind", key=lambda k: k != "concentration").reset_index(drop=True)
    from . import email_html as E
    subject = f"Cense: your holdings need a look ({', '.join(a['ticker'].replace('ACCOUNT', 'account').unique()[:4])})"
    E.send(subject, email_model(a, site_url, today, coach), smtp_cls)
    _private().mkdir(parents=True, exist_ok=True)
    p = _private() / "alerts_sent.csv"
    row = a[["ticker", "kind"]].assign(date=today.date().isoformat())[["date", "ticker", "kind"]]
    (pd.concat([pd.read_csv(p), row]) if p.exists() else row).to_csv(p, index=False)
    last_emailed = list(zip(a["ticker"], a["kind"]))
    return f"emailed {len(a)} heads-ups"
