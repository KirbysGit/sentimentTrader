"""Write dashboard/demo.json: SYNTHETIC numbers in the same shape as src/n_dashboard/export.build(), so the site
can be seen (dashboard/index.html?demo) before the first real nightly export. Nothing in it is real.

    python scripts/ci/dashboard_demo.py
"""
from __future__ import annotations

import json
import random
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

out_path = Path(__file__).resolve().parents[3] / "dashboard" / "demo.json"

COMPANIES = [  # ticker, name, sector, sub-industry (public GICS labels)
    ("AAPL", "Apple", "Information Technology", "Technology Hardware"), ("MSFT", "Microsoft", "Information Technology", "Systems Software"),
    ("NVDA", "Nvidia", "Information Technology", "Semiconductors"), ("AMD", "AMD", "Information Technology", "Semiconductors"),
    ("AVGO", "Broadcom", "Information Technology", "Semiconductors"), ("INTC", "Intel", "Information Technology", "Semiconductors"),
    ("QCOM", "Qualcomm", "Information Technology", "Semiconductors"), ("MU", "Micron", "Information Technology", "Semiconductors"),
    ("AMAT", "Applied Materials", "Information Technology", "Semiconductor Equipment"), ("LRCX", "Lam Research", "Information Technology", "Semiconductor Equipment"),
    ("KLAC", "KLA", "Information Technology", "Semiconductor Equipment"), ("ORCL", "Oracle", "Information Technology", "Application Software"),
    ("CRM", "Salesforce", "Information Technology", "Application Software"), ("ADBE", "Adobe", "Information Technology", "Application Software"),
    ("NOW", "ServiceNow", "Information Technology", "Systems Software"), ("PLTR", "Palantir", "Information Technology", "Application Software"),
    ("CSCO", "Cisco", "Information Technology", "Communications Equipment"), ("ANET", "Arista", "Information Technology", "Communications Equipment"),
    ("DELL", "Dell", "Information Technology", "Technology Hardware"), ("SMCI", "Super Micro", "Information Technology", "Technology Hardware"),
    ("GOOGL", "Alphabet", "Communication Services", "Interactive Media"), ("META", "Meta", "Communication Services", "Interactive Media"),
    ("NFLX", "Netflix", "Communication Services", "Movies & Entertainment"), ("DIS", "Disney", "Communication Services", "Movies & Entertainment"),
    ("T", "AT&T", "Communication Services", "Telecom Services"), ("VZ", "Verizon", "Communication Services", "Telecom Services"),
    ("TMUS", "T-Mobile", "Communication Services", "Telecom Services"), ("AMZN", "Amazon", "Consumer Discretionary", "Broadline Retail"),
    ("TSLA", "Tesla", "Consumer Discretionary", "Automobiles"), ("F", "Ford", "Consumer Discretionary", "Automobiles"),
    ("GM", "General Motors", "Consumer Discretionary", "Automobiles"), ("HD", "Home Depot", "Consumer Discretionary", "Home Improvement"),
    ("LOW", "Lowe's", "Consumer Discretionary", "Home Improvement"), ("NKE", "Nike", "Consumer Discretionary", "Apparel"),
    ("SBUX", "Starbucks", "Consumer Discretionary", "Restaurants"), ("MCD", "McDonald's", "Consumer Discretionary", "Restaurants"),
    ("CMG", "Chipotle", "Consumer Discretionary", "Restaurants"), ("WMT", "Walmart", "Consumer Staples", "Consumer Staples Retail"),
    ("COST", "Costco", "Consumer Staples", "Consumer Staples Retail"), ("PG", "Procter & Gamble", "Consumer Staples", "Household Products"),
    ("KO", "Coca-Cola", "Consumer Staples", "Soft Drinks"), ("PEP", "PepsiCo", "Consumer Staples", "Soft Drinks"),
    ("JPM", "JPMorgan", "Financials", "Diversified Banks"), ("BAC", "Bank of America", "Financials", "Diversified Banks"),
    ("WFC", "Wells Fargo", "Financials", "Diversified Banks"), ("C", "Citigroup", "Financials", "Diversified Banks"),
    ("GS", "Goldman Sachs", "Financials", "Investment Banking"), ("MS", "Morgan Stanley", "Financials", "Investment Banking"),
    ("V", "Visa", "Financials", "Transaction Processing"), ("MA", "Mastercard", "Financials", "Transaction Processing"),
    ("PYPL", "PayPal", "Financials", "Transaction Processing"), ("COIN", "Coinbase", "Financials", "Financial Exchanges"),
    ("UNH", "UnitedHealth", "Health Care", "Managed Health Care"), ("LLY", "Eli Lilly", "Health Care", "Pharmaceuticals"),
    ("JNJ", "Johnson & Johnson", "Health Care", "Pharmaceuticals"), ("PFE", "Pfizer", "Health Care", "Pharmaceuticals"),
    ("MRK", "Merck", "Health Care", "Pharmaceuticals"), ("ABBV", "AbbVie", "Health Care", "Biotechnology"),
    ("AMGN", "Amgen", "Health Care", "Biotechnology"), ("ISRG", "Intuitive Surgical", "Health Care", "Health Care Equipment"),
    ("XOM", "Exxon Mobil", "Energy", "Integrated Oil & Gas"), ("CVX", "Chevron", "Energy", "Integrated Oil & Gas"),
    ("COP", "ConocoPhillips", "Energy", "Oil & Gas E&P"), ("OXY", "Occidental", "Energy", "Oil & Gas E&P"),
    ("SLB", "Schlumberger", "Energy", "Oil & Gas Equipment"), ("BA", "Boeing", "Industrials", "Aerospace & Defense"),
    ("LMT", "Lockheed Martin", "Industrials", "Aerospace & Defense"), ("RTX", "RTX", "Industrials", "Aerospace & Defense"),
    ("GE", "GE Aerospace", "Industrials", "Aerospace & Defense"), ("CAT", "Caterpillar", "Industrials", "Construction Machinery"),
    ("DE", "Deere", "Industrials", "Construction Machinery"), ("UPS", "UPS", "Industrials", "Air Freight & Logistics"),
    ("FDX", "FedEx", "Industrials", "Air Freight & Logistics"), ("UBER", "Uber", "Industrials", "Passenger Ground Transport"),
    ("NEE", "NextEra", "Utilities", "Electric Utilities"), ("DUK", "Duke Energy", "Utilities", "Electric Utilities"),
    ("SO", "Southern Co", "Utilities", "Electric Utilities"), ("VST", "Vistra", "Utilities", "Independent Power Producers"),
    ("CEG", "Constellation", "Utilities", "Independent Power Producers"), ("PLD", "Prologis", "Real Estate", "Industrial REITs"),
    ("AMT", "American Tower", "Real Estate", "Telecom Tower REITs"), ("EQIX", "Equinix", "Real Estate", "Data Center REITs"),
    ("LIN", "Linde", "Materials", "Industrial Gases"), ("FCX", "Freeport-McMoRan", "Materials", "Copper"),
    ("NEM", "Newmont", "Materials", "Gold"), ("DOW", "Dow", "Materials", "Commodity Chemicals"),
]
SUPPLY = [("AAPL", "AVGO"), ("AAPL", "QCOM"), ("NVDA", "MU"), ("AMD", "MU"), ("NVDA", "SMCI"), ("NVDA", "DELL"), ("AMAT", "INTC"),
          ("LRCX", "MU"), ("KLAC", "INTC"), ("TSLA", "LIN"), ("BA", "GE"), ("BA", "RTX"), ("AMZN", "UPS"), ("AMZN", "FDX"),
          ("WMT", "PG"), ("COST", "KO"), ("MSFT", "NVDA"), ("META", "NVDA"), ("GOOGL", "AVGO"), ("ANET", "AVGO"), ("CEG", "MSFT"), ("VST", "AMZN")]
COMP = [("AMD", "INTC"), ("AMD", "NVDA"), ("KO", "PEP"), ("V", "MA"), ("HD", "LOW"), ("F", "GM"), ("UPS", "FDX"), ("WMT", "COST"),
        ("CRM", "ORCL"), ("NFLX", "DIS"), ("T", "VZ"), ("VZ", "TMUS"), ("XOM", "CVX"), ("LMT", "RTX"), ("JPM", "BAC"), ("GS", "MS"), ("PYPL", "V")]
PEOPLE = [("JPM", "GE"), ("AAPL", "NKE"), ("DIS", "SBUX"), ("PG", "GE"), ("MSFT", "UBER"), ("CAT", "DE"), ("MRK", "PFE"), ("GOOGL", "AMGN")]


def demo_coach(hsec: dict, rnd, today, lookthrough: dict) -> dict:
    """The coach (src/n_dashboard/coach.py) run on the demo holdings with made-up price paths."""
    import numpy as np
    import pandas as pd
    from src.n_dashboard import coach
    start = {"NVDA": 140, "AAPL": 230, "MSFT": 420, "AMD": 150, "JPM": 240, "XOM": 115, "LLY": 780, "CEG": 290, "TSLA": 350, "COIN": 260}
    drift = {"NVDA": .0012, "AMD": -.0004, "COIN": .001}
    tail = {"AMD": [-.03, -.025, -.02, -.03, -.02], "COIN": [.02, .03, .025, .02, .02]}

    def hist(tickers, lookup=True):
        out = {}
        for i, t in enumerate(tickers):
            g = np.random.default_rng(100 + i)
            r = g.normal(drift.get(t, .0004), .018, 300)
            if t in tail:
                r[-5:] = tail[t]
            out[t] = pd.Series(start.get(t, 100) * np.exp(np.cumsum(r)), index=pd.bdate_range(end=today, periods=300))
        return out
    real, coach.price_history = coach.price_history, hist
    try:
        days = pd.date_range(end=today, periods=37)
        reddit = pd.DataFrame({"date": list(days) * 2, "ticker": ["CEG"] * 37 + ["JPM"] * 37,
                               "mention_count": [1] * 30 + [6, 7, 5, 8, 9, 7, 8] + [2] * 37})
        return coach.build(hsec, reddit, lookup=False, lookthrough=lookthrough)
    finally:
        coach.price_history = real


def main() -> None:
    rnd = random.Random(42)
    today = date(2026, 12, 8)
    days = [today - timedelta(days=i) for i in range(70, -1, -1)]
    tdays = [d for d in days if d.weekday() < 5]

    # paper book vs SPY: a slow random walk each
    book, spy, eq = 0.0, 0.0, []
    for d in tdays:
        spy += rnd.gauss(0.05, 0.8)
        book += rnd.gauss(0.05, 0.8) * 0.9 + (spy - book) * 0.15
        eq.append({"date": d.isoformat(), "book_value": round(1000 * (1 + book / 100), 2), "book_return_%": round(book, 3),
                   "spy_return_%": round(spy, 3), "book_vs_spy_%": round(book - spy, 3)})
    shadow = []
    for v, drift in (("A", 0.02), ("B", 0.0), ("C", -0.03)):
        x = 0.0
        for d in tdays[-30:]:
            x += rnd.gauss(drift, 0.25)
            shadow.append({"date": d.isoformat(), "variant": v, "value": round(1000 * (1 + x / 100), 2), "return_%": round(x + 1, 3),
                           "spy_return_%": 1.0, "vs_spy_%": round(x, 3), "mode": "spy" if v == "B" else "picks", "names": 1})

    steps = ["snapshots", "nlp", "altdata", "graph", "model", "dictionary", "checks", "segments", "ledger", "discovery",
             "smallcap", "leads", "confidence", "paper", "shadow", "report"]
    details = {"model": "no input passes -> hold SPY", "ledger": "64 picks recorded, 58 resolved", "paper": "ok (spy_hold), 0 orders, book $1004.12",
               "graph": "industry 3,912 links, people 611 links, supply 1,204 links", "nlp": "6 judges, 1,842 texts", "leads": "flags 41, picks: none"}
    recent = []
    for i, d in enumerate(reversed(days[-14:])):
        st = {}
        for s in steps:
            fail = (i == 3 and s == "snapshots") or (i == 8 and s == "altdata")
            secs = rnd.randint(2, 40) * (12 if s in ("nlp", "model", "graph") else 1)
            st[s] = {"status": "FAILED" if fail else "ok", "detail": ("ConnectionError: Yahoo options timed out" if fail else details.get(s, "")), "secs": secs}
        when = datetime(d.year, d.month, d.day, 23, 40, tzinfo=timezone.utc)
        recent.append({"run_id": when.strftime("%Y%m%d_%H%M%S"), "when": when.isoformat(), "steps": st,
                       "failed": sum(v["status"] == "FAILED" for v in st.values()), "secs": sum(v["secs"] for v in st.values())})

    feats = ["reddit.mentions_z20", "news.shrug_5d", "domain.sector_hype", "graph.industry_catchup_5d", "options.skew_30d", "insider.cluster_buy_30d",
             "crowd.new_subs_3d", "price.reversal_5d", "wiki.views_z20", "shorts.days_to_cover", "nlp_wsb.tone_3d", "nlp_meme.hype_1d"]
    top = [{"feature": f, "status": "FAIL", "sign": rnd.choice([-1, 1]), "oos_ic_12m": round(rnd.uniform(-0.03, 0.03), 4),
            "oos_t_12m": round(3.05 - i * 0.22 + rnd.uniform(-0.1, 0.1), 2), "oos_t_all": round(rnd.uniform(0.5, 2.5), 2), "pass_bar": 3.11}
           for i, f in enumerate(feats)]
    luck = [{"feature": r["feature"], "status": "FAIL", "oos_t_12m": r["oos_t_12m"], "p": round(0.002 + i * 0.01, 3),
             "q_bh": round(0.2 + i * 0.05, 3), "bh_pass": False, "stepm_keep": False} for i, r in enumerate(top[:8])]
    signals = [{"signal_id": "input." + f, "version": "v" + str(rnd.randint(100, 999)), "status": s, "weight_mult": w, "n_resolved": rnd.randint(20, 60),
                "mean_excess_5d_%": round(rnd.gauss(0, 0.4), 3), "hit_rate_%": round(rnd.uniform(42, 58), 1), "paper_pnl_%": round(rnd.gauss(0, 1.5), 3),
                "t_recent": round(rnd.gauss(0, 1.2), 2)}
               for f, (s, w) in zip(feats, [("ACTIVE", 1.2), ("ACTIVE", 1.0), ("WARMING_UP", 1.0), ("WARMING_UP", 1.0), ("DOWNWEIGHTED", 0.5), ("PARKED", 0.0)] * 2)]
    signals.insert(0, {"signal_id": "model.combined", "version": "v101", "status": "WARMING_UP", "weight_mult": 1.0, "n_resolved": 12,
                       "mean_excess_5d_%": 0.08, "hit_rate_%": 50.0, "paper_pnl_%": 0.2, "t_recent": 0.31})
    conf = [{"subject": s["signal_id"], "n_results": s["n_resolved"], "confidence": round(rnd.uniform(0.3, 0.8), 3),
             "band": rnd.choice(["LOW", "MEDIUM", "LOW"]), "edge_mid_%": round(rnd.gauss(0.05, 0.2), 3)} for s in signals[:10]]
    for c in conf:
        c["edge_low_%"], c["edge_high_%"] = round(c["edge_mid_%"] - 0.6, 3), round(c["edge_mid_%"] + 0.6, 3)

    hype_t = ["NVDA", "TSLA", "PLTR", "AMD", "AAPL", "SMCI", "COIN", "META", "AMZN", "MSFT", "GME", "RKLB", "SOFI", "HOOD", "INTC"]
    reddit, series = [], {}
    for i, t in enumerate(hype_t):
        base = 400 / (i + 1.5)
        vals = [max(0, int(base * (1 + 0.6 * (k / 30) * (1 if i % 3 else -0.5)) + rnd.gauss(0, base * 0.25))) for k in range(30)]
        m7, p7 = sum(vals[-7:]), sum(vals[-14:-7])
        reddit.append({"ticker": t, "mentions_1d": vals[-1], "mentions_7d": m7, "prev_7d": p7, "change_%": round(100 * (m7 / p7 - 1), 1) if p7 else None,
                       "engagement_7d": m7 * rnd.randint(8, 30), "subs": rnd.randint(2, 7), "sentiment": round(rnd.uniform(-0.2, 0.4), 3)})
        series[t] = vals
    reddit.sort(key=lambda r: -r["mentions_7d"])
    heads = ["beats estimates, raises guidance; shares slip after hours", "announces $2B buyback", "downgraded to neutral on valuation",
             "wins multi-year cloud contract", "CEO to step down at year end", "unveils new AI accelerator", "recall widens to 40,000 vehicles"]
    news = [{"ticker": t, "headlines": rnd.randint(3, 18), "latest": f"{t} {rnd.choice(heads)}", "latest_at": f"2026-12-08T{rnd.randint(12, 21)}:15:00",
             "source": "benzinga"} for t in ["NVDA", "TSLA", "AAPL", "INTC", "UNH", "BA", "AVGO", "ORCL", "LLY", "AMZN"]]
    news.sort(key=lambda r: -r["headlines"])

    small = ["RXRX", "ACHR", "LUNR", "IONQ", "BBAI", "SOUN", "KTOS", "ASTS", "OKLO", "NNE"]
    cands = [{"date": today.isoformat(), "ticker": t, "recent_mentions": rnd.randint(6, 40), "base_rate": round(rnd.uniform(0.3, 2.5), 2),
              "ratio": round(rnd.uniform(3, 14), 1), "sources": rnd.choice(["reddit", "reddit+news", "news"]), "news_recent": rnd.randint(0, 5)} for t in small]
    cands.sort(key=lambda r: -r["ratio"])
    watch = [{"ticker": t, "leads": l, "expected_excess_5d_%": round(rnd.uniform(-0.2, 0.9), 2), "confidence": round(rnd.uniform(0.45, 0.8), 3),
              "band": "MEDIUM", "status": s}
             for t, l, s in [("KTOS", "insider_cluster", "pick"), ("LUNR", "new_subs|news_shrug", "pick"), ("ACHR", "new_subs", "watch"),
                             ("SOUN", "viral_top", "avoid: viral peak"), ("OKLO", "news_shrug", "watch"), ("RXRX", "insider_cluster", "watch")]]
    lead_w = [{"lead": l, "horizon": h, "status": s, "prior_mean_%": p, "n_live": n, "live_mean_%": lm, "live_t": lt, "est_mean_%": e}
              for l, h, s, p, n, lm, lt, e in [("insider_cluster", 5, "ACTIVE", 0.4, 18, 0.62, 1.1, 0.5), ("new_subs", 5, "ACTIVE", 0.75, 23, 0.21, 0.4, 0.4),
                                                ("news_shrug", 5, "WARMING_UP", 0.3, 6, -0.4, -0.5, 0.2), ("viral_top", 2, "ACTIVE", -0.3, 31, -0.55, -1.4, -0.45)]]

    nodes = []
    for t, name, sec, sub in COMPANIES:
        m = next((r["mentions_7d"] for r in reddit if r["ticker"] == t), None)
        nodes.append({"ticker": t, "name": name, "sector": sec, "sub_industry": sub, "ret_5d_vs_spy_%": round(rnd.gauss(0, 2.4), 3),
                      "mentions_7d": m, "pick": False})
    tick = [c[0] for c in COMPANIES]
    corr = []
    for i, (t, _, sec, sub) in enumerate(COMPANIES):
        peers = [c[0] for c in COMPANIES if c[3] == sub and c[0] != t]
        for p in peers[:2]:
            if t < p:
                corr.append({"a": t, "b": p, "layer": "corr", "w": round(rnd.uniform(0.5, 0.85), 3)})
    edges = corr + [{"a": a, "b": b, "layer": "supply", "w": rnd.randint(1, 6)} for a, b in SUPPLY] \
        + [{"a": a, "b": b, "layer": "competitor", "w": rnd.randint(1, 4)} for a, b in COMP] \
        + [{"a": a, "b": b, "layer": "people", "w": 1} for a, b in PEOPLE] \
        + [{"a": rnd.choice(tick), "b": rnd.choice(tick), "layer": "mention", "w": 1} for _ in range(25)]
    edges = [e for e in edges if e["a"] != e["b"]]
    layers = [{"layer": l, "links": sum(e["layer"] == l for e in edges)} for l in ("supply", "competitor", "mention", "people", "corr")]

    # synthetic holdings (made-up positions, not anyone's real account)
    hold = [("NVDA", 9000), ("AAPL", 5200), ("MSFT", 4100), ("AMD", 2500), ("JPM", 2100), ("XOM", 1500), ("LLY", 1800),
            ("CEG", 1300), ("TSLA", 1200), ("COIN", 900), ("VOO", 7000), ("SCHD", 3000)]
    sec = {c[0]: (c[2], c[3]) for c in COMPANIES}
    tot = sum(v for _, v in hold)
    pos = []
    for t, v in hold:
        fund = t in ("VOO", "SCHD")
        s_, u_ = ("Funds", "ETF / index fund") if fund else sec[t]
        node = next((n for n in nodes if n["ticker"] == t), None)
        pos.append({"ticker": t, "description": t + " (demo)", "sector": s_, "sub_industry": u_, "value": v, "weight_%": round(100 * v / tot, 2),
                    "gain_%": round(rnd.uniform(-30, 120), 1), "ret_5d_vs_spy_%": node["ret_5d_vs_spy_%"] if node else round(rnd.gauss(0, 1), 2),
                    "is_fund": fund, "alerts": 0})
        if node:
            node["held_%"] = round(100 * v / tot, 2)
    halerts = [{"ticker": "TSLA", "kind": "reddit_spike", "level": "WARN", "detail": "212 Reddit mentions today vs 48.3/day over the last month"},
               {"ticker": "COIN", "kind": "big_move", "level": "WARN", "detail": "+11.4% vs SPY over 5 days"},
               {"ticker": "NVDA", "kind": "earnings_soon", "level": "INFO", "detail": "reports Wed Dec 10"},
               {"ticker": "AMD", "kind": "big_move", "level": "WARN", "detail": "-12.6% vs SPY over 5 days"}]
    for a in halerts:
        next(p for p in pos if p["ticker"] == a["ticker"])["alerts"] += 1
    # look-through: the two demo funds spread over sectors, with a few named top holdings
    fund_sec = {"VOO": {"Information Technology": .33, "Financials": .13, "Health Care": .10, "Consumer Discretionary": .10,
                        "Communication Services": .09, "Industrials": .08, "Consumer Staples": .06, "Energy": .04, "Other": .07},
                "SCHD": {"Financials": .2, "Health Care": .16, "Consumer Staples": .15, "Industrials": .13, "Energy": .12,
                         "Information Technology": .1, "Other": .14}}
    fund_top = {"VOO": {"NVDA": .075, "AAPL": .065, "MSFT": .06, "AMZN": .04, "JPM": .015, "LLY": .014}, "SCHD": {"XOM": .04, "JPM": .0}}
    by_sec, names = {}, {}
    for p in pos:
        if p["is_fund"]:
            for s_, w in fund_sec[p["ticker"]].items():
                by_sec.setdefault(s_, {"sector": s_, "direct": 0, "via_funds": 0, "names": 0})["via_funds"] += p["value"] * w
            for t, w in fund_top[p["ticker"]].items():
                if w:
                    names.setdefault(t, {"ticker": t, "name": t + " (demo)", "direct": 0, "via_funds": 0})["via_funds"] += p["value"] * w
            continue
        b = by_sec.setdefault(p["sector"], {"sector": p["sector"], "direct": 0, "via_funds": 0, "names": 0})
        b["direct"] += p["value"]; b["names"] += 1
        names.setdefault(p["ticker"], {"ticker": p["ticker"], "name": p["description"], "direct": 0, "via_funds": 0})["direct"] += p["value"]
    by_sector = sorted(({**b, "value": round(b["direct"] + b["via_funds"], 2), "via_funds": round(b["via_funds"], 2),
                         "weight_%": round(100 * (b["direct"] + b["via_funds"]) / tot, 2), "move_5d_vs_spy_%": round(rnd.gauss(0, 2), 2)}
                        for b in by_sec.values()), key=lambda b: -b["value"])
    by_name = sorted(({**n, "value": round(n["direct"] + n["via_funds"], 2), "via_funds": round(n["via_funds"], 2),
                       "weight_%": round(100 * (n["direct"] + n["via_funds"]) / tot, 2)} for n in names.values()), key=lambda n: -n["value"])
    th = {}
    for p in pos:
        if not p["is_fund"]:
            th[p["sub_industry"]] = th.get(p["sub_industry"], 0) + p["value"]
    by_sub = sorted(({"sub_industry": k, "value": v, "weight_%": round(100 * v / tot, 2)} for k, v in th.items()), key=lambda b: -b["value"])[:8]
    it = next(b for b in by_sector if b["sector"] == "Information Technology")
    if it["weight_%"] >= 40:
        halerts.insert(0, {"ticker": "ACCOUNT", "kind": "concentration", "level": "WARN",
                           "detail": f"sector Information Technology is {it['weight_%']:.0f}% of the account (funds looked through), above 40%"})
    crypto = {"total_value": 1843.2, "cost_basis": 2650.0, "unrealized_pnl": -831.8, "pnl_%": -31.39, "portfolios": 1,
              "positions": [{"asset": "BTC", "value": 1120.4, "amount": 0.0121, "cost_basis": 1400.0, "unrealized_pnl": -279.6, "is_cash": False, "pnl_%": -19.97},
                            {"asset": "SOL", "value": 410.1, "amount": 3.2, "cost_basis": 750.0, "unrealized_pnl": -339.9, "is_cash": False, "pnl_%": -45.32},
                            {"asset": "DOGE", "value": 287.7, "amount": 1900, "cost_basis": 500.0, "unrealized_pnl": -212.3, "is_cash": False, "pnl_%": -42.46},
                            {"asset": "USD", "value": 25.0, "amount": 25.0, "cost_basis": 0.0, "unrealized_pnl": 0.0, "is_cash": True, "pnl_%": None}]}

    d = {
        "meta": {"schema": 1, "generated_at": datetime(2026, 12, 8, 23, 58, tzinfo=timezone.utc).isoformat()[:19] + "Z", "runner": "demo",
                 "errors": {}, "prices_through": today.isoformat(), "synthetic": True},
        "health": {"level": "WARN", "generated_at": "2026-12-08T23:55:00+00:00", "posts": 512,
                   "problems": [{"check": "check: input quiet: wiki", "level": "WARN", "detail": "0% of stocks have a value tonight vs 41% normally"}]},
        "runs": {"recent": recent, "collection": {"log": recent[0]["run_id"], "status": "ok"}},
        "checks": [{"check": "raw feed fresh: options", "level": "OK", "detail": "today"},
                   {"check": "input went quiet: wiki.views_z20", "level": "WARN", "detail": "no new values for 3 days"},
                   {"check": "feature store shape", "level": "OK", "detail": "503 names x 412 inputs"}],
        "paper": {"equity": eq, "last_run": {"run_id": recent[0]["run_id"], "status": "ok", "mode": "spy_hold", "orders": 0, "book_value": eq[-1]["book_value"]},
                  "yardsticks": {"start": eq[0]["date"], "as_of": eq[-1]["date"], "book_%": eq[-1]["book_return_%"], "strategy": "baseline", "pool_n": 498,
                                 "rows": [{"key": k, "name": n, "question": q, "return_%": r, "book_minus_%": round(eq[-1]["book_return_%"] - r, 3)}
                                          for k, n, q, r in (("spy", "SPY", "Would doing nothing have been better?", eq[-1]["spy_return_%"]),
                                                             ("iwm", "IWM (small companies)", "Did we pick well, or were small stocks just up?", 2.1),
                                                             ("pool", "Average S&P 500 stock", "Did picking beat buying a bit of everything?", 1.4),
                                                             ("random", "Random 10 stocks (middle of 500 tries)", "Skill, or a lucky draw?", 1.3))],
                                 "random": {"low_%": -2.6, "high_%": 5.2, "book_beats_%": 61.0}},
                  "decisions": [{"ticker": "SPY", "action": "hold", "side": "", "usd": 0, "target_usd": eq[-1]["book_value"], "reason": "no input passes: hold the baseline"}]},
        "shadow": shadow,
        "ledger": {"counts": {"ACTIVE": 4, "WARMING_UP": 5, "DOWNWEIGHTED": 2, "PARKED": 2}, "signals": signals,
                   "events": [{"date": "2026-12-07", "signal_id": "input.price.reversal_5d", "from": "ACTIVE", "to": "DOWNWEIGHTED", "reason": "t_recent fell below 0"},
                              {"date": "2026-12-04", "signal_id": "input.news.shrug_5d", "from": "WARMING_UP", "to": "ACTIVE", "reason": "20 results, t_recent 1.3"}]},
        "inputs": {"counts": {"PASS": 0, "FAIL": 371, "PARKED": 28, "NEW": 13}, "top": top, "luck": luck, "family_spa_p": 0.31,
                   "luck_as_of": "2026-12-01", "pass_bar": 3.11},
        "confidence": {"date": today.isoformat(), "bar_t": 3.11, "n_tested": 412, "signals": conf, "picks": []},
        "picks": {"date": today.isoformat().replace("-", ""), "n_scored": 503, "picks": [], "holding_spy": True},
        "hype": {"reddit": reddit, "reddit_series": {"dates": [(today - timedelta(days=29 - k)).isoformat() for k in range(30)], "series": series},
                 "reddit_as_of": today.isoformat(), "news": news, "news_as_of": "2026-12-08T21:15:00"},
        "discovery": {"picks": [], "candidates": cands, "sleeve": {"n_picks": 46, "n_days": 19, "n_live": 12, "mean_excess_5d_%": 0.31,
                                                                    "hit_rate_%": 52.0, "paper_pnl_%": 1.2, "t_stat": 0.8, "followthrough_%": 41.0}},
        "leads": {"date": today.isoformat(), "watchlist": watch,
                  "viral_peaks": [{"date": today.isoformat(), "ticker": t, "value": round(rnd.uniform(2, 9), 2)} for t in ("SOUN", "BBAI", "GME")],
                  "weights": lead_w, "adjustments": []},
        "graph": {"as_of": today.isoformat(), "nodes": nodes, "edges": edges, "layers": layers},
        "holdings": {"total_value": tot, "n_positions": len(pos), "positions": pos, "by_sector": by_sector, "by_sub_industry": by_sub,
                     "by_name": by_name[:25], "funds_looked_through": ["SCHD", "VOO"], "funds_not_looked_through": [],
                     "concentration_limit_%": 40.0, "alerts": halerts, "crypto": crypto},
    }
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    d["holdings"]["coach"] = demo_coach(d["holdings"], rnd, today, {t: {"sectors": w} for t, w in fund_sec.items()})
    d["voice"] = demo_voice(rnd, today)
    d["sources"] = demo_sources(rnd, today)
    from src.n_dashboard.export import flow_section
    d["flow"] = flow_section(d, extras={"tickers_found": 214, "mentions": 1380, "headlines_1d": 236, "posts_normal": 488})
    d["logos"] = demo_logos(d, out_path)
    out_path.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size:,} bytes, synthetic)")



def demo_sources(rnd: random.Random, today: date) -> dict:
    """Synthetic Sources page (src/n_dashboard/sources.py shape). Made-up posts and headlines: nothing here happened."""
    from src.a_social.reddit_archive import CORE, EXTRA
    from src.n_dashboard.sources import STANDARD
    g = lambda s=1.0: round(rnd.gauss(0, s), 2)
    at = lambda h: (datetime.combine(today, datetime.min.time()) - timedelta(hours=h)).isoformat()[:19] + "Z"
    style = {  # meme, hype, dd, question, news, gain_loss, sarcasm, lean
        "wallstreetbets": (46, 38, 4, 12, 6, 18, 9, "bullish"), "investing": (3, 6, 12, 48, 14, 1, 2, "mixed"),
        "stocks": (6, 9, 10, 41, 22, 3, 3, "mixed"), "securityanalysis": (1, 2, 38, 18, 16, 0, 1, None),
        "valueinvesting": (2, 4, 31, 35, 9, 1, 2, None), "etfs": (1, 3, 6, 62, 4, 0, 1, None), "financialnews": (2, 5, 2, 4, 71, 0, 1, None),
        "pennystocks": (22, 41, 14, 19, 12, 6, 4, "bullish"), "smallstreetbets": (34, 36, 9, 15, 5, 14, 7, "bullish"),
        "shortsqueeze": (31, 44, 18, 9, 7, 5, 6, "bullish"), "options": (9, 8, 7, 44, 5, 11, 4, "mixed"),
        "stockmarket": (12, 14, 5, 26, 31, 6, 5, "mixed"), "daytrading": (8, 11, 4, 39, 3, 16, 5, "mixed"),
        "wallstreetbetselite": (39, 35, 6, 10, 9, 15, 8, "bullish"), "superstonk": (28, 30, 21, 6, 8, 2, 12, "bullish"),
        "robinhoodpennystocks": (19, 37, 6, 33, 4, 7, 3, "bullish"), "thetagang": (7, 4, 9, 37, 2, 14, 6, "mixed"),
        "dividends": (2, 2, 11, 52, 3, 6, 1, None), "wallstreetbetsnew": (37, 40, 3, 14, 4, 13, 10, "bearish"),
        "biotechplays": (6, 18, 29, 21, 24, 2, 2, "bullish"), "weedstocks": (9, 16, 8, 17, 39, 3, 6, "bearish"), "spacs": (5, 12, 12, 24, 28, 1, 3, None),
    }
    talk = {"wallstreetbets": ["NVDA", "TSLA", "PLTR", "AMD", "RKLB"], "investing": ["VOO", "MSFT", "GOOGL", "BRK-B"], "stocks": ["NVDA", "AAPL", "META", "AMZN"],
            "securityanalysis": ["BRK-B", "META"], "valueinvesting": ["GOOGL", "PYPL", "UNH"], "etfs": ["SCHD", "VTI"], "financialnews": ["NVDA", "JPM"],
            "pennystocks": ["SOUN", "BBAI", "ACHR", "LUNR"], "smallstreetbets": ["ASTS", "LUNR", "OKLO"], "shortsqueeze": ["GME", "BYND", "OPEN"],
            "options": ["SPY", "TSLA", "NVDA"], "stockmarket": ["NVDA", "TSLA", "PLTR"], "daytrading": ["TSLA", "NVDA"], "wallstreetbetselite": ["GME", "PLTR", "RKLB"],
            "superstonk": ["GME"], "robinhoodpennystocks": ["SOUN", "BBAI"], "thetagang": ["TSLA", "AMD"], "dividends": ["SCHD", "O", "JEPI"],
            "wallstreetbetsnew": ["TSLA", "NVDA"], "biotechplays": ["RXRX", "NVAX", "SAVA"], "weedstocks": ["TLRY", "CGC"], "spacs": ["DJT"]}
    flairs = {"wallstreetbets": ["Discussion", "YOLO", "Gain"], "pennystocks": ["DD", "General Discussion", "Bullish"], "options": ["Discussion", "Strategy"],
              "superstonk": ["Data", "Discussion"], "biotechplays": ["DD", "Catalyst"], "stocks": ["Company Discussion", "Industry Discussion"]}
    size = {"wallstreetbets": 610, "stocks": 220, "investing": 180, "stockmarket": 160, "options": 140, "pennystocks": 120, "daytrading": 110, "superstonk": 95,
            "wallstreetbetselite": 70, "smallstreetbets": 48, "shortsqueeze": 45, "dividends": 60, "thetagang": 30, "valueinvesting": 40, "etfs": 35,
            "robinhoodpennystocks": 22, "wallstreetbetsnew": 18, "biotechplays": 16, "weedstocks": 9, "spacs": 7, "securityanalysis": 6, "financialnews": 0}
    phrase = {"bullish": "leans bullish", "bearish": "leans bearish", "mixed": "no clear lean", None: "too little meme talk to call a lean"}
    from src.a_social.post_kinds import KIND_ORDER, KIND_VERSION
    from src.a_social.themes import THEMES, THEMES_VERSION

    def demo_mood(n, gl, q, hist):
        if n < 15:
            return {"posts_3d": n, "kinds": None, "kinds_normal": None, "euphoria": None, "euphoria_normal": None,
                    "image_%": None, "image_normal_%": None, "newcomers_%": None, "big_wins_3d": 0, "history_days": hist}
        w = {"gain": gl * 0.6 + rnd.uniform(1, 4), "loss": gl * 0.4 + rnd.uniform(0, 3), "yolo": rnd.uniform(1, 6), "dd": rnd.uniform(3, 15),
             "question": q * 0.8, "meme": rnd.uniform(5, 25), "chart": rnd.uniform(1, 6), "news": rnd.uniform(2, 10), "other": rnd.uniform(15, 35)}
        tot = sum(w.values())
        k = {x: round(w[x] / tot * 100, 1) for x in KIND_ORDER}
        base = {x: round(max(0, v + rnd.gauss(0, 2)), 1) for x, v in k.items()} if hist >= 7 else None
        eu = lambda d: round(d["gain"] + d["yolo"] - d["loss"] - d["question"], 1)
        return {"posts_3d": n, "kinds": k, "kinds_normal": base, "euphoria": eu(k), "euphoria_normal": eu(base) if base else None,
                "image_%": round(rnd.uniform(10, 45), 1), "image_normal_%": round(rnd.uniform(10, 40), 1) if hist >= 7 else None,
                "newcomers_%": round(rnd.uniform(20, 55), 1) if hist >= 7 else None, "big_wins_3d": rnd.choice([0, 0, 1, 3]), "history_days": hist}

    subs = []
    for name in CORE + EXTRA:
        k = name.lower()
        m, h, dd, q, nw, gl, sar, lean = style[k]
        n = size[k]
        bits = (["meme-heavy"] if m >= 25 else ["plain-spoken"] if m <= 5 else []) + (["research-minded"] if dd >= 15 else []) + \
               (["mostly questions"] if q >= 35 else []) + (["news-driven"] if nw >= 25 else []) + (["lots of gain and loss screenshots"] if gl >= 10 else []) + \
               (["hype over substance"] if h >= 30 else [])
        sent = (", ".join(bits) or "a mix of styles")
        sent = sent[0].upper() + sent[1:] + "; " + phrase[lean] + "."
        hist = 3 if name in EXTRA else 28
        pop = [{"ticker": t, "posts": max(3, int(n * rnd.uniform(0.06, 0.12))), "authors": max(2, int(n * rnd.uniform(0.02, 0.06))),
                "vs_normal": round(rnd.uniform(0.7, 3.2), 2) if hist >= 7 else None,
                "people_vs_normal": round(rnd.uniform(0.8, 2.4), 2) if hist >= 7 else None, "new_here": (i == 3 and hist >= 7),
                "headlines_3d": rnd.choice([0, 0, 2, 5, 14]), "vs_spy_5d": g(4)} for i, t in enumerate(talk[k][:5])]
        pop.sort(key=lambda p: -p["authors"])
        posts = [{"title": tt, "score": rnd.randint(40, 4000), "comments": rnd.randint(20, 900), "flair": (flairs.get(k) or [""])[0],
                  "tickers": talk[k][:1], "url": None, "at": at(rnd.randint(6, 140))}
                 for tt in ("Example post title (synthetic demo data)", "Another example thread, made up for the layout", "Third example post")] if n else []
        subs.append({"name": name, "key": k, "tier": "core" if name in CORE else "archive", "posts_3d": n, "authors_3d": int(n * 0.7),
                     "mood": demo_mood(n, gl, q, hist),
                     "normal_3d": round(n / rnd.uniform(0.7, 1.6), 1) if hist >= 7 else None,
                     "vs_normal": round(rnd.uniform(0.7, 1.6), 2) if hist >= 7 and n else None, "history_days": hist,
                     "voice": {"posts": min(400, n * 2), "sentence": sent if n >= 8 else "Too few posts this week to describe.", "lean": lean,
                               "shares": {"meme": m, "hype": h, "dd": dd, "question": q, "news": nw, "gain_loss": gl, "sarcasm": sar} if n >= 8 else {}},
                     "flairs": [{"flair": f, "share": round(rnd.uniform(8, 40), 1)} for f in flairs.get(k, [])][:3],
                     "popular": pop if n else [], "top_posts": posts, "names_3d": rnd.randint(3, 60) if n else 0})
    spread = [
        {"ticker": "LUNR", "subs": ["pennystocks", "smallstreetbets", "stocks", "options"], "new_subs": ["stocks", "options"], "n_subs": 4, "posts": 9,
         "authors": 8, "who": "several people", "timing": "no news yet", "lead_h": None, "headline": None, "vs_spy_5d": 2.1, "already_moved": False,
         "examples": [{"sub": "pennystocks", "title": "Example: why I think this one is early (synthetic)"}]},
        {"ticker": "OKLO", "subs": ["smallstreetbets", "wallstreetbets", "stockmarket"], "new_subs": ["stockmarket"], "n_subs": 3, "posts": 7,
         "authors": 6, "who": "several people", "timing": "talk came first", "lead_h": 31.0, "headline": "Example headline that came later (synthetic)",
         "vs_spy_5d": 6.4, "already_moved": False, "examples": [{"sub": "smallstreetbets", "title": "Example: nobody is talking about this yet (synthetic)"}]},
        {"ticker": "RXRX", "subs": ["biotechplays", "pennystocks", "investing"], "new_subs": ["investing"], "n_subs": 3, "posts": 5, "authors": 3,
         "who": "a few people", "timing": "after news", "lead_h": -20.0, "headline": "Example headline that came first (synthetic)", "vs_spy_5d": 11.8,
         "already_moved": True, "examples": [{"sub": "biotechplays", "title": "Example: thoughts on the trial news? (synthetic)"}]},
        {"ticker": "KTOS", "subs": ["pennystocks", "daytrading", "robinhoodpennystocks"], "new_subs": [], "n_subs": 3, "posts": 3, "authors": 1,
         "who": "one account", "timing": "no news yet", "lead_h": None, "headline": None, "vs_spy_5d": -0.8, "already_moved": False,
         "examples": [{"sub": "pennystocks", "title": "Example: cross-posted everywhere by one account (synthetic)"}]},
    ]
    for r in spread:
        r["first_sub"] = r["subs"][0]
    reddit = {"as_of": today.isoformat(), "window_days": 3, "base_days": 28, "voice_days": 7, "posts_3d": sum(size.values()),
              "authors_3d": int(sum(size.values()) * 0.62), "archive_from": "2026-12-11", "subs": subs, "spread": spread,
              "kinds_version": KIND_VERSION, "themes_version": THEMES_VERSION, "mood": demo_mood(2000, 12, 20, 28),
              "results": [{"kind": kd, "sub": sb, "title": tt, "score": sc, "comments": cm, "multiple": mu, "image": im, "images": ni,
                           "tickers": tk, "url": None, "at": at(h),
                           "screenshot": {"image_kind": "gain_screenshot", "pnl_pct": 4234.8, "pnl_usd": 12704, "options": ["LUNR 12.5C 1/16"]} if mu else None}
                          for kd, sb, tt, sc, cm, mu, im, ni, tk, h in [
                  ("gain", "smallstreetbets", "Example: $300 to 13k in 3 days (synthetic)", 2140, 410, 43.33, True, 2, [], 9),
                  ("loss", "wallstreetbets", "Example: down 92% on weeklies, lesson learned (synthetic)", 1820, 655, None, True, 1, ["SPY"], 20),
                  ("yolo", "wallstreetbets", "Example: all in on earnings calls (synthetic)", 990, 300, None, True, 1, ["NVDA"], 30),
                  ("gain", "pennystocks", "Example: +340% on a small cap nobody mentioned (synthetic)", 420, 96, None, False, 0, ["LUNR"], 41)]],
              "screenshots": {"read_3d": 118, "kinds": {"gain_screenshot": 31, "loss_screenshot": 22, "position": 17, "picture": 26, "text_image": 15, "chart": 7},
                              "riding": [{"ticker": t, "people": p, "images": p + 2, "gains": gn, "losses": ls, "median_pnl_%": md} for t, p, gn, ls, md in
                                         [("SPY", 14, 5, 8, -41.0), ("NVDA", 9, 6, 2, 63.0), ("LUNR", 6, 4, 1, 210.0), ("TSLA", 5, 2, 3, -12.0), ("OKLO", 4, 3, 0, 88.0)]]},
              "themes": [{"key": key, "label": THEMES[key][0], "fund": THEMES[key][1], "posts_3d": p, "authors_3d": int(p * 0.7), "subs_3d": sb,
                          "normal_3d": round(p / v, 1), "vs_normal": v, "example": {"title": f"Example {THEMES[key][0].lower()} thread (synthetic)", "sub": "stocks"}}
                         for key, p, sb, v in [("ai", 212, 14, 1.1), ("nuclear", 64, 9, 2.6), ("rates", 51, 8, 0.9), ("quantum", 33, 6, 3.4), ("squeeze", 29, 7, 1.4)]]}
    att = lambda t, n, r, **x: {"ticker": t, "authors_3d": n, "vs_normal": r, **x}
    st = {"as_of": today.isoformat(), "messages_3d": 2140, "authors_3d": 1210, "names_3d": 180, "history_days": 4, "labelled_%": 41.0, "bull_%": 71.0,
          "loud": [att(t, rnd.randint(30, 240), None, **{"bull_%": round(rnd.uniform(45, 85)), "labelled": rnd.randint(10, 90)}) for t in ("NVDA", "TSLA", "PLTR", "AMD", "SOUN", "RKLB")],
          "rising": []}
    bs = {"as_of": today.isoformat(), "posts_3d": 610, "authors_3d": 402, "asked_about": 80, "theme_posts_3d": 190, "history_days": 4,
          "loud": [att(t, rnd.randint(8, 60), None) for t in ("NVDA", "TSLA", "AAPL", "META")], "rising": [],
          "theme_found": [{"ticker": "ASTS", "authors_3d": 5, "posts_3d": 7, "phrase": "short squeeze"},
                          {"ticker": "NNE", "authors_3d": 3, "posts_3d": 3, "phrase": "stock market"}]}
    cf = [{"ticker": "OKLO", "headlines_3d": 3, "first_headline": at(10), "headline": "Example headline that came after the talk (synthetic)",
           "posts_before": 7, "subs_before": 3, "crowd_first": True, "lead_h": 31.0},
          {"ticker": "PLTR", "headlines_3d": 9, "first_headline": at(30), "headline": "Example headline (synthetic)", "posts_before": 44, "subs_before": 6,
           "crowd_first": True, "lead_h": 70.0}]
    mc = cf + [{"ticker": t, "headlines_3d": rnd.randint(3, 20), "first_headline": at(rnd.randint(4, 60)), "headline": "Example headline (synthetic)",
                "posts_before": rnd.choice([0, 0, 1]), "subs_before": 0, "crowd_first": False, "lead_h": None} for t in ("AAPL", "JPM", "UNH", "XOM")]
    news = {"as_of": at(2), "headlines_3d": 640, "names_3d": 290, "minor_%": 38.0,
            "publishers": [{"source": "benzinga", "share": 88.0}, {"source": "unknown", "share": 12.0}],
            "crowd_first": cf, "crowd_first_n": 2, "names_with_story": 210, "most_covered": sorted(mc, key=lambda r: -r["headlines_3d"])}
    return {"display_only": True, "standard": STANDARD, "prices_through": today.isoformat(), "reddit": reddit, "stocktwits": st, "bluesky": bs, "news": news,
            "inside": demo_inside(rnd, today, subs)}


def demo_inside(rnd: random.Random, today: date, subs: list) -> dict:
    """Synthetic "Look inside" data (src/n_dashboard/inside.py shape). The posts are made up, but each one is traced by
    the real code (ticker finder, collision check, hype rules, slang reader, tags), so the walk shows real behaviour."""
    import pandas as pd
    from src.n_dashboard import inside as I
    at = lambda h: (datetime.combine(today, datetime.min.time()) - timedelta(hours=h)).isoformat()[:19] + "Z"
    posts = {s["key"]: [{"title": p["title"], "excerpt": "Made-up body text for the demo layout. Nothing here was posted.", "at": p["at"],
                         "score": p["score"], "comments": p["comments"], "flair": p["flair"], "tickers": p["tickers"], "url": None}
                        for p in s["top_posts"]] for s in subs}
    comments = {s["key"]: [{"text": t, "at": at(rnd.randint(2, 30)), "score": rnd.randint(1, 400)}
                           for t in ("Example comment (synthetic demo data).", "Another made-up reply for the layout.")] for s in subs}
    made_up = [
        dict(id="t3_demo1", sub="wallstreetbets", created=pd.Timestamp(at(9)), flair="YOLO", score=2400, comments=610, permalink="",
             title="Example: all in on NVDA calls before earnings, to the moon (synthetic)",
             text="Example: all in on NVDA calls before earnings, to the moon (synthetic)\nIMO this can't go tits up. Diamond hands, "
                  "see you on the moon. Wife's boyfriend approved. Not financial advice, I just like the stock."),
        dict(id="t3_demo2", sub="stocks", created=pd.Timestamp(at(20)), flair="Company Discussion", score=310, comments=140, permalink="",
             title="Example: Microsoft's cloud growth vs the capex bill (synthetic)",
             text="Example: Microsoft's cloud growth vs the capex bill (synthetic)\nRevenue up 16% year over year, Azure up 39%. "
                  "Capex guidance raised again to $30 billion a quarter. Margins held, but free cash flow fell. Is MSFT priced for it?"),
        dict(id="t3_demo3", sub="investing", created=pd.Timestamp(at(30)), flair="", score=95, comments=70, permalink="",
             title="Example: is GOLD a hedge or is CAT the better buy here? (synthetic)",
             text="Example: is GOLD a hedge or is CAT the better buy here? (synthetic)\nI keep hearing gold is the hedge, "
                  "and someone said CAT. Thoughts on AMZN instead?"),
    ]
    proc = I._processor()
    scores = {"vader": {}, "finbert": {}, "wsb": {}}
    for r in made_up:
        tid = "reddit:" + r["id"][3:]
        scores["vader"][tid] = {"tone": round(rnd.uniform(-0.6, 0.9), 3), "hype": None}
        scores["finbert"][tid] = {"tone": round(rnd.uniform(-0.5, 0.8), 3), "hype": None}
        scores["wsb"][tid] = {"tone": round(rnd.uniform(-0.4, 0.9), 3), "hype": None}
    traces = []
    labels = [("A meme post", "The most-engaged post of the last 3 days written mostly in crowd slang (synthetic demo post)."),
              ("A research post", "The most-engaged post of the last 3 days that reads as research (synthetic demo post)."),
              ("A word that looked like a ticker", "A post where the collision check threw out a word that only looked like a stock symbol (synthetic demo post).")]
    for r, (label, why) in zip(made_up, labels):
        kept = I.find_tickers(r["title"], r.get("text", ""), proc)["kept"]   # the "nightly" kept the same names here
        sent = {"NVDA": 0.62, "MSFT": 0.18, "AMZN": 0.05}
        t = I.trace_post(r, proc, scores, {r["id"][3:]: {k: sent.get(k) for k in kept}})
        traces.append(dict(t, label=label, why=why))
    return {"display_only": True, "reddit_posts": posts, "reddit_comments": comments,
            "headlines": [{"headline": h, "at": at(rnd.randint(1, 20)), "source": "benzinga", "tickers": [t]}
                          for h, t in (("Example headline about a chipmaker (synthetic)", "NVDA"), ("Example earnings headline (synthetic)", "JPM"),
                                       ("Example analyst note (synthetic)", "AAPL"))],
            "stocktwits": [{"text": "Example message (synthetic demo data).", "at": at(3), "tickers": ["TSLA"], "label": "Bullish"},
                           {"text": "Another made-up message.", "at": at(4), "tickers": ["PLTR"], "label": None}],
            "bluesky": [{"text": "Example Bluesky post (synthetic demo data).", "at": at(5), "tickers": ["NVDA"], "label": None}],
            "trace": traces}


def demo_voice(rnd: random.Random, today: date) -> dict:
    """Synthetic Market page (src/n_dashboard/voice.py shape). Bland, made-up headlines: nothing here happened."""
    from src.n_dashboard.voice import _summary
    g = lambda s=1.0: round(rnd.gauss(0, s), 2)
    groups = [("smallcap", "Small caps", "IWM", "size"), ("nasdaq", "Nasdaq 100", "QQQ", "size"), ("chips", "Semiconductors", "SMH", "theme"),
              ("Information Technology", "Technology", "XLK", "sector"), ("Communication Services", "Communication", "XLC", "sector"),
              ("Consumer Discretionary", "Consumer discretionary", "XLY", "sector"), ("Consumer Staples", "Consumer staples", "XLP", "sector"),
              ("Financials", "Financials", "XLF", "sector"), ("Health Care", "Health care", "XLV", "sector"), ("Industrials", "Industrials", "XLI", "sector"),
              ("Energy", "Energy", "XLE", "sector"), ("Materials", "Materials", "XLB", "sector"), ("Utilities", "Utilities", "XLU", "sector"),
              ("Real Estate", "Real estate", "XLRE", "sector"), ("favorites", "Crowd favorites", None, "crowd")]
    loud = {"Information Technology": ["NVDA", "AMD", "PLTR"], "chips": ["NVDA", "AMD", "SMCI"], "smallcap": ["RKLB", "SOUN", "BBAI"],
            "Consumer Discretionary": ["TSLA", "AMZN"], "Communication Services": ["META", "GOOGL"], "Financials": ["COIN", "HOOD", "SOFI"],
            "favorites": ["NVDA", "TSLA", "PLTR"], "Health Care": ["LLY"], "Energy": ["XOM"]}
    share = {"Information Technology": 31.0, "chips": 18.5, "smallcap": 12.2, "Consumer Discretionary": 14.1, "Communication Services": 7.3,
             "Financials": 9.8, "favorites": 46.0, "Health Care": 2.1, "Energy": 1.2, "Industrials": 1.9, "Materials": 0.4, "Utilities": 0.6,
             "Consumer Staples": 0.8, "Real Estate": 0.2}
    G = []
    for key, name, fund, kind in groups:
        G.append({"key": key, "name": name, "fund": fund, "kind": kind, "vs_spy_1d": g(0.6), "vs_spy_5d": g(1.4), "vs_spy_20d": g(2.5),
                  "voice_%": share.get(key), "talk_vs_normal": round(rnd.uniform(0.6, 1.8), 2) if key != "nasdaq" else None,
                  "loudest": loud.get(key, []), "headlines_3d": None if key == "nasdaq" else rnd.randint(4, 140)})
    att = []
    for t, why, plats, sec, small in [("NVDA", ["loud"], ["reddit", "stocktwits", "bluesky"], "Information Technology", False),
                                      ("RKLB", ["loud", "rising"], ["reddit", "stocktwits", "bluesky"], "Small cap", True),
                                      ("TSLA", ["loud"], ["reddit", "stocktwits", "bluesky"], "Consumer Discretionary", False),
                                      ("PLTR", ["loud"], ["reddit", "stocktwits"], "Information Technology", False),
                                      ("SOUN", ["rising"], ["reddit", "stocktwits"], "Small cap", True),
                                      ("COIN", ["rising"], ["stocktwits", "bluesky"], "Financials", False),
                                      ("AMD", ["loud"], ["reddit", "stocktwits"], "Information Technology", False),
                                      ("LLY", ["rising"], ["bluesky"], "Health Care", False),
                                      ("GME", ["loud"], ["reddit"], "Consumer Discretionary", False),
                                      ("HOOD", ["rising"], ["reddit"], "Financials", False)]:
        att.append({"ticker": t, "sector": sec, "voice_%": round(rnd.uniform(0.8, 9.0), 2) if "loud" in why else round(rnd.uniform(0.3, 1.5), 2),
                    "ratio": round(rnd.uniform(2.2, 6.5), 2) if "rising" in why else round(rnd.uniform(0.8, 1.6), 2), "why": why, "platforms": plats,
                    "counts": {"reddit": rnd.randint(8, 400), "stocktwits": rnd.randint(4, 90), "bluesky": rnd.randint(1, 30)},
                    "vs_spy_1d": g(3.0), "vs_spy_5d": g(6.0), "headlines_3d": rnd.randint(0, 25), "small": small})
    att.sort(key=lambda a: (-len(a["platforms"]), -a["voice_%"]))
    at = lambda h: f"{today.isoformat()}T{h:02d}:{rnd.randint(0, 59):02d}:00Z"
    st = [("Fed minutes show officials divided on the pace of further rate cuts", [], 6, "Minutes from the last meeting showed a split over how fast to cut."),
          ("SMCI files delayed annual report, keeps listing", ["SMCI"], 5, "The company filed its annual report and said it remains in compliance."),
          ("RKLB wins launch contract for satellite constellation", ["RKLB"], 4, "Multi-launch agreement; terms not disclosed."),
          ("Chip stocks slide as export rule changes are discussed", ["NVDA", "AMD"], 4, ""),
          ("TSLA delivery estimates trimmed by two brokers", ["TSLA"], 3, ""),
          ("LLY obesity drug trial meets main goal", ["LLY"], 3, "Late-stage trial met its primary endpoint."),
          ("COIN adds new derivatives products", ["COIN"], 2, ""),
          ("Oil falls on higher inventories", ["XOM"], 2, ""),
          ("ORCL reports quarterly results after the bell", ["ORCL"], 2, ""),
          ("HOOD monthly metrics show higher trading volumes", ["HOOD"], 1, "")]
    stories = []
    for i, (h, tk, n, summ) in enumerate(st):
        pending = h.startswith("ORCL")
        ticks = [{"ticker": t, "vs_spy_1d": None if pending else g(3.0), "vs_spy_5d": g(5.0), "voice_%": round(rnd.uniform(0, 6), 2)} for t in tk]
        from src.n_dashboard.voice import _reaction
        lead = next((x for x in ticks if x["vs_spy_1d"] is not None), None)
        stories.append({"headline": h, "summary": summ, "source": "benzinga", "at": at(13 + i % 8), "articles": n, "tickers": ticks,
                        "pending": pending, "macro": not tk, "spy_1d": 0.42 if not tk else None,
                        "reaction": "next session" if pending else (_reaction(lead["vs_spy_1d"]) if lead else None)})
    after = [s for s in stories if s["pending"]]
    stories = [s for s in stories if not s["pending"]]
    movers = []
    for t, cw, small in [("SMCI", "news and crowd", False), ("RKLB", "news and crowd", True), ("LLY", "news", False), ("BBAI", "crowd", True),
                         ("DOW", "no story found", False), ("NVDA", "news and crowd", False), ("FCX", "no story found", False), ("HOOD", "news", False)]:
        movers.append({"ticker": t, "vs_spy_1d": round(rnd.choice([-1, 1]) * rnd.uniform(3, 11), 2), "vs_spy_5d": g(6), "headlines_3d": 0 if cw in ("crowd", "no story found") else rnd.randint(1, 12),
                       "latest": next((s[0] for s in st if t in s[1]), None), "voice_%": round(rnd.uniform(0, 5), 2) if "crowd" in cw else 0.05,
                       "came_with": cw, "small": small})
    movers.sort(key=lambda m: -abs(m["vs_spy_1d"]))
    v = {"prices_through": today.isoformat(), "display_only": True, "spy": {"ret_1d": 0.42, "ret_5d": 1.18, "ret_20d": 2.9},
         "coverage": {"reddit": {"as_of": today.isoformat(), "mentions": 4210, "has_normal": True, "history_days": 28},
                      "stocktwits": {"as_of": today.isoformat(), "mentions": 1630, "has_normal": False, "history_days": 0},
                      "bluesky": {"as_of": today.isoformat(), "mentions": 388, "has_normal": False, "history_days": 0}},
         "groups": G, "attention": att, "stories": stories, "after_close": after, "movers": movers}
    v["summary"] = _summary(v)
    return v


def demo_logos(d: dict, path: Path) -> dict:
    """Company logos for the demo's (public, made-up) tickers. Offline by default: reuses the logos already in
    demo.json. With RTSA_LOGOS=1 it also fetches missing ones (needs the internet). Funds show a monogram."""
    import os
    from src.n_dashboard import logos
    old = {}
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8")).get("logos") or {}
        except json.JSONDecodeError:
            old = {}
    out = {}
    for t in logos.wanted(d):
        if t in old:
            out[t] = old[t]
            continue
        if os.getenv("RTSA_LOGOS") != "1":
            continue
        png = logos.fetch(t)
        enc = logos.encode(png) if png else None
        if enc:
            out[t] = enc
    return out


if __name__ == "__main__":
    main()
