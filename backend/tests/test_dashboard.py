"""Dashboard export: every section builds from synthetic files, a broken section stays empty, the encrypted
blob round-trips, and the published site never gets unencrypted data."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.i_pipeline import paths
from src.n_dashboard import export as X

backend = Path(__file__).resolve().parents[1]


def _setup(tmp, monkeypatch):
    for name in ("ledger_dir", "trading_dir", "reports_dir", "signals_dir", "discovery_dir", "market_dir", "pipeline_dir"):
        (tmp / name).mkdir(exist_ok=True)
        monkeypatch.setattr(paths, name, tmp / name)
    monkeypatch.setattr(paths, "data_dir", tmp)
    monkeypatch.setattr(paths, "input_status_path", tmp / "pipeline_dir" / "input_status.csv")
    monkeypatch.setattr(paths, "prices_path", tmp / "market_dir" / "prices.csv")
    monkeypatch.setattr(paths, "reddit_daily_path", tmp / "reddit_daily_all.csv")
    monkeypatch.setattr(paths, "news_dir", tmp / "news")
    from src.j_ledger import confidence as C
    from src.j_ledger import ledger as L
    from src.i_pipeline import checks, luck
    from src.m_graph import industry, store
    for name in ("predictions", "outcomes", "scorecard", "status", "events"):
        monkeypatch.setattr(L, f"{name}_path", tmp / "ledger_dir" / f"{name}.csv")
    monkeypatch.setattr(C, "hist_path", tmp / "ledger_dir" / "confidence_history.csv")
    monkeypatch.setattr(C, "picks_path", tmp / "ledger_dir" / "pick_confidence.csv")
    monkeypatch.setattr(checks, "latest_path", tmp / "checks.csv")
    monkeypatch.setattr(luck, "luck_path", tmp / "luck.csv")
    monkeypatch.setattr(store, "graph_dir", tmp / "graph")
    monkeypatch.setattr(industry, "industries_path", tmp / "graph" / "industries.csv")
    (tmp / "graph").mkdir(exist_ok=True)

    days = pd.bdate_range("2026-06-01", "2026-12-08")
    tickers = ["AAA", "BBB", "CCC", "DDD", "SPY"]
    rng = np.random.default_rng(0)
    common = rng.normal(0, 0.01, len(days))
    rows = []
    for t in tickers:
        r = common + rng.normal(0, 0.004 if t in ("AAA", "BBB") else 0.01, len(days))
        px = 100 * np.cumprod(1 + r)
        rows += [{"date": d.date().isoformat(), "ticker": t, "close": p, "adj_close": p} for d, p in zip(days, px)]
    pd.DataFrame(rows).to_csv(paths.prices_path, index=False)
    pd.DataFrame({"ticker": ["AAA", "BBB", "CCC", "DDD"], "name": ["A co", "B co", "C co", "D co"],
                  "sector": ["Tech", "Tech", "Energy", "Energy"], "sub_industry": ["Chips", "Chips", "Oil", "Gas"],
                  "cik": [1, 2, 3, 4], "last_seen": "2026-12-01"}).to_csv(tmp / "graph" / "industries.csv", index=False)
    store.save_edges("supply", pd.DataFrame({"src": ["T:AAA"], "dst": ["T:CCC"], "relation": ["customer"], "weight": [3],
                                             "known_from": ["2025-01-01"], "known_until": [None], "source": ["sec_10k"], "evidence": ["x"]}))
    pd.DataFrame([{"run_id": "20261207_234000", "snapshots": "ok (a) [3s]", "model": "ok (no input passes -> hold SPY) [90s]"},
                  {"run_id": "20261208_234000", "snapshots": "FAILED: OSError: yahoo down [2s]", "model": "ok [80s]"}]
                 ).to_csv(paths.reports_dir / "evening_runs.csv", index=False)
    pd.DataFrame({"date": ["2026-12-05", "2026-12-08"], "account_equity": [1e5, 1e5], "book_value": [1000.0, 1004.5],
                  "book_return_%": [0.0, 0.45], "spy_return_%": [0.0, 0.3], "book_vs_spy_%": [0.0, 0.15]}
                 ).to_csv(paths.trading_dir / "paper_equity.csv", index=False)
    pd.DataFrame({"feature": ["x.a", "x.b"], "status": ["FAIL", "PASS"], "sign": [1, -1], "oos_t_12m": [1.2, -3.4],
                  "pass_bar": [3.1, 3.1]}).to_csv(paths.input_status_path, index=False)
    rd = []
    for i, d in enumerate(pd.date_range("2026-11-20", "2026-12-08")):
        rd += [{"date": d.date().isoformat(), "ticker": "AAA", "mention_count": 5 + i, "total_engagement": 50, "avg_sentiment": 0.1,
                "weighted_sentiment": 0.2, "subreddit_diversity": 3},
               {"date": d.date().isoformat(), "ticker": "zzz", "mention_count": 1, "total_engagement": 2, "avg_sentiment": 0,
                "weighted_sentiment": float("nan"), "subreddit_diversity": 1}]
    pd.DataFrame(rd).to_csv(paths.reddit_daily_path, index=False)
    pd.DataFrame({"ticker": ["AAA", "BBB"], "score": [1.0, 0.5], "pick": [True, False]}).to_csv(paths.signals_dir / "signals_20261208.csv", index=False)


def test_build_all_sections(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    d = X.build()
    assert set(d) >= {"meta", "runs", "paper", "ledger", "inputs", "hype", "graph", "leads", "discovery"}
    r0 = d["runs"]["recent"][0]
    assert r0["run_id"] == "20261208_234000" and r0["failed"] == 1
    assert r0["steps"]["snapshots"] == {"status": "FAILED", "detail": "OSError: yahoo down", "secs": 2}
    assert d["runs"]["recent"][1]["steps"]["model"]["detail"] == "no input passes -> hold SPY"
    assert d["paper"]["equity"][-1]["book_value"] == 1004.5
    assert d["inputs"]["counts"] == {"FAIL": 1, "PASS": 1} and d["inputs"]["top"][0]["feature"] == "x.b"
    assert d["hype"]["reddit"][0]["ticker"] == "AAA" and d["hype"]["reddit"][0]["mentions_7d"] > 0
    assert "AAA" in d["hype"]["reddit_series"]["series"]
    assert d["picks"]["picks"][0]["ticker"] == "AAA" and d["picks"]["holding_spy"] is False
    g = d["graph"]
    assert {n["ticker"] for n in g["nodes"]} == {"AAA", "BBB", "CCC", "DDD"}
    assert any(e["layer"] == "supply" and {e["a"], e["b"]} == {"AAA", "CCC"} for e in g["edges"])
    assert any(e["layer"] == "corr" and {e["a"], e["b"]} == {"AAA", "BBB"} for e in g["edges"])
    assert next(n for n in g["nodes"] if n["ticker"] == "AAA")["pick"] is True
    json.loads(X.to_json(d))   # strict JSON: no NaN


def test_broken_section_stays_empty(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(X, "hype_section", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    d = X.build()
    assert d["hype"] == {"reddit": [], "news": []} and "boom" in d["meta"]["errors"]["hype"]
    assert d["paper"]["equity"]


def test_encrypt_round_trip():
    d = {"meta": {"generated_at": "x"}, "a": [1, 2]}
    blob = X.encrypt(d, "correct horse battery")
    assert "a" not in blob and blob["iter"] == X.PBKDF2_ITER
    assert X.decrypt(blob, "correct horse battery") == d
    with pytest.raises(Exception):
        X.decrypt(blob, "wrong passphrase!!")


def test_parse_step_shapes():
    assert X.parse_step("ok [5s]") == {"status": "ok", "detail": "", "secs": 5}
    assert X.parse_step("ok (flags {'a': 1}, picks: none) [12s]")["detail"] == "flags {'a': 1}, picks: none"
    assert X.parse_step(float("nan"))["status"] == "skipped"


def test_plain_refused_on_actions(tmp_path):
    env = {"GITHUB_ACTIONS": "true", "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, str(backend / "scripts/ci/build_dashboard.py"), "--site", str(tmp_path / "s"), "--plain"],
                       capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "public" in r.stderr


def test_site_without_passphrase_has_no_data(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    monkeypatch.delenv("DASHBOARD_PASSPHRASE", raising=False)
    sys.path.insert(0, str(backend / "scripts" / "ci"))
    import build_dashboard
    assert build_dashboard.main(["--site", str(tmp_path / "site")]) == 0
    site = tmp_path / "site"
    assert (site / "index.html").exists() and (site / "app.js").exists()
    assert not (site / "data.json").exists() and not (site / "data.enc.json").exists()
    monkeypatch.setenv("DASHBOARD_PASSPHRASE", "a long enough passphrase")
    assert build_dashboard.main(["--site", str(site)]) == 0
    blob = json.loads((site / "data.enc.json").read_text())
    assert X.decrypt(blob, "a long enough passphrase")["paper"]["equity"]


FIDELITY = """﻿Account number,Account name,Symbol,Description,Quantity,Last price,Last price change,Current value,Today's gain/loss dollar,Today's gain/loss percent,Total gain/loss dollar,Total gain/loss percent,Percent of account,Cost basis total,Average cost basis,Type
X123,Individual,SPAXX**,HELD IN MONEY MARKET,,,,$237.62,,,,,0.31%,,,Cash,
X123,Individual,AAA,A CO INC,10,$10.00,+$0.1,$100.00,,,,,1%,$50.00,$5.00,Cash,
X123,Individual,VOO,VANGUARD INDEX FUNDS S&P 500 ETF USD,1,$500,,$500.00,,,,,1%,$400.00,,Cash,
Y999,ROTH IRA,AAA,A CO INC,5,$10.00,,$50.00,,,,,1%,$50.00,,Cash,
Y999,ROTH IRA,ZZZ,SMALL THING INC,5,$4.00,,$20.00,,,,,1%,$40.00,,Cash,
C777,Crypto,ETH/USD,ETHEREUM,0.03,,,$52.94,,,,,,,,Cash,

"The data and information in this spreadsheet is provided to you solely for your use"
"""


def test_parse_fidelity_drops_accounts_cash_crypto():
    from src.n_dashboard import holdings as H
    h = H.parse_fidelity(FIDELITY)
    assert list(h["ticker"]) == ["VOO", "AAA", "ZZZ"]
    a = h.set_index("ticker").loc["AAA"]
    assert a["value"] == 150 and a["quantity"] == 15 and a["cost"] == 100
    assert bool(h.set_index("ticker").loc["VOO", "is_fund"])
    assert "X123" not in h.to_csv() and "Individual" not in h.to_csv()


def test_holdings_section_alerts_and_graph_nodes(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from src.n_dashboard import holdings as H
    monkeypatch.setenv("HOLDINGS_CSV", FIDELITY)
    monkeypatch.setenv("RTSA_HOLDINGS_LOOKUP", "0")
    # a Reddit spike on AAA today
    rd = pd.read_csv(paths.reddit_daily_path)
    rd.loc[(rd["ticker"] == "AAA") & (rd["date"] == "2026-12-08"), "mention_count"] = 500
    rd.to_csv(paths.reddit_daily_path, index=False)
    d = X.build()
    h = d["holdings"]
    assert h["n_positions"] == 3 and h["total_value"] == 670
    kinds = {(a["ticker"], a["kind"]) for a in h["alerts"]}
    assert ("AAA", "reddit_spike") in kinds
    secs = {r["sector"]: r for r in h["by_sector"]}
    assert secs["Funds"]["value"] == 500 and secs["Tech"]["value"] == 150
    nodes = {n["ticker"]: n for n in d["graph"]["nodes"]}
    assert nodes["AAA"]["held_%"] > 20 and "ZZZ" in nodes and "VOO" not in nodes   # funds stay off the graph
    assert "X123" not in X.to_json(d)

    sent = []

    class FakeSMTP:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def login(self, u, p): pass
        def send_message(self, m): sent.append(m)
    assert H.send_email(h["alerts"], smtp_cls=FakeSMTP).startswith("email off")
    for k, v in {"ALERT_SMTP_USER": "me@example.com", "ALERT_SMTP_PASS": "x", "ALERT_EMAIL_TO": "me@example.com"}.items():
        monkeypatch.setenv(k, v)
    today = pd.Timestamp("2026-12-08")
    assert H.send_email(h["alerts"], "https://x/", today=today, smtp_cls=FakeSMTP).startswith("emailed")
    assert "AAA" in sent[0]["Subject"] and "Watch only" in sent[0].get_content()
    assert H.send_email(h["alerts"], today=today + pd.Timedelta(days=1), smtp_cls=FakeSMTP) == "no new heads-ups to email"
    assert H.send_email(h["alerts"], today=today + pd.Timedelta(days=6), smtp_cls=FakeSMTP).startswith("emailed")


def test_viral_flag_only_tonight_and_lookup_funds(tmp_path, monkeypatch):
    from src.n_dashboard import holdings as H
    _setup(tmp_path, monkeypatch)
    today = pd.Timestamp.now().normalize()
    pd.DataFrame({"date": [(today - pd.Timedelta(days=60)).date().isoformat(), today.date().isoformat()],
                  "ticker": ["AAA", "QQQX"], "lead": ["viral_top", "viral_top"], "value": [9, 9], "origin": ["live", "live"]}
                 ).to_csv(paths.discovery_dir / "leads_flags.csv", index=False)
    h = pd.DataFrame({"ticker": ["AAA"], "sector": ["Tech"], "is_fund": [False], "ret_5d_vs_spy_%": [0.0]})
    assert H.heads_ups(h, None, pd.Series(dtype=float)).query("kind == 'viral_peak'").empty   # old AAA flag not resurrected
    monkeypatch.setattr(H, "_yahoo_sector", lambda t: ("Funds", "ETF / index fund"))
    out = H.sectors(pd.DataFrame({"ticker": ["FXAIX"], "is_fund": [False]}), pd.DataFrame())
    assert bool(out["is_fund"].iloc[0]) and out["sector"].iloc[0] == "Funds"
