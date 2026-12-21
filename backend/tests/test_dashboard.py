"""Dashboard export: every section builds from synthetic files, a broken section stays empty, the encrypted
blob round-trips, and the published site never gets unencrypted data."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.i_pipeline import paths
from src.n_dashboard import export as X

backend = Path(__file__).resolve().parents[1]



def E_body(msg):
    from src.n_dashboard.email_html import body_text
    return body_text(msg)

def _setup(tmp, monkeypatch):
    monkeypatch.delenv("RTSA_LOGOS", raising=False)   # no network in tests: logos come from the (empty) cache only
    from src.n_dashboard import logos
    monkeypatch.setattr(logos, "fetch", lambda t, timeout=6.0: pytest.fail(f"network logo lookup for {t} in a test"))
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
    f = d["flow"]   # snapshots FAILED on the last run -> step 1 Collect failed, and it is the bottleneck
    nums = [s["num"] for s in f["steps"]]
    assert nums[:6] == ["1", "1b", "2a", "2b", "2c", "2"] and "10" in nums and {"D", "L"} <= set(nums)
    st = {s["key"]: s for s in f["steps"]}
    assert st["inputs"]["status"] == "fail" and f["bottleneck"]["stage"] == "inputs" and f["bottleneck"]["why"] == "broke"
    assert any("yahoo down" in p for p in st["inputs"]["problems"])
    assert "prices through" in st["inputs"]["said"]
    assert st["scoring"]["value"] == 1 and st["picks"]["value"] == 1   # 1 input passes, 1 pick
    assert st["crowd"]["status"] == "none" and st["crowd"]["history"] == []   # no step of its own
    assert [s["row"] for s in f["steps"]] == sorted(s["row"] for s in f["steps"])


def _flow_out(steps, problems=(), passing=0):
    ok = {"status": "ok", "detail": "", "secs": 1}
    run = {"run_id": "r1", "when": None, "steps": {k: dict(ok) for k in steps}}
    return {"meta": {}, "runs": {"recent": [run, run], "collection": {"status": "ok"}},
            "health": {"level": "WARN" if problems else "OK", "posts": 400, "problems": list(problems)},
            "inputs": {"counts": {"PASS": passing, "FAIL": 80}}, "picks": {"n_scored": 500, "picks": [], "holding_spy": True},
            "paper": {"last_run": {"orders": 0, "book_value": 1000.0}, "equity": []}, "ledger": {"counts": {}}, "checks": []}


def test_flow_bottleneck_and_health_mapping():
    all_steps = [s for *_, st in X.FLOW_STAGES for s in st]
    ex = {"tickers_found": 120, "mentions": 900}
    # everything ran, nothing passes: scoring (step 4) is the bottleneck, nothing is broken
    f = X.flow_section(_flow_out(all_steps), ex)
    assert all(s["status"] in ("ok", "none") for s in f["steps"])
    assert f["bottleneck"]["stage"] == "scoring" and f["bottleneck"]["why"] == "dry" and f["bottleneck"]["num"] == "4"
    assert next(s for s in f["steps"] if s["key"] == "inputs")["history"] == ["ok", "ok"]
    # an empty Reddit night is a real failure; a data check on one input (even a health FAIL) is only a warning
    out = _flow_out([s for s in all_steps if s not in ("paper", "shadow")], passing=2,
                    problems=[{"check": "reddit posts", "level": "FAIL", "detail": "0 posts"},
                              {"check": "check: infinite values", "level": "FAIL", "detail": "1 input(s): price.x"}])
    f = X.flow_section(out, ex)
    st = {s["key"]: s for s in f["steps"]}
    assert st["inputs"]["status"] == "fail" and st["features"]["status"] == "warn" and st["trades"]["status"] == "warn"
    assert f["bottleneck"]["stage"] == "inputs" and "0 posts" in st["inputs"]["problems"][0]
    # only the data check: a warning, never "failed"
    f = X.flow_section(_flow_out(all_steps, passing=2, problems=[{"check": "check: infinite values", "level": "FAIL", "detail": "x"}]), ex)
    assert f["bottleneck"]["why"] == "warn" and "warning" in f["bottleneck"]["note"]
    assert X.flow_section({"meta": {}}, {})["steps"][0]["status"] == "warn"   # no run at all never crashes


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
    html = (site / "index.html").read_text(encoding="utf-8")
    assert "?v=dev" not in html and re.search(r"app\.js\?v=[0-9a-f]{10}", html)   # cache-busting stamp
    # Cense brand kit files ship with the site unchanged, and the token stylesheet is cache-busted too
    for f in ("cense-horizontal-dark.svg", "cense-horizontal-light.svg", "cense-symbol-dark.svg", "cense-stacked-dark.svg",
              "app-dark-192.png", "favicon.ico", "carbon.css", "carbon.json"):
        assert (site / "brand" / f).read_bytes() == (backend.parent / "dashboard" / "brand" / f).read_bytes()
    assert re.search(r"brand/carbon\.css\?v=[0-9a-f]{10}", html)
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
    assert secs[H.OTHER_FUNDS]["value"] == 500 and secs["Tech"]["value"] == 150   # lookup off: VOO not looked through
    assert h["funds_not_looked_through"] == ["VOO"]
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
    # only what needs Colin is emailed: a Reddit spike, news burst or a 10-15% move stays on the dashboard / agent log
    assert H.send_email(h["alerts"], "https://x/", today=today, smtp_cls=FakeSMTP).startswith("nothing on your holdings")
    assert not sent and H.last_emailed == []
    big = h["alerts"] + [{"ticker": "ZZZ", "kind": "big_move", "level": "WARN", "detail": "-23.3% vs SPY over 5 days"},
                         {"ticker": "AAA", "kind": "big_move", "level": "WARN", "detail": "+12.0% vs SPY over 5 days"},
                         {"ticker": "ZZZ", "kind": "news_burst", "level": "INFO", "detail": "12 headlines in 3 days"}]
    assert H.send_email(big, "https://x/", today=today, smtp_cls=FakeSMTP) == "emailed 1 heads-ups"
    body = E_body(sent[0])
    assert "ZZZ" in sent[0]["Subject"] and "Watch only" in body and "-23.3%" in body
    assert "AAA" not in body and "headlines" not in body and H.last_emailed == [("ZZZ", "big_move")]
    assert H.send_email(big, today=today + pd.Timedelta(days=1), smtp_cls=FakeSMTP).startswith("nothing on your holdings")
    assert H.send_email(big, today=today + pd.Timedelta(days=6), smtp_cls=FakeSMTP).startswith("emailed")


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


def test_lookthrough_adds_fund_stocks_and_concentration():
    from src.n_dashboard import holdings as H
    h = pd.DataFrame({"ticker": ["NVDA", "QQQ", "XOM"], "value": [300.0, 600.0, 100.0], "is_fund": [False, True, False],
                      "sector": ["Information Technology", "Funds", "Energy"],
                      "sub_industry": ["Semiconductors", "Funds", "Integrated Oil & Gas"]})
    lt = {"QQQ": {"sectors": {"Information Technology": 0.5, "Communication Services": 0.5}, "top": {"NVDA": 0.1, "AAPL": 0.08}}}
    ex = H.exposures(h, lt, {"NVDA": "Semiconductors", "AAPL": "Technology Hardware"})
    nv = ex["by_name"].set_index("ticker").loc["NVDA"]
    assert nv["direct"] == 300 and abs(nv["via_funds"] - 60) < 1e-9 and abs(nv["weight_%"] - 36) < 1e-9
    it = ex["by_sector"].set_index("sector").loc["Information Technology"]
    assert it["direct"] == 300 and it["via_funds"] == 300 and abs(it["weight_%"] - 60) < 1e-9
    al = H.concentration_alerts(ex)
    assert [a["kind"] for a in al] == ["concentration"] and "Information Technology" in al[0]["detail"]
    assert H.concentration_alerts(ex, limit=70) == []
    # a balanced fund: 60% stocks, so only 60% of it lands in stock sectors
    lt["QQQ"]["equity"] = 0.6
    ex = H.exposures(h, lt, {})
    bs = ex["by_sector"].set_index("sector")
    assert abs(bs.loc["Information Technology", "via_funds"] - 180) < 1e-9 and abs(bs.loc[H.FUND_NON_EQUITY, "value"] - 240) < 1e-9
    assert abs(bs["value"].sum() - 1000) < 1e-9


def _ec_key():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    k = ec.generate_private_key(ec.SECP256R1())
    pem = k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL, serialization.NoEncryption())
    return k, pem


def test_coinbase_jwt_signature_verifies():
    import base64, json
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
    from src.n_dashboard import coinbase as C
    k, pem = _ec_key()
    tok = C.make_jwt("GET", "/api/v3/brokerage/portfolios", "organizations/o/apiKeys/k", pem, now=1000)
    h, c, s = tok.split(".")
    dec = lambda x: base64.urlsafe_b64decode(x + "=" * (-len(x) % 4))
    claims = json.loads(dec(c))
    assert json.loads(dec(h))["kid"] == "organizations/o/apiKeys/k" and claims["exp"] == 1120
    assert claims["uri"] == "GET api.coinbase.com/api/v3/brokerage/portfolios"
    raw = dec(s)
    sig = encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big"))
    k.public_key().verify(sig, f"{h}.{c}".encode(), ec.ECDSA(hashes.SHA256()))   # raises if wrong


class _Resp:
    def __init__(self, d, code=200): self._d, self.status_code = d, code
    def json(self): return self._d


def test_coinbase_fetch_sums_and_refuses_trade_keys(monkeypatch):
    from src.n_dashboard import coinbase as C
    monkeypatch.delenv("COINBASE_API_KEY_NAME", raising=False)
    assert C.fetch() == {}
    _, pem = _ec_key()
    monkeypatch.setenv("COINBASE_API_KEY_NAME", "organizations/o/apiKeys/k")
    monkeypatch.setenv("COINBASE_API_PRIVATE_KEY", pem.decode().replace("\n", "\\n"))
    perms = {"can_view": True, "can_trade": False, "can_transfer": False}
    seen = []

    def http(url, params=None, headers=None, timeout=None):
        seen.append(url)
        assert headers["Authorization"].startswith("Bearer ")
        if url.endswith("key_permissions"):
            return _Resp(perms)
        if url.endswith("/portfolios"):
            return _Resp({"portfolios": [{"uuid": "p1"}, {"uuid": "p2"}, {"uuid": "gone", "deleted": True}]})
        pos = [{"asset": "BTC", "total_balance_fiat": 800, "total_balance_crypto": 0.01, "cost_basis": {"value": "1000", "currency": "USD"},
                "unrealized_pnl": -200, "is_cash": False},
               {"asset": "USD", "total_balance_fiat": 5, "total_balance_crypto": 5, "is_cash": True}]
        return _Resp({"breakdown": {"spot_positions": pos}})
    c = C.fetch(http=http)
    assert c["total_value"] == 1610 and c["cost_basis"] == 2000 and c["unrealized_pnl"] == -400 and c["pnl_%"] == -20
    assert c["positions"][0]["asset"] == "BTC" and c["positions"][0]["amount"] == 0.02
    assert not any("gone" in u for u in seen) and all("GET" not in u for u in seen)
    perms["can_trade"] = True
    seen.clear()
    assert "View-only" in C.fetch(http=http)["error"] and len(seen) == 1   # stopped after the permission check


def _pipeline_def():
    """dashboard/pipeline.js is plain data assigned to window.SCRIP_PIPELINE; read it without a JS engine: park the
    strings, drop comments, quote the keys and trailing commas, then parse as JSON."""
    import json
    import re
    js = (backend.parent / "dashboard" / "pipeline.js").read_text(encoding="utf-8")
    body = js[js.index("window.SCRIP_PIPELINE = ") + len("window.SCRIP_PIPELINE = "):js.rstrip().rindex(";")]
    strings = []

    def keep(m):   # park string literals so the key quoting below never touches text inside them
        strings.append(m.group(0))
        return f'"@{len(strings) - 1}@"'

    body = re.sub(r'"(?:[^"\\]|\\.)*"', keep, body)
    body = re.sub(r"//[^\n]*", "", body)
    body = re.sub(r"([A-Za-z_][A-Za-z0-9_]*):", r'"\1":', body)
    body = re.sub(r",(\s*[}\]])", r"\1", body)
    body = re.sub(r'"@(\d+)@"', lambda m: strings[int(m.group(1))], body)
    return json.loads(body)


def test_pipeline_definition_matches_export_steps_and_code():
    """The Pipeline Explorer draws the system from dashboard/pipeline.js and lays last night's numbers on it by step
    number, so every step export.flow_section() reports needs a node there (else its light never shows). Every code
    path and doc heading it names must exist, so a rename can't leave a dead reference."""
    d = _pipeline_def()
    nodes = {n["id"]: n for n in d["nodes"]}
    assert len(nodes) == len(d["nodes"])
    assert {num for num, *_ in X.FLOW_STEPS} <= {n["step"] for n in d["nodes"]}
    stages = {s["id"] for s in d["stages"]}
    assert all(n["stage"] in stages and n["type"] in ("source", "processor", "storage", "gate", "output") for n in nodes.values())
    assert all(e[0] in nodes and e[1] in nodes and (len(e) < 4 or e[3] in ("data", "feedback")) for e in d["edges"])
    groups = {g["id"] for g in d["groups"]}
    assert all(n.get("group") in (None, *groups) for n in nodes.values())
    root = backend.parent
    missing = [c for n in nodes.values() for c in n.get("code", []) if not (root / c).exists()]
    assert not missing, missing
    arch = (root / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    heads = {line.lstrip("#").strip() for line in arch.splitlines() if line.startswith("#")}
    assert not [n["doc"] for n in nodes.values() if n.get("doc") and n["doc"] not in heads]
    # every component is connected to something
    linked = {e[0] for e in d["edges"]} | {e[1] for e in d["edges"]}
    assert set(nodes) <= linked


def test_every_pipeline_component_says_why_it_is_there():
    """Every component in dashboard/pipeline.js carries a plain-language note (the (i) on the map): what it is, why
    it's in the system, what it can and can't tell us, and an honest status from the shared word list. A new input
    can't land without saying why; notes stay short and free of quant jargon so a non-quant can read them."""
    import re
    d = _pipeline_def()
    words = d["statusWords"]
    assert words and all(isinstance(m, str) and m for m in words.values())
    jargon = re.compile(r"\bt[ -]?(stat|value)|\bt [<>=~-]*\d|\bOOS\b|out[- ]of[- ]sample|walk[- ]forward|\bbeta\b|\balpha\b"
                        r"|z[- ]?score|point[- ]in[- ]time|\bPIT\b|survivorship|\bregime\b|\bbps\b|\bstd\b|[pq][- ]value|cross[- ]validat|sharpe"
                        r"|\bOLS\b|regression|heteroskedastic|autocorrelat", re.I)
    problems = []
    for n in d["nodes"]:
        a = n.get("about")
        if not isinstance(a, dict):
            problems.append(f"{n['id']}: no about note")
            continue
        for k in ("what", "why", "tells", "cant"):
            v = a.get(k)
            if not isinstance(v, str) or not 10 <= len(v) <= 260:
                problems.append(f"{n['id']}.{k}: missing or not 10-260 characters")
        st = a.get("status")
        if not (isinstance(st, list) and len(st) == 2 and st[0] in words and isinstance(st[1], str) and 5 <= len(st[1]) <= 220):
            problems.append(f"{n['id']}.status: must be [one of {sorted(words)}, a sentence up to 220 characters]")
        text = " ".join(str(a.get(k, "")) for k in ("what", "why", "tells", "cant")) + " " + (st[1] if isinstance(st, list) and len(st) > 1 else "")
        hit = jargon.search(text)
        if hit:
            problems.append(f"{n['id']}: jargon in its note ({hit.group(0)!r}); say it in plain words")
    assert not problems, problems


def test_site_scripts_are_cache_busted():
    html = (backend.parent / "dashboard" / "index.html").read_text(encoding="utf-8")
    for f in ("app.js", "style.css", "pipeline.js", "explorer.js", "explorer.css"):
        assert f"{f}?v=dev" in html, f   # build_dashboard.py stamps these (cache-busting)
    build = (backend / "scripts" / "ci" / "build_dashboard.py").read_text(encoding="utf-8")
    assert all(f'"{f}"' in build for f in ("pipeline.js", "explorer.js", "explorer.css"))


def _png(color=(200, 30, 30, 255), size=(120, 60)):
    import io
    from PIL import Image
    im = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    im.paste(Image.new("RGBA", size, color), (40, 70))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def test_logos_ship_inside_summary_with_cache(tmp_path, monkeypatch):
    from src.n_dashboard import logos
    monkeypatch.setattr(paths, "data_dir", tmp_path)
    d = {"holdings": {"positions": [{"ticker": "AAA"}, {"ticker": "VOO"}, {"ticker": "FUNDX", "is_fund": True}, "junk"],
                      "by_name": [{"ticker": "AAA"}, {"ticker": "ZZZ"}]},
         "paper": {"decisions": [{"ticker": "WHT"}, {"ticker": "SPY"}]}, "hype": {"reddit": [{"ticker": "bad/../x"}]}}
    # holdings first, de-duplicated; funds/ETFs (known list or is_fund) keep the monogram; junk rows dropped
    assert logos.wanted(d) == ["AAA", "ZZZ", "WHT"]
    calls = []
    art = {"AAA": _png(), "WHT": _png((250, 250, 250, 255))}
    def fake(t):
        calls.append(t)
        return art.get(t)
    out = logos.logos_section(d, lookup=True, fetcher=fake)
    assert set(out) == {"AAA", "WHT"} and out["AAA"]["src"].startswith("data:image/webp;base64,")
    assert out["WHT"]["light"] is True and out["AAA"]["light"] is False
    assert calls == ["AAA", "ZZZ", "WHT"]
    cache = json.loads((tmp_path / "private" / "logos.json").read_text())
    assert cache["ZZZ"]["src"] is None   # a miss is remembered (retried after MISS_DAYS)
    calls.clear()
    assert logos.logos_section(d, lookup=True, fetcher=fake) == out and calls == []   # served from cache
    assert logos.logos_section(d, lookup=False) == out   # tests / offline: cache only, no network


def test_logos_never_become_public_files(tmp_path, monkeypatch):
    # tickers in file names would leak holdings from the public site: logos only ever live in the summary
    app = (backend.parent / "dashboard" / "app.js").read_text(encoding="utf-8")
    assert "DATA?.logos" in app and not re.search(r"https?://[^\"'`]*(logo|icon)", app, re.I)
    assert not (backend.parent / "dashboard" / "logos").exists()
    # only the nightly (which pushes the data, keeping the cache) fetches; the read-only rebuild and tests don't
    wf = backend.parent / ".github" / "workflows"
    assert 'RTSA_LOGOS: "1"' in (wf / "nightly.yml").read_text() and "RTSA_LOGOS" not in (wf / "dashboard.yml").read_text()
    assert "RTSA_LOGOS" not in (wf / "tests.yml").read_text()


def test_inside_views_are_wired_and_plain():
    """System > Pipeline > Look inside: each sub-map in pipeline.js `insides` must be a sound little map (known node
    types, edges between real nodes or framed groups, walk steps pointing at real nodes) with the same plain-language
    notes as the main map, and every main-map `inside` / `logo` must point at something that exists."""
    import re
    d = _pipeline_def()
    ins = d["insides"]
    main = {n["id"]: n for n in d["nodes"]}
    assert {n["inside"] for n in main.values() if n.get("inside")} <= set(ins)
    logos_js = (backend.parent / "dashboard" / "source-logos.js").read_text(encoding="utf-8")
    for n in main.values():
        if n.get("logo"):
            assert re.search(rf"\b{n['logo']}\s*:", logos_js), n["logo"]
        assert not (n.get("logo") and n.get("mono")), n["id"]
        assert len(n.get("mono") or "") <= 3
    jargon = re.compile(r"\bt[ -]?(stat|value)|\bOOS\b|out[- ]of[- ]sample|walk[- ]forward|\bbeta\b|z[- ]?score|\bPIT\b"
                        r"|survivorship|[pq][- ]value|sharpe|regression", re.I)
    for key, sub in ins.items():
        nodes = {n["id"]: n for n in sub["nodes"]}
        assert len(nodes) == len(sub["nodes"]), key
        stages = {s["id"] for s in sub["stages"]}
        groups = {g["id"] for g in sub.get("groups", [])}
        assert sub["parent"] in main and main[sub["parent"]].get("inside") == key
        for n in nodes.values():
            assert n["stage"] in stages and n["type"] in ("source", "feed", "processor", "storage", "gate", "output"), (key, n["id"])
            assert n.get("group") in (None, *groups), (key, n["id"])
            a = n.get("about") or {}
            assert isinstance(a.get("what"), str) and 10 <= len(a["what"]) <= 260, (key, n["id"])
            assert not jargon.search(" ".join(str(v) for v in a.values())), (key, n["id"])
        ends = set(nodes) | {f"group:{g}" for g in groups}
        assert all(e[0] in ends and e[1] in ends for e in sub["edges"]), key
        linked = {e[0] for e in sub["edges"]} | {e[1] for e in sub["edges"]}
        grouped = {n["id"] for n in nodes.values() if n.get("group") and f"group:{n['group']}" in linked}
        benched = {n["id"] for n in nodes.values() if (n.get("about") or {}).get("status", [""])[0] == "benched"}
        assert set(nodes) <= linked | grouped | benched, (key, set(nodes) - linked - grouped - benched)
        for step in sub.get("walk", []):
            ids = step.get("nodes") or [step["node"]]
            assert all(i == "$sub" or i in nodes for i in ids), (key, step["key"])
        for row in sub.get("then", []):
            assert len(row) == 3 and all(isinstance(x, str) and x for x in row)


def test_inside_trace_reads_a_post_without_models_or_handles(monkeypatch):
    """The 'walk through a post' trace runs the real reading code on a post; with no ticker lists or models on disk it
    falls back to the light reader and says so, and the section never carries an author."""
    import pandas as pd
    from src.n_dashboard import inside as I, sources as S
    # no disk: archive reads return nothing, and the report's cutoff is fixed
    monkeypatch.setattr(S, "_read_archive", lambda kind, days, cols: pd.DataFrame(columns=cols))
    monkeypatch.setattr(S, "_CUTOFF", pd.Timestamp("2026-12-10 23:00", tz="UTC"))
    row = {"id": "t3_abc", "sub": "wallstreetbets", "created": pd.Timestamp("2026-12-10 15:00", tz="UTC"),
           "title": "YOLO $NVDA calls to the moon", "text": "Diamond hands, not financial advice. IMO it rips.",
           "flair": "YOLO", "score": 900, "comments": 300, "permalink": "/r/wallstreetbets/comments/abc/x/",
           "author": "someone"}
    t = I.trace_post(row, proc=None, scores={}, sentiment={})
    assert t["tickers"]["method"] == "light" and "NVDA" in t["tickers"]["kept"]
    assert t["slang"]["intensity"] and t["slang"]["intensity"] > 0
    assert {r["judge"] for r in t["readers"]} >= {"hype_rules", "meme"}
    assert all(r["state"] in ("stored", "recomputed", "not read yet") for r in t["readers"])
    assert "someone" not in repr(t) and "author" not in t
    assert t["tickers"]["nightly"] is None and t["tickers"]["scope"] == "title and body"
    t2 = I.trace_post(row, proc=None, scores={}, sentiment={"abc": {"NVDA": 0.4, "AMD": None}})
    assert t2["tickers"]["nightly"] == ["AMD", "NVDA"]          # the nightly also read comments: shown as-is
    assert t2["old_sentiment"]["per_ticker"] == {"NVDA": 0.4}
    js = (backend.parent / "dashboard" / "inside.js").read_text(encoding="utf-8")
    assert "news_" in js and "nightly" in js                    # news-only nlp numbers never count as Reddit
    posts = pd.DataFrame([row])
    out = I.trace_examples(posts, use_processor=False, scores={}, sentiment={})
    assert out and out[0]["label"] and "someone" not in repr(out)
    rec = I.recent_posts(posts.assign(tickers=[["NVDA"]]))
    assert "someone" not in repr(rec) and rec["wallstreetbets"][0]["tickers"] == ["NVDA"]
    late = dict(row, id="t3_late", created=pd.Timestamp("2026-12-11 14:00", tz="UTC"), title="Morning $AMD post")
    both = pd.DataFrame([row, late]).assign(tickers=[["NVDA"], ["AMD"]])
    iso = both.assign(created=["2026-12-10T15:00:00+00:00", "2026-12-11T09:00:00-05:00"])   # strings, mixed zones
    assert [p["title"] for p in I.recent_posts(iso)["wallstreetbets"]] == [row["title"]]
    assert [t["id"] for t in I.trace_examples(iso, use_processor=False, scores={}, sentiment={})] == ["t3_abc"]
    # handles and emails written inside the text never leave the snapshot
    leak = dict(row, title="$NVDA thanks u/DeepValue_99", text="via @alice.bsky.social, ask /u/someone_else or me@mail.com")
    lt = I.trace_post(leak, proc=None, scores={}, sentiment={})
    shown = repr(lt) + repr(I.recent_posts(pd.DataFrame([leak])))
    assert not any(h in shown for h in ("DeepValue_99", "alice", "someone_else", "me@mail.com")), shown
    assert "u/[user]" in lt["title"] and "@[user]" in lt["body"]
    for t in ("see reddit.com/user/Hidden_One", "https://www.reddit.com/u/Hidden_One/", "/user/Hidden_One"):
        assert "Hidden_One" not in I.redact(t), t
    assert I.redact("menu/today and $NVDA") == "menu/today and $NVDA"
    assert I._url("/r/stocks/comments/abc123/some_title/") == "https://www.reddit.com/r/stocks/comments/abc123/some_title/"
    for bad in ("/user/Hidden_One/comments/abc/", "/r/stocks/comments/abc123/x/?u=me", "/r/stocks/about", "https://evil.example/r/x"):
        assert I._url(bad) is None, bad
    odd = pd.DataFrame([dict(row, score="n/a", comments=None), dict(row, id="t3_b2", score="12", comments="3")])
    assert [p["score"] for p in I.recent_posts(odd.assign(tickers=[[], []]))["wallstreetbets"]] in ([0, 12], [12, 0])
    assert I.trace_examples(odd, use_processor=False, scores={}, sentiment={})
    assert [p["title"] for p in I.recent_posts(both)["wallstreetbets"]] == [row["title"]]   # after the 6 PM cutoff: out
    assert all(t["id"] != "t3_late" for t in I.trace_examples(both, use_processor=False, scores={}, sentiment={}))
    empty = I.build(pd.DataFrame(), pd.DataFrame())
    assert empty["display_only"] and empty["trace"] == [] and empty["reddit_posts"] == {}


def test_inside_scripts_are_loaded_and_cache_busted():
    html = (backend.parent / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert "source-logos.js?v=dev" in html and "inside.js?v=dev" in html
    assert html.index("pipeline.js?v=dev") < html.index("source-logos.js?v=dev")
    assert html.index("explorer.js?v=dev") < html.index("inside.js?v=dev") < html.index("app.js?v=dev")
    build = (backend / "scripts" / "ci" / "build_dashboard.py").read_text(encoding="utf-8")
    assert '"source-logos.js"' in build and '"inside.js"' in build
    logos = (backend.parent / "dashboard" / "source-logos.js").read_text(encoding="utf-8")
    code = "\n".join(l for l in logos.splitlines() if not l.lstrip().startswith("//"))
    assert "http" not in code and "url(" not in code    # marks are inline paths, never fetched


def test_inside_score_lookup_reads_in_chunks(tmp_path, monkeypatch):
    """Score and post-ticker files only grow: lookups read them in chunks and keep just the wanted rows."""
    import pandas as pd
    from src.n_dashboard import inside as I
    p = tmp_path / "scores.csv.gz"
    pd.DataFrame({"text_id": [f"reddit:{i}" for i in range(50)], "tone": 0.1, "hype": 0.2}).to_csv(p, index=False)
    monkeypatch.setattr(I, "CHUNK", 7)
    d = I._lookup(p, ["text_id", "tone", "hype"], "text_id", {"reddit:3", "reddit:44", "reddit:999"})
    assert sorted(d["text_id"]) == ["reddit:3", "reddit:44"]
    assert I._lookup(p, ["text_id", "tone", "hype"], "text_id", {"nope"}).empty
