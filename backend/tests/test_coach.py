"""Holdings coach (src/n_dashboard/coach.py): synthetic numbers only, no network."""
import numpy as np
import pytest
import pandas as pd

from src.i_pipeline import paths
from src.n_dashboard import coach as C


@pytest.fixture(autouse=True)
def _no_local_snapshots(monkeypatch):
    monkeypatch.setattr(C, "_iv", lambda tickers: {})   # never read real option snapshots in a test


def _series(start=100.0, drift=0.0, n=300, vol=0.01, seed=0, tail=None):
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, vol, n)
    if tail is not None:
        r[-len(tail):] = tail
    return pd.Series(start * np.exp(np.cumsum(r)), index=pd.bdate_range(end="2026-12-11", periods=n))


def _section(weights, sectors, alerts=(), total=10_000.0):
    pos = [{"ticker": t, "value": total * w / 100, "weight_%": w, "gain_%": 20.0, "is_fund": t.startswith("F"),
            "sector": sectors[t], "taxable_%": 100.0} for t, w in weights.items()]
    by = {}
    for p in pos:
        by[p["sector"]] = by.get(p["sector"], 0) + p["weight_%"]
    return {"total_value": total, "positions": pos, "alerts": list(alerts),
            "by_sector": [{"sector": k, "weight_%": v} for k, v in sorted(by.items(), key=lambda x: -x[1])]}


def test_trim_price_hits_the_cap_exactly():
    p = C.trim_price(100.0, 1000.0, 10_000.0, 20.0)
    k = p / 100
    assert abs(1000 * k / (9000 + 1000 * k) - 0.20) < 1e-12
    assert np.isnan(C.trim_price(100.0, 0.0, 10_000.0, 20.0))


def test_levels_review_line_is_below_recent_high():
    lv = C.levels(_series())
    assert lv["review_below"] < lv["high_3m"] and lv["month_move_%"] > 0 and lv["ma200"] > 0
    assert C.levels(_series(n=30)) == {}   # too little history: no levels, never a made-up number


def test_build_turns_flags_into_options_with_a_default(monkeypatch):
    hist = {"NVDA": _series(seed=1, tail=[0.03] * 5), "MU": _series(seed=2, tail=[-0.04] * 5), "XOM": _series(seed=3)}
    monkeypatch.setattr(C, "price_history", lambda t, lookup=False: {k: v for k, v in hist.items() if k in t})
    sec = _section({"NVDA": 35.0, "MU": 25.0, "XOM": 10.0, "FUND": 30.0},
                   {"NVDA": "Information Technology", "MU": "Information Technology", "XOM": "Energy", "FUND": "Funds"},
                   alerts=[{"ticker": "NVDA", "kind": "big_move", "level": "WARN", "detail": "+13.0% vs SPY over 5 days"},
                           {"ticker": "MU", "kind": "big_move", "level": "WARN", "detail": "-14.0% vs SPY over 5 days"},
                           {"ticker": "XOM", "kind": "earnings_soon", "level": "INFO", "detail": "reports Thu Dec 17"}])
    out = C.build(sec, lookup=False, lookthrough={"FUND": {"sectors": {"Information Technology": 0.1, "Energy": 0.9}}})
    items = {i["id"]: i for i in out["items"]}
    conc = items["conc:Information Technology"]
    assert conc["priority"] == 1 and "60%" in conc["title"]
    assert sum(o["default"] for o in conc["options"]) == 1 and any(o["label"] == "Do nothing" for o in conc["options"])
    assert "FUND" in " ".join(o["what"] for o in conc["options"])   # new money pointed at a fund he already holds
    up = items["move:NVDA"]
    assert up["default"] == "Trim back to target" and "above your one-name line" in up["means"]   # 35% > 20% cap
    down = items["move:MU"]
    assert any(o["label"] == "Do nothing" for o in down["options"]) and sum(o["default"] for o in down["options"]) == 1
    assert items["earn:XOM"]["default"] == "Hold through it"
    for i in out["items"]:
        assert i["nothing_ok"] is not None and i["means"] and i["default_why"]
    plan = {p["ticker"]: p for p in out["plan"]}
    assert plan["NVDA"]["status"] == "at trim line" and np.isnan(plan["NVDA"].get("add_below") or np.nan)
    assert plan["XOM"]["add_below"] > 0 and plan["XOM"]["trim_above"] > plan["XOM"]["price"]
    qs = {a["q"] for a in out["answers"]}
    assert {"Should I trim NVDA?", "What if MU drops 20%?", "Am I too concentrated?", "Do I need to do anything today?"} <= qs
    assert "FUND" not in plan   # funds get no price plan


def test_concentration_points_new_money_at_a_fund_light_in_that_sector(monkeypatch):
    monkeypatch.setattr(C, "price_history", lambda t, lookup=False: {})
    sec = _section({"XOM": 50.0, "FENERGY": 25.0, "FBROAD": 25.0}, {"XOM": "Energy", "FENERGY": "Funds", "FBROAD": "Funds"})
    lt = {"FENERGY": {"sectors": {"Energy": 1.0}}, "FBROAD": {"sectors": {"Energy": 0.1, "Health Care": 0.9}}}
    out = C.build(sec, lookup=False, lookthrough=lt)
    conc = next(i for i in out["items"] if i["kind"] == "concentration")
    move = next(o for o in conc["options"] if o["label"] == "Point new money elsewhere")
    assert "FBROAD" in move["what"] and "FENERGY" not in move["what"]
    # 50% Energy of $10,000; into a fund with 10% Energy: (5000 + .1N) / (10000 + N) = .4 -> N = 1000 / .3
    assert "$3,333" in move["what"]


def test_no_price_history_keeps_the_coach(monkeypatch):
    monkeypatch.setattr(C, "price_history", lambda t, lookup=False: {})
    sec = _section({"AAA": 30.0, "FUND": 70.0}, {"AAA": "Energy", "FUND": "Funds"},
                   alerts=[{"ticker": "AAA", "kind": "big_move", "level": "WARN", "detail": "-12.0% vs SPY over 5 days"}])
    out = C.build(sec, lookup=False)
    assert out["no_prices"] == ["AAA"] and out["plan"][0]["status"] == "no price history"
    assert "not necessarily a loss" in next(i for i in out["items"] if i["kind"] == "big_move")["means"]


def test_one_valuation_basis_trim_anchored_to_the_export_price(monkeypatch):
    monkeypatch.setattr(C, "price_history", lambda t, lookup=False: {"AAA": _series(start=220.0, vol=0.0001)})
    sec = _section({"AAA": 10.0, "FUND": 90.0}, {"AAA": "Energy", "FUND": "Funds"})
    sec["positions"][0]["export_price"] = 100.0   # export: $1,000 at $100 in a $10,000 account; tonight ~$220
    p = C.build(sec)["plan"][0]
    assert p["weight_export_%"] == 10.0                            # the export's weight, like the look-through
    assert abs(p["value"] - 10 * p["price"]) < 0.01               # this stock moved to tonight's close, the rest as exported
    assert abs(p["trim_above"] - 225.0) < 0.01                    # 20% at $225, solved from the export's price
    assert p["status"] == "near trim line" and p["weight_%"] < 20  # tonight's ~$220 is within 3% of it


def test_price_past_trim_line_agrees_everywhere(monkeypatch):
    monkeypatch.setattr(C, "price_history", lambda t, lookup=False: {"AAA": _series(start=240.0, vol=0.0001)})
    sec = _section({"AAA": 10.0, "FUND": 90.0}, {"AAA": "Energy", "FUND": "Funds"})
    sec["positions"][0]["export_price"] = 100.0
    out = C.build(sec)
    p = out["plan"][0]
    assert p["status"] == "at trim line" and p["weight_%"] > 20 and p["trim_above"] is None
    ans = next(a["a"] for a in out["answers"] if a["q"] == "Should I trim AAA?")
    assert ans.startswith("By your plan, yes")
    assert next(i for i in out["items"] if i["ticker"] == "AAA")["default"] == "Trim to target"


def test_spike_and_big_move_both_show_and_blank_news_is_safe(monkeypatch):
    monkeypatch.setattr(C, "price_history", lambda t, lookup=False: {"AAA": _series()})
    sec = _section({"AAA": 10.0, "FUND": 90.0}, {"AAA": "Energy", "FUND": "Funds"},
                   alerts=[{"ticker": "AAA", "kind": "big_move", "level": "WARN", "detail": "+12.0% vs SPY over 5 days"},
                           {"ticker": "AAA", "kind": "reddit_spike", "level": "WARN", "detail": "300 Reddit mentions today"},
                           {"ticker": "AAA", "kind": "news_burst", "level": "INFO", "detail": "   "}])
    days = pd.date_range("2026-11-01", "2026-12-08")
    rd = pd.DataFrame({"date": days, "ticker": "AAA", "mention_count": [1] * (len(days) - 7) + [9] * 7})
    kinds = {i["kind"] for i in C.build(sec, rd)["items"]}
    assert {"big_move", "reddit_spike"} <= kinds and "crowd_building" not in kinds   # loud tonight is not "building"


def test_missing_prices_never_claim_levels(monkeypatch):
    monkeypatch.setattr(C, "price_history", lambda t, lookup=False: {})
    sec = _section({"AAA": 10.0, "FUND": 90.0}, {"AAA": "Energy", "FUND": "Funds"},
                   alerts=[{"ticker": "AAA", "kind": "big_move", "level": "WARN", "detail": "-12.0% vs SPY over 5 days"},
                           {"ticker": "AAA", "kind": "news_burst", "level": "INFO", "detail": "9 headlines in 3 days"}])
    out = C.build(sec)
    mv = next(i for i in out["items"] if i["kind"] == "big_move")
    assert "no review line" in mv["means"] and "–" not in mv["plan"] and "No price history" in mv["plan"]
    assert "inside their plan levels" not in out["note"] and "No price history here for AAA" in out["note"]
    days = pd.date_range("2026-11-01", "2026-12-08")
    rd = pd.DataFrame({"date": [d.date().isoformat() for d in days], "ticker": "AAA", "mention_count": [1] * (len(days) - 7) + [6] * 7})
    out = C.build(sec, rd)
    for it in out["items"]:
        assert all("$–" not in o["what"] and "at –" not in o["what"] for o in it["options"])


def test_tax_account_names():
    from src.n_dashboard.holdings import TAX_FREE_RE
    assert TAX_FREE_RE.search("ROTH IRA") and TAX_FREE_RE.search("401(K) PLAN") and TAX_FREE_RE.search("TRADITIONAL IRA")
    assert not TAX_FREE_RE.search("INDIVIDUAL") and not TAX_FREE_RE.search("SPIRAL JOINT") and not TAX_FREE_RE.search("SEPTEMBER FUND")


def test_round3_level_card_next_to_big_move_and_dollars(monkeypatch):
    monkeypatch.setattr(C, "price_history", lambda t, lookup=False: {"AAA": _series(start=240.0, vol=0.0001)})
    sec = _section({"AAA": 10.0, "FUND": 90.0}, {"AAA": "Energy", "FUND": "Funds"},
                   alerts=[{"ticker": "AAA", "kind": "big_move", "level": "WARN", "detail": "+12.0% vs SPY over 5 days"}])
    sec["positions"][0]["export_price"] = 100.0
    out = C.build(sec)
    kinds = [i["kind"] for i in out["items"] if i["ticker"] == "AAA"]
    assert "big_move" in kinds and "level" in kinds
    for i in out["items"]:
        assert "$" in i["means"] and i["nothing_ok"]
    p = out["plan"][0]
    drop = next(a["a"] for a in out["answers"] if a["q"] == "What if AAA drops 20%?")
    assert f"{100 * 0.2 * p['value'] / p['account_now']:.1f}%" in drop


def test_price_file_error_is_reported_not_fatal(tmp_path, monkeypatch):
    bad = tmp_path / "prices.csv"
    bad.write_text("nonsense\n1,2\n")
    monkeypatch.setattr(paths, "prices_path", bad)
    assert C.price_history(["AAA"]) == {}
    assert C.PRICE_ERROR
    out = C.build(_section({"AAA": 10.0, "FUND": 90.0}, {"AAA": "Energy", "FUND": "Funds"}))
    assert out["price_error"] and out["no_prices"] == ["AAA"]


def test_account_name_number_header():
    from src.n_dashboard import holdings as H
    csv = "Account Name/Number,Symbol,Description,Quantity,Last Price,Current Value,Cost Basis Total\nROTH IRA,AAA,A CO,1,$10,$10.00,$5.00\n"
    h = H.parse_fidelity(csv)
    assert h.loc[0, "taxable_%"] == 0 and h.loc[0, "export_price"] == 10


def test_every_card_says_what_to_do_and_the_email_carries_it(monkeypatch):
    from src.n_dashboard import holdings as H
    monkeypatch.setattr(C, "price_history", lambda t, lookup=False: {"ALAB": _series(seed=4, tail=[0.05] * 5)})
    al = [{"ticker": "ALAB", "kind": "big_move", "level": "WARN", "detail": "+25.2% vs SPY over 5 days"}]
    co = C.build(_section({"ALAB": 4.0, "FUND": 96.0}, {"ALAB": "Information Technology", "FUND": "Funds"}, alerts=al))
    card = next(i for i in co["items"] if i["kind"] == "big_move")
    assert "of your account. Do: " in card["do"] and "$" in card["do"]
    assert co["today"].startswith("ALAB jumped")
    m = H.email_model(pd.DataFrame(al), "https://x/", pd.Timestamp("2026-12-19"), coach=co)
    row = m["sections"][0]["rows"][0]
    assert "Do: " in row["note"] and "Today: ALAB" in m["lead"]
    calm = C.build(_section({"AAA": 5.0, "FUND": 95.0}, {"AAA": "Energy", "FUND": "Funds"}))
    assert calm["today"].startswith("No action needed today") or any(i["tone"] == "warn" for i in calm["items"])


def test_email_matches_concentration_advice_to_its_own_sector():
    from src.n_dashboard import holdings as H
    co = {"items": [{"id": "conc:Energy", "kind": "concentration", "ticker": "ACCOUNT", "do": "Do: trim Energy."},
                    {"id": "conc:Information Technology", "kind": "concentration", "ticker": "ACCOUNT", "do": "Do: trim IT."}],
          "today": "x"}
    al = pd.DataFrame([
        {"ticker": "ACCOUNT", "kind": "concentration", "level": "WARN",
         "detail": "sector Information Technology is 58% of the account (funds looked through), above 40%"},
        {"ticker": "ACCOUNT", "kind": "concentration", "level": "WARN",
         "detail": "theme Semiconductors is 30% of the account (funds looked through), above 25%"}])
    rows = H.email_model(al, "https://x/", pd.Timestamp("2026-12-19"), coach=co)["sections"][0]["rows"]
    it, semi = (next(r for r in rows if r["key"] == k) for k in ("Information Technology", "Semiconductors"))
    assert "Do: trim IT." in it["note"] and "Energy" not in it["note"]
    assert "Do:" not in semi["note"]
