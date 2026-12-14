"""Holdings coach (src/n_dashboard/coach.py): synthetic numbers only, no network."""
import numpy as np
import pandas as pd

from src.i_pipeline import paths
from src.n_dashboard import coach as C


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
    monkeypatch.setattr(C, "price_history", lambda t, lookup=True: {k: v for k, v in hist.items() if k in t})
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
    monkeypatch.setattr(C, "price_history", lambda t, lookup=True: {})
    sec = _section({"XOM": 50.0, "FENERGY": 25.0, "FBROAD": 25.0}, {"XOM": "Energy", "FENERGY": "Funds", "FBROAD": "Funds"})
    lt = {"FENERGY": {"sectors": {"Energy": 1.0}}, "FBROAD": {"sectors": {"Energy": 0.1, "Health Care": 0.9}}}
    out = C.build(sec, lookup=False, lookthrough=lt)
    conc = next(i for i in out["items"] if i["kind"] == "concentration")
    move = next(o for o in conc["options"] if o["label"] == "Point new money elsewhere")
    assert "FBROAD" in move["what"] and "FENERGY" not in move["what"]
    # 50% Energy of $10,000; into a fund with 10% Energy: (5000 + .1N) / (10000 + N) = .4 -> N = 1000 / .3
    assert "$3,333" in move["what"]


def test_no_price_history_keeps_the_coach(monkeypatch):
    monkeypatch.setattr(C, "price_history", lambda t, lookup=True: {})
    sec = _section({"AAA": 30.0, "FUND": 70.0}, {"AAA": "Energy", "FUND": "Funds"},
                   alerts=[{"ticker": "AAA", "kind": "big_move", "level": "WARN", "detail": "-12.0% vs SPY over 5 days"}])
    out = C.build(sec, lookup=False)
    assert out["no_prices"] == ["AAA"] and out["plan"][0]["status"] == "no price history"
    assert "not necessarily a loss" in next(i for i in out["items"] if i["kind"] == "big_move")["means"]


def test_positions_marked_to_tonights_close(monkeypatch):
    monkeypatch.setattr(C, "price_history", lambda t, lookup=True: {"AAA": _series(start=200.0, vol=0.0001)})
    sec = _section({"AAA": 10.0, "FUND": 90.0}, {"AAA": "Energy", "FUND": "Funds"})
    sec["positions"][0]["quantity"] = 10.0   # export said $1,000 at $100; tonight it's ~$200 a share
    p = C.build(sec, lookup=False)["plan"][0]
    assert abs(p["value"] - 10 * p["price"]) < 0.01 and abs(p["weight_%"] - 100 * p["value"] / (p["value"] + 9000)) < 0.01
    assert abs(C.trim_price(p["price"], p["value"], p["value"] + 9000, 20.0) - p["trim_above"]) < 0.01


def test_calm_day_says_do_nothing(monkeypatch):
    monkeypatch.setattr(C, "price_history", lambda t, lookup=True: {k: _series(seed=i, vol=0.002) for i, k in enumerate(t)})
    sec = _section({"AAA": 10.0, "BBB": 10.0, "FUND": 80.0}, {"AAA": "Energy", "BBB": "Health Care", "FUND": "Funds"})
    out = C.build(sec, lookup=False)
    assert all(i["kind"] in ("level",) for i in out["items"])
    if not out["items"]:
        assert out["note"].startswith("Nothing needs a decision today")


def test_crowd_building_before_a_spike():
    days = pd.date_range("2026-11-01", "2026-12-08")
    rd = pd.DataFrame({"date": days, "ticker": "AAA", "mention_count": [1] * (len(days) - 7) + [5] * 7})
    rd = pd.concat([rd, rd.assign(ticker="BBB", mention_count=2)])
    got = C.crowd_building(rd, ["AAA", "BBB"])
    assert list(got) == ["AAA"] and "5.0 Reddit mentions a day" in got["AAA"]


def test_coach_rides_inside_the_encrypted_holdings_section(tmp_path, monkeypatch):
    from tests.test_dashboard import FIDELITY, _setup
    from src.n_dashboard import export as X
    _setup(tmp_path, monkeypatch)
    monkeypatch.setenv("HOLDINGS_CSV", FIDELITY)
    monkeypatch.setenv("RTSA_HOLDINGS_LOOKUP", "0")
    d = X.build()
    co = d["holdings"]["coach"]
    assert "error" not in co and co["note"] and {p["ticker"] for p in co["plan"]} == {"AAA", "ZZZ"}
    pos = {p["ticker"]: p for p in d["holdings"]["positions"]}
    assert abs(pos["AAA"]["taxable_%"] - 100 * 100 / 150) < 1e-3 and pos["ZZZ"]["taxable_%"] == 0   # Roth IRA share
    assert "ROTH" not in X.to_json(d) and "X123" not in X.to_json(d)
