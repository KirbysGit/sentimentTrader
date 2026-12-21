"""Exit and risk rules (option B live, A / B / C shadow books). Synthetic prices only, no network."""
import numpy as np
import pandas as pd
import pytest

from src.h_trade import paper_trader as PT
from src.h_trade import risk as R
from src.h_trade import shadow as S
from src.h_trade.config import risk_variants
from src.i_pipeline import paths

A, B, C = risk_variants["A"], risk_variants["B"], risk_variants["C"]


def stats(**rows):
    """stats(AAA=(close, avg_move, dollar_volume, max_jump), ...)"""
    if not rows:
        return pd.DataFrame(columns=["close", "avg_move", "dollar_volume", "max_jump", "date"])
    return pd.DataFrame({t: {"close": r[0], "avg_move": r[1], "dollar_volume": r[2], "max_jump": r[3], "date": "2026-12-03"}
                         for t, r in rows.items()}).T.astype({"close": float, "avg_move": float, "dollar_volume": float, "max_jump": float})


def picks(*rows):
    return pd.DataFrame([{"ticker": t, "rank": i + 1, "sleeve": s} for i, (t, s) in enumerate(rows)])


# ---------------------------------------------------------------- screen

def test_discovery_filters_and_core_passes():
    st = stats(CORE=(3.0, 0.02, 1e5, 0.5), PENNY=(2.0, 0.05, 5e6, 0.05), THIN=(8.0, 0.03, 5e5, 0.05),
               SPIKE=(9.0, 0.04, 9e6, 0.40), TINY=(9.0, 0.03, 9e6, 0.05), OK=(12.0, 0.03, 9e6, 0.05))
    p = picks(("CORE", "core"), ("PENNY", "discovery"), ("THIN", "discovery"), ("SPIKE", "discovery"),
              ("TINY", "discovery"), ("OK", "discovery"))
    kept, dropped = R.screen(p, st, B, caps={"TINY": 1e8, "OK": 5e8})
    assert list(kept["ticker"]) == ["CORE", "OK"]
    why = dict(dropped)
    assert "floor" in why["PENNY"] and "a day" in why["THIN"] and "jumped" in why["SPIKE"] and "market cap" in why["TINY"]
    kept_a, _ = R.screen(p, st, A, caps={"TINY": 1e8})  # A has no spike or market-cap filter
    assert set(kept_a["ticker"]) == {"CORE", "SPIKE", "TINY", "OK"}


def test_cooldown_blocks_rebuy_until_date():
    p = picks(("AAA", "core"))
    kept, dropped = R.screen(p, stats(AAA=(10, .02, 1e9, .01)), B, cooldown={"AAA": "2026-12-10"}, today="2026-12-04")
    assert kept.empty and "sitting out" in dropped[0][1]
    kept, _ = R.screen(p, stats(AAA=(10, .02, 1e9, .01)), B, cooldown={"AAA": "2026-12-10"}, today="2026-12-11")
    assert list(kept["ticker"]) == ["AAA"]


# ---------------------------------------------------------------- sizing

def test_caps_and_leftover_to_spy():
    p = picks(*[(f"C{i}", "core") for i in range(3)], *[(f"D{i}", "discovery") for i in range(8)])
    st = stats(**{f"C{i}": (50, 0.02, 1e9, .01) for i in range(3)}, **{f"D{i}": (10, 0.04, 1e7, .01) for i in range(8)})
    t = R.size_targets(p, st, A, book=1000, invest=980)
    disc = sum(v for k, v in t.items() if k.startswith("D"))
    assert disc == pytest.approx(200) and max(v for k, v in t.items() if k.startswith("D")) <= 40 + 1e-9
    assert all(t[f"C{i}"] == pytest.approx(100) for i in range(3))
    assert t["SPY"] == pytest.approx(980 - 200 - 300)


def test_inverse_vol_gives_volatile_names_less_with_a_floor():
    p = picks(*[(f"C{i}", "core") for i in range(10)])
    moves = [0.01] * 9 + [0.10]
    st = stats(**{f"C{i}": (50, m, 1e9, .01) for i, m in enumerate(moves)})
    t = R.size_targets(p, st, B, book=1000, invest=980)
    assert t["C9"] == pytest.approx(30)          # floored at 3%
    assert t["C0"] == pytest.approx(100)         # capped at 10%
    assert sum(t.values()) == pytest.approx(980)


def test_no_picks_means_spy():
    assert R.size_targets(picks(), stats(), B, 1000, 980) == {"SPY": 980}


# ---------------------------------------------------------------- exits

def test_discovery_stop_is_wide_and_core_is_not_stopped_under_b():
    st = stats(D=(7.0, 0.02, 1e7, .01), W=(6.0, 0.12, 1e7, .01), K=(50, .02, 1e9, .01))
    h = {"D": {"entry": 10, "price": 7.0, "sleeve": "discovery"},   # -30% -> stop
         "W": {"entry": 10, "price": 6.0, "sleeve": "discovery"},   # -40% but 3 x 12% = 36% -> stop too
         "K": {"entry": 100, "price": 50, "sleeve": "core"}}        # core: B never stops
    ex = R.daily_exits(h, st, B, "2026-12-03")
    assert set(ex) == {"D", "W"}
    h["W"]["price"] = 6.7  # -33%, inside the 36% volatility band
    assert "W" not in R.daily_exits(h, st, B, "2026-12-03")


def test_c_stops_trailing_and_take_profit():
    st = stats()
    h = {"S": {"entry": 100, "price": 91, "sleeve": "core"},              # -9% -> stop
         "T": {"entry": 100, "high": 130, "price": 113, "sleeve": "core"},  # -13% from best -> trailing
         "P": {"entry": 100, "high": 121, "price": 121, "sleeve": "core"}}  # +21% -> sell half
    ex = R.daily_exits(h, st, C, "2026-12-03")
    assert ex["S"][0] == 1.0 and "stop-loss" in ex["S"][1]
    assert ex["T"][0] == 1.0 and "trailing" in ex["T"][1]
    assert ex["P"][0] == 0.5
    assert R.daily_exits(h, st, A, "2026-12-03") == {}


def test_discovery_sold_before_earnings():
    cal = pd.DataFrame({"ticker": ["D", "K"], "report_date": ["2026-12-04", "2026-12-04"]})
    h = {"D": {"entry": 10, "price": 10, "sleeve": "discovery"}, "K": {"entry": 10, "price": 10, "sleeve": "core"}}
    ex = R.daily_exits(h, stats(), B, "2026-12-03", cal)
    assert list(ex) == ["D"] and "earnings" in ex["D"][1]


def test_max_hold():
    h = {"OLD": {"date": "2026-11-01"}, "NEW": {"date": "2026-11-28"}, "SPY": {"date": "2026-01-01"}}
    assert list(R.aged_out(h, B, "2026-12-03")) == ["OLD"]
    assert R.aged_out(h, A, "2026-12-03") == {}


def test_drawdown_brake_trips_and_expires():
    st = {}
    assert R.update_brake(st, 0.05, 0.0, B, "2026-12-01") == (False, "")
    on, why = R.update_brake(st, -0.06, 0.0, B, "2026-12-02")  # 0.94/1.05 = -10.5% from best
    assert on and "until 2026-12-30" in why
    assert R.update_brake(st, 0.0, 0.0, B, "2026-12-15")[0]
    assert not R.update_brake(st, 0.0, 0.0, B, "2026-12-30")[0]
    assert R.update_brake({}, -0.5, 0.0, A, "2026-12-02") == (False, "")


# ---------------------------------------------------------------- live paper book

@pytest.fixture
def tmp_trading(tmp_path, monkeypatch):
    for name, fn in (("trading_dir", ""), ("kill_switch_path", "KILL_SWITCH"), ("decisions_log", "d.csv"),
                     ("runs_log", "r.csv"), ("equity_log", "e.csv"), ("state_path", "state.json")):
        monkeypatch.setattr(PT, name, tmp_path / fn if fn else tmp_path)
    monkeypatch.setattr(paths, "trading_dir", tmp_path)
    monkeypatch.setattr(paths, "prices_path", tmp_path / "prices.csv")
    monkeypatch.setattr(paths, "signals_dir", tmp_path / "signals")
    monkeypatch.setattr(paths, "earnings_calendar_dir", tmp_path / "cal")
    return tmp_path


class Client:
    def __init__(self, positions, equity=100_000.0):
        self.p, self.equity = positions, equity
        self.orders, self.closed = [], []

    def account(self):
        return {"status": "ACTIVE", "equity": str(self.equity), "last_equity": str(self.equity)}

    def positions(self):
        return [{"symbol": s, "side": "long", "qty": "1", "market_value": str(mv), "avg_entry_price": str(e),
                 "current_price": str(px)} for s, (mv, e, px) in self.p.items()]

    def open_orders(self):
        return []

    def asset(self, sym):
        return {"tradable": True, "fractionable": True}

    def submit_market_order(self, sym, side, cid, qty=None, notional=None):
        self.orders.append((sym, side, notional or qty))
        return {"id": "o", "status": "accepted"}

    def close_position(self, sym):
        self.closed.append(sym)
        return {"id": "c", "status": "accepted"}

    def cancel_all_orders(self):
        pass


def _sig(date, rows):
    return pd.DataFrame([{"ticker": t, "date": date, "score": 1.0, "rank": i + 1, "pick": True, "sleeve": s}
                         for i, (t, s) in enumerate(rows)])


def test_live_book_stops_out_a_discovery_name_midweek(tmp_trading):
    PT.save_state({"start_equity": 100_000.0, "start_mode": "paper", "capital_usd": 1000.0, "mode": "model",
                   "last_rebalance": "2026-12-02", "entries": {"DDD": {"date": "2026-12-02", "sleeve": "discovery"}}})
    c = Client({"DDD": (28.0, 10.0, 7.0), "AAA": (100.0, 50.0, 50.0), "SPY": (800.0, 600.0, 600.0)})
    s = PT.run_paper_trading(_sig("2026-12-03", [("AAA", "core"), ("DDD", "discovery")]),
                             today=pd.Timestamp("2026-12-03"), client=c)   # Thursday: not a rebalance day
    assert [o[:2] for o in c.orders] == [("DDD", "sell")] and s["status"] == "exits_only"
    st = PT.load_state()
    assert st["cooldown"]["DDD"] == "2026-12-10" and "DDD" not in st["entries"]
    d = pd.read_csv(PT.decisions_log)
    assert "discovery stop" in d.loc[d["ticker"] == "DDD", "reason"].iloc[0]


# ---------------------------------------------------------------- shadow books

def _prices(days, paths_by_ticker):
    rows = []
    for t, closes in paths_by_ticker.items():
        for d, c in zip(days, closes):
            rows.append({"date": d.date().isoformat(), "ticker": t, "close": c, "adj_close": c, "volume": 1e7})
    return pd.DataFrame(rows)


def test_shadow_books_diverge_when_a_discovery_name_crashes(tmp_trading):
    days = pd.bdate_range("2026-11-02", periods=30)
    flat = np.full(30, 100.0)
    crash = np.r_[np.full(10, 20.0), np.linspace(20, 8, 20)]  # discovery name falls 60%
    px = _prices(days, {"SPY": flat * 6, "AAA": flat, "DDD": crash})
    sig = _sig(days[0].date().isoformat(), [("AAA", "core"), ("DDD", "discovery")])
    for d in days:
        sig["date"] = d.date().isoformat()
        S.run_shadow(signals=sig, prices=px[pd.to_datetime(px["date"]) <= d], today=d)
    eq = pd.read_csv(tmp_trading / "shadow_equity.csv")
    assert set(eq["variant"]) == {"A", "B", "C"} and len(eq) == 90
    last = eq[eq["date"] == eq["date"].max()].set_index("variant")["value"]
    assert last["B"] > last["A"] and last["C"] > last["A"]
    tr = pd.read_csv(tmp_trading / "shadow_trades.csv")
    assert tr[(tr["variant"] == "B") & tr["reason"].str.contains("discovery stop")].shape[0] >= 1
    # re-running the same evening is a no-op
    assert "already ran" in S.run_shadow(signals=sig, prices=px, today=days[-1])["status"]
