"""Paper trader against a fake Alpaca client: SPY baseline, weekly cadence, switching to model picks,
loss limit and kill switch. Nothing here touches the network."""
import pandas as pd
import pytest

from src.h_trade import paper_trader as PT
from src.i_pipeline import paths


class FakeClient:
    def __init__(self, equity=100_000.0, last_equity=None, positions=None):
        self.equity, self.last_equity = equity, last_equity if last_equity is not None else equity
        self._positions = positions or {}
        self.orders, self.closed, self.cancelled_all = [], [], False

    def account(self):
        return {"status": "ACTIVE", "equity": str(self.equity), "last_equity": str(self.last_equity)}

    def positions(self):
        return [{"symbol": s, "side": "long", "qty": "1", "market_value": str(v), "current_price": "100"}
                for s, v in self._positions.items()]

    def open_orders(self):
        return []

    def asset(self, sym):
        return {"tradable": True, "fractionable": True}

    def submit_market_order(self, sym, side, cid, qty=None, notional=None):
        self.orders.append((sym, side, notional or qty))
        return {"id": f"o{len(self.orders)}", "status": "accepted"}

    def close_position(self, sym):
        self.closed.append(sym)
        return {"id": f"c{sym}", "status": "accepted"}

    def cancel_all_orders(self):
        self.cancelled_all = True


@pytest.fixture(autouse=True)
def tmp_trading(tmp_path, monkeypatch):
    for name, fn in (("trading_dir", ""), ("kill_switch_path", "KILL_SWITCH"), ("decisions_log", "d.csv"),
                     ("runs_log", "r.csv"), ("equity_log", "e.csv"), ("state_path", "state.json")):
        monkeypatch.setattr(PT, name, tmp_path / fn if fn else tmp_path)
    monkeypatch.setattr(paths, "prices_path", tmp_path / "no_prices.csv")
    monkeypatch.setattr(paths, "signals_dir", tmp_path / "signals")
    return tmp_path


def sig(date, picks=()):
    t = ["AAA", "BBB", "CCC", "DDD"]
    return pd.DataFrame({"ticker": t, "date": date, "score": [4, 3, 2, 1], "rank": [1, 2, 3, 4],
                         "pick": [x in picks for x in t], "inputs_used": "x(+)" if picks else ""})


WED, THU, FRI = pd.Timestamp("2026-12-02"), pd.Timestamp("2026-12-03"), pd.Timestamp("2026-12-04")


def test_empty_book_buys_spy_baseline():
    c = FakeClient()
    s = PT.run_paper_trading(sig("2026-12-02"), today=WED, client=c)
    assert s["status"] == "rebalanced" and s["strategy"] == "baseline"
    assert c.orders == [("SPY", "buy", pytest.approx(980.0))]


def test_holds_between_rebalance_days():
    c = FakeClient()
    PT.run_paper_trading(sig("2026-12-02"), today=WED, client=c)
    c2 = FakeClient(equity=100_010, last_equity=100_000, positions={"SPY": 990.0})
    s = PT.run_paper_trading(sig("2026-12-03"), today=THU, client=c2)
    assert s["status"] == "hold" and c2.orders == [] and c2.closed == []
    assert s["book_value"] == pytest.approx(1010.0)


def test_switch_to_model_picks_closes_spy():
    PT.run_paper_trading(sig("2026-12-02"), today=WED, client=FakeClient())
    c = FakeClient(positions={"SPY": 980.0})
    s = PT.run_paper_trading(sig("2026-12-03", picks=("AAA", "BBB")), today=THU, client=c)
    assert s["strategy"] == "model"
    # option B caps each core name at 10% of the book ($100); what the caps leave unused stays in SPY.
    got = {o[0]: (o[1], o[2]) for o in c.orders}
    assert got["AAA"] == ("buy", pytest.approx(100.0)) and got["BBB"] == ("buy", pytest.approx(100.0))
    assert got["SPY"] == ("sell", pytest.approx(200.0))


def test_weekly_rebalance_skips_small_drift():
    PT.run_paper_trading(sig("2026-12-02"), today=WED, client=FakeClient())
    c = FakeClient(positions={"SPY": 975.0})
    s = PT.run_paper_trading(sig("2026-12-04"), today=FRI, client=c)
    assert s["status"] == "rebalanced" and c.orders == []


def test_loss_limit_flattens_and_trips_kill_switch():
    PT.run_paper_trading(sig("2026-12-02"), today=WED, client=FakeClient())
    c = FakeClient(equity=99_900, last_equity=100_000, positions={"SPY": 880.0})  # book 1000 -> 900, -10%
    s = PT.run_paper_trading(sig("2026-12-03"), today=THU, client=c)
    assert s["status"] == "loss_limit_tripped" and c.closed == ["SPY"] and c.cancelled_all
    assert PT.kill_switch_reason()
    s = PT.run_paper_trading(sig("2026-12-04"), today=FRI, client=FakeClient())
    assert s["status"] == "killed"
    assert PT.clear_kill_switch()


def test_stale_signals_place_nothing():
    PT.run_paper_trading(sig("2026-12-02"), today=WED, client=FakeClient())
    c = FakeClient(positions={"SPY": 980.0})
    s = PT.run_paper_trading(sig("2026-11-20", picks=("AAA",)), today=FRI, client=c)
    assert s["status"] == "stale_signals" and c.orders == [] and c.closed == []


def test_dry_run_never_touches_paper_state():
    PT.run_paper_trading(sig("2026-12-02"), today=WED, client=FakeClient())
    before = PT.load_state()
    s = PT.run_paper_trading(sig("2026-12-04"), today=FRI, dry_run=True)
    assert s["mode"] == "dry_run" and PT.load_state() == before
    d = pd.read_csv(PT.decisions_log)
    assert "would_open" in set(d["action"])


class FlakyClient(FakeClient):
    def __init__(self, fail=(), **kw):
        super().__init__(**kw)
        self.fail = set(fail)

    def submit_market_order(self, sym, side, cid, qty=None, notional=None):
        if sym in self.fail:
            raise RuntimeError("rejected")
        return super().submit_market_order(sym, side, cid, qty, notional)


def test_failed_order_is_retried_next_run():
    PT.run_paper_trading(sig("2026-12-02"), today=WED, client=FakeClient())
    c = FlakyClient(fail={"BBB"}, positions={"SPY": 980.0})
    s = PT.run_paper_trading(sig("2026-12-03", picks=("AAA", "BBB")), today=THU, client=c)
    assert s["status"] == "rebalance_incomplete"
    # next (non-Friday) run: AAA is held, but the failed BBB buy is retried instead of holding till Friday
    c2 = FakeClient(positions={"AAA": 100.0, "SPY": 780.0})
    s = PT.run_paper_trading(sig("2026-12-03", picks=("AAA", "BBB")), today=THU, client=c2)
    assert s["status"] == "rebalanced" and [o[0] for o in c2.orders] == ["BBB"]


def test_switch_from_simulated_to_paper_starts_a_clean_equity_history(tmp_trading):
    PT.run_paper_trading(sig("2026-12-02"), today=WED, client=None)  # no keys: simulated book
    if PT.state_path.exists():
        assert PT.load_state()["start_mode"] == "dry_run"
    PT.run_paper_trading(sig("2026-12-03"), today=THU, client=FakeClient())
    eq = pd.read_csv(PT.equity_log)
    assert list(eq["date"]) == ["2026-12-03"]
    assert PT.load_state()["start_mode"] == "paper"


def test_failed_data_checks_hold_back_the_rebalance_and_the_next_clean_run_retries():
    PT.run_paper_trading(sig("2026-12-02"), today=WED, client=FakeClient())
    c = FakeClient(positions={"SPY": 980.0})
    s = PT.run_paper_trading(sig("2026-12-03", picks=("AAA", "BBB")), today=THU, client=c, data_problems=["infinite values"])
    assert s["status"] == "data_check_failed" and c.orders == [] and c.closed == []
    d = pd.read_csv(PT.decisions_log)
    assert "infinite values" in d[d["action"] == "deferred"]["reason"].iloc[-1]
    c2 = FakeClient(positions={"SPY": 980.0})
    s = PT.run_paper_trading(sig("2026-12-03", picks=("AAA", "BBB")), today=THU, client=c2, data_problems=[])
    assert s["status"] == "rebalanced" and {o[0] for o in c2.orders} == {"AAA", "BBB", "SPY"}


def test_failed_data_checks_never_hold_back_an_exit_or_the_brake(monkeypatch):
    PT.run_paper_trading(sig("2026-12-02"), today=WED, client=FakeClient())
    monkeypatch.setattr(PT.R, "daily_exits", lambda *a, **k: {"AAA": (1.0, "stop hit")})
    c = FakeClient(positions={"SPY": 880.0, "AAA": 100.0})
    s = PT.run_paper_trading(sig("2026-12-04", picks=("BBB",)), today=FRI, client=c, data_problems=["prices fresh"])
    assert s["status"] == "data_check_failed" and [(o[0], o[1]) for o in c.orders] == [("AAA", "sell")]
    monkeypatch.setattr(PT.R, "daily_exits", lambda *a, **k: {})
    monkeypatch.setattr(PT.R, "update_brake", lambda *a, **k: (True, "book trails SPY by 10%"))
    c = FakeClient(positions={"BBB": 500.0})
    s = PT.run_paper_trading(sig("2026-12-04", picks=("BBB",)), today=FRI, client=c, data_problems=["prices fresh"])
    assert s["strategy"] == "brake" and "SPY" in {o[0] for o in c.orders}


def test_data_problems_change_nothing_on_a_quiet_day():
    PT.run_paper_trading(sig("2026-12-02"), today=WED, client=FakeClient())
    s = PT.run_paper_trading(sig("2026-12-03"), today=THU, client=FakeClient(positions={"SPY": 980.0}), data_problems=["x"])
    assert s["status"] == "hold"


def test_picks_that_are_all_filtered_out_dont_rebalance_every_night(monkeypatch):
    """The signals ask for "model", the filters drop every name, the book stays in SPY: that is not a new switch the next
    night. A name that passes later waits for the weekly day; a real change in what the signals ask for doesn't."""
    drop = lambda p, *a, **k: (p.iloc[0:0], [(t, "filtered") for t in p["ticker"]])
    keep = PT.R.screen
    monkeypatch.setattr(PT.R, "screen", drop)
    spy = {"SPY": 980.0}
    run = lambda d, pos, picks=("AAA",): PT.run_paper_trading(sig(d, picks=picks), today=pd.Timestamp(d), client=FakeClient(positions=pos))
    assert run("2026-12-02", {})["status"] == "rebalanced"
    assert run("2026-12-03", spy)["status"] == "hold"
    monkeypatch.setattr(PT.R, "screen", keep)
    assert run("2026-12-03", spy)["status"] == "hold"                       # passes now, but it's Thursday
    s = run("2026-12-04", spy)                                              # Friday: the weekly day
    assert s["status"] == "rebalanced" and s["strategy"] == "model"
    assert run("2026-12-07", {"AAA": 100.0, "SPY": 880.0}, picks=())["status"] == "rebalanced"   # the signals dropped out
