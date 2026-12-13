"""The order window in front of every paper order (src/h_trade/timing.py): orders go in only while the market is closed,
before the open of the session right after the signals' session, once per session. Fake clock, no network."""
import pandas as pd
import pytest

from src.h_trade import paper_trader as PT
from src.h_trade import timing
from src.i_pipeline import paths

# December 2026 sessions (NY open 9:30 = 14:30 UTC), plus Thanksgiving week (no session on Thu Nov 26)
SESSIONS = ["2026-11-24", "2026-11-25", "2026-11-27", "2026-11-30",
            "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15"]


class ClockClient:
    """Alpaca paper client with a market clock fixed at `now` (UTC)."""

    def __init__(self, now, prior_orders=(), positions=None, equity=100_000.0, fail_clock=False):
        self.now = pd.Timestamp(now, tz="UTC")
        self.prior = [c if isinstance(c, dict) else {"client_order_id": c} for c in prior_orders]
        self._positions = positions or {}
        self.equity, self.fail_clock = equity, fail_clock
        self.sent = []   # (symbol, side, client_order_id)
        self.cancelled = []

    def clock(self):
        if self.fail_clock:
            raise RuntimeError("alpaca GET /v2/clock -> 503")
        ny = self.now.tz_convert("America/New_York")
        opens = [pd.Timestamp(f"{d} 09:30", tz="America/New_York") for d in SESSIONS]
        is_open = any(o <= ny < o.replace(hour=16, minute=0) for o in opens)
        nxt = next(o for o in opens if o > ny)
        return {"timestamp": self.now.isoformat(), "is_open": is_open, "next_open": nxt.isoformat()}

    def calendar(self, start, end):
        return [{"date": d, "open": "09:30", "close": "16:00"} for d in SESSIONS if start <= d <= end]

    def orders_since(self, after):
        return self.prior + [{"client_order_id": c} for _, _, c in self.sent]

    def account(self):
        return {"status": "ACTIVE", "equity": str(self.equity), "last_equity": str(self.equity)}

    def positions(self):
        return [{"symbol": s, "side": "long", "qty": "2", "market_value": str(v), "current_price": "100"}
                for s, v in self._positions.items()]

    def open_orders(self):   # queued before the open: everything sent (this run or earlier) is still open
        return [{"id": c, "symbol": c.split("-")[2] if c.count("-") >= 2 else "?", "client_order_id": c}
                for c in [o["client_order_id"] for o in self.prior] + [c for _, _, c in self.sent]
                if c not in self.cancelled]

    def cancel_order(self, oid):
        self.cancelled.append(oid)

    def asset(self, sym):
        return {"tradable": True, "fractionable": True}

    def submit_market_order(self, sym, side, cid, qty=None, notional=None):
        self.sent.append((sym, side, cid))
        return {"id": f"o{len(self.sent)}", "status": "accepted"}

    def close_position(self, sym):
        raise AssertionError("closes must carry a session-tagged id (submit_market_order), not close_position")

    def cancel_all_orders(self):
        pass


# ---------------------------------------------------------------- the gate on its own

def test_friday_signals_sent_on_saturday_target_monday_open():
    w = timing.check(ClockClient("2026-12-12 11:30"), "2026-12-11")
    assert w.ok and w.status == "open_window" and w.target == "2026-12-14"


def test_weekday_morning_before_the_open_is_fine():
    w = timing.check(ClockClient("2026-12-11 12:40"), "2026-12-10")   # 7:40 AM ET
    assert w.ok and w.target == "2026-12-11" and w.minutes_to_open == pytest.approx(110)


def test_after_the_open_is_late():
    w = timing.check(ClockClient("2026-12-11 14:45"), "2026-12-10")   # 9:45 AM ET, market open
    assert not w.ok and w.status == "late" and "mid-session" in w.reason


def test_too_close_to_the_open_is_late():
    w = timing.check(ClockClient("2026-12-11 14:20"), "2026-12-10")   # 9:20 AM ET, 10 min before the open
    assert not w.ok and w.status == "late"
    assert timing.check(ClockClient("2026-12-11 14:20"), "2026-12-10", cutoff_min=5).ok


def test_a_session_that_already_happened_is_missed():
    # Wednesday's signals target Thursday; a run on Friday morning must not trade them at Friday's open
    w = timing.check(ClockClient("2026-12-11 12:00"), "2026-12-09")
    assert not w.ok and w.status == "missed" and w.target == "2026-12-10"
    # same during Friday's session
    assert timing.check(ClockClient("2026-12-11 16:00"), "2026-12-09").status == "missed"


def test_holiday_is_skipped_by_the_calendar():
    # Wednesday before Thanksgiving: the next session is Friday Nov 27, and a run on Thanksgiving Day may send
    w = timing.check(ClockClient("2026-11-26 15:00"), "2026-11-25")
    assert w.ok and w.target == "2026-11-27"


def test_orders_already_sent_for_the_session_block_a_second_send():
    c = ClockClient("2026-12-12 11:30", prior_orders=["rtsa-20261214-SPY", "rtsa-20261211-AAA"])
    w = timing.check(c, "2026-12-11")
    assert not w.ok and w.status == "already_placed"
    # an order for an earlier session doesn't count
    assert timing.check(ClockClient("2026-12-12 11:30", prior_orders=["rtsa-20261211-SPY"]), "2026-12-11").ok


def test_unreachable_clock_fails_closed():
    w = timing.check(ClockClient("2026-12-12 11:30", fail_clock=True), "2026-12-11")
    assert not w.ok and w.status == "unchecked"


# ---------------------------------------------------------------- the gate inside the paper step

@pytest.fixture(autouse=True)
def tmp_trading(tmp_path, monkeypatch):
    for name, fn in (("trading_dir", ""), ("kill_switch_path", "KILL_SWITCH"), ("decisions_log", "d.csv"),
                     ("runs_log", "r.csv"), ("equity_log", "e.csv"), ("state_path", "state.json")):
        monkeypatch.setattr(PT, name, tmp_path / fn if fn else tmp_path)
    monkeypatch.setattr(paths, "prices_path", tmp_path / "no_prices.csv")
    monkeypatch.setattr(paths, "signals_dir", tmp_path / "signals")
    return tmp_path


def sig(date):
    return pd.DataFrame({"ticker": ["AAA"], "date": date, "score": [1.0], "rank": [1], "pick": [False], "inputs_used": ""})


THU, FRI = pd.Timestamp("2026-12-10"), pd.Timestamp("2026-12-11")


def test_orders_carry_the_target_session_in_their_id():
    c = ClockClient("2026-12-11 12:00")
    s = PT.run_paper_trading(sig("2026-12-10"), today=THU, client=c)
    assert s["status"] == "rebalanced" and s["target_session"] == "2026-12-11"
    assert [cid for _, _, cid in c.sent] == ["rtsa-20261211-SPY"]


def test_late_run_places_nothing_and_the_next_run_retries():
    c = ClockClient("2026-12-11 15:10")   # 10:10 AM ET: market open
    s = PT.run_paper_trading(sig("2026-12-10"), today=THU, client=c)
    assert s["status"] == "deferred" and s["order_window"] == "late" and c.sent == []
    assert PT.load_state()["rebalance_incomplete"] is True
    d = pd.read_csv(PT.decisions_log)
    assert "deferred" in set(d["action"]) and d["reason"].str.contains("mid-session").any()
    # the next night (Friday's signals, Saturday morning) rebalances for Monday's open
    c2 = ClockClient("2026-12-12 11:30")
    s = PT.run_paper_trading(sig("2026-12-11"), today=FRI, client=c2)
    assert s["status"] == "rebalanced" and [cid for _, _, cid in c2.sent] == ["rtsa-20261214-SPY"]


def test_rerun_for_the_same_session_sends_nothing_twice():
    c = ClockClient("2026-12-11 12:00")
    PT.run_paper_trading(sig("2026-12-10"), today=THU, client=c)
    PT.state_path.unlink()   # as if the first run's data push failed: state lost, the orders are still at Alpaca
    s = PT.run_paper_trading(sig("2026-12-10"), today=THU, client=c)
    assert s["status"] == "already_placed" and len(c.sent) == 1


def test_late_exit_is_deferred_not_sent_mid_session(monkeypatch):
    PT.save_state({"start_equity": 100_000.0, "start_mode": "paper", "capital_usd": 1000.0, "mode": "baseline",
                   "last_rebalance": "2026-12-09", "entries": {"SPY": {"date": "2026-12-09", "sleeve": "core"}}})
    monkeypatch.setattr(PT.R, "daily_exits", lambda *a, **k: {"SPY": (1.0, "test exit")})
    c = ClockClient("2026-12-11 15:10", positions={"SPY": 980.0})
    s = PT.run_paper_trading(sig("2026-12-10"), today=THU, client=c)
    assert c.sent == [] and s["status"] == "exits_deferred" and s["exits_deferred"] == 1
    d = pd.read_csv(PT.decisions_log)
    assert "exit_deferred" in set(d["action"])
    assert "SPY" in PT.load_state()["entries"]   # nothing changed: tomorrow's run looks at the exit again


def test_simulated_book_needs_no_clock():
    s = PT.run_paper_trading(sig("2026-12-10"), today=THU, client=None)
    assert s["mode"] == "dry_run" and s["order_window"] == "simulated"


def test_close_sends_the_exact_fractional_qty(monkeypatch):
    from src.h_trade.alpaca_paper import AlpacaPaper
    sent = {}
    a = AlpacaPaper("PKx", "y")
    monkeypatch.setattr(a, "_req", lambda m, path, **kw: sent.update(kw["json"]) or {"id": "o"})
    PT._close(a, "SPY", {"symbol": "SPY", "side": "long", "qty": "1.123456789"}, "rtsa-20261214-SPY-c")
    assert sent["qty"] == "1.123456789" and sent["side"] == "sell" and sent["client_order_id"] == "rtsa-20261214-SPY-c"


def test_loss_limit_flatten_never_waits_on_the_clock():
    PT.save_state({"start_equity": 100_000.0, "start_mode": "paper", "capital_usd": 1000.0, "mode": "baseline",
                   "last_rebalance": "2026-12-09"})
    c = ClockClient("2026-12-11 15:10", positions={"SPY": 900.0}, fail_clock=True)
    c.flattened = []
    c.cancel_all_orders = lambda: None
    c.close_position = lambda sym: c.flattened.append(sym) or {"id": "x", "status": "accepted"}
    c.account = lambda: {"status": "ACTIVE", "equity": "99900", "last_equity": "100000"}   # book -10% today
    s = PT.run_paper_trading(sig("2026-12-10"), today=THU, client=c)
    assert s["status"] == "loss_limit_tripped" and c.flattened == ["SPY"]


def test_cutoff_crossed_mid_batch_stops_sending(monkeypatch):
    c = ClockClient("2026-12-11 12:00", positions={"SPY": 980.0})
    PT.save_state({"start_equity": 100_000.0, "start_mode": "paper", "capital_usd": 1000.0, "mode": "baseline",
                   "last_rebalance": "2026-12-04"})
    real = timing.check

    def check(*a, **k):
        w = real(*a, **k)
        calls = {"n": 0}

        def still_open():
            calls["n"] += 1
            return calls["n"] <= 1   # the first order goes out, then the cutoff passes
        w.still_open = still_open
        return w
    monkeypatch.setattr(timing, "check", check)
    picks = pd.DataFrame({"ticker": ["AAA", "BBB"], "date": "2026-12-10", "score": [2.0, 1.0], "rank": [1, 2],
                          "pick": [True, True], "inputs_used": "x(+)"})
    s = PT.run_paper_trading(picks, today=THU, client=c)
    assert s["status"] == "rebalance_incomplete" and s["not_sent_cutoff"] >= 1 and len(c.sent) == 1
    assert PT.load_state()["rebalance_incomplete"] is True
    assert PT.load_state()["last_rebalance"] == "2026-12-04"   # not marked done


def test_deferred_rebalance_retries_on_a_non_rebalance_day():
    PT.save_state({"start_equity": 100_000.0, "start_mode": "paper", "capital_usd": 1000.0, "mode": "baseline",
                   "last_rebalance": "2026-12-07", "rebalance_incomplete": True})
    # same strategy (SPY baseline), Tuesday, rebalanced yesterday: only the retry flag makes this a rebalance
    c = ClockClient("2026-12-09 12:00", positions={"SPY": 500.0})   # Wednesday morning, Tuesday's signals
    s = PT.run_paper_trading(sig("2026-12-08"), today=pd.Timestamp("2026-12-08"), client=c)
    assert s["status"] == "rebalanced" and [x[0] for x in c.sent] == ["SPY"]
    assert PT.load_state()["rebalance_incomplete"] is False
    d = pd.read_csv(PT.decisions_log)
    assert d["reason"].str.contains("retrying").any()


def test_a_full_page_of_orders_fails_closed():
    c = ClockClient("2026-12-12 11:30", prior_orders=[f"other-{i}" for i in range(timing.ORDER_SCAN_LIMIT)])
    assert timing.check(c, "2026-12-11").status == "unchecked"


def test_late_rerun_of_a_night_that_traded_says_already_placed():
    c = ClockClient("2026-12-11 12:00")
    PT.run_paper_trading(sig("2026-12-10"), today=THU, client=c)
    before = PT.load_state()
    c.now = pd.Timestamp("2026-12-11 15:30", tz="UTC")   # rerun after the open
    s = PT.run_paper_trading(sig("2026-12-10"), today=THU, client=c)
    assert s["order_window"] == "already_placed" and len(c.sent) == 1
    assert PT.load_state().get("rebalance_incomplete") == before.get("rebalance_incomplete")


@pytest.mark.parametrize("payload", [{}, {"is_open": "no", "next_open": "x"}, {"is_open": False}, None])
def test_malformed_clock_fails_closed(payload):
    c = ClockClient("2026-12-12 11:30")
    c.clock = lambda: payload
    w = timing.check(c, "2026-12-11")
    assert not w.ok and w.status == "unchecked"


def test_close_qty_in_scientific_notation_is_sent_fixed_point(monkeypatch):
    from src.h_trade.alpaca_paper import AlpacaPaper
    sent = {}
    a = AlpacaPaper("PKx", "y")
    monkeypatch.setattr(a, "_req", lambda m, path, **kw: sent.update(kw["json"]) or {"id": "o"})
    PT._close(a, "SPY", {"symbol": "SPY", "side": "long", "qty": "1E+1"}, "rtsa-20261214-SPY-c")
    assert sent["qty"] == "10"


def _rebalance_day_with_a_stop(monkeypatch, prior=()):
    PT.save_state({"start_equity": 100_000.0, "start_mode": "paper", "capital_usd": 1000.0, "mode": "baseline",
                   "last_rebalance": "2026-12-04", "entries": {"DDD": {"date": "2026-12-04", "sleeve": "discovery"}}})
    monkeypatch.setattr(PT.R, "daily_exits", lambda *a, **k: {"DDD": (1.0, "discovery stop")})
    c = ClockClient("2026-12-12 11:30", prior_orders=prior, positions={"DDD": 30.0, "SPY": 950.0})
    s = PT.run_paper_trading(sig("2026-12-11"), today=FRI, client=c)   # Friday signals -> Monday open
    return c, s


def test_exit_and_rebalance_in_one_run_keep_the_exit(monkeypatch):
    c, s = _rebalance_day_with_a_stop(monkeypatch, prior=["rtsa-20261211-SPY"])   # an old, unfilled order
    ids = [cid for _, _, cid in c.sent]
    assert ids.count("rtsa-20261214-DDD-x") == 1 and "rtsa-20261214-DDD-c" not in ids   # one sell, not two
    assert c.cancelled == ["rtsa-20261211-SPY"]   # only the earlier session's order was cancelled
    assert s["status"] == "rebalanced"


def test_rerun_after_an_exit_only_run_still_rebalances_without_resending_the_exit(monkeypatch):
    c, s = _rebalance_day_with_a_stop(monkeypatch, prior=["rtsa-20261214-DDD-x"])
    ids = [cid for _, _, cid in c.sent]
    assert "rtsa-20261214-DDD-x" not in ids and "rtsa-20261214-DDD-c" not in ids
    assert s["order_window"] == "open_window" and s["status"] == "rebalanced"


def test_rejected_rebalance_order_is_retried_next_session(monkeypatch):
    c = ClockClient("2026-12-11 12:00")
    real = c.submit_market_order
    c.submit_market_order = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("422 rejected"))
    s = PT.run_paper_trading(sig("2026-12-10"), today=THU, client=c)
    assert s["status"] == "rebalance_incomplete" and PT.load_state()["rebalance_incomplete"] is True
    c2 = ClockClient("2026-12-12 11:30")   # next night: Friday's signals, Monday's open
    s = PT.run_paper_trading(sig("2026-12-11"), today=FRI, client=c2)
    assert s["status"] == "rebalanced" and [cid for _, _, cid in c2.sent] == ["rtsa-20261214-SPY"]


def test_zero_quantity_position_is_not_closed():
    with pytest.raises(ValueError):
        PT._close(None, "SPY", {"symbol": "SPY", "side": "long", "qty": "0"}, "x")


def test_rebalance_order_rejected_after_acceptance_is_retried():
    c = ClockClient("2026-12-09 12:00")   # Wednesday morning: Tuesday's signals, Wednesday's open
    s = PT.run_paper_trading(sig("2026-12-08"), today=pd.Timestamp("2026-12-08"), client=c)
    assert s["status"] == "rebalanced" and PT.load_state()["last_order_session"] == "2026-12-09"
    # the broker rejected it after accepting it. Thursday morning is not a rebalance day (same strategy, rebalanced
    # yesterday, not Friday), so only the rejected order makes this run rebalance again.
    late_reject = [{"client_order_id": "rtsa-20261209-SPY", "status": "rejected", "filled_qty": "0"}]
    c2 = ClockClient("2026-12-10 12:00", prior_orders=late_reject, positions={"SPY": 500.0})
    s = PT.run_paper_trading(sig("2026-12-09"), today=pd.Timestamp("2026-12-09"), client=c2)
    assert s["status"] == "rebalanced" and [cid for _, _, cid in c2.sent] == ["rtsa-20261210-SPY"]
    d = pd.read_csv(PT.decisions_log)
    assert d["reason"].str.contains("rejected, cancelled or expired").any()
    # and without the rejection the same morning would just hold
    PT.save_state({**PT.load_state(), "rebalance_incomplete": False, "last_rebalance": "2026-12-09"})
    c3 = ClockClient("2026-12-10 12:00", positions={"SPY": 500.0})
    assert PT.run_paper_trading(sig("2026-12-09"), today=pd.Timestamp("2026-12-09"), client=c3)["status"] == "hold"
