"""Late GitHub starts: snapshots are labeled with the market day they belong to, and half-day bars are dropped."""
from datetime import datetime, timezone

import pandas as pd

from src.i_pipeline import fetch


def _utc(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def test_session_day_on_time_and_late_starts():
    # Thu Dec 10 2026, on time: 23:17 UTC = 6:17 PM ET -> Thursday
    assert fetch.session_day(_utc("2026-12-10T23:17:00")).isoformat() == "2026-12-10"
    # the same night's run started by GitHub at 11:17 UTC Friday (6:17 AM ET) -> still Thursday
    assert fetch.session_day(_utc("2026-12-11T11:17:00")).isoformat() == "2026-12-10"
    # Friday's run started Saturday morning -> Friday, not Saturday
    assert fetch.session_day(_utc("2026-12-12T04:22:00")).isoformat() == "2026-12-11"
    # a weekend slot run on Sunday or Monday morning -> Friday
    assert fetch.session_day(_utc("2026-12-14T08:00:00")).isoformat() == "2026-12-11"
    # Monday after 4:15 PM ET -> Monday
    assert fetch.session_day(_utc("2026-12-14T21:30:00")).isoformat() == "2026-12-14"
    # naive times are UTC
    assert fetch.session_day(datetime(2026, 12, 11, 11, 17)).isoformat() == "2026-12-10"


def test_snapshot_after_the_open_is_not_backdated():
    # Friday 6:30 AM ET (before the open): chains still show Thursday's close -> Thursday
    assert fetch.snapshot_day(_utc("2026-12-11T11:30:00")).isoformat() == "2026-12-10"
    # Friday 11 AM ET: chains carry Friday's trading -> Friday, never Thursday (its label enters at Friday's open)
    assert fetch.snapshot_day(_utc("2026-12-11T16:00:00")).isoformat() == "2026-12-11"
    # Saturday morning -> Friday
    assert fetch.snapshot_day(_utc("2026-12-12T04:22:00")).isoformat() == "2026-12-11"


def test_unfinished_bars_are_dropped():
    px = pd.DataFrame({"ticker": ["A", "A", "A"], "date": ["2026-12-09", "2026-12-10", "2026-12-11"],
                       "close": [1.0, 2.0, 2.5]})
    # 11 AM ET Friday: Friday's bar is half a day -> dropped; Thursday's stays
    out = fetch.drop_unfinished_bars(px, _utc("2026-12-11T16:00:00"))
    assert list(out["date"]) == ["2026-12-09", "2026-12-10"]
    # after the close it's kept
    assert len(fetch.drop_unfinished_bars(px, _utc("2026-12-11T21:30:00"))) == 3


def test_options_snapshot_filed_under_session_day(tmp_path, monkeypatch):
    from src.i_pipeline import paths
    monkeypatch.setattr(paths, "options_dir", tmp_path)
    monkeypatch.setattr(paths, "ensure_dirs", lambda: None)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    monkeypatch.setattr(fetch, "snapshot_day", lambda now=None: pd.Timestamp("2026-12-10").date())

    class _Chain:
        calls = pd.DataFrame({"strike": [100.0], "impliedVolatility": [0.3], "volume": [5], "openInterest": [7]})
        puts = calls

    class _Tk:
        options = [(pd.Timestamp.now() + pd.Timedelta(days=d)).strftime("%Y-%m-%d") for d in (10, 30)]
        fast_info = {"lastPrice": 100.0}

        def option_chain(self, e):
            return _Chain()

    class _YF:
        def Ticker(self, t):
            return _Tk()

    monkeypatch.setattr(fetch, "_yf", lambda: _YF())
    out = fetch.snapshot_options(symbols=["AAA"])
    assert (tmp_path / "options_20261210.csv").exists()
    assert out["date"].iloc[0] == "2026-12-10" and "snapshot_utc" in out.columns


def test_old_snapshots_relabeled_by_fetch_time(tmp_path, monkeypatch):
    from src.i_pipeline import paths
    monkeypatch.setattr(paths, "options_dir", tmp_path)
    # Friday Dec 11's evening, fetched Saturday 04:30 UTC, filed under Saturday by the old code
    pd.DataFrame({"date": ["2026-12-12"] * 2, "ticker": ["A", "B"], "atm_iv": [0.2, 0.3],
                  "snapshot_utc": ["2026-12-12T04:30:00Z"] * 2}).to_csv(tmp_path / "options_20261212.csv", index=False)
    # Thursday's file already holds A from an on-time run (earlier fetch wins)
    pd.DataFrame({"date": ["2026-12-10"], "ticker": ["A"], "atm_iv": [0.9],
                  "snapshot_utc": ["2026-12-10T23:30:00Z"]}).to_csv(tmp_path / "options_20261210.csv", index=False)
    pd.DataFrame({"date": ["2026-12-11"], "ticker": ["A"], "atm_iv": [0.5],
                  "snapshot_utc": ["2026-12-11T10:00:00Z"]}).to_csv(tmp_path / "options_20261211.csv", index=False)
    assert fetch.relabel_options_snapshots() == 3
    assert not (tmp_path / "options_20261212.csv").exists()
    fri = pd.read_csv(tmp_path / "options_20261211.csv")
    assert sorted(fri["ticker"]) == ["A", "B"] and set(fri["date"]) == {"2026-12-11"}
    thu = pd.read_csv(tmp_path / "options_20261210.csv")
    assert list(thu["atm_iv"]) == [0.9]          # the earlier, on-time fetch is kept
    assert fetch.relabel_options_snapshots() == 0   # idempotent


def test_midday_rows_dont_block_the_evening_snapshot():
    d = pd.DataFrame({"date": ["2026-12-11"] * 3, "ticker": ["A", "A", "B"], "atm_iv": [0.1, 0.2, 0.3],
                      "snapshot_utc": ["2026-12-11T16:00:00Z",    # 11 AM ET: mid-session
                                       "2026-12-11T23:30:00Z",    # 6:30 PM ET: finished session
                                       "2026-12-11T16:05:00Z"]})
    settled = fetch.settled_fetch(d["snapshot_utc"], d["date"])
    assert list(settled) == [False, True, False]
    best = fetch.best_snapshot_rows(d).set_index("ticker")
    assert best.loc["A", "atm_iv"] == 0.2      # the after-close fetch replaces the mid-day one
    assert best.loc["B", "atm_iv"] == 0.3      # a mid-day row stays until something better arrives


def test_alpaca_bars_drop_the_unfinished_day(monkeypatch):
    """The Alpaca fallback (and delisted names) go through _alpaca_bars, which filters too."""
    class _R:
        def __init__(self, js):
            self.js = js

        def raise_for_status(self):
            pass

        def json(self):
            return self.js

    class _S:
        def get(self, *a, **k):
            return _R({"bars": {"AAA": [{"t": "2026-12-10T05:00:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1},
                                        {"t": "2026-12-11T05:00:00Z", "o": 2, "h": 2, "l": 2, "c": 2, "v": 2}]}})

    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    monkeypatch.setattr(fetch, "session_day", lambda now=None: pd.Timestamp("2026-12-10").date())
    d = fetch._alpaca_bars(["AAA"], "2026-12-01", "split", "sip", {}, session=_S())
    assert list(d["date"]) == ["2026-12-10"]


def test_a_late_run_gives_overnight_reddit_posts_and_headlines_to_the_next_session():
    """A nightly that starts the next morning has already collected overnight posts. None of them may count for the
    session it decides on (issue 64): Reddit goes by UTC date (ends 7-8 PM New York), the rest by the 6 PM cutoff."""
    from src.i_pipeline.news import assign_days
    from src.i_pipeline.sources.reddit import map_to_trading_day
    cal = pd.DatetimeIndex(pd.to_datetime(["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14"]))
    times = pd.Series(pd.to_datetime(["2026-12-09T22:30Z",     # Wed 5:30 PM New York: known that evening
                                      "2026-12-10T02:00Z",     # Wed 9 PM: after the cutoff
                                      "2026-12-10T12:00Z",     # Thu 7 AM: what a late run would also see
                                      "2026-12-12T15:00Z"]))   # Saturday
    want = ["2026-12-09", "2026-12-10", "2026-12-10", "2026-12-14"]
    assert list(assign_days(times, cal)["decision_day"].astype(str)) == want
    utc_dates = pd.to_datetime(times.dt.tz_localize(None).dt.normalize())
    assert list(map_to_trading_day(utc_dates, cal).astype(str)) == want
