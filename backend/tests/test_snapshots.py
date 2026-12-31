"""Earnings calendar snapshot: Nasdaq, then Alpha Vantage's free calendar, then the yfinance dates on disk."""
import pandas as pd

from src.i_pipeline import fetch, paths


def test_empty_nasdaq_falls_back_to_yfinance(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "earnings_calendar_dir", tmp_path)
    monkeypatch.setattr(paths, "ensure_dirs", lambda: None)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    monkeypatch.setattr(fetch, "_nasdaq_earnings_day", lambda d: pd.DataFrame())
    monkeypatch.delenv("ALPHA_VANTAGE_API_KEY", raising=False)              # no backup key -> straight to yfinance
    soon = (pd.Timestamp.now(tz="America/New_York") + pd.Timedelta(days=2)).normalize() + pd.Timedelta(hours=16, minutes=5)
    e = tmp_path / "earnings_dates.csv"
    pd.DataFrame({"ticker": ["AAPL"], "earnings_ts": [soon.isoformat()], "eps_estimate": [1.5]}).to_csv(e, index=False)
    monkeypatch.setattr(paths, "earnings_path", e)
    out = fetch.snapshot_earnings_calendar(days_ahead=10)
    assert out is not None and list(out["ticker"]) == ["AAPL"] and out["source"].iloc[0] == "yfinance"
    assert out["time"].iloc[0] == "after-hours"


class _AV:
    def __init__(self, text, status=200):
        self.text, self.status_code = text, status


def _cal_env(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "earnings_calendar_dir", tmp_path)
    monkeypatch.setattr(paths, "ensure_dirs", lambda: None)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    monkeypatch.setattr(paths, "earnings_path", tmp_path / "none.csv")

    def down(d):
        raise TimeoutError("nasdaq read timeout")
    monkeypatch.setattr(fetch, "_nasdaq_earnings_day", down)


def test_nasdaq_down_uses_alpha_vantage(tmp_path, monkeypatch):
    _cal_env(tmp_path, monkeypatch)
    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "k123")
    soon = (pd.Timestamp.now() + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    far = (pd.Timestamp.now() + pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    csv = ("symbol,name,reportDate,fiscalDateEnding,estimate,currency,timeOfTheDay\n"
           f"BRK.B,Berkshire,{soon},2026-12-31,5.1,USD,post-market\nAAPL,Apple,{far},2026-12-31,2.0,USD,pre-market\n")
    seen = {}
    monkeypatch.setattr(fetch.requests, "get", lambda url, params=None, timeout=None: seen.update(params) or _AV(csv))
    out = fetch.snapshot_earnings_calendar(days_ahead=10)
    assert seen["function"] == "EARNINGS_CALENDAR"
    assert list(out["ticker"]) == ["BRK-B"] and out["source"].iloc[0] == "alphavantage"      # outside 10 days dropped
    assert out["time"].iloc[0] == "after-hours" and out["eps_forecast"].iloc[0] == 5.1


def test_alpha_vantage_quota_note_never_shows_the_key(tmp_path, monkeypatch, capsys):
    _cal_env(tmp_path, monkeypatch)
    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "k123")
    monkeypatch.setattr(fetch.requests, "get", lambda *a, **k: _AV('{"Information": "rate limit for key k123"}'))
    assert fetch.snapshot_earnings_calendar(days_ahead=10) is None           # nothing on disk either
    out = capsys.readouterr().out
    assert "Alpha Vantage unavailable" in out and "k123" not in out


def test_health_warns_when_the_calendar_is_only_yahoo_dates(tmp_path, monkeypatch):
    from src.n_dashboard import health
    monkeypatch.setattr(paths, "earnings_calendar_dir", tmp_path)
    pd.DataFrame({"ticker": ["AAPL"], "source": ["yfinance"]}).to_csv(tmp_path / "earnings_cal_20261230.csv", index=False)
    r = health.earnings_rows()
    assert r[0]["level"] == "WARN" and "ALPHA_VANTAGE_API_KEY" in r[0]["detail"]
    pd.DataFrame({"ticker": ["AAPL", "KO"], "source": ["alphavantage"] * 2}).to_csv(
        tmp_path / "earnings_cal_20261230.csv", index=False)
    assert health.earnings_rows()[0]["level"] == "OK"


def test_health_warns_when_tonight_saved_no_calendar(tmp_path, monkeypatch):
    import os, time as _t
    from src.n_dashboard import health
    monkeypatch.setattr(paths, "earnings_calendar_dir", tmp_path)
    assert health.earnings_rows("20261231_030000")[0]["detail"].startswith("no snapshot saved tonight (newest on disk: none")
    f = tmp_path / "earnings_cal_20261229.csv"
    pd.DataFrame({"ticker": ["AAPL"], "source": ["nasdaq"]}).to_csv(f, index=False)
    old = _t.mktime((2026, 12, 30, 3, 0, 0, 0, 0, 0))
    os.utime(f, (old, old))                                                  # last night's good file can't stand in
    r = health.earnings_rows("20261231_030000")
    assert r[0]["level"] == "WARN" and "20261229" in r[0]["detail"]
    os.utime(f, None)                                                        # written during tonight's run
    assert health.earnings_rows("20261231_030000")[0]["level"] == "OK"
