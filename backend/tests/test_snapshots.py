"""Earnings calendar snapshot: an empty Nasdaq answer falls back to the yfinance dates on disk."""
import pandas as pd

from src.i_pipeline import fetch, paths


def test_empty_nasdaq_falls_back_to_yfinance(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "earnings_calendar_dir", tmp_path)
    monkeypatch.setattr(paths, "ensure_dirs", lambda: None)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    monkeypatch.setattr(fetch, "_nasdaq_earnings_day", lambda d: pd.DataFrame())
    soon = (pd.Timestamp.now(tz="America/New_York") + pd.Timedelta(days=2)).normalize() + pd.Timedelta(hours=16, minutes=5)
    e = tmp_path / "earnings_dates.csv"
    pd.DataFrame({"ticker": ["AAPL"], "earnings_ts": [soon.isoformat()], "eps_estimate": [1.5]}).to_csv(e, index=False)
    monkeypatch.setattr(paths, "earnings_path", e)
    out = fetch.snapshot_earnings_calendar(days_ahead=10)
    assert out is not None and list(out["ticker"]) == ["AAPL"] and out["source"].iloc[0] == "yfinance"
    assert out["time"].iloc[0] == "after-hours"
