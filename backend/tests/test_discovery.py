"""Discovery watchlist: finds a quiet non-core ticker whose mentions accelerate, filters ETFs and illiquid
names, keeps it out of the core files, and scores the simulated sleeve vs SPY. Synthetic data, no network."""
import numpy as np
import pandas as pd
import pytest

from src.i_pipeline import paths
from src.k_discovery import discovery as D


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    for sub in ("market", "processed/reddit/by_day", "discovery", "market/news"):
        (data / sub).mkdir(parents=True)
    monkeypatch.setattr(paths, "prices_path", data / "market" / "prices_daily.csv")
    monkeypatch.setattr(paths, "reddit_daily_path", data / "processed/reddit/by_day/reddit_daily_all.csv")
    monkeypatch.setattr(paths, "news_dir", data / "market" / "news")
    monkeypatch.setattr(paths, "discovery_dir", data / "discovery")
    monkeypatch.setattr(paths, "membership_path", data / "market" / "none.csv")
    monkeypatch.setattr(paths, "ensure_dirs", lambda: None)
    D._SPY_CACHE.clear()
    dates = pd.bdate_range("2026-06-01", periods=90)
    spy = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "ticker": "SPY", "open": 500.0, "high": 500.0, "low": 500.0,
                        "close": 500.0, "adj_close": 500.0, "volume": 1e8})
    spy.to_csv(paths.prices_path, index=False)

    rows = []
    for i, d in enumerate(dates):
        rows.append({"date": d.strftime("%Y-%m-%d"), "ticker": "AAPL", "mention_count": 20, "total_engagement": 100,
                     "avg_sentiment": 0, "boost_score_sum": 0, "subreddit_diversity": 5, "weighted_sentiment": 0})
        if i >= 84:  # quiet for 84 days, then 3 mentions a day in 3 subreddits
            for t in ("ZZZQ", "FUNDX", "TINYQ"):
                rows.append({"date": d.strftime("%Y-%m-%d"), "ticker": t, "mention_count": 3, "total_engagement": 10,
                             "avg_sentiment": 0, "boost_score_sum": 0, "subreddit_diversity": 3, "weighted_sentiment": 0})
        elif i % 10 == 0:
            rows.append({"date": d.strftime("%Y-%m-%d"), "ticker": "ZZZQ", "mention_count": 1, "total_engagement": 1,
                         "avg_sentiment": 0, "boost_score_sum": 0, "subreddit_diversity": 1, "weighted_sentiment": 0})
    pd.DataFrame(rows).to_csv(paths.reddit_daily_path, index=False)

    def download(symbols, start):
        out = []
        for t in symbols:
            if t == "TINYQ":   # trades, but far too thin
                px, vol = 1.0, 1000
            else:
                px, vol = 20.0, 1e6
            rng = np.random.default_rng(len(t))
            close = px * np.cumprod(1 + rng.normal(0.01 if t == "ZZZQ" else 0, 0.001, len(dates)))
            out.append(pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "ticker": t, "open": close, "high": close, "low": close,
                                     "close": close, "adj_close": close, "volume": vol}))
        return pd.concat(out) if out else pd.DataFrame()

    meta = lambda s: {"quoteType": "ETF" if s == "FUNDX" else "EQUITY", "shortName": s}
    return dates, download, meta


def test_finds_accelerating_non_core_name(env):
    dates, download, meta = env
    cal = D.trading_calendar()
    att = D.attention_table(cal)
    c = D.candidates(att, cal[-1], D.core_symbols(), D.blocked_words())
    assert "ZZZQ" in set(c["ticker"])
    assert "AAPL" not in set(c["ticker"])          # core names are never discovery candidates


def test_update_filters_and_sleeve(env):
    dates, download, meta = env
    r = D.update(replay_days=10, download=download, meta_lookup=meta)
    picks = pd.read_csv(D.files()["picks"])
    assert set(picks["ticker"]) == {"ZZZQ"}         # FUNDX is an ETF, TINYQ is too illiquid
    assert set(picks["origin"]) <= {"live", "replay"}
    # everything lives under data/discovery (the core ledger and paper book never see these picks).
    assert all(p.parent == paths.discovery_dir for p in D.files().values())
    assert r["recorded"] >= 1


def test_resolve_scores_vs_spy(env, monkeypatch):
    dates, download, meta = env
    cal = D.trading_calendar()
    pd.DataFrame([{"date": cal[-20].strftime("%Y-%m-%d"), "ticker": "ZZZQ", "score": 1, "recent_mentions": 9, "base_rate": 0.1,
                   "ratio": 10, "sources": 3, "news_recent": 0, "price": 20, "dollar_vol_20d": 2e7, "origin": "live", "rules": "1"}]
                 ).to_csv(D.files()["picks"], index=False)
    px = download(["ZZZQ"], "2026-01-01")
    px["date"] = pd.to_datetime(px["date"])
    new = D.resolve(px, cal, None, today=cal[-1])
    assert len(new) == 1
    assert new["excess_5d"].iloc[0] > 0.03          # ~1%/day drift, SPY flat
    s = D.sleeve_summary()
    assert s["n_picks"] == 1 and s["mean_excess_5d_%"] > 3


def test_pending_pick_prices_refreshed_after_attention_fades(env):
    dates, download, meta = env
    cal = D.trading_calendar()
    pd.DataFrame([{"date": cal[-20].strftime("%Y-%m-%d"), "ticker": "OLDQ", "score": 1, "recent_mentions": 9, "base_rate": 0.1,
                   "ratio": 10, "sources": 3, "news_recent": 0, "price": 20, "dollar_vol_20d": 2e7, "origin": "live", "rules": "1"}]
                 ).to_csv(D.files()["picks"], index=False)
    asked = []
    def dl(symbols, start):
        asked.extend(symbols)
        return download(symbols, start)
    D.update(replay_days=0, download=dl, meta_lookup=meta)
    assert "OLDQ" in asked                          # no longer accelerating, but still waiting to resolve
    out = pd.read_csv(D.files()["outcomes"])
    assert "OLDQ" in set(out["ticker"])


def test_picks_go_to_paper_sleeve_not_core_ledger(env, tmp_path, monkeypatch):
    from src.h_trade.paper_trader import _picks
    from src.j_ledger.ledger import model_predictions
    monkeypatch.setattr(paths, "signals_dir", tmp_path / "signals")
    (tmp_path / "signals").mkdir()
    day = pd.Timestamp("2026-10-02")
    core = pd.DataFrame({"ticker": ["AAPL", "MSFT"], "date": "2026-10-02", "score": [1.0, 0.5], "rank": [1, 2],
                         "pick": [True, True], "inputs_used": "price.ret_5d(-)"})
    core.to_csv(paths.signals_dir / "signals_20261002.csv", index=False)
    tonight = pd.DataFrame({"ticker": ["ZZZQ"], "score": [2.0]})
    assert D.publish_to_signals(tonight, day) == 1
    assert D.publish_to_signals(tonight, day) == 1      # re-run replaces, doesn't duplicate
    sig = pd.read_csv(paths.signals_dir / "signals_20261002.csv")
    assert list(sig["sleeve"]) == ["core", "core", "discovery"] and sig["rank"].iloc[-1] == 3
    p = _picks(sig)
    assert dict(zip(p["ticker"], p["sleeve"]))["ZZZQ"] == "discovery"
    assert "ZZZQ" not in set(model_predictions(sig)["ticker"])   # core ledger never sees discovery picks
    monkeypatch.setenv("RTSA_DISCOVERY_PAPER", "0")
    assert D.publish_to_signals(tonight, day) == 0
