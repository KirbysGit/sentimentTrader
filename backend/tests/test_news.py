"""News source: timing, walk-forward (no peeking) and that the reaction model learns a planted effect.
Runs on synthetic fixtures, so no Alpaca keys or network are needed."""
import numpy as np
import pandas as pd
import pytest

from src.i_pipeline import news as N
from src.i_pipeline.registry import BuildContext
from src.i_pipeline.sources.news import NewsSource


def make_ctx(n_days=320, tickers=None, seed=0):
    rng = np.random.default_rng(seed)
    tickers = tickers or [f"T{i:02d}" for i in range(30)]
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    rets = pd.DataFrame(rng.normal(0, 0.01, (n_days, len(tickers))), index=dates, columns=tickers)
    bench = pd.Series(rng.normal(0, 0.005, n_days), index=dates)
    return dates, tickers, rets, bench


def to_ctx(dates, tickers, rets, bench):
    close = (1 + rets).cumprod() * 100
    bclose = (1 + bench).cumprod() * 100
    ctx = BuildContext(dates=dates, tickers=tickers, open=close, high=close, low=close, close=close,
                       volume=close * 0 + 1e6)
    ctx.extras["benchmark_close"] = bclose
    return ctx


def planted_news(dates, tickers, rets, bench, per_day=12, seed=1):
    """Headlines at 10:00 ET; 'beats' days get +3% excess, 'misses' days -3%, 'update' days nothing."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in dates[1:]:
        for t in rng.choice(tickers, per_day, replace=False):
            kind = rng.choice(["beats", "misses", "update"])
            if kind == "beats":
                rets.loc[d, t] += 0.03
            elif kind == "misses":
                rets.loc[d, t] -= 0.03
            ts = pd.Timestamp(d.strftime("%Y-%m-%d") + " 10:00", tz="America/New_York").tz_convert("UTC")
            rows.append({"id": f"{d:%Y%m%d}{t}", "created_at": ts, "headline": f"{t} {kind} quarterly estimates analysts say",
                         "summary": "", "symbols": t, "source": "benzinga", "author": ""})
    return pd.DataFrame(rows)


def test_timing_decision_and_event_day():
    cal = pd.bdate_range("2024-03-04", periods=5)  # Mon..Fri
    ts = pd.Series(pd.to_datetime([
        "2024-03-04 14:00",   # Mon 9 AM ET   -> event Mon, decision Mon
        "2024-03-04 21:30",   # Mon 4:30 PM   -> event Tue (after close), decision Mon (before 6 PM run)
        "2024-03-04 23:30",   # Mon 6:30 PM   -> event Tue, decision Tue
        "2024-03-09 15:00",   # Saturday      -> both Monday... next trading day in cal is beyond -> NaT
    ], utc=True))
    d = N.assign_days(ts, cal)
    assert list(d["event_day"][:3]) == [cal[0], cal[1], cal[1]]
    assert list(d["decision_day"][:3]) == [cal[0], cal[0], cal[1]]
    assert pd.isna(d["event_day"].iloc[3])


def test_roundups_dropped_and_universe_filter():
    df = pd.DataFrame({"id": ["1", "2", "3"], "created_at": pd.to_datetime(["2024-01-02"] * 3, utc=True),
                       "headline": ["a", "b", "c"], "summary": "", "source": "", "author": "",
                       "symbols": ["AAPL", "AAPL|MSFT|NVDA|AMD", "BRK.B|ZZZZ"]})
    ex = N.explode_symbols(df, ["AAPL", "MSFT", "BRK-B"])
    assert sorted(zip(ex["id"], ex["ticker"])) == [("1", "AAPL"), ("3", "BRK-B")]


@pytest.fixture
def planted(monkeypatch):
    monkeypatch.setattr(N, "MIN_TRAIN_ROWS", 300)
    dates, tickers, rets, bench = make_ctx()
    raw = planted_news(dates, tickers, rets, bench)
    return to_ctx(dates, tickers, rets, bench), raw


def test_model_learns_planted_reaction(planted):
    ctx, raw = planted
    ex = N.explode_symbols(raw, ctx.tickers)
    ex = N.attach_reactions(ex, ctx.close, ctx.extras["benchmark_close"])
    assert ex.loc[ex["headline"].str.contains("beats"), "reaction"].mean() > 0.02
    ex = N.walk_forward_predictions(ex)
    late = ex[ex["decision_day"] >= ctx.dates[200]]
    b = late.loc[late["headline"].str.contains("beats"), "pred_reaction"].mean()
    m = late.loc[late["headline"].str.contains("misses"), "pred_reaction"].mean()
    assert b > 0.01 and m < -0.01
    w = N.term_weights(ex.attrs["last_model"]).set_index("term")
    assert w.loc["beats", "weight_bps"] > 0 > w.loc["misses", "weight_bps"]
    # first month has no past to learn from -> no prediction (never a peek at the future).
    assert ex.loc[ex["decision_day"] < ctx.dates[21], "pred_reaction"].isna().all()


def test_walk_forward_ignores_the_future(planted):
    ctx, raw = planted
    ex = N.attach_reactions(N.explode_symbols(raw, ctx.tickers), ctx.close, ctx.extras["benchmark_close"])
    cut = pd.Timestamp("2023-09-01")
    a = N.walk_forward_predictions(ex)
    scrambled = ex.copy()
    later = scrambled["event_day"] >= cut
    scrambled.loc[later, "reaction"] = -scrambled.loc[later, "reaction"]   # flip every future reaction
    b = N.walk_forward_predictions(scrambled)
    before = a["decision_day"] < cut
    np.testing.assert_allclose(a.loc[before, "pred_reaction"], b.loc[before, "pred_reaction"])


def test_source_features_shape_and_missing_semantics(planted):
    ctx, raw = planted
    out = NewsSource().build_from(ctx, raw, save=False).set_index(["date", "ticker"])
    assert set(out.columns) == {f"news.{k}" for k in NewsSource.features}
    first = ctx.dates[0]
    assert out.loc[first, "news.count"].isna().all()          # before the first headline: missing
    mid = ctx.dates[100]
    c = out.loc[mid, "news.count"]
    assert (c.fillna(-1) >= 0).all() and (c == 0).any()       # covered day: no news = 0, not NaN
    # realized reaction appears only where there was news that day.
    r = out.loc[mid, "news.reaction_1d"]
    assert r.notna().sum() == (c > 0).sum()


class FakeResp:
    def __init__(self, status, js=None):
        self.status_code, self._js = status, js or {}

    def json(self):
        return self._js

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    """Two pages of the documented v1beta1/news response, with one rate-limit hiccup in between."""
    def __init__(self):
        self.calls = []
        self.queue = [
            FakeResp(200, {"news": [{"id": 1, "headline": "AAPL beats", "created_at": "2024-01-02T14:00:00Z",
                                     "symbols": ["AAPL"], "source": "benzinga", "author": "x", "summary": ""}],
                           "next_page_token": "abc"}),
            FakeResp(429),
            FakeResp(200, {"news": [{"id": 2, "headline": "MSFT misses", "created_at": "2024-01-02T15:00:00Z",
                                     "symbols": ["MSFT", "AAPL"], "source": "benzinga", "author": "y", "summary": ""}],
                           "next_page_token": None}),
        ]

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(dict(params))
        return self.queue.pop(0)


def test_fetch_paginates_and_retries(monkeypatch):
    monkeypatch.setattr(N.time, "sleep", lambda s: None)
    from datetime import datetime
    s = FakeSession()
    df = N.fetch_news_range(datetime(2024, 1, 1), datetime(2024, 1, 3), session=s, headers={"k": "v"})
    assert list(df["id"]) == [1, 2] and df["symbols"].iloc[1] == "MSFT|AAPL"
    assert s.calls[-1]["page_token"] == "abc" and len(s.calls) == 3


def test_no_keys_is_a_clean_skip(monkeypatch, tmp_path):
    monkeypatch.setattr(N, "alpaca_keys", lambda: None)
    assert N.fetch_news(verbose=False) == 0


def test_after_close_headline_on_latest_day_is_kept(planted):
    ctx, raw = planted
    last = ctx.dates[-1]
    ts = pd.Timestamp(last.strftime("%Y-%m-%d") + " 17:00", tz="America/New_York").tz_convert("UTC")
    extra = pd.DataFrame([{"id": "late", "created_at": ts, "headline": "T01 beats estimates", "summary": "",
                           "symbols": "T01", "source": "benzinga", "author": ""}])
    ex = N.attach_reactions(N.explode_symbols(pd.concat([raw, extra]), ctx.tickers), ctx.close, ctx.extras["benchmark_close"])
    row = ex[ex["id"] == "late"].iloc[0]
    assert row["decision_day"] == last and pd.isna(row["event_day"]) and pd.isna(row["reaction"])


def test_fetch_accepts_plain_and_utc_dates(monkeypatch, tmp_path):
    monkeypatch.setattr(N, "alpaca_keys", lambda: {"k": "v"})
    monkeypatch.setattr(N.paths, "news_dir", tmp_path)
    seen = []
    monkeypatch.setattr(N, "fetch_news_range", lambda s, e, **kw: seen.append(s) or pd.DataFrame(columns=N.NEWS_COLS))
    for start in ("2026-10-15", "2026-10-15T00:00:00Z"):
        seen.clear()
        N.fetch_news(start=start, verbose=False)
        assert seen and seen[0].isoformat().startswith("2026-10-15")
