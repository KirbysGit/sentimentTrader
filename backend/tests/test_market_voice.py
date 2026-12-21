"""Market voice (Cense Market page): attention across platforms, top stories paired with moves, sub-markets vs SPY.
Synthetic files only, no network."""
import gzip
import json

import numpy as np
import pandas as pd
import pytest

from src.i_pipeline import paths
from src.n_dashboard import voice as V

DAYS = pd.bdate_range("2026-10-01", "2026-12-11")
LAST = DAYS[-1]


def _setup(tmp, monkeypatch, archive=True):
    for name in ("market_dir", "reports_dir"):
        (tmp / name).mkdir(exist_ok=True)
        monkeypatch.setattr(paths, name, tmp / name)
    monkeypatch.setattr(paths, "data_dir", tmp)
    monkeypatch.setattr(paths, "prices_path", tmp / "market_dir" / "prices.csv")
    monkeypatch.setattr(paths, "sectors_path", tmp / "market_dir" / "sectors.csv")
    monkeypatch.setattr(paths, "reddit_daily_path", tmp / "reddit_daily_all.csv")
    monkeypatch.setattr(paths, "news_dir", tmp / "news")
    from src.m_graph import industry
    monkeypatch.setattr(industry, "industries_path", tmp / "industries.csv")
    rng = np.random.default_rng(1)
    rows = []
    tickers = ["SPY", "XLK", "XLE", "IWM", "QQQ", "AAA", "BBB", "CCC", "SMOL"]
    for t in tickers:
        r = rng.normal(0, 0.005, len(DAYS))
        if t == "AAA":
            r[-1] = 0.08          # AAA jumps 8% on the last session
        if t == "XLK":
            r[-5:] += 0.004
        px = 100 * np.cumprod(1 + r)
        rows += [{"date": d.date().isoformat(), "ticker": t, "close": p, "adj_close": p} for d, p in zip(DAYS, px)]
    pd.DataFrame(rows).to_csv(paths.prices_path, index=False)
    pd.DataFrame({"ticker": ["AAA", "BBB", "CCC"], "sector": ["Information Technology", "Information Technology", "Energy"]}).to_csv(paths.sectors_path, index=False)
    pd.DataFrame({"date": ["2026-11-28"], "tickers": ["SMOL,TINY"], "source": ["test"]}).to_csv(tmp / "market_dir" / "smallcap_membership.csv", index=False)
    # Reddit: BBB is always loud; AAA goes from quiet to loud in the last 3 days
    rd = []
    for d in pd.date_range(LAST - pd.Timedelta(days=40), LAST):
        recent = d > LAST - pd.Timedelta(days=3)
        rd += [{"date": d.date().isoformat(), "ticker": "BBB", "mention_count": 40},
               {"date": d.date().isoformat(), "ticker": "AAA", "mention_count": 30 if recent else 2},
               {"date": d.date().isoformat(), "ticker": "CCC", "mention_count": 5}]
    pd.DataFrame(rd).to_csv(paths.reddit_daily_path, index=False)
    if archive:
        for kind, auth in (("stocktwits", 8), ("bluesky", 4)):
            for i in range(3):
                d = (LAST - pd.Timedelta(days=i)).date().isoformat()
                f = tmp / "social_archive" / d[:7] / kind / f"{d}.csv.gz"
                f.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([{"platform": kind, "id": f"{kind}{d}{j}", "author_id": f"u{j % auth}", "created_utc": f"{d}T15:00:00Z",
                               "collected_utc": f"{d}T23:00:00Z", "tickers": "AAA" if j % 2 else "AAA|BBB"} for j in range(20)]
                             ).to_csv(f, index=False, compression="gzip")
    (tmp / "news").mkdir(exist_ok=True)
    t0 = pd.Timestamp(LAST.date()).tz_localize("America/New_York") + pd.Timedelta(hours=10)
    news = [
        {"id": "1", "created_at": t0.tz_convert("UTC").isoformat(), "headline": "AAA wins giant cloud contract with federal agency",
         "summary": "AAA signed a multi-year deal.", "symbols": "AAA", "source": "benzinga", "author": "x"},
        {"id": "2", "created_at": (t0 + pd.Timedelta(hours=1)).tz_convert("UTC").isoformat(), "headline": "AAA cloud contract with federal agency: details",
         "summary": "", "symbols": "AAA", "source": "benzinga", "author": "y"},
        {"id": "3", "created_at": (t0 + pd.Timedelta(hours=2)).tz_convert("UTC").isoformat(), "headline": "10 stocks moving in Thursday's mid-day session",
         "summary": "", "symbols": "AAA|BBB", "source": "benzinga", "author": "z"},
        {"id": "4", "created_at": (t0 + pd.Timedelta(hours=8)).tz_convert("UTC").isoformat(), "headline": "CCC reports quarterly results after the bell",
         "summary": "", "symbols": "CCC", "source": "benzinga", "author": "z"},
        {"id": "5", "created_at": (t0 + pd.Timedelta(hours=3)).tz_convert("UTC").isoformat(), "headline": "ZZZZ microcap announces press release",
         "summary": "", "symbols": "ZZZZ", "source": "globenewswire", "author": "z"},
        {"id": "6", "created_at": (t0 - pd.Timedelta(days=3)).tz_convert("UTC").isoformat(), "headline": "Old AAA headline",
         "summary": "", "symbols": "AAA", "source": "benzinga", "author": "z"},
    ]
    pd.DataFrame(news).to_csv(tmp / "news" / f"news_{LAST:%Y%m}.csv.gz", index=False, compression="gzip")
    monkeypatch.setattr(V, "_now", lambda: (LAST + pd.Timedelta(hours=30)).tz_localize("UTC"))


def test_voice_folds_platforms_and_pairs_news_with_moves(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    v = V.build_section()
    assert v["display_only"] is True
    assert v["prices_through"] == LAST.date().isoformat()
    assert set(v["coverage"]) == {"reddit", "stocktwits", "bluesky"}
    assert v["coverage"]["reddit"]["has_normal"] and not v["coverage"]["stocktwits"]["has_normal"]   # 3 days of history
    att = {a["ticker"]: a for a in v["attention"]}
    assert "AAA" in att and "rising" in att["AAA"]["why"] and att["AAA"]["ratio"] > 5
    assert set(att["AAA"]["platforms"]) == {"reddit", "stocktwits", "bluesky"}
    assert v["attention"][0]["ticker"] == "AAA"          # most platforms first
    assert att["AAA"]["vs_spy_1d"] > 5
    # stories: the two AAA headlines are one story, the roundup and the unknown micro-cap are dropped,
    # an after-close headline waits for the next session, the old one is out of the window
    heads = [s["headline"] for s in v["stories"]]
    assert heads[0].startswith("AAA wins") and v["stories"][0]["articles"] == 2
    assert v["stories"][0]["reaction"] == "jumped"
    assert not any("mid-day" in h or "ZZZZ" in h or "Old" in h for h in heads)
    assert not any(h.startswith("CCC") for h in heads)         # after the close: its own list, not ranked with the session
    ccc = next(s for s in v["after_close"] if s["headline"].startswith("CCC"))
    assert ccc["pending"] and ccc["reaction"] == "next session" and ccc["tickers"][0]["vs_spy_1d"] is None
    # sub-markets: funds vs SPY, the crowd's favorites basket, talk share per sector
    g = {x["key"]: x for x in v["groups"]}
    assert {"smallcap", "nasdaq", "Information Technology", "Energy", "favorites"} <= set(g)
    assert g["Information Technology"]["voice_%"] > g["Energy"]["voice_%"]
    assert g["Information Technology"]["loudest"][0] in ("AAA", "BBB")
    mv = {m["ticker"]: m for m in v["movers"]}
    assert mv["AAA"]["came_with"] == "news and crowd"
    assert v["summary"] and v["summary"][0].startswith("SPY")
    json.dumps(v)   # serializable


def test_rebuild_without_archive_reuses_the_nightly_section(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    first = V.section()
    assert V.voice_path().exists() and first["coverage"]["stocktwits"]
    import shutil
    shutil.rmtree(tmp_path / "social_archive")
    again = V.section()
    assert again.get("reused") and again["coverage"]["stocktwits"] == first["coverage"]["stocktwits"]


def test_voice_without_social_or_news_still_shows_the_market(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, archive=False)
    paths.reddit_daily_path.unlink()
    for f in (tmp_path / "news").glob("*"):
        f.unlink()
    v = V.build_section()
    assert v["attention"] == [] and v["stories"] == []
    assert v["spy"]["ret_1d"] is not None and any(x["key"] == "smallcap" for x in v["groups"])


def test_session_close_knows_early_closes_and_weekend_news_counts():
    assert V._session_close(pd.Timestamp("2026-11-27")).tz_convert("America/New_York").hour == 13   # day after Thanksgiving
    assert V._session_close(pd.Timestamp("2026-12-24")).tz_convert("America/New_York").hour == 13
    assert V._session_close(pd.Timestamp("2026-12-11")).tz_convert("America/New_York").hour == 16
    # a Friday after-close headline belongs to Monday's session, even when it is more than 3 days old by Monday night
    days = pd.DatetimeIndex(["2026-12-11", "2026-12-14"])
    n = pd.DataFrame([{"id": "1", "created_at": pd.Timestamp("2026-12-11 22:00", tz="UTC"), "headline": "AAA signs a big deal",
                       "summary": "", "source": "x", "syms": ["AAA"]}])
    moves = pd.DataFrame({"ret_1d": [4.0, 0.0], "vs_spy_1d": [4.0, 0.0], "vs_spy_5d": [1.0, 0.0]}, index=["AAA", "SPY"])
    st = V.stories(n, days, moves, pd.DataFrame(), {"AAA"})
    assert st and st[0]["tickers"][0]["vs_spy_1d"] == 4.0 and not st[0]["pending"]


def test_tickerless_macro_news_and_platform_agreement(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    f = next((tmp_path / "news").glob("*.csv.gz"))
    n = pd.read_csv(f, dtype={"id": str})
    t0 = pd.Timestamp(LAST.date()).tz_localize("America/New_York") + pd.Timedelta(hours=11)
    n = pd.concat([n, pd.DataFrame([{"id": "9", "created_at": t0.tz_convert("UTC").isoformat(), "headline": "Fed holds rates steady",
                                     "summary": "", "symbols": np.nan, "source": "benzinga", "author": "z"}])])
    n.to_csv(f, index=False, compression="gzip")
    v = V.build_section()
    macro = next(s for s in v["stories"] if s["headline"].startswith("Fed"))
    assert macro["macro"] and macro["tickers"] == [] and macro["spy_1d"] is not None
    # platform marks = platforms where the name is loud or rising there, not just mentioned
    att, _ = V.attention_table()
    for a in v["attention"]:
        assert all(bool(att.loc[a["ticker"], f"{k}_agrees"]) for k in a["platforms"])


def test_rebuild_with_a_newer_prices_date_does_not_reuse_old_social(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    V.section()
    import shutil
    shutil.rmtree(tmp_path / "social_archive")
    p = paths.prices_path
    d = pd.read_csv(p)
    extra = d[d["date"] == d["date"].max()].assign(date=(LAST + pd.offsets.BDay(1)).date().isoformat())
    pd.concat([d, extra]).to_csv(p, index=False)
    again = V.section()
    assert not again.get("reused") and again.get("social_missing")
