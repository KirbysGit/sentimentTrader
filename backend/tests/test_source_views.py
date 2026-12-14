"""Source views (Scrip Research > Sources): per-subreddit activity, voice and names, early cross-subreddit spread with
news timing, Stocktwits / Bluesky / news views. Synthetic files only, no network."""
import json

import numpy as np
import pandas as pd

from src.i_pipeline import paths
from src.n_dashboard import sources as S

LAST = pd.Timestamp("2026-12-11")
NOW = (LAST + pd.Timedelta(hours=30)).tz_localize("UTC")


def _post(i, sub, day, text, author, tags="", flair="", score=5, comments=2):
    t = (pd.Timestamp(day) + pd.Timedelta(hours=15)).tz_localize("America/New_York").tz_convert("UTC")
    return {"platform": "reddit", "id": f"t3_{sub}{i}", "author_id": author, "author_name": author,
            "created_utc": t.isoformat(), "collected_utc": t.isoformat(), "community": sub.lower(), "text": text,
            "tickers": "", "tags": tags, "tag_version": "tags-v1", "title": text.split("\n")[0], "flair": flair,
            "score": score, "upvote_ratio": 0.9, "num_comments": comments, "is_self": True, "domain": "",
            "over_18": False, "stickied": False, "permalink": f"/r/{sub}/comments/{i}/x/"}


def _write(tmp, kind, rows):
    df = pd.DataFrame(rows)
    df["day"] = pd.to_datetime(df.get("collected_utc", df.get("created_utc")), utc=True).dt.strftime("%Y-%m-%d")
    for d, g in df.groupby("day"):
        f = tmp / "social_archive" / d[:7] / kind / f"{d}.csv.gz"
        f.parent.mkdir(parents=True, exist_ok=True)
        g.drop(columns="day").to_csv(f, index=False, compression="gzip")


def _setup(tmp, monkeypatch, news=True):
    for name in ("market_dir", "reports_dir"):
        (tmp / name).mkdir(exist_ok=True)
        monkeypatch.setattr(paths, name, tmp / name)
    monkeypatch.setattr(paths, "data_dir", tmp)
    monkeypatch.setattr(paths, "prices_path", tmp / "market_dir" / "prices.csv")
    monkeypatch.setattr(paths, "news_dir", tmp / "news")
    monkeypatch.setattr(S, "_now", lambda: NOW)
    import src.l_nlp.texts as T
    # the 7 core subreddits' processed posts (before the archive): no author ids, tickers from post_tickers_all.csv
    monkeypatch.setattr(T, "posts_path", tmp / "posts_all.csv")
    monkeypatch.setattr(T, "post_tickers_path", tmp / "post_tickers_all.csv")
    monkeypatch.setattr(T, "backfill_tickers_path", tmp / "none.csv.gz")
    core = [{"post_id": f"old{k}", "created_at": f"{(LAST - pd.Timedelta(days=25 - 5 * k)).date()} 14:00:00", "subreddit": "investing",
             "title": "Long term MSFT holders?", "text": "thoughts", "engagement": 3} for k in range(5)]
    pd.DataFrame(core).to_csv(T.posts_path, index=False)
    pd.DataFrame({"post_id": [c["post_id"] for c in core], "ticker": "MSFT"}).to_csv(T.post_tickers_path, index=False)
    rows, i = [], 0
    days = pd.date_range(LAST - pd.Timedelta(days=20), LAST)
    for d in days:
        recent = d > LAST - pd.Timedelta(days=3)
        # wallstreetbets: loud NVDA every day, meme-heavy, bullish rockets; doubles in the last 3 days
        for k in range(6 if recent else 3):
            i += 1
            rows.append(_post(i, "wallstreetbets", d, "NVDA to the moon 🚀🚀 tendies incoming, calls printing", f"u{k}",
                              tags="meme|hype", flair="YOLO", score=50 + k, comments=10))
        # stocks: plain questions about AAPL
        for k in range(3):
            i += 1
            rows.append(_post(i, "stocks", d, "Should I buy AAPL here? Thoughts on valuation", f"s{k}", tags="question",
                              flair="Question"))
        # pennystocks: quiet chatter
        i += 1
        rows.append(_post(i, "pennystocks", d, "Watching some small names today", "p1"))
    # 16 loud names in the last 3 days (the loudest 15 never count as "early")
    loud = ["MSFT", "AMZN", "META", "GOOGL", "AMD", "INTC", "PLTR", "TSLA", "NFLX", "ORCL", "CRM", "ADBE", "QCOM", "AVGO", "MU", "SHOP"]
    for j, tk in enumerate(loud):
        for k in range(6):
            i += 1
            rows.append(_post(i, "wallstreetbets", LAST - pd.Timedelta(days=k % 3), f"{tk} calls are printing", f"l{j}{k}", tags="meme"))
    # AARD: never mentioned before, then 4 different people in 4 subreddits over the last 3 days (early spread)
    for j, (sub, who) in enumerate([("pennystocks", "a1"), ("smallstreetbets", "a2"), ("stocks", "a3"), ("wallstreetbets", "a4")]):
        d = LAST - pd.Timedelta(days=2 - min(j, 2))
        rows.append(_post(1000 + j, sub, d, f"AARD quietly building, small float, nobody talking yet", who))
    # AAPG: one account cross-posting to three subreddits (not a crowd)
    for j, sub in enumerate(["pennystocks", "options", "Daytrading"]):
        rows.append(_post(2000 + j, sub, LAST, "AAPG is the next big one, buy now", "spammer"))
    _write(tmp, "reddit_posts", rows)
    st = []
    for d in pd.date_range(LAST - pd.Timedelta(days=12), LAST):
        for k in range(12 if d > LAST - pd.Timedelta(days=3) else 3):
            st.append({"platform": "stocktwits", "id": f"st{d:%m%d}{k}", "author_id": f"x{k}", "created_utc": f"{d.date()}T15:00:00Z",
                       "collected_utc": f"{d.date()}T23:00:00Z", "tickers": "NVDA", "sentiment": "Bullish" if k % 3 else "Bearish"})
    _write(tmp, "stocktwits", st)
    bs = [{"platform": "bluesky", "id": f"bs{k}", "author_id": f"b{k}", "created_utc": f"{LAST.date()}T15:00:00Z",
           "indexed_utc": f"{LAST.date()}T15:00:05Z", "collected_utc": f"{LAST.date()}T23:00:00Z",
           "tickers": "NVDA" if k < 4 else "AARD", "query": "$NVDA" if k < 4 else "short squeeze",
           "text": "talking about $NVDA" if k < 4 else "$AARD squeeze setup", "likes": 1, "backfill": False} for k in range(7)]
    _write(tmp, "bluesky", bs)
    # prices: AARD and NVDA flat, SPY flat
    pr = []
    for d in pd.bdate_range(LAST - pd.Timedelta(days=14), LAST):
        for t in ("SPY", "NVDA", "AARD", "AAPL"):
            pr.append({"date": d.date().isoformat(), "ticker": t, "close": 100.0 + (2.0 if t == "AARD" and d == LAST else 0), "adj_close": None})
    pd.DataFrame(pr).to_csv(paths.prices_path, index=False)
    (tmp / "news").mkdir(exist_ok=True)
    if news:
        t0 = (LAST + pd.Timedelta(hours=18)).tz_localize("America/New_York").tz_convert("UTC")
        nw = [{"id": "1", "created_at": t0.isoformat(), "headline": "AARD announces partnership with major retailer",
               "summary": "", "symbols": "AARD", "source": "benzinga", "author": "x"},
              {"id": "2", "created_at": (t0 - pd.Timedelta(days=5)).isoformat(), "headline": "AAPL unveils new product line",
               "summary": "", "symbols": "AAPL", "source": "reuters", "author": "x"},
              {"id": "3", "created_at": t0.isoformat(), "headline": "10 stocks moving in after-hours", "summary": "",
               "symbols": "AARD|NVDA|AAPL|SPY", "source": "benzinga", "author": "x"}]
        pd.DataFrame(nw).to_csv(tmp / "news" / "news_202612.csv.gz", index=False, compression="gzip")


def test_reader_needs_listing_and_passes_collision_gate():
    got = S.read_tickers("IMO the CEO said NVDA and $aard look good, DD inside. AAPL too. THE END")
    assert "NVDA" in got and "AARD" in got and "AAPL" in got
    assert not {"IMO", "CEO", "DD", "THE", "END"} & set(got)


def test_every_subreddit_listed_with_activity_voice_and_names(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    out = S.section()
    R = out["reddit"]
    from src.a_social.reddit_archive import SUBS
    assert [s["name"] for s in R["subs"]] == SUBS            # all 22, in the configured order
    wsb = next(s for s in R["subs"] if s["key"] == "wallstreetbets")
    assert wsb["tier"] == "core" and wsb["vs_normal"] > 1.5   # doubled vs its own normal
    assert wsb["popular"][0]["ticker"] == "NVDA" and wsb["authors_unknown_3d"] == 0
    inv = next(s for s in R["subs"] if s["key"] == "investing")
    assert inv["history_days"] >= 5 and inv["authors_3d"] == 0      # core-only posts: no author on file, no "people"
    assert "Meme-heavy" in wsb["voice"]["sentence"] and wsb["voice"]["shares"]["meme"] > 80
    assert wsb["flairs"][0]["flair"] == "YOLO" and wsb["top_posts"][0]["url"].startswith("https://www.reddit.com/r/")
    stocks = next(s for s in R["subs"] if s["key"] == "stocks")
    assert "questions" in stocks["voice"]["sentence"]
    penny = next(s for s in R["subs"] if s["key"] == "pennystocks")
    assert penny["tier"] == "archive"
    empty = next(s for s in R["subs"] if s["key"] == "spacs")
    assert empty["posts_3d"] == 0 and empty["voice"]["sentence"].startswith("Too few")
    assert out["display_only"] and "Preventative" in out["standard"]
    assert json.loads(json.dumps(out, allow_nan=False, default=str))   # the dashboard JSON can't carry NaN


def test_early_spread_finds_quiet_cross_sub_names_and_news_timing(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    sp = {r["ticker"]: r for r in S.section()["reddit"]["spread"]}
    assert "NVDA" not in sp                                   # loud already: not "early"
    a = sp["AARD"]
    assert a["n_subs"] == 4 and a["authors"] == 4 and a["who"] == "several people"
    assert set(a["new_subs"]) >= {"stocks", "wallstreetbets"}  # subreddits with history that never named it before
    assert a["timing"] == "talk came first" and a["lead_h"] > 24   # the headline came after the talk
    assert a["first_sub"] == "pennystocks" and a["examples"]
    one = sp["AAPG"]
    assert one["authors"] == 1 and one["who"] == "one account"
    assert "MSFT" not in sp                                   # loud (top 15), even though it is in 2+ subreddits
    assert list(sp).index("AARD") < list(sp).index("AAPG")   # a real crowd ranks above one cross-poster


def test_other_sources_and_news_crowd_first(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    out = S.section()
    st = out["stocktwits"]
    assert st["loud"][0]["ticker"] == "NVDA" and st["bull_%"] > 50 and st["rising"][0]["ticker"] == "NVDA"
    bs = out["bluesky"]
    assert bs["asked_about"] == 1 and [f["ticker"] for f in bs["theme_found"]] == ["AARD"]
    assert bs["theme_found"][0]["phrase"] == "short squeeze" and "text" not in json.dumps(bs["theme_found"])
    nw = out["news"]
    first = {r["ticker"]: r for r in nw["crowd_first"]}
    assert "AARD" in first and first["AARD"]["subs_before"] >= 2
    assert nw["minor_%"] > 0 and nw["publishers"]


def test_steady_crowd_is_not_rising_and_followups_are_not_first(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    # the same 10 Stocktwits authors post about SOFI every day: steady, not rising
    st = [{"platform": "stocktwits", "id": f"so{d:%m%d}{k}", "author_id": f"y{k}", "created_utc": f"{d.date()}T15:00:00Z",
           "collected_utc": f"{d.date()}T23:00:00Z", "tickers": "SOFI", "sentiment": ""}
          for d in pd.date_range(LAST - pd.Timedelta(days=30), LAST) for k in range(10)]
    _write(tmp_path, "stocktwits", st)
    sofi = next(r for r in S.stocktwits_section()["loud"] if r["ticker"] == "SOFI")
    assert 0.8 < sofi["vs_normal"] < 1.25
    # AAPL: story broke 5 days ago, posts after it, a follow-up headline in the window -> not "crowd first"
    t = (LAST + pd.Timedelta(hours=12)).tz_localize("America/New_York").tz_convert("UTC")
    old = pd.read_csv(tmp_path / "news" / "news_202612.csv.gz")
    add = pd.DataFrame([{"id": "9", "created_at": t.isoformat(), "headline": "AAPL product line ships to stores", "summary": "",
                         "symbols": "AAPL", "source": "reuters", "author": "x"}])
    pd.concat([old, add]).to_csv(tmp_path / "news" / "news_202612.csv.gz", index=False, compression="gzip")
    nw = S.section()["news"]
    aapl = next(r for r in nw["most_covered"] if r["ticker"] == "AAPL")
    assert aapl["first_headline"][:10] == (LAST - pd.Timedelta(days=5)).date().isoformat()   # the story, not the follow-up
    assert not aapl["crowd_first"]


def test_report_stops_at_the_evening_cutoff_and_asked_names_are_not_discoveries(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    # GitHub starts the run the next morning: posts made after 6 PM on the priced session belong to the next report
    late = []
    for j, sub in enumerate(["pennystocks", "options", "stocks", "Daytrading"]):
        t = (LAST + pd.Timedelta(hours=32)).tz_localize("America/New_York").tz_convert("UTC")
        r = _post(3000 + j, sub, LAST, "AAON is about to run", f"z{j}")
        r["created_utc"] = r["collected_utc"] = t.isoformat()
        late.append(r)
    _write(tmp_path, "reddit_posts", late)
    from src.a_social import archive as A
    monkeypatch.setattr(A, "state_dir", tmp_path / "social_state")
    A.save_state("bluesky", {"since": {"$AARD": "2026-12-10T00:00:00Z"}})   # asked about before, found nothing tonight
    out = S.section()
    assert out["cutoff"].startswith(f"{(LAST + pd.Timedelta(days=1)).date()}T") or out["cutoff"].startswith(f"{LAST.date()}T")
    assert out["reddit"]["as_of"] == LAST.date().isoformat()
    assert not any(p["ticker"] == "AAON" for s in out["reddit"]["subs"] for p in s["popular"])
    assert out["bluesky"]["theme_found"] == []
    inv = next(s for s in out["reddit"]["subs"] if s["key"] == "investing")
    assert inv["top_posts"] and all(p["title"] == "Long term MSFT holders?" for p in inv["top_posts"])   # core titles come from the title column
    assert not list(S.sources_path().parent.glob("*.tmp"))


def test_round3_people_and_platform_edges(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    wsb = next(s for s in S.section()["reddit"]["subs"] if s["key"] == "wallstreetbets")
    assert wsb["people_vs_normal"] is not None and wsb["people_normal_3d"] > 0
    # Bluesky: AARD also turns up in a cashtag search -> not a phrase-only discovery; a missing author isn't a person
    bs = [{"platform": "bluesky", "id": "bsx", "author_id": "", "created_utc": f"{LAST.date()}T16:00:00Z",
           "indexed_utc": f"{LAST.date()}T16:00:05Z", "collected_utc": f"{LAST.date()}T23:00:00Z", "tickers": "AARD|NVDA",
           "query": "$NVDA", "likes": 0, "backfill": False}]
    _write(tmp_path, "bluesky", bs)
    out = S.bluesky_section()
    assert out["theme_found"] == []
    # every Stocktwits row after the cutoff -> the no-data state, not a crash
    import shutil
    for d in (tmp_path / "social_archive").glob("*/stocktwits"):
        shutil.rmtree(d)
    _write(tmp_path, "stocktwits", [{"platform": "stocktwits", "id": "late", "author_id": "q", "created_utc": "2026-12-12T20:00:00Z",
                                     "collected_utc": "2026-12-12T23:00:00Z", "tickers": "NVDA", "sentiment": ""}])
    monkeypatch.setattr(S, "_CUTOFF", S.report_cutoff(LAST.date().isoformat()))
    assert S.stocktwits_section() == {"as_of": None}


def test_rebuild_without_archive_reuses_saved_or_says_so(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    first = S.section()
    assert S.sources_path().exists()
    import shutil
    shutil.rmtree(tmp_path / "social_archive")
    again = S.section()
    assert again.get("reused") and again["reddit"]["spread"] == first["reddit"]["spread"]
    S.sources_path().unlink()
    bare = S.section()
    assert bare.get("archive_missing") and not bare["reddit"]["spread"]   # core history only, no archive
    assert bare["reddit"]["archive_missing"]          # the page shows "partial view", not "0 people"
    inv = next(s for s in bare["reddit"]["subs"] if s["key"] == "investing")
    assert inv["authors_3d"] == 0 and inv["authors_unknown_3d"] == inv["posts_3d"]


def test_image_and_no_ticker_posts_count(tmp_path, monkeypatch):
    """A gain screenshot with no ticker (r/smallstreetbets "$300 to $13k") still counts as a post and a person."""
    _setup(tmp_path, monkeypatch)
    before = next(s for s in S.section()["reddit"]["subs"] if s["key"] == "smallstreetbets")
    day = LAST.date().isoformat()
    f = tmp_path / "social_archive" / day[:7] / "reddit_posts" / f"{day}.csv.gz"
    old = pd.read_csv(f, dtype=str) if f.exists() else pd.DataFrame()
    img = _post(900, "smallstreetbets", day, "$300 to 13k with investment, 3 days", "t2_gain")
    img.update({"is_self": False, "domain": "i.redd.it", "flair": "Gain"})
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([old, pd.DataFrame([img]).astype(str)]).to_csv(f, index=False, compression="gzip")
    after = next(s for s in S.section()["reddit"]["subs"] if s["key"] == "smallstreetbets")
    assert after["posts_3d"] == before["posts_3d"] + 1
    assert after["authors_3d"] >= 1 and after["authors_unknown_3d"] == before["authors_unknown_3d"]
    assert any(p["title"].startswith("$300 to 13k") for p in after["top_posts"]) or after["posts_3d"] > 3


def test_crowd_mood_results_and_themes(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    day = LAST.date().isoformat()
    f = tmp_path / "social_archive" / day[:7] / "reddit_posts" / f"{day}.csv.gz"
    old = pd.read_csv(f, dtype=str) if f.exists() else pd.DataFrame()
    win = _post(901, "smallstreetbets", day, "$300 to 13k in 3 days", "t2_win", score=900, comments=300)
    win.update({"is_self": False, "domain": "i.redd.it", "image_urls": "https://i.redd.it/x.png"})
    nuke = _post(902, "stocks", day, "Uranium is the next AI trade, SMR names everywhere", "t2_nuke")
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([old, pd.DataFrame([win, nuke]).astype(str)]).to_csv(f, index=False, compression="gzip")
    R = S.section()["reddit"]
    res = R["results"]
    assert res and res[0]["title"].startswith("$300 to 13k") and res[0]["multiple"] == 43.33
    assert res[0]["kind"] == "gain" and res[0]["image"] and res[0]["images"] == 1
    th = {t["key"]: t for t in R["themes"]}
    assert "nuclear" in th and th["nuclear"]["fund"] == "URA" and th["nuclear"]["posts_3d"] >= 1
    m = R["mood"]
    assert set(m) >= {"kinds", "kinds_normal", "euphoria", "image_%", "newcomers_%", "big_wins_3d"}
    assert m["big_wins_3d"] >= 1
    if m["kinds"]:
        assert abs(sum(v or 0 for v in m["kinds"].values()) - 100) < 1.5
    for s in R["subs"]:
        assert "mood" in s and s["mood"]["posts_3d"] <= s["posts_3d"]


def test_screenshots_join_results_and_riding(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    day = LAST.date().isoformat()
    f = tmp_path / "social_archive" / day[:7] / "reddit_posts" / f"{day}.csv.gz"
    old = pd.read_csv(f, dtype=str) if f.exists() else pd.DataFrame()
    win = _post(903, "smallstreetbets", day, "Look at this one", "t2_w", flair="Gain", score=800, comments=200)
    win.update({"is_self": False, "domain": "i.redd.it", "image_urls": "https://i.redd.it/x.png"})
    pd.concat([old, pd.DataFrame([win]).astype(str)]).to_csv(f, index=False, compression="gzip")
    t = (pd.Timestamp(day) + pd.Timedelta(hours=15)).tz_localize("America/New_York").tz_convert("UTC").isoformat()
    imgs = [{"platform": "reddit", "id": "t3_smallstreetbets903#img0", "post_id": "t3_smallstreetbets903", "author_id": "t2_w",
             "created_utc": t, "collected_utc": t, "community": "smallstreetbets", "image_kind": "gain_screenshot",
             "pnl_pct": 4234.78, "pnl_usd": 12704.33, "options": "LUNR 12.5C 1/16", "tickers": "LUNR", "ocr_conf": 0.99},
            {"platform": "reddit", "id": "t3_x#img0", "post_id": "t3_x", "author_id": "t2_z", "created_utc": t,
             "collected_utc": t, "community": "wallstreetbets", "image_kind": "loss_screenshot", "pnl_pct": -90,
             "pnl_usd": -8000, "options": "LUNR 15C 1/16", "tickers": "LUNR", "ocr_conf": 0.9}]
    _write(tmp_path, "reddit_images", imgs)
    R = S.section()["reddit"]
    sc = R["screenshots"]
    assert sc["read_3d"] == 2 and sc["kinds"] == {"gain_screenshot": 1, "loss_screenshot": 1}
    lunr = sc["riding"][0]
    assert lunr["ticker"] == "LUNR" and lunr["people"] == 2 and lunr["gains"] == 1 and lunr["losses"] == 1
    top = next(p for p in R["results"] if p["title"] == "Look at this one")
    assert top["kind"] == "gain" and top["screenshot"]["pnl_pct"] == 4234.8 and top["screenshot"]["options"] == ["LUNR 12.5C 1/16"]
