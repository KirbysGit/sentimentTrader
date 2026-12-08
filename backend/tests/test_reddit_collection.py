"""Reddit collector backfill + the daily master table no longer losing data on partial days."""
import sys
import types
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest


# ---- daily master: partial days add up instead of overwriting -----------------------------------

def _pt(rows):
    return pd.DataFrame(rows, columns=["created_date", "post_id", "ticker", "created_at", "subreddit", "engagement",
                                       "boost_score", "post_sentiment"])


@pytest.fixture
def processor_mod(monkeypatch):
    # the processor imports the transformer sentiment scorer at import time; stub it for these tests.
    fake = types.ModuleType("src.b_analysis.helpers.sentiment_scorer")
    fake.SentimentScorer = object
    monkeypatch.setitem(sys.modules, "src.b_analysis.helpers.sentiment_scorer", fake)
    sys.modules.pop("src.b_analysis.reddit_processor", None)
    import src.b_analysis.reddit_processor as rp
    return rp


def test_partial_runs_accumulate(processor_mod, tmp_path):
    rp = processor_mod
    # run 1 at 23:00 UTC sees most of Jan 5; run 2 sees the last hour of Jan 5 plus Jan 6.
    run1 = _pt([("2026-01-05", "a", "NVDA", "", "stocks", 100, 3, 0.5),
                ("2026-01-05", "b", "NVDA", "", "wallstreetbets", 50, 3, -0.5),
                ("2026-01-05", "c", "AAPL", "", "stocks", 10, 2, 0.2)])
    run2 = _pt([("2026-01-05", "d", "NVDA", "", "stocks", 20, 2, 1.0),
                ("2026-01-06", "e", "AAPL", "", "stocks", 30, 2, 0.1)])
    rp.update_daily_masters(run1, tmp_path)
    daily = rp.update_daily_masters(run2, tmp_path).set_index(["date", "ticker"])
    # old code: NVDA on Jan 5 would be overwritten by run 2's single post.
    assert daily.loc[("2026-01-05", "NVDA"), "mention_count"] == 3
    assert daily.loc[("2026-01-05", "NVDA"), "total_engagement"] == 170
    assert daily.loc[("2026-01-05", "AAPL"), "mention_count"] == 1
    assert daily.loc[("2026-01-06", "AAPL"), "mention_count"] == 1


def test_refresh_updates_engagement_without_dropping_comment_tickers(processor_mod, tmp_path):
    rp = processor_mod
    rp.update_daily_masters(_pt([("2026-01-05", "a", "NVDA", "", "stocks", 100, 3, 0.5),
                                 ("2026-01-05", "a", "AMD", "", "stocks", 100, 2, 0.1)]), tmp_path)
    # refresh re-reads only title/body (no comments), so AMD (found in comments) isn't re-extracted.
    daily = rp.update_daily_masters(_pt([("2026-01-05", "a", "NVDA", "", "stocks", 400, 3, 0.5)]), tmp_path)
    d = daily.set_index(["date", "ticker"])
    assert d.loc[("2026-01-05", "NVDA"), "total_engagement"] == 400
    assert d.loc[("2026-01-05", "AMD"), "total_engagement"] == 400   # same post, engagement refreshed
    assert d.loc[("2026-01-05", "AMD"), "mention_count"] == 1


def test_days_older_than_post_master_are_kept(processor_mod, tmp_path):
    rp = processor_mod
    pd.DataFrame([{"date": "2025-12-01", "ticker": "TSLA", "mention_count": 9, "total_engagement": 1,
                   "avg_sentiment": 0, "boost_score_sum": 1, "subreddit_diversity": 1, "weighted_sentiment": 0}]
                 ).to_csv(tmp_path / "reddit_daily_all.csv", index=False)
    daily = rp.update_daily_masters(_pt([("2026-01-05", "a", "NVDA", "", "stocks", 1, 3, 0.5)]), tmp_path)
    assert set(daily["date"]) == {"2025-12-01", "2026-01-05"}


# ---- collector backfill --------------------------------------------------------------------------

class FakePost:
    def __init__(self, i, created):
        self.id, self.created_utc = f"p{i}", created
        self.selftext, self.link_flair_text, self.score, self.upvote_ratio = "", "", 1, 1.0
        self.num_comments, self.title, self.permalink = 0, f"post {i}", f"/r/x/{i}"


class FakeSub:
    def __init__(self, new_posts, top_posts):
        self._new, self._top = new_posts, top_posts
        self.top_calls = []

    def new(self, limit=None):
        return iter(self._new[:limit])

    def top(self, time_filter=None, limit=None):
        self.top_calls.append(time_filter)
        return iter(self._top[:limit])


@pytest.fixture
def collector(monkeypatch, tmp_path):
    fake_praw = types.ModuleType("praw")
    fake_praw.Reddit = lambda **kw: None
    monkeypatch.setitem(sys.modules, "praw", fake_praw)
    sys.modules.pop("src.a_social.reddit_collector", None)
    import src.a_social.reddit_collector as rc
    monkeypatch.setattr(rc, "last_seen_created_utc_path", tmp_path / "cursor.json")
    monkeypatch.setattr(rc, "raw_reddit_dir", tmp_path / "raw")
    c = rc.RedditCollector(run_date="2026-12-02", run_id="20261202_230000")
    c.get_comments_text = lambda post: ""
    c.save_gaps = lambda: None
    return rc, c


def test_missed_days_are_picked_up(collector):
    rc, c = collector
    now = datetime.now(timezone.utc).timestamp()
    c.last_seen_created_utc = {"stocks": now - 4 * 86400}          # last run was 4 days ago
    posts = [FakePost(i, now - i * 3600) for i in range(1, 120)]    # one post an hour, newest first
    c.reddit = types.SimpleNamespace(subreddit=lambda name: FakeSub(posts, []))
    df = c.fetch_subreddit_posts("stocks", "new")
    # old code stopped after 1 day (24 posts); now everything since the cursor (95 posts) comes back.
    assert len(df) == 95
    assert c.last_seen_created_utc["stocks"] == pytest.approx(now - 3600)
    assert not c.gaps


def test_gap_beyond_listing_is_logged_and_partly_filled(collector):
    rc, c = collector
    now = datetime.now(timezone.utc).timestamp()
    c.last_seen_created_utc = {"wallstreetbets": now - 10 * 86400}
    monkey_new = [FakePost(i, now - i * 60) for i in range(1, rc.LISTING_MAX + 1)]  # listing ends ~17h back
    top = [FakePost(5000 + i, now - (2 + i) * 86400) for i in range(5)] + [FakePost(9999, now - 20 * 86400)]
    sub = FakeSub(monkey_new, top)
    c.reddit = types.SimpleNamespace(subreddit=lambda name: sub)
    df = c.fetch_subreddit_posts("wallstreetbets", "new")
    assert len(c.gaps) == 1 and c.gaps[0]["filled_from_top"] == 5   # the 20-day-old top post is outside the gap
    assert sub.top_calls == ["month"]
    assert (df["collected_via"] == "top_month").sum() == 5


def test_never_reaches_back_more_than_max_days(collector):
    rc, c = collector
    now = datetime.now(timezone.utc).timestamp()
    c.last_seen_created_utc = {"etfs": now - 90 * 86400}
    assert c.since_for("etfs") == pytest.approx(now - rc.MAX_BACKFILL_DAYS * 86400, abs=5)
    assert c.since_for("never_seen") == pytest.approx(now - 86400, abs=5)   # first run: normal 1-day lookback


def test_upgrade_keeps_existing_rows_for_days_before_the_post_master(processor_mod, tmp_path):
    rp = processor_mod
    # existing install: daily table has Jan 4 with AMD (found only in comments) and NVDA.
    pd.DataFrame([
        {"date": "2026-01-04", "ticker": "AMD", "mention_count": 5, "total_engagement": 50, "avg_sentiment": 0,
         "boost_score_sum": 5, "subreddit_diversity": 1, "weighted_sentiment": 0},
        {"date": "2026-01-04", "ticker": "NVDA", "mention_count": 7, "total_engagement": 70, "avg_sentiment": 0,
         "boost_score_sum": 7, "subreddit_diversity": 1, "weighted_sentiment": 0},
    ]).to_csv(tmp_path / "reddit_daily_all.csv", index=False)
    # first run after upgrade: refresh of Jan 4 (no comments -> only NVDA, one post) + new Jan 5 posts,
    # plus an archive-style row for a ticker the old table didn't have on Jan 4.
    daily = rp.update_daily_masters(_pt([("2026-01-04", "a", "NVDA", "", "stocks", 10, 3, 0.5),
                                         ("2026-01-04", "z", "PLTR", "", "stocks", 10, 3, 0.5),
                                         ("2026-01-05", "b", "NVDA", "", "stocks", 10, 3, 0.5)]), tmp_path)
    d = daily.set_index(["date", "ticker"])
    assert d.loc[("2026-01-04", "AMD"), "mention_count"] == 5     # not wiped
    assert d.loc[("2026-01-04", "NVDA"), "mention_count"] == 7    # not replaced by the partial refresh
    assert d.loc[("2026-01-04", "PLTR"), "mention_count"] == 1    # new pair added
    assert d.loc[("2026-01-05", "NVDA"), "mention_count"] == 1


def test_archive_full_day_replaces_thin_day_and_keeps_live_marker(processor_mod, tmp_path):
    import json
    rp = processor_mod
    rp.update_daily_masters(_pt([("2026-12-01", "live", "NVDA", "", "stocks", 5, 3, 0.1)]), tmp_path)   # live run
    pd.concat([pd.read_csv(tmp_path / "reddit_daily_all.csv"), pd.DataFrame([{
        "date": "2026-11-26", "ticker": "NVDA", "mention_count": 2, "total_engagement": 2, "avg_sentiment": 0,
        "boost_score_sum": 2, "subreddit_diversity": 1, "weighted_sentiment": 0}])]).to_csv(tmp_path / "reddit_daily_all.csv", index=False)
    arch = _pt([("2026-11-26", f"a{i}", "NVDA", "", "stocks", 1, 3, 0.2) for i in range(42)])
    d = rp.update_daily_masters(arch, tmp_path, full_days=True).set_index(["date", "ticker"])
    assert d.loc[("2026-11-26", "NVDA"), "mention_count"] == 42                  # thin day replaced
    assert d.loc[("2026-12-01", "NVDA"), "mention_count"] == 1
    assert json.loads((tmp_path / "post_tickers_all.meta.json").read_text())["complete_from"] == "2026-12-01"


def test_env_strips_quotes_from_secrets(monkeypatch):
    from src.a_social.reddit_collector import _env
    monkeypatch.setenv("REFRESH_TOKEN", ' "abc-123" ')
    assert _env("REFRESH_TOKEN") == "abc-123"
    monkeypatch.setenv("REFRESH_TOKEN", "plain")
    assert _env("REFRESH_TOKEN") == "plain"
    monkeypatch.delenv("REFRESH_TOKEN")
    assert _env("REFRESH_TOKEN") is None
