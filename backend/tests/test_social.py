"""Storage-only social archive (Stocktwits, Bluesky, wide Reddit) and the variant bake-off. Synthetic data, no network."""
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.a_social import archive as A
from src.a_social import bluesky as B
from src.a_social import collect as C
from src.a_social import reddit_archive as RA
from src.a_social import stocktwits as ST
from src.a_social import tags as T


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "archive_dir", tmp_path / "social_archive")
    monkeypatch.setattr(A, "state_dir", tmp_path / "social_state")
    monkeypatch.setattr(A, "log_path", tmp_path / "social_state" / "collection_log.csv")
    # watchlist: no Reddit / leads / universe files in tests -> only what the platform itself gives
    monkeypatch.setattr("src.a_social.watchlist.reddit_top", lambda n=40, days=3: ["GME"])
    monkeypatch.setattr("src.a_social.watchlist.leads", lambda n=30: [])
    monkeypatch.setattr("src.a_social.watchlist.universe", lambda: ["AAPL", "MSFT", "KO"])
    return tmp_path


class Resp:
    def __init__(self, status=200, data=None, ctype="application/json", headers=None):
        self.status_code, self._data = status, data or {}
        self.headers = {"Content-Type": ctype, **(headers or {})}
        self.ok = status < 400
        self.text = str(data)

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


# ---- archive ---------------------------------------------------------------------------------------------

def test_archive_keeps_first_seen_version_and_tags(store):
    when = pd.Timestamp("2026-12-11 23:30", tz="UTC").to_pydatetime()
    n = A.write_rows("bluesky", [{"platform": "bluesky", "id": "x1", "text": "$GME to the moon 🚀🚀 diamond hands", "likes": 3},
                                  {"platform": "bluesky", "id": "x1", "text": "dup in the same batch", "likes": 9}], collected=when)
    assert n == 1
    later = pd.Timestamp("2026-12-12 23:30", tz="UTC").to_pydatetime()
    assert A.write_rows("bluesky", [{"platform": "bluesky", "id": "x1", "text": "seen again", "likes": 50}], collected=later) == 0
    d = A.read_kind("bluesky")
    assert len(d) == 1 and d["likes"].iloc[0] == 3                       # engagement as first collected
    assert "meme" in d["tags"].iloc[0] and d["tag_version"].iloc[0] == T.TAG_VERSION
    assert (store / "social_archive" / "2026-12" / "bluesky" / "2026-12-11.csv.gz").exists()
    v = A.volume(days=3, today="2026-12-12")
    assert v.loc[(v["day"] == "2026-12-11") & (v["kind"] == "bluesky"), "rows"].iloc[0] == 1


def test_cashtags_and_tags():
    assert A.cashtags("long $gme and $BRK.B, not $5 or US$") == ["GME", "BRK-B"]
    assert "question" in T.tag_text("Should I sell my NVDA?")
    assert "dd" in T.tag_text("DD: thesis, catalyst is FDA approval, revenue up 40% yoy, float 12M, short interest 30%")
    assert T.tag_text("") == ""


# ---- Stocktwits ------------------------------------------------------------------------------------------

def _st_msg(i, sym="GME", sent="Bullish"):
    return {"id": i, "body": f"${sym} looking good {i}", "created_at": "2026-12-11T15:00:00Z",
            "user": {"id": 100 + i % 3, "username": f"u{i % 3}", "followers": 10, "ideas": 500, "join_date": "2020-01-01"},
            "symbols": [{"symbol": sym}], "entities": {"sentiment": {"basic": sent} if sent else None},
            "likes": {"total": 2}}


class StSession:
    def __init__(self, blocked=False):
        self.calls, self.blocked = [], blocked

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        if self.blocked:
            return Resp(403, ctype="text/html")
        if url.endswith("trending/symbols.json"):
            return Resp(data={"symbols": [{"symbol": "TSLA"}]})
        sym = url.rsplit("/", 1)[1].replace(".json", "")
        return Resp(data={"messages": [_st_msg(10, sym), _st_msg(11, sym, None)], "cursor": {"more": False}})


def test_stocktwits_collects_with_author_and_self_label(store):
    s = StSession()
    r = ST.collect(session=s, pause=0, max_requests=6)
    assert r["status"] == "ok" and r["rows"] >= 2
    d = A.read_kind("stocktwits")
    assert set(d["author_id"]) <= {"100", "101", "102"} and d["sentiment"].fillna("").isin(["Bullish", ""]).all()
    assert d["id"].str.startswith("st:").all()
    asked = [u.rsplit("/", 1)[1] for u, _ in s.calls if "streams" in u]
    assert asked[:2] == ["TSLA.json", "GME.json"]                 # trending first, then Reddit's top names
    st = A.load_state("stocktwits")
    assert st["since"]["TSLA"] == 11
    s2 = StSession()
    ST.collect(session=s2, pause=0, max_requests=3)
    assert any(p.get("since") == 11 for u, p in s2.calls if "TSLA" in u)   # next night reads only newer messages


def test_stocktwits_blocked_is_logged_not_raised(store):
    r = ST.collect(session=StSession(blocked=True), pause=0)
    assert r["status"] == "blocked" and r["rows"] == 0
    log = pd.read_csv(A.log_path)
    assert log["status"].iloc[-1] == "blocked"


# ---- Bluesky ---------------------------------------------------------------------------------------------

def _bsky_post(uri, text, did="did:plc:a"):
    return {"uri": uri, "author": {"did": did, "handle": "a.bsky.social"},
            "record": {"text": text, "createdAt": "2026-12-11T14:00:00Z", "langs": ["en"]},
            "indexedAt": "2026-12-11T14:00:02Z", "likeCount": 4}


class BskySession:
    def __init__(self, public_status=200):
        self.public_status, self.calls, self.logged_in = public_status, [], False

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, dict(params or {}), dict(headers or {})))
        if url.startswith(B.PUBLIC) and self.public_status != 200:
            return Resp(self.public_status)
        q = params["q"]
        posts = [_bsky_post(f"at://p/{q}/1", f"I like {q} a lot"), _bsky_post(f"at://p/{q}/2", "no cashtag here $A")]
        return Resp(data={"posts": posts})

    def post(self, url, json=None, headers=None, timeout=None):
        self.logged_in = True
        return Resp(data={"accessJwt": "jwt"})


def test_bluesky_keeps_only_real_cashtag_matches(store):
    s = BskySession()
    r = B.collect(session=s, pause=0, max_tickers=2)
    assert r["status"] == "ok"
    d = A.read_kind("bluesky")
    gme = d[d["query"] == "$GME"]
    assert len(gme) == 1 and gme["tickers"].iloc[0] == "GME"            # "$A" post dropped for the $GME query
    assert (d["author_id"] == "did:plc:a").all() and (d["indexed_utc"] != "").all()
    assert set(B.THEMES) <= set(d["query"])                               # theme queries keep every post
    assert A.load_state("bluesky")["since"]["$GME"].startswith("2026-12-11T14:00:02")


def test_bluesky_403_uses_account_only_when_configured(store, monkeypatch):
    monkeypatch.delenv("BSKY_HANDLE", raising=False)
    r = B.collect(session=BskySession(403), pause=0, max_tickers=1)
    assert r["status"] == "blocked"
    monkeypatch.setenv("BSKY_HANDLE", "me.bsky.social")
    monkeypatch.setenv("BSKY_APP_PASSWORD", "app-pass")
    s = BskySession(403)
    r = B.collect(session=s, pause=0, max_tickers=1)
    assert r["status"] == "ok" and s.logged_in and "via account" in r["detail"]
    assert s.calls[-1][2].get("Authorization") == "Bearer jwt"


# ---- wide Reddit archive ---------------------------------------------------------------------------------

def _post(pid, created, n_comments=2):
    return SimpleNamespace(id=pid, created_utc=created, title=f"$GME thread {pid}", selftext="body text",
                           author=SimpleNamespace(name="ape1"), author_fullname="t2_ape1", link_flair_text="Meme",
                           score=10, upvote_ratio=0.9, num_comments=n_comments, is_self=True, url="", over_18=False,
                           stickied=False, permalink=f"/r/x/{pid}")


class FakeComments:
    def __init__(self, items):
        self._items = items

    def replace_more(self, limit=0):
        pass

    def list(self):
        return self._items


class FakeReddit:
    def __init__(self, now):
        self.now, self.fetched = now, []

    def subreddit(self, name):
        now = self.now
        return SimpleNamespace(new=lambda limit: iter([_post(f"{name}a", now - 60), _post(f"{name}b", now - 120, 0)]))

    def submission(self, id):
        self.fetched.append(id)
        c = SimpleNamespace(id=f"c{id}", body="$AMC too", author=None, author_fullname="", created_utc=self.now - 30,
                            parent_id=f"t3_{id}", score=1, depth=0)
        return SimpleNamespace(comment_sort=None, comments=FakeComments([c]))


def test_reddit_archive_posts_now_comments_a_night_later(store):
    now = time.time()
    fr = FakeReddit(now)
    r = RA.collect(reddit=fr)
    assert r["status"] == "ok" and r["posts"] == 2 * len(RA.SUBS) and r["comments"] == 0
    p = A.read_kind("reddit_posts")
    assert p["author_id"].eq("t2_ape1").all() and p["id"].str.startswith("t3_").all() and (p["flair"] == "Meme").all()
    st = A.load_state("reddit_archive")
    for k in st["pending"]:
        st["pending"][k][0] -= RA.COMMENT_DELAY_H * 3600 + 1             # pretend a night has passed
    A.save_state("reddit_archive", st)
    r2 = RA.collect(reddit=FakeReddit(now))
    assert r2["posts"] == 0                                               # cursor: nothing new
    c = A.read_kind("reddit_comments")
    assert len(c) == len(RA.SUBS) and c["tickers"].eq("AMC").all()        # posts with 0 comments are not fetched
    assert c["post_id"].str.startswith("t3_").all() and (c["author_name"] == "[deleted]").all()


def test_social_step_never_raises(store, monkeypatch):
    monkeypatch.setenv("REDDIT_CLIENT_ID", "x")
    monkeypatch.setattr(RA, "collect", lambda **k: (_ for _ in ()).throw(RuntimeError("praw down")))
    monkeypatch.setattr(ST, "collect", lambda **k: {"rows": 3, "status": "ok"})
    monkeypatch.setattr(B, "collect", lambda **k: {"rows": 0, "status": "blocked"})
    res = C.run(budget_min=1)
    assert res["reddit_archive"]["status"] == "failed" and res["stocktwits"]["rows"] == 3
    assert "bluesky: 0 rows blocked" in C.summary(res)


def test_evening_social_step_is_wrapped(monkeypatch):
    from src import evening
    monkeypatch.setattr("src.a_social.collect.run", lambda **k: (_ for _ in ()).throw(RuntimeError("boom")))
    res = evening.run_evening(snapshots=False, model=False, ledger=False, paper=False, shadow=False, report=False,
                              nlp=False, altdata=False, social=True)
    assert res["social"].startswith("FAILED")
    res = evening.run_evening(snapshots=False, model=False, ledger=False, paper=False, shadow=False, report=False,
                              nlp=False, altdata=False)
    assert "social" not in res                                            # RTSA_SOCIAL=0 in tests


def test_data_store_keeps_social_archive_out_of_the_snapshot(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("ds", Path(__file__).resolve().parents[1] / "scripts/ci/data_store.py")
    ds = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ds)
    (tmp_path / "social_archive" / "2026-12" / "bluesky").mkdir(parents=True)
    (tmp_path / "social_archive" / "2026-12" / "bluesky" / "2026-12-11.csv.gz").write_bytes(b"x")
    (tmp_path / "social_state").mkdir()
    (tmp_path / "social_state" / "bluesky.json").write_text("{}")
    out = tmp_path / "out"
    ds.unpack(ds.pack(tmp_path), out)
    assert (out / "social_state" / "bluesky.json").exists() and not (out / "social_archive").exists()
    month = tmp_path / "social_archive" / "2026-12"
    out2 = tmp_path / "out2"
    ds.unpack(ds.pack(month), out2)
    assert (out2 / "bluesky" / "2026-12-11.csv.gz").exists()
    from datetime import datetime, timezone
    assert ds.social_months(datetime(2027, 1, 1, 3, tzinfo=timezone.utc)) == ["2026-12", "2027-01"]


# ---- variant bake-off ------------------------------------------------------------------------------------

def test_author_habits_use_only_earlier_posts():
    from src.l_nlp import variants as V
    t0 = pd.Timestamp("2026-03-02 15:00", tz="UTC")
    m = pd.DataFrame({"post_id": ["p0", "p1", "p2", "p3"], "author_id": ["b", "a", "a", "a"],
                      "created_at": [t0, t0 + pd.Timedelta(hours=1), t0 + pd.Timedelta(hours=2), t0 + pd.Timedelta(hours=3)],
                      "tone": [-1.0, 1.0, 1.0, -1.0], "meme": [0.0, 0.9, 0.9, 0.1], "sarcasm": [0.0, 1.0, 0.0, 0.0],
                      "ticker": "GME"})
    h = V.author_habits(m).set_index("post_id")
    assert h.loc["p1", "author_n_prior"] == 0 and h.loc["p3", "author_n_prior"] == 2
    # p3's habit only knows p1 + p2 (both tone 1): changing p3's own tone must not move it
    m2 = m.copy()
    m2.loc[3, "tone"] = 5.0
    assert V.author_habits(m2).set_index("post_id").loc["p3", "habit_tone"] == h.loc["p3", "habit_tone"]
    assert h.loc["p2", "habit_tone"] == pytest.approx((1 + 5 * 0.0) / 6)    # 1 own post, shrunk toward the crowd (0)
    assert h.loc["p3", "habit_tone"] == pytest.approx((2 + 5 * (1 / 3)) / 7)  # more own evidence, more own habit


def _variant_world(n_days=160, n_names=24, seed=3):
    """Names that get NEW authors on day D go up over the next days; plain mention volume is noise."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-05", periods=n_days)
    tickers = [f"T{i:02d}" for i in range(n_names)]
    rows, y = [], pd.DataFrame(0.0, index=dates, columns=tickers)
    for i, d in enumerate(dates):
        for t in tickers:
            for k in range(rng.integers(1, 4)):                          # regulars: same 3 authors every day
                rows.append(("reddit", f"r{i}{t}{k}", f"reg{t}{k}", d + pd.Timedelta(hours=14), "stocks", t, "ok", ""))
            if rng.random() < 0.25:                                        # fresh attention
                for k in range(3):
                    rows.append(("reddit", f"n{i}{t}{k}", f"new{i}{t}{k}", d + pd.Timedelta(hours=14), "wsb", t, "ok", ""))
                y.loc[d, t] += 0.01
        y.loc[d] += rng.normal(0, 0.005, n_names)
    m = pd.DataFrame(rows, columns=["platform", "post_id", "author_id", "created_at", "community", "ticker", "text", "sentiment"])
    m["created_at"] = m["created_at"].dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    feats = y.stack().rename("y_excess_5d").reset_index().rename(columns={"level_0": "date", "level_1": "ticker"})
    for h in (1, 2):
        feats[f"y_excess_{h}d"] = feats["y_excess_5d"]
    return m, feats


def test_variant_bakeoff_finds_attention_shift_and_reports_every_variant(monkeypatch):
    from src.l_nlp import variants as V
    m, feats = _variant_world()
    monkeypatch.setattr(V, "load_mentions", lambda universe=None: m)
    res = V.run(feats=feats, mentions=m, save=False, verbose=False)
    t = res["table"]
    assert {"mentions", "attention", "tone", "author"} <= set(t["variant"])
    best = t[t["horizon"] == 5].set_index("feature")
    assert best.loc["var_attention.new_authors_5d", "t"] > 3              # the planted effect is found ...
    assert abs(best.loc["var_attention.new_authors_5d", "resid_t"]) > 2   # ... and is not just mention volume
    assert (t["bar"] > 2).all() and "q_bh" in t and "status" in t
    s = res["summary"]
    assert list(s["variant"])[:2] == ["mentions", "attention"]
    assert "## By variant" in res["report"] and "with_author_%" in res["report"]


# ---- weekly digest ---------------------------------------------------------------------------------------

def test_weekly_digest_due_on_sunday_counts_and_flags(store, tmp_path, monkeypatch):
    from src.i_pipeline import paths
    from src.n_dashboard import digest as D
    monkeypatch.setattr(paths, "reports_dir", tmp_path / "reports")
    (tmp_path / "reports").mkdir()
    pd.DataFrame({"run_id": ["20261209_230000", "20261210_230000"], "social": ["ok (x)", "FAILED: boom"],
                  "model": ["ok", "ok"]}).to_csv(tmp_path / "reports" / "evening_runs.csv", index=False)
    pd.DataFrame({"run": ["20261209_230000", "20261210_230000"], "posts": [800, 0]}).to_csv(
        tmp_path / "reports" / "collection_history.csv", index=False)
    A.write_rows("bluesky", [{"platform": "bluesky", "id": "a", "text": "$GME"}],
                 collected=pd.Timestamp("2026-12-10 23:00", tz="UTC").to_pydatetime())
    for _ in range(2):
        A.log_run("stocktwits", 0, "blocked", 1.0, when=pd.Timestamp("2026-12-10 23:00", tz="UTC").to_pydatetime())
    sunday = pd.Timestamp("2026-12-13")
    assert D.due(sunday) and not D.due(pd.Timestamp("2026-12-12"))
    sent = []

    class SMTP:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def login(self, *a): pass
        def send_message(self, m): sent.append(m)

    monkeypatch.setenv("ALERT_SMTP_USER", "me@example.com")
    monkeypatch.setenv("ALERT_SMTP_PASS", "x")
    monkeypatch.setenv("ALERT_EMAIL_TO", "me@example.com")
    res = D.maybe_send(sunday, smtp_cls=SMTP)
    assert "emailed" in res and len(sent) == 1
    body = sent[0].get_content()
    assert "Bluesky: 1 rows" in body and "social x1" in body and "stocktwits did not work any night" in body
    assert "a night collected 0 Reddit posts" in body
    assert D.maybe_send(sunday, smtp_cls=SMTP) == "weekly digest not due"     # once a week


def test_archive_reddit_rows_count_from_when_we_saw_them(store):
    from src.l_nlp import variants as V
    A.write_rows("reddit_comments", [{"platform": "reddit", "id": "t1_a", "author_id": "t2_x", "text": "$GME edited later",
                                      "tickers": "GME", "created_utc": "2026-03-02T14:00:00+00:00", "community": "wsb"}],
                 collected=pd.Timestamp("2026-03-03 23:00", tz="UTC").to_pydatetime(), tag=False)
    A.write_rows("bluesky", [{"platform": "bluesky", "id": "at://b", "author_id": "did:x", "text": "$GME", "tickers": "GME",
                              "created_utc": "2026-03-02T14:00:00+00:00", "indexed_utc": "2026-03-02T14:00:01+00:00",
                              "community": "bluesky"}],
                 collected=pd.Timestamp("2026-03-05 23:00", tz="UTC").to_pydatetime(), tag=False)
    m = V.archive_mentions().set_index("post_id")
    assert m.loc["t1_a", "created_at"] == pd.Timestamp("2026-03-03 23:00", tz="UTC")     # collected, not created
    assert m.loc["at://b", "created_at"] == pd.Timestamp("2026-03-02 14:00:01", tz="UTC")  # immutable: index time


def test_one_family_across_universes():
    from src.l_nlp import variants as V
    t = pd.DataFrame({"feature": ["var_a.x", "var_a.y"], "t": [3.0, 0.5], "p": 0.1, "q_bh": 0.1, "bh_pass": True})
    allt = V.combine_family({"core": t, "smallcap": t.assign(t=[0.2, 0.1])})
    assert len(allt) == 4 and set(allt["universe"]) == {"core", "smallcap"}
    q_alone = V.combine_family({"core": t}).loc[0, "q_bh"]
    assert allt.loc[0, "q_bh"] > q_alone                                    # more tests searched, larger q


def test_health_warns_when_a_social_collector_failed(tmp_path, monkeypatch):
    from src.i_pipeline import paths
    from src.n_dashboard import health
    monkeypatch.setattr(paths, "reports_dir", tmp_path)
    pd.DataFrame([{"run_id": "20261211_230000", "model": "ok",
                   "social": "ok (reddit_archive: 0 rows failed; stocktwits: 0 rows blocked; bluesky: 4 rows ok)"}]
                 ).to_csv(tmp_path / "evening_runs.csv", index=False)
    rows = health._evening_rows("20261211_000000")
    assert [r["level"] for r in rows] == ["OK", "WARN"] and rows[1]["check"] == "social collectors"
    pd.DataFrame([{"run_id": "20261211_230000", "social": "ok (stocktwits: 0 rows blocked; bluesky: 4 rows ok)"}]
                 ).to_csv(tmp_path / "evening_runs.csv", index=False)
    assert [r["level"] for r in health._evening_rows("20261211_000000")] == ["OK"]       # blocked is not a failure
