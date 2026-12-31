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


def E_body(msg):
    from src.n_dashboard.email_html import body_text
    return body_text(msg)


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
    assert len(c) == 2 * len(RA.SUBS) and c["tickers"].eq("AMC").all()    # 0-comment threads are checked too
    assert c["post_id"].str.startswith("t3_").all() and (c["author_name"] == "[deleted]").all()


def test_social_step_never_raises(store, monkeypatch):
    monkeypatch.setenv("REDDIT_CLIENT_ID", "x")
    monkeypatch.setattr(RA, "collect", lambda **k: (_ for _ in ()).throw(RuntimeError("praw down")))
    monkeypatch.setattr(ST, "collect", lambda **k: {"rows": 3, "status": "ok"})
    monkeypatch.setattr(B, "collect", lambda **k: {"rows": 0, "status": "blocked"})
    res = C.run(budget_min=1)
    assert res["reddit_archive"]["status"] == "failed" and res["stocktwits"]["rows"] == 3
    assert "bluesky: 0 rows blocked" in C.summary(res)


def test_social_runs_as_its_own_step_not_an_evening_step(store, tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    from src import evening
    from src.i_pipeline import paths
    assert "social" not in evening.run_evening.__code__.co_varnames            # never inside the 6 PM job
    monkeypatch.setattr(paths, "reports_dir", tmp_path / "reports")
    monkeypatch.setenv("RTSA_SOCIAL", "1")
    monkeypatch.setenv("RUN_STARTED", "20261211_230000")
    monkeypatch.setattr(C, "run", lambda budget_min=None: {"stocktwits": {"rows": 5, "status": "ok"},
                                                          "reddit_archive": {"rows": 0, "status": "failed"}})
    spec = importlib.util.spec_from_file_location("rs", Path(__file__).resolve().parents[1] / "scripts/pipeline/run_social.py")
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    assert rs.main([]) == 0
    from src.n_dashboard import health
    rows = health.social_rows("20261211_000000")
    assert rows[0]["level"] == "WARN" and "reddit_archive: 0 rows failed" in rows[0]["detail"]
    assert health.social_rows("20261212_000000") == []                          # an older result says nothing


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
    body = E_body(sent[0])
    assert len([x for x in body.splitlines() if x.strip()]) <= 12              # short: the detail is in the agent log
    html_part = sent[0].get_body(("html",)).get_content()
    assert "Cense" in html_part and "<table" in html_part and "prefers-color-scheme: dark" in html_part
    assert "social x1" in body and "a night collected 0 Reddit posts" in body and "agent_digest.json" in body
    assert "stocktwits" not in body                                             # blocked 2 runs: not 3 running yet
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


def test_health_blocked_source_is_ok(tmp_path, monkeypatch):
    import json
    from src.i_pipeline import paths
    from src.n_dashboard import health
    monkeypatch.setattr(paths, "reports_dir", tmp_path)
    (tmp_path / "social_latest.json").write_text(json.dumps({"run_id": "20261211_230000", "results": {
        "stocktwits": {"rows": 0, "status": "blocked"}, "bluesky": {"rows": 4, "status": "ok"}}}))
    assert [r["level"] for r in health.social_rows("20261211_000000")] == ["OK"]


def _ds():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("ds", Path(__file__).resolve().parents[1] / "scripts/ci/data_store.py")
    ds = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ds)
    return ds


def test_a_month_stays_readable_through_an_interrupted_replacement():
    ds = _ds()
    S = ds.SUFFIX
    a = lambda i, n: {"id": i, "name": n + S, "size": 1}                       # noqa: E731
    assert ds.social_month_assets([a(1, "social-2026-12")])["2026-12"]["id"] == 1
    # new copy uploaded, old one moved aside, rename of the new one failed -> the new tmp copy is used
    got = ds.social_month_assets([a(2, "old-2026-12-20261212010101"), a(3, "tmp-2026-12-20261212010101")])
    assert got["2026-12"]["id"] == 3
    # upload done but the old one never moved: the final name still wins
    got = ds.social_month_assets([a(1, "social-2026-12"), a(3, "tmp-2026-12-20261212010101"), a(9, "data-x")])
    assert got["2026-12"]["id"] == 1 and set(got) == {"2026-12"}


def test_failed_push_puts_cursors_back(tmp_path, monkeypatch):
    ds = _ds()
    arch = tmp_path / "social_archive"
    (tmp_path / "social_state").mkdir()
    (tmp_path / "social_state" / "bluesky.json").write_text('{"since": "old"}')
    monkeypatch.setattr(ds, "get_release", lambda create=False: None)
    monkeypatch.setattr(ds, "_assets", lambda rel: [])
    assert ds.cmd_social_pull(arch) == 0
    (tmp_path / "social_state" / "bluesky.json").write_text('{"since": "advanced"}')   # tonight moved the cursor
    ds.cmd_social_restore_state(arch)
    assert (tmp_path / "social_state" / "bluesky.json").read_text() == '{"since": "old"}'
    (arch / ds.SOCIAL_PULLED).unlink()
    assert ds.cmd_social_push(arch) == 4                                        # no finished pull -> no push


def test_write_failure_leaves_cursors_where_they_were(store, monkeypatch):
    A.save_state("stocktwits", {"since": {"TSLA": 5}})
    monkeypatch.setattr(A, "write_rows", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        ST.collect(session=StSession(), pause=0, max_requests=3)
    assert A.load_state("stocktwits")["since"] == {"TSLA": 5}


def test_bluesky_page_cap_queues_the_unread_window(store):
    import datetime as _dt
    day = (_dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=1)).strftime("%Y-%m-%d")   # inside the look-back window, whatever today is

    class Busy(BskySession):
        def get(self, url, params=None, headers=None, timeout=None):
            self.calls.append((url, dict(params or {}), {}))
            q = params["q"]
            k = len(self.calls)
            posts = [_bsky_post(f"at://p/{q}/{k}/{i}", f"{q} {i}") for i in range(B.PAGE)]
            for i, p in enumerate(posts):
                p["indexedAt"] = f"{day}T{10 + k % 10:02d}:{i % 60:02d}:00Z"
            return Resp(data={"posts": posts, "cursor": "more"})
    B.collect(session=Busy(), pause=0, max_tickers=1)
    gaps = A.load_state("bluesky")["gaps"]
    assert "$GME" in gaps and gaps["$GME"][1] > gaps["$GME"][0]
    s2 = Busy()
    B.collect(session=s2, pause=0, max_tickers=1)
    assert any(p.get("until") for _, p, _ in s2.calls)                          # next night reads the debt first


def test_push_refuses_a_month_that_lost_rows(store, tmp_path, monkeypatch):
    ds = _ds()
    from datetime import datetime, timezone
    A.write_rows("stocktwits", [{"platform": "stocktwits", "id": f"st:{i}", "text": "x\ny"} for i in range(5)],
                 collected=datetime(2026, 12, 11, tzinfo=timezone.utc))
    month = A.archive_dir / "2026-12"
    assert ds._month_rows(month) == {"stocktwits/2026-12-11.csv.gz": 5}
    (month / "manifest.json").unlink()                                          # fallback count handles multi-line texts
    assert ds._month_rows(month) == {"stocktwits/2026-12-11.csv.gz": 5}
    assert ds.lost_rows({"stocktwits/2026-12-11.csv.gz": 5}, {"stocktwits/2026-12-11.csv.gz": 5}) == []
    assert ds.lost_rows({"stocktwits/2026-12-11.csv.gz": 5, "bluesky/2026-12-10.csv.gz": 2},
                        {"stocktwits/2026-12-11.csv.gz": 4}) == ["bluesky/2026-12-10.csv.gz (2 -> 0)",
                                                                  "stocktwits/2026-12-11.csv.gz (5 -> 4)"]


def test_bluesky_backfill_resumes_a_page_capped_week(store):
    class Busy(BskySession):
        def get(self, url, params=None, headers=None, timeout=None):
            self.calls.append((url, dict(params or {}), {}))
            top = params.get("until", "2026-11-08T00:00:00Z")
            posts = [_bsky_post(f"at://p/{top}/{i}", "$GME") for i in range(B.PAGE)]
            for i, p in enumerate(posts):          # newest first, all just below the window's top
                p["indexedAt"] = f"2026-11-0{2 + len(self.calls) % 5}T12:{59 - i % 60:02d}:00Z"
            return Resp(data={"posts": posts, "cursor": "more"})
    r = B.backfill("2026-11-01", "2026-11-07", ["GME"], pages_per_week=1, session=Busy())
    st = A.load_state("bluesky_backfill")
    assert r["left"] == 1 and "GME:2026-11-01" in st["partial"] and not st["done"]
    s2 = Busy()
    B.backfill("2026-11-01", "2026-11-07", ["GME"], pages_per_week=1, session=s2)
    assert s2.calls[0][1]["until"] == st["partial"]["GME:2026-11-01"]           # picks up below where it stopped


def test_reddit_listing_cut_by_deadline_keeps_the_cursor(store):
    now = time.time()

    class Slow(FakeReddit):
        def subreddit(self, name):
            def gen(limit):
                yield _post(f"{name}a", now - 60)
                time.sleep(0.05)
                yield _post(f"{name}b", now - 120)
            return SimpleNamespace(new=gen)
    st = {"cursor": {"stocks": now - 3600}}
    r = RA.collect_posts(Slow(now), budget_s=0.01, st=st, subs=["stocks"])
    assert r["rows"] == 0 and st["cursor"]["stocks"] == now - 3600 and "stocks (budget)" in r["failed"]


def test_reddit_comments_keep_the_highest_scored(store, monkeypatch):
    monkeypatch.setattr(RA, "MAX_COMMENTS", 2)
    now = time.time()

    class Many(FakeReddit):
        def submission(self, id):
            cs = [SimpleNamespace(id=f"c{i}", body="hi", author=None, author_fullname="", created_utc=now - 30,
                                  parent_id=f"t3_{id}", score=s, depth=0) for i, s in enumerate([1, 50, 3, 40])]
            return SimpleNamespace(comment_sort=None, comments=FakeComments(cs))
    st = {"pending": {"t3_x": [now - 30 * 3600, "stocks", 4]}}
    RA.collect_comments(Many(now), budget_s=60, st=st)
    d = A.read_kind("reddit_comments")
    assert sorted(d["score"]) == [40, 50]


def test_mentions_mix_naive_and_aware_times(monkeypatch):
    from src.l_nlp import variants as V
    hist = pd.DataFrame({"platform": "reddit", "post_id": ["t3_a"], "author_id": ["u"], "created_at": ["2026-01-02 10:00:00"],
                         "community": ["stocks"], "ticker": ["GME"], "text": ["x"], "sentiment": [""]})
    arch = hist.assign(post_id="st:1", created_at=pd.to_datetime(["2026-01-01T10:00:00Z"], utc=True))
    monkeypatch.setattr(V, "reddit_history_mentions", lambda universe=None: hist)
    monkeypatch.setattr(V, "archive_mentions", lambda skip, universe=None: arch)
    m = V.load_mentions().sort_values("created_at")
    assert list(m["post_id"]) == ["st:1", "t3_a"]
    assert (m["created_at"] < pd.Timestamp("2026-06-01", tz="UTC")).all()


def test_bluesky_logs_in_again_when_the_token_expires(store, monkeypatch):
    monkeypatch.setenv("BSKY_HANDLE", "me.bsky.social")
    monkeypatch.setenv("BSKY_APP_PASSWORD", "app-pass")

    class Expiring(BskySession):
        logins = 0

        def post(self, url, json=None, headers=None, timeout=None):
            self.logins += 1
            return Resp(data={"accessJwt": f"jwt{self.logins}"})

        def get(self, url, params=None, headers=None, timeout=None):
            if url.startswith(B.PUBLIC):
                return Resp(403)
            if headers.get("Authorization") == "Bearer jwt1" and len(self.calls) > 0:
                self.calls.append((url, dict(params or {}), dict(headers or {})))
                return Resp(400, data={"error": "ExpiredToken"})
            return super().get(url, params, headers, timeout)
    s = Expiring(403)
    r = B.collect(session=s, pause=0, max_tickers=2)
    assert r["status"] == "ok" and s.logins == 2


# ---- Bluesky rate limits (Dec 14 2026: the backfill stopped after ~30 s of 429s and was reported "blocked") --------

def test_bluesky_waits_for_the_rate_limit_reset(store, monkeypatch):
    waits = []
    monkeypatch.setattr(B, "_sleep", waits.append)

    class Limited(BskySession):
        def get(self, url, params=None, headers=None, timeout=None):
            if len(self.calls) < 4:
                self.calls.append((url, dict(params or {}), {}))
                return Resp(429, headers={"RateLimit-Reset": str(int(time.time()) + 120)})
            return super().get(url, params, headers, timeout)
    r = B.collect(session=Limited(), pause=0, max_tickers=1)
    assert r["status"] == "ok" and len(waits) == 4 and all(100 < w <= 125 for w in waits)


def test_bluesky_backfill_rate_limited_is_paused_not_blocked(store, monkeypatch):
    monkeypatch.setattr(B, "_sleep", lambda s: None)

    class Limited(BskySession):
        def get(self, url, params=None, headers=None, timeout=None):
            self.calls.append((url, dict(params or {}), {}))
            if len(self.calls) <= 2:
                return super().get(url, params, headers, timeout)
            return Resp(429, headers={"retry-after": "30"})
    r = B.backfill("2026-03-02", "2026-03-15", ["GME"], session=Limited())
    assert r["status"] == "paused" and "resume next run" in r["detail"] and r["left"] == 0 + r["left"]
    log = pd.read_csv(A.log_path)
    assert log["status"].iloc[-1] == "paused"
    assert len(A.load_state("bluesky_backfill")["done"]) >= 1               # what it read is kept for next run


def test_bluesky_slows_down_when_the_window_is_nearly_used(store, monkeypatch):
    waits = []
    monkeypatch.setattr(B, "_sleep", waits.append)

    class Nearly(BskySession):
        def get(self, url, params=None, headers=None, timeout=None):
            r = super().get(url, params, headers, timeout)
            r.headers.update({"ratelimit-remaining": "1", "ratelimit-reset": str(int(time.time()) + 60)})
            return r
    B.collect(session=Nearly(), pause=0, max_tickers=1)
    assert waits and all(50 < w <= 65 for w in waits)


# ---- agent log: only what needs Colin is emailed ------------------------------------------------------------

def _reports(tmp_path, monkeypatch):
    from src.i_pipeline import paths
    monkeypatch.setattr(paths, "reports_dir", tmp_path / "reports")
    (tmp_path / "reports").mkdir(exist_ok=True)


def test_streaks_need_three_nights_and_skip_research_jobs(store, tmp_path, monkeypatch):
    from src.n_dashboard import agent_log as AL
    _reports(tmp_path, monkeypatch)
    pd.DataFrame({"run_id": ["20261210_230000", "20261211_230000", "20261212_230000"],
                  "social": ["FAILED: a", "FAILED: b", "FAILED: c"], "model": ["ok", "FAILED: x", "ok"]}).to_csv(
        tmp_path / "reports" / "evening_runs.csv", index=False)
    for d in (10, 11, 12):
        t = pd.Timestamp(f"2026-12-{d} 23:00", tz="UTC").to_pydatetime()
        A.log_run("stocktwits", 0, "blocked", 1.0, "HTTP 403", when=t)
        A.log_run("bluesky_backfill", 0, "blocked", 1.0, "rate limited", when=t)   # research job: never a streak
        A.log_run("bluesky", 5, "paused" if d == 11 else "blocked", 1.0, when=t)  # a pause breaks the streak
        A.log_run("reddit_archive", 0, "failed", 1.0, "401", when=t)              # nightly wide Reddit: counts
    got = {(s["source"], s["subject"]) for s in AL.streaks()}
    assert got == {("evening", "social"), ("social", "stocktwits"), ("social", "reddit_archive")}
    today = pd.Timestamp("2026-12-13")
    assert len(AL.new_streaks(today)) == 3
    AL.mark_sent(AL.new_streaks(today), today)
    assert AL.new_streaks(today + pd.Timedelta(days=3)) == []                  # once a week per issue
    assert len(AL.new_streaks(today + pd.Timedelta(days=7))) == 3


def test_health_emails_streaks_but_not_warnings(store, tmp_path, monkeypatch):
    from src.n_dashboard import health
    sent = []

    class SMTP:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def login(self, *a): pass
        def send_message(self, m): sent.append(m)
    for k in ("ALERT_SMTP_USER", "ALERT_SMTP_PASS", "ALERT_EMAIL_TO"):
        monkeypatch.setenv(k, "me@example.com")
    warn = {"problems": [{"check": "data feeds", "level": "WARN", "detail": "Yahoo missed 3"}]}
    assert health.alert(warn, smtp_cls=SMTP).startswith("no heads-up") and not sent
    st = [{"source": "social", "subject": "stocktwits", "nights": 3, "detail": "stocktwits collector blocked 3 nights running"}]
    assert health.alert(warn, smtp_cls=SMTP, streaks=st).startswith("emailed")
    assert "stocktwits broken 3 nights" in sent[0]["Subject"] and "Yahoo" not in E_body(sent[0])


def test_agent_digest_keeps_holdings_out_of_the_public_copy(store, tmp_path, monkeypatch):
    import json
    from src.n_dashboard import agent_log as AL
    _reports(tmp_path, monkeypatch)
    today = pd.Timestamp("2026-12-13")
    A.log_run("bluesky_backfill", 5902, "paused", 2400.0, "1019 ticker-weeks, 109815 left; rate limited",
              when=pd.Timestamp("2026-12-11 20:43", tz="UTC").to_pydatetime())
    AL.record_holdings([{"ticker": "NVDA", "kind": "news_burst", "level": "INFO", "detail": "11 headlines in 3 days"},
                        {"ticker": "SMR", "kind": "big_move", "level": "WARN", "detail": "-19.9% vs SPY over 5 days"}],
                       emailed=[("SMR", "big_move")], today=today)
    AL.record_holdings([{"ticker": "NVDA", "kind": "news_burst", "level": "INFO", "detail": "12 headlines in 3 days"}],
                       emailed=[], today=today)                                # same night again: updated, not doubled
    AL.record([{"source": "health", "kind": "warn", "subject": "data feeds", "detail": "Yahoo missed 3"}], today)
    AL.write_digest(today)
    full = json.loads(AL.digest_path().read_text())
    pub = json.loads(AL.digest_path(public=True).read_text())
    assert len(full["items"]) == 3 and {"NVDA", "SMR"} <= {i["subject"] for i in full["items"]}
    assert [i["detail"] for i in full["items"] if i["subject"] == "NVDA"] == ["12 headlines in 3 days"]
    assert [i["subject"] for i in full["items"] if i["emailed"]] == ["SMR"]
    assert [i["subject"] for i in pub["items"]] == ["data feeds"]             # holdings never in the public copy
    assert "NVDA" not in json.dumps(pub) and "SMR" not in json.dumps(pub)
    rj = full["research_jobs"]["bluesky_backfill"]
    assert rj["last_status"] == "paused" and rj["rows"] == 5902 and "bluesky_backfill" not in full["social"]["nightly_status"]


def test_bluesky_backfill_skips_a_week_on_502_and_pauses_on_a_run_of_them(store, monkeypatch):
    waits = []
    monkeypatch.setattr(B, "_sleep", waits.append)

    class Flaky(BskySession):
        def get(self, url, params=None, headers=None, timeout=None):
            self.calls.append((url, dict(params or {}), {}))
            if params.get("since", "").startswith("2026-03-09"):         # one week Bluesky can't answer
                return Resp(502)
            return Resp(data={"posts": [_bsky_post(f"at://p/{params['since']}", f"{params['q']} up")]})
    r = B.backfill("2026-03-02", "2026-03-22", ["GME"], session=Flaky())
    assert r["status"] == "ok" and "1 ticker-weeks skipped" in r["detail"] and waits == list(B.SERVER_WAITS)
    assert r["left"] == 1 and "GME:2026-03-09" not in A.load_state("bluesky_backfill")["done"]

    class Down(BskySession):
        def get(self, url, params=None, headers=None, timeout=None):
            self.calls.append((url, dict(params or {}), {}))
            return Resp(502)
    r = B.backfill("2026-04-06", "2026-06-29", ["AMC"], session=Down())
    assert r["status"] == "paused" and "resume next run" in r["detail"]


def _nights(plat, counts, status="ok", start=1):
    for i, n in enumerate(counts):
        t = pd.Timestamp(f"2026-12-{start + i:02d} 23:00", tz="UTC").to_pydatetime()
        st = status if isinstance(status, str) else status[i]
        A.log_run(plat, n, st, 100.0, "rate limited (window resets in 290s)" if st != "ok" else "", when=t)


def test_volume_drop_flags_a_quiet_fade_not_a_normal_wobble(store):
    _nights("bluesky", [1500, 1700, 1600, 1800, 1650, 900])                    # 900 of ~1,650: a wobble, not low
    _nights("stocktwits", [2000, 2100, 2200, 2050, 1900, 2000])
    _nights("reddit_images", [20, 25, 30, 0, 22, 1])                           # usually < 50 rows: never "low"
    assert A.volume_drops(1) == []
    _nights("bluesky", [55], status="partial", start=7)
    got = A.volume_drops(1)
    assert [g["platform"] for g in got] == ["bluesky"]
    assert got[0]["rows"] == 55 and got[0]["normal"] > 1000 and "rate limited" in got[0]["detail"]
    assert A.volume_drops(3) == []                                              # one low night is not a streak


def test_a_fade_three_nights_running_is_a_streak_and_low_partials_dont_drag_the_usual_down(store, tmp_path, monkeypatch):
    from src.n_dashboard import agent_log as AL
    from src.i_pipeline import paths
    _reports(tmp_path, monkeypatch)
    monkeypatch.setattr(paths, "earnings_calendar_dir", tmp_path / "cal")
    _nights("bluesky", [1500, 1700, 1600, 1800, 1650, 1700])
    _nights("bluesky", [600, 290, 280, 260, 4, 20, 238, 10, 55], status="partial", start=7)   # Dec 2026 as it happened
    got = [s for s in AL.streaks() if s["subject"] == "bluesky"]
    assert len(got) == 1 and "under a third" in got[0]["detail"] and "55 vs ~1,675" in got[0]["detail"]


def test_health_warns_on_a_quiet_fade(store, tmp_path, monkeypatch):
    import json
    from src.n_dashboard import health
    from src.i_pipeline import paths
    _reports(tmp_path, monkeypatch)
    _nights("bluesky", [1500, 1700, 1600, 1800])
    _nights("bluesky", [55], status="partial", start=5)
    (tmp_path / "reports" / "social_latest.json").write_text(json.dumps(
        {"run_id": "20261206_030000", "results": {"bluesky": {"rows": 55, "status": "partial"},
                                                  "stocktwits": {"rows": 2000, "status": "ok"}}}))
    rows = health.social_rows()
    assert rows[0]["level"] == "WARN" and rows[0]["detail"].startswith("bluesky 55 rows vs ~1,650 usual (partial")


def test_bluesky_night_pays_back_at_most_a_page_per_unread_window(store):
    A.save_state("bluesky", {"since": {}, "gaps": {f"$T{i}": ["2026-12-01T00:00:00Z", "2026-12-02T00:00:00Z"]
                                                    for i in range(30)}})
    s = BskySession()
    B.collect(session=s, pause=0, max_tickers=1)
    gap_calls = [p for _, p, _ in s.calls if p.get("until")]
    assert len(gap_calls) == B.GAP_QUERIES


def test_bluesky_rate_limit_message_says_the_limit(store, monkeypatch):
    monkeypatch.setattr(B, "_sleep", lambda s: None)

    class Limited(BskySession):
        def get(self, url, params=None, headers=None, timeout=None):
            self.calls.append((url, dict(params or {}), {}))
            return Resp(status=429, headers={"ratelimit-reset": str(time.time() + 5000), "ratelimit-limit": "100",
                                             "ratelimit-policy": "100;w=300"})
    out = B.collect(session=Limited(), pause=0, max_tickers=1)
    assert out["status"] == "paused" and "limit 100, policy 100;w=300" in out["detail"]
