"""Nightly health (src/n_dashboard/health.py) and the watchdog (scripts/ci/watchdog.py): a missed or empty collection,
a failed step or a run that never started is never silent. Synthetic data, no network."""
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.i_pipeline import checks, paths
from src.n_dashboard import health as H

backend = Path(__file__).resolve().parents[1]


def E_body(msg):
    from src.n_dashboard.email_html import body_text
    return body_text(msg)


@pytest.fixture
def env(tmp_path, monkeypatch):
    for name in ("reports_dir", "market_dir", "pipeline_dir", "trading_dir"):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(paths, name, tmp_path / name)
    monkeypatch.setattr(paths, "data_dir", tmp_path)
    monkeypatch.setattr(paths, "prices_path", tmp_path / "market_dir" / "prices.csv")
    monkeypatch.setattr(paths, "reddit_daily_path", tmp_path / "reddit_daily_all.csv")
    monkeypatch.setattr(paths, "news_dir", tmp_path / "news")
    monkeypatch.setattr(checks, "latest_path", tmp_path / "checks.csv")
    (tmp_path / "logs").mkdir()
    pd.DataFrame({"run_id": ["20261208_081500"], "model": ["ok [10s]"], "paper": ["ok [2s]"]}).to_csv(
        tmp_path / "reports_dir" / "evening_runs.csv", index=False)
    return tmp_path


GOOD_LOG = """=== stage 1 : reddit data collection ===
r/wallstreetbets:
  [1/1] new... we got 300 posts
we got 512 total posts from our original 530 posts
=== OK stage 1 done! ===
"""
LOGIN_FAIL_LOG = """=== stage 1 : reddit data collection ===
r/wallstreetbets:
  [1/1] new... issue w/ r/wallstreetbets: received 401 HTTP response
we got no posts from r/wallstreetbets
r/stocks:
  [2/2] new... issue w/ r/stocks: received 401 HTTP response
we got no posts from any subreddits
=== no new reddit data collected. stopping pipeline (try again later). ===
=== FAIL stage 1 failed! ===
"""


def levels(h):
    return {r["check"]: r["level"] for r in h["rows"]}


def test_reddit_login_failure_is_a_fail_with_the_reason(env):
    h = H.assess(started="20261208_080000", log_text=LOGIN_FAIL_LOG)
    assert h["level"] == "FAIL" and levels(h)["reddit posts"] == "FAIL" and levels(h)["collection"] == "FAIL"
    detail = next(r["detail"] for r in h["rows"] if r["check"] == "reddit posts")
    assert "0 posts" in detail and "2 subreddit(s) refused" in detail and "401" in detail


def test_good_night_is_ok_and_low_count_warns(env):
    h = H.assess(started="20261208_080000", log_text=GOOD_LOG)
    assert levels(h)["reddit posts"] == "OK" and levels(h)["evening steps"] == "OK"
    H.record(h)
    for _ in range(5):
        H.record({**h, "run_started": "x"})
    low = H.assess(started="20261208_080000", log_text=GOOD_LOG.replace("512 total", "40 total"))
    assert levels(low)["reddit posts"] == "WARN"


def test_failed_step_and_missing_evening_row_fail(env):
    pd.DataFrame({"run_id": ["20261208_081500"], "model": ["FAILED: KeyError: x [3s]"]}).to_csv(
        env / "reports_dir" / "evening_runs.csv", index=False)
    assert levels(H.assess(started="20261208_080000", log_text=GOOD_LOG))["step model"] == "FAIL"
    assert levels(H.assess(started="20261209_080000", log_text=GOOD_LOG))["evening steps"] == "FAIL"   # stale row


def test_alert_emails_only_on_fail(env, monkeypatch):
    for k, v in {"ALERT_SMTP_USER": "a@x", "ALERT_SMTP_PASS": "p", "ALERT_EMAIL_TO": "b@x"}.items():
        monkeypatch.setenv(k, v)
    sent = []

    class FakeSMTP:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def login(self, *a): pass
        def send_message(self, m): sent.append(m)
    assert "emailed" in H.alert(H.assess(started="20261208_080000", log_text=LOGIN_FAIL_LOG), smtp_cls=FakeSMTP)
    assert "reddit posts" in sent[0]["Subject"] or "collection" in sent[0]["Subject"]
    assert "401" in E_body(sent[0])
    ok = {"problems": [{"check": "x", "level": "WARN", "detail": "y"}]}
    assert "no heads-up" in H.alert(ok, smtp_cls=FakeSMTP) and len(sent) == 1


def test_dashboard_export_carries_health(env):
    from src.n_dashboard import export as X
    H.record(H.assess(started="20261208_080000", log_text=LOGIN_FAIL_LOG))
    sec = X.health_section()
    assert sec["level"] == "FAIL" and any(p["check"] == "reddit posts" for p in sec["problems"])


def _watchdog():
    spec = importlib.util.spec_from_file_location("watchdog", backend / "scripts" / "ci" / "watchdog.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fake_api(runs, steps=None, state="active"):
    def api(path):
        if path.endswith("nightly.yml"):
            return {"state": state}
        if "/runs?" in path:
            return {"workflow_runs": runs}
        return {"jobs": [{"name": "nightly", "steps": [{"name": n, "conclusion": c} for n, c in (steps or {}).items()]}]}
    return api


NOW = datetime(2026, 12, 9, 17, 40, tzinfo=timezone.utc)


# earlier nights' runs (Dec 6 and Dec 7 slots, both late starts), so only the run under test decides
HIST = [{"id": 90, "created_at": "2026-12-07T09:00:00Z", "status": "completed", "conclusion": "success"},
        {"id": 91, "created_at": "2026-12-08T10:00:00Z", "status": "completed", "conclusion": "success"}]


def test_watchdog_flags_missing_hung_and_early_death():
    W = _watchdog()
    ok_run = {"id": 1, "created_at": "2026-12-09T04:10:00Z", "status": "completed", "conclusion": "success"}
    assert W.assess(fake_api(HIST + [ok_run], {"Pull data": "success", "Step results": "success"}), NOW) == []
    # red run whose own checks ran: they already emailed, the watchdog stays quiet
    assert W.assess(fake_api(HIST + [{**ok_run, "conclusion": "failure"}], {"Step results": "failure"}), NOW) == []
    old = {**ok_run, "created_at": "2026-12-05T04:10:00Z"}
    assert "no nightly run has started" in W.assess(fake_api([old]), NOW)[0]
    hung = {**ok_run, "status": "in_progress", "created_at": "2026-12-09T05:00:00Z"}
    assert "still" in W.assess(fake_api(HIST + [hung]), NOW)[0]
    died = {**ok_run, "conclusion": "failure"}
    p = W.assess(fake_api(HIST + [died], {"Install": "success", "Pull data": "failure", "Step results": "skipped"}), NOW)
    assert "before its own checks" in p[0] and "Pull data" in p[0]
    assert "disabled" in W.assess(fake_api(HIST + [ok_run], {"Step results": "success"},
                                           state="disabled_inactivity"), NOW)[0]


def test_watchdog_a_skipped_night_cannot_hide_behind_a_later_good_run():
    """Codex review of PR 53: the Dec 7 slot never ran, the Dec 8 one did. Checking only the newest run would pass."""
    W = _watchdog()
    later = {"id": 2, "created_at": "2026-12-09T08:00:00Z", "status": "completed", "conclusion": "success"}
    p = W.assess(fake_api([HIST[0], later], {"Step results": "success"}), datetime(2026, 12, 10, 1, 0, tzinfo=timezone.utc))
    assert len(p) == 1 and "Dec 07 23:17" in p[0]


def test_watchdog_waits_for_a_late_github_start():
    """Dec 10 2026: GitHub ran the 17:40 watchdog at 07:07 UTC, 8 h after the 23:17 slot, before the (late) nightly
    had started. That is normal GitHub lateness, not a missed night."""
    W = _watchdog()
    early = datetime(2026, 12, 10, 7, 7, tzinfo=timezone.utc)
    prev = {"id": 1, "created_at": "2026-12-09T07:41:00Z", "status": "completed", "conclusion": "failure"}
    assert W.assess(fake_api(HIST + [prev], {"Step results": "failure"}), early) == []
    # long after the next slot with still nothing new: that IS a missed night
    late = datetime(2026, 12, 11, 3, 0, tzinfo=timezone.utc)
    assert "no nightly run has started" in W.assess(fake_api([prev]), late)[0]


def test_watchdog_waits_for_an_18_hour_late_start():
    """Dec 15 2026: the watchdog ran at 13:29 UTC, 14 h after the Dec 14 23:17 slot; that night's nightly only started
    at 16:49 UTC (17.5 h late) and succeeded. The watchdog must not call that a missed night."""
    W = _watchdog()
    now = datetime(2026, 12, 15, 13, 29, tzinfo=timezone.utc)
    runs = [{"id": i, "created_at": c, "status": "completed", "conclusion": "success"}
            for i, c in enumerate(["2026-12-13T10:00:11Z", "2026-12-14T10:45:01Z"])]
    assert W.assess(fake_api(runs, {"Step results": "success"}), now) == []


def test_watchdog_checkout_has_the_email_module():
    """Dec 15 2026: the sparse checkout held only scripts/ci, so the heads-up email died on 'No module named src'."""
    wf = (backend.parent / ".github" / "workflows" / "nightly-watchdog.yml").read_text()
    assert "backend/src/n_dashboard" in wf
    src = (backend / "scripts" / "ci" / "watchdog.py").read_text()
    assert "from src.n_dashboard import email_html" in src


def test_paper_orders_too_late_is_a_warning_not_an_email(env):
    pd.DataFrame({"run_id": ["20261208_081500"], "status": ["deferred"], "order_window": ["late"],
                  "target_session": ["2026-12-08"]}).to_csv(env / "trading_dir" / "paper_runs.csv", index=False)
    rows = H.paper_rows("20261208_080000")
    assert rows[0]["level"] == "WARN" and "2026-12-08" in rows[0]["detail"]
    assert H.paper_rows("20261209_080000") == []   # tonight's paper step didn't run: the step row covers it
    pd.DataFrame({"run_id": ["20261208_081500"], "status": ["rebalanced"], "order_window": ["open_window"],
                  "target_session": ["2026-12-08"]}).to_csv(env / "trading_dir" / "paper_runs.csv", index=False)
    assert H.paper_rows("20261208_080000")[0]["level"] == "OK"


def test_paper_orders_empty_log_is_fine(env):
    (env / "trading_dir" / "paper_runs.csv").write_text("")
    assert H.paper_rows("") == []
    (env / "trading_dir" / "paper_runs.csv").write_text("run_id,status,order_window\n")
    assert H.paper_rows("") == []


def test_paper_orders_old_log_without_window_column(env):
    pd.DataFrame({"run_id": ["20261208_081500"], "status": ["hold"]}).to_csv(env / "trading_dir" / "paper_runs.csv", index=False)
    assert H.paper_rows("") == []


def test_scrip_email_has_html_and_plain_text_and_escapes():
    from src.n_dashboard import email_html as E
    m = {"status": "warning", "eyebrow": "Your holdings, Dec 13", "title": "Your holdings need a look",
         "sections": [{"label": "Big moves", "rows": [{"key": "<b>APLD</b>", "value": "-23.3%", "tone": "neg", "mono": True,
                                                       "note": "vs SPY over 5 days"}]}],
         "links": [("Open Portfolio", "https://x/#holdings"), ("This run", "")], "footer": "Watch only."}
    msg = E.message("Scrip: test", m, "a@example.com", "b@example.com")
    plain, page = E.body_text(msg), msg.get_body(("html",)).get_content()
    assert "NEEDS A LOOK: Your holdings need a look" in plain and "<b>APLD</b>: -23.3% (vs SPY over 5 days)" in plain
    assert "&lt;b&gt;APLD&lt;/b&gt;" in page and "<b>APLD</b>" not in page           # escaped in HTML
    assert E.LIGHT["neg"] in page and "▲" in page and "Needs a look" in page            # red only on the return, status has a shape + word
    assert "This run" not in page and "https://x/#holdings" in page                    # empty links dropped
