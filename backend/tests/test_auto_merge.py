"""Auto-merge rules (scripts/ci/auto_merge.py): what counts as sensitive and when a PR is ready. No network."""
import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

spec = importlib.util.spec_from_file_location("auto_merge", Path(__file__).resolve().parents[1] / "scripts" / "ci" / "auto_merge.py")
am = importlib.util.module_from_spec(spec)
spec.loader.exec_module(am)

NOW = datetime(2026, 12, 14, 22, 0, tzinfo=timezone.utc)


def _f(name, patch="@@ -1 +1 @@\n-a\n+b", **kw):
    return {"filename": name, "patch": patch, "status": "modified", **kw}


def test_safe_changes_pass():
    files = [_f("dashboard/app.js"), _f("docs/ARCHITECTURE.md"), _f("backend/src/n_dashboard/sources.py"),
             _f("backend/tests/test_source_views.py"), _f("dashboard/brand/logo.png", patch=None)]
    assert am.sensitive(files) == []


def test_protected_paths_need_colin():
    for name in [".github/workflows/nightly.yml", "AGENTS.md", "CLAUDE.md", "backend/requirements.txt",
                 "backend/src/evening.py", "backend/src/h_trade/paper.py", "backend/src/f_train/train.py",
                 "backend/src/i_pipeline/holdout.py", "backend/src/k_discovery/leads.py",
                 "backend/scripts/ci/data_store.py", "backend/scripts/ci/auto_merge.py", "config/prod.env",
                 "backend/my_secret_notes.txt", "backend/scripts/review/panel.py"]:
        assert am.sensitive([_f(name)]), name
    # a rename out of a protected place counts too
    assert am.sensitive([_f("docs/x.py", previous_filename="backend/src/h_trade/x.py")])


def test_secret_lines_need_colin():
    for line in ["key = os.environ['ALPACA_KEY']", "token: ${{ secrets.FOO }}", "api_key='abc'",
                 "headers={'Authorization': 'Bearer x'}", "x = os.getenv('BSKY_APP_PASSWORD')"]:
        assert am.sensitive([_f("dashboard/app.js", patch=f"@@ -0,0 +1 @@\n+{line}")]), line
    # removing such a line, or the diff header, is not flagged
    assert am.sensitive([_f("dashboard/app.js", patch="@@ -1 +0,0 @@\n-x = os.environ['A']")]) == []
    # an unreadable diff on a code file needs a human
    assert am.sensitive([_f("backend/src/n_dashboard/huge.py", patch=None)])


def _pr(**kw):
    pr = {"number": 7, "state": "open", "draft": False, "labels": [], "mergeable_state": "clean",
          "head": {"repo": {"full_name": "o/r"}}, "base": {"repo": {"full_name": "o/r"}}}
    pr.update(kw)
    return pr


GREEN = [{"name": "tests", "status": "completed", "conclusion": "success"},
         {"name": "panel", "status": "completed", "conclusion": "skipped"},
         {"name": "auto-merge", "status": "in_progress", "conclusion": None}]
OLD = NOW - timedelta(minutes=45)


def test_ready_when_everything_green():
    assert am.readiness(_pr(), GREEN, 0, False, OLD, None, NOW) == []


def test_waits_for_each_reason():
    cases = [
        (dict(pr=_pr(draft=True)), "draft"),
        (dict(pr=_pr(head={"repo": {"full_name": "x/fork"}})), "fork"),
        (dict(pr=_pr(labels=[{"name": "hold"}])), "hold"),
        (dict(pr=_pr(labels=[{"name": "needs-colin"}])), "hold"),
        (dict(pr=_pr(mergeable_state="blocked")), "merge state"),
        (dict(checks=GREEN[1:]), "tests have not passed"),
        (dict(checks=GREEN + [{"name": "lint", "status": "completed", "conclusion": "failure"}]), "ended failure"),
        (dict(checks=GREEN + [{"name": "GitGuardian", "status": "queued", "conclusion": None}]), "still running"),
        (dict(head=NOW - timedelta(minutes=10)), "under 30 minutes"),
        (dict(threads=2), "unresolved"),
        (dict(changes=True), "asks for changes"),
    ]
    for kw, expect in cases:
        why = am.readiness(kw.get("pr", _pr()), kw.get("checks", GREEN), kw.get("threads", 0),
                           kw.get("changes", False), kw.get("head", OLD), None, NOW)
        assert any(expect in w for w in why), (expect, why)


def test_design_review_label_needs_fresh_approve():
    pr = _pr(labels=[{"name": "design-review"}])
    after = (OLD + timedelta(minutes=5)).isoformat()
    before = (OLD - timedelta(minutes=5)).isoformat()
    ok = {"created_at": after, "body": am.PANEL_MARKER + "\n## Design review, round 2 of 3: ✅ **approve**"}
    assert am.readiness(pr, GREEN, 0, False, OLD, ok, NOW) == []
    assert am.readiness(pr, GREEN, 0, False, OLD, None, NOW)
    assert am.readiness(pr, GREEN, 0, False, OLD, {**ok, "created_at": before}, NOW)
    assert am.readiness(pr, GREEN, 0, False, OLD, {**ok, "body": "round 3: 🛠️ **revise**"}, NOW)
