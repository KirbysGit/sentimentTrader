"""Nightly watchdog: catches the bad nights the nightly run can't report itself.

The nightly run checks its own health (health_check.py, run_summary.py) and emails on a problem, but it can't email if
it never started (GitHub skipped or disabled the schedule), hung, or died before those steps (install / data pull
failed). This runs separately, once a day in the early afternoon New York time, and looks at the nightly runs through
GitHub's API:

  * the scheduled nightly is disabled                    -> FAIL (and it tries to re-enable it)
  * no nightly run started for one of the last SLOTS_CHECKED scheduled times that are more than START_GRACE_HOURS
    old -> FAIL. Each slot is checked on its own (a run counts for a slot if it started within the 24 h after it),
    so a skipped night can't hide behind a later good run. GitHub often starts scheduled runs 5-18 h late, and
    can start this watchdog late too, so a younger slot is not judged yet; the next day's watchdog covers it.
  * the newest run is still going after MAX_RUN_HOURS    -> FAIL
  * the newest run ended before its "Step results" step  -> FAIL (the run's own checks never ran)
Anything else (including a red run whose own checks DID run and already emailed) is left alone.

It also keeps the schedule alive: GitHub turns off scheduled workflows in a public repo after 60 days without
activity, and during a feature freeze nobody pushes. Calling the "enable workflow" endpoint counts as activity.

Standard library only (no pip install). Env: GITHUB_TOKEN, GITHUB_REPOSITORY, optional ALERT_SMTP_USER /
ALERT_SMTP_PASS / ALERT_EMAIL_TO (+ ALERT_SMTP_HOST / ALERT_SMTP_PORT). Exit 1 when it found a problem.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Callable, List, Optional

WORKFLOW = "nightly.yml"
KEEPALIVE = ("nightly.yml", "nightly-watchdog.yml")
CRON_UTC = (23, 17)          # nightly.yml's schedule
MAX_RUN_HOURS = 6
START_GRACE_HOURS = 22       # GitHub starts the 23:17 schedule up to ~18 h late (Dec 15 2026: 17.5 h); a slot isn't
                             # "missed" before this. Kept under 24 h so a truly skipped night is still caught next day.
SLOTS_CHECKED = 2            # this watchdog runs once a day, sometimes late or skipped: look at 2 slots each time
CHECK_STEP = "Step results"


def last_scheduled(now: datetime) -> datetime:
    t = now.replace(hour=CRON_UTC[0], minute=CRON_UTC[1], second=0, microsecond=0)
    return t if t <= now else t - timedelta(days=1)


def _ts(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def assess(api: Callable[[str], dict], now: Optional[datetime] = None) -> List[str]:
    """Problems found (empty = fine). api(path) -> parsed JSON for GET https://api.github.com/repos/<repo>/<path>."""
    now = now or datetime.now(timezone.utc)
    problems = []
    wf = api(f"actions/workflows/{WORKFLOW}")
    if wf.get("state") != "active":
        problems.append(f"the nightly workflow is {wf.get('state')} on GitHub (no runs will start until it is enabled)")
    runs = [r for r in api(f"actions/workflows/{WORKFLOW}/runs?per_page=10").get("workflow_runs", [])]
    due = last_scheduled(now - timedelta(hours=START_GRACE_HOURS))
    if not runs:
        return problems + ["no nightly run has ever started"]
    newest = max(runs, key=lambda r: r["created_at"])
    started = _ts(newest["created_at"])
    starts = [_ts(r["created_at"]) for r in runs]
    for k in range(SLOTS_CHECKED - 1, -1, -1):          # oldest first
        slot = due - timedelta(days=k)
        lo, hi = slot - timedelta(minutes=30), slot + timedelta(hours=24) - timedelta(minutes=30)
        if not any(lo <= t < hi for t in starts):
            hrs = (now - slot).total_seconds() / 3600
            problems.append(f"no nightly run has started for the {slot:%b %d %H:%M} UTC schedule ({hrs:.0f} h ago); "
                            f"the last one started {started:%b %d %H:%M} UTC")
    if started < due - timedelta(minutes=30):
        return problems
    if newest["status"] != "completed":
        if now - started > timedelta(hours=MAX_RUN_HOURS):
            problems.append(f"the nightly run that started {started:%b %d %H:%M} UTC is still '{newest['status']}' after "
                            f"{(now - started).total_seconds() / 3600:.0f} h")
        return problems
    jobs = api(f"actions/runs/{newest['id']}/jobs").get("jobs", [])
    job = next((j for j in jobs if j.get("name") == "nightly"), None)
    steps = {s.get("name"): s.get("conclusion") for s in (job or {}).get("steps", [])}
    if steps.get(CHECK_STEP) not in ("success", "failure"):
        broke = next((n for n, c in steps.items() if c == "failure"), None)
        problems.append(f"the nightly run of {started:%b %d} ended '{newest.get('conclusion')}' before its own checks ran"
                        + (f" (failed at step '{broke}')" if broke else ""))
    return problems


def github_api(repo: str, token: str):
    def call(path: str, method: str = "GET") -> dict:
        req = urllib.request.Request(f"https://api.github.com/repos/{repo}/{path}", method=method,
                                     headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                                              "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "rtsa-watchdog"})
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read()
        return json.loads(body) if body else {}
    return call


def send_email(subject: str, problems: List[str], repo: str, smtp_cls=None) -> str:
    """A Scrip email (src/n_dashboard/email_html.py: standard library only, so no install is needed here)."""
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
    from src.n_dashboard import email_html as E
    model = {"status": "failed", "eyebrow": f"Watchdog, {datetime.now(timezone.utc):%b %d}",
             "title": "The nightly run was missed or broke early",
             "lead": "Its own checks never ran, so this is the only heads-up. Re-run by hand: Actions > nightly > Run workflow.",
             "sections": [{"label": "What the watchdog saw", "rows": [{"key": p, "value": ""} for p in problems]}],
             "links": [("Nightly runs", f"https://github.com/{repo}/actions/workflows/{WORKFLOW}")],
             "footer": "You get email only when something needs you."}
    return E.send(subject, model, smtp_cls)


def main() -> int:
    repo, token = os.getenv("GITHUB_REPOSITORY", ""), os.getenv("GITHUB_TOKEN", "")
    if not repo or not token:
        print("GITHUB_REPOSITORY / GITHUB_TOKEN not set")
        return 1
    api = github_api(repo, token)
    for wf in KEEPALIVE:   # keeps the schedules from being auto-disabled after 60 quiet days (and re-enables)
        try:
            api(f"actions/workflows/{wf}/enable", "PUT")
            print(f"keepalive: {wf} enabled")
        except Exception as ex:
            print(f"::warning::keepalive for {wf} failed: {ex}")
    problems = assess(api)
    if not problems:
        print("watchdog: last nightly run started on time and ran its own checks")
        return 0
    for p in problems:
        print(f"::error::{p}")
    try:
        print("heads-up: " + send_email("Scrip: nightly run missed or broken", problems, repo))
    except Exception as ex:
        print(f"::warning::watchdog email failed: {type(ex).__name__}: {str(ex)[:200]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
