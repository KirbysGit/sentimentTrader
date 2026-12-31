"""Facts for the daily self-review (docs/review/README.md), as one JSON object. Stdlib + the `gh` CLI, read-only.

  python3 backend/scripts/review/nightly_facts.py [owner/repo]

What it gathers: the last nightly run (result, health table, the agent log's public half), run times of the last 14
nights, other workflows that failed this week, open review actions with their age, open and recently merged pull
requests, and the last weekly experiment.

Blind on purpose: nothing here says how any signal, pick or the paper book has done since the locked test began on
2026-12-07. Don't add it: the review proposes changes, so it must not see those results.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from typing import Dict, List

DEFAULT_REPO = "KirbysGit/rtsa"
EXPERIMENTS_SINCE = "2026-12-31"   # no weekly experiment exists before this day
STAMP = re.compile(r"^\ufeff?\d{4}-\d\d-\d\dT[\d:.]+Z ?")
HEALTH = re.compile(r"^\| (?P<check>[^|]+) \| (?P<level>OK|WARN|FAIL) \| (?P<detail>.*) \|$")
SOURCE = re.compile(r"^\| (?P<check>[^|]+) \| (?P<level>BLOCKED/FAILED) \| (?P<detail>.*) \|$")


def gh(path: str) -> str:
    r = subprocess.run(["gh", "api", path], capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        raise RuntimeError(f"gh api {path}: {r.stderr.strip()[:200]}")
    return r.stdout


def parse_log(text: str) -> Dict[str, object]:
    """Health rows, sources that refused, and the agent digest from a nightly run's log."""
    health: Dict[str, dict] = {}
    blocked: List[dict] = []
    digest = None
    for line in text.splitlines():
        line = STAMP.sub("", line)
        m = HEALTH.match(line)
        if m:
            health[m["check"]] = {"check": m["check"], "level": m["level"], "detail": m["detail"]}
            continue
        m = SOURCE.match(line)
        if m:
            blocked.append({"source": m["check"], "detail": m["detail"][:160]})
        elif line.startswith("AGENT-DIGEST "):
            try:
                digest = json.loads(line[len("AGENT-DIGEST "):])
            except ValueError:
                pass
    return {"health": list(health.values()), "sources_refused": blocked, "agent_digest": digest}


def _t(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _minutes(run: dict) -> int:
    return round((_t(run["updated_at"]) - _t(run["run_started_at"])).total_seconds() / 60)


def gather(repo: str, now: datetime) -> Dict[str, object]:
    out: Dict[str, object] = {"repo": repo, "gathered_at": now.isoformat(timespec="seconds"), "missing": []}
    week = (now - timedelta(days=7)).date().isoformat()

    def part(name, fn):
        try:
            out[name] = fn()
        except Exception as ex:   # one missing part must not hide the others, and must be visible
            out[name] = None
            out["missing"].append(f"{name}: {ex}")

    def nightly():
        runs = json.loads(gh(f"repos/{repo}/actions/workflows/nightly.yml/runs?per_page=14&status=completed"))["workflow_runs"]
        last = runs[0]
        jobs = json.loads(gh(f"repos/{repo}/actions/runs/{last['id']}/jobs"))["jobs"]
        job = next(j for j in jobs if j["name"] == "nightly")
        return {"run": last["html_url"], "result": last["conclusion"], "started": last["run_started_at"],
                "hours_ago": round((now - _t(last["run_started_at"])).total_seconds() / 3600, 1),
                "minutes_last_14": [_minutes(r) for r in runs], "failed_last_14": sum(r["conclusion"] != "success" for r in runs),
                **parse_log(gh(f"repos/{repo}/actions/jobs/{job['id']}/logs"))}

    def failures():
        rs = json.loads(gh(f"repos/{repo}/actions/runs?status=failure&per_page=30&created=%3E%3D{week}"))["workflow_runs"]
        return [{"workflow": r["name"], "when": r["created_at"], "branch": r["head_branch"], "url": r["html_url"]} for r in rs]

    def actions():
        rs = json.loads(gh(f"repos/{repo}/issues?labels=review-action&state=open&per_page=100"))
        return [{"number": i["number"], "title": i["title"], "days_open": (now - _t(i["created_at"])).days,
                 "due": (re.search(r"^Due: (\d{4}-\d\d-\d\d)", i.get("body") or "", re.M) or [None, None])[1]} for i in rs if "pull_request" not in i]

    def pulls():
        op = json.loads(gh(f"repos/{repo}/pulls?state=open&per_page=50"))
        cl = json.loads(gh(f"repos/{repo}/pulls?state=closed&sort=updated&direction=desc&per_page=50"))
        return {"open": [{"number": p["number"], "title": p["title"], "days_open": (now - _t(p["created_at"])).days} for p in op],
                "merged_last_7_days": [{"number": p["number"], "title": p["title"]} for p in cl
                                       if p.get("merged_at") and p["merged_at"][:10] >= week]}

    def experiment():
        # the workflow also runs bake-offs and backfills: only a run whose "Weekly experiment" step ran counts
        rs = json.loads(gh(f"repos/{repo}/actions/workflows/nlp-bakeoff.yml/runs?per_page=20&status=success"))["workflow_runs"]
        for r in rs:
            if r["created_at"][:10] < EXPERIMENTS_SINCE:
                break
            jobs = json.loads(gh(f"repos/{repo}/actions/runs/{r['id']}/jobs"))["jobs"]
            if any(s["name"] == "Weekly experiment" and s["conclusion"] == "success" for j in jobs for s in j["steps"]):
                return {"last_run": r["html_url"], "days_ago": (now - _t(r["created_at"])).days}
        return None

    def weekly():
        rs = json.loads(gh(f"repos/{repo}/actions/workflows/design-review.yml/runs?event=schedule&per_page=1"))["workflow_runs"]
        return {"result": rs[0]["conclusion"], "when": rs[0]["created_at"], "url": rs[0]["html_url"]} if rs else None

    for name, fn in (("nightly", nightly), ("failed_runs_this_week", failures), ("open_actions", actions), ("pull_requests", pulls),
                     ("last_experiment", experiment), ("weekly_ai_review", weekly)):
        part(name, fn)
    return out


def main(argv: List[str]) -> int:
    facts = gather(argv[0] if argv else DEFAULT_REPO, datetime.now(timezone.utc))
    print(json.dumps(facts, indent=1))
    return 1 if facts["missing"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
