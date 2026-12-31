"""Auto-merge for safe pull requests: merge a PR on its own once it has passed every check, but only when it
touches nothing sensitive. Anything sensitive waits for Colin's tap (label `needs-colin`).

Runs in .github/workflows/auto-merge.yml, stdlib only (no pip install needed).

A PR is merged (squash) only when ALL of these hold:
  - it is open, not a draft, from a branch of this repository (never a fork), and has no `hold` / `needs-colin` /
    `do-not-merge` label;
  - GitHub says it merges cleanly (mergeable_state "clean");
  - every check on its newest commit finished green (success, neutral or skipped), including `tests`;
  - Codex is not mid-review, and either finished reviewing the newest commit (its summary comment says so) or
    that commit is at least WAIT_MINUTES old (Codex reviews when a PR opens, not on every push);
  - no review thread is left unresolved and no review asks for changes (Codex findings come in as threads);
  - if it carries the `design-review` label: the newest panel comment came after its newest commit and says approve;
  - no changed file is on the PROTECTED list and no added line touches secrets or keys (see `sensitive`).

A PR that is otherwise ready but sensitive gets the `needs-colin` label and one comment saying why, once.
After a merge that changes the site, the dashboard workflow is started (a merge made by the Actions token does
not start push workflows on its own). While the nightly is running, site changes wait for the next pass: a nightly
that started before the merge would republish the old site.
"""
from __future__ import annotations

import fnmatch
import html
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

WAIT_MINUTES = 30
HOLD_LABELS = {"hold", "needs-colin", "do-not-merge"}
MARKER = "<!-- auto-merge -->"
PANEL_MARKER = "<!-- design-review-panel -->"
BOT = "github-actions[bot]"
CODEX = "chatgpt-codex-connector[bot]"
VERDICT = re.compile(r"^## Design review, round \d+ of \d+: \S* ?\*\*(approve|revise|reject|unclear)\*\*", re.M)
CODEX_STATE = re.compile(r"<!-- codex-review-state:v1 (.*?) -->", re.S)
OK_CONCLUSIONS = {"success", "neutral", "skipped"}
SELF_CHECKS = {"auto-merge"}   # this workflow's own job

# Paths a merge without Colin must never touch: workflows and secrets, the money path (model, signals, paper book,
# evening loop), the test bar and holdout, dependencies, and the rules for agents.
PROTECTED = [
    ".github/*",
    "AGENTS.md", "CLAUDE.md", "**/CLAUDE.md",
    "backend/requirements*.txt", "requirements*.txt", "package.json", "package-lock.json",
    "backend/src/evening.py", "backend/src/orchestrator.py",
    "backend/src/c_features/*", "backend/src/e_merge/*", "backend/src/f_train/*", "backend/src/g_predict/*",
    "backend/src/h_trade/*", "backend/src/i_pipeline/*", "backend/src/j_ledger/*", "backend/src/k_discovery/*",
    "docs/HOLDOUT_PLAN.md", "docs/TARGET_20D_PREREG.md", "docs/VERSION2_PREREG.md", "docs/MONEY_RULES.md",
    "backend/scripts/ci/data_store.py", "backend/scripts/ci/auto_merge.py", "backend/scripts/review/*",
    "*.env", "*.env.*", "*.pem", "*.key", "*secret*", "*credential*",
]
# An added line that reads or names a secret, a key or the environment.
SECRET_LINE = re.compile(
    r"secrets\.|os\.environ|getenv\(|api[_-]?key|passphrase|password|private[_-]?key|BEGIN [A-Z ]*PRIVATE|"
    r"bearer |authorization|access[_-]?token|client[_-]?secret", re.I)
SITE_PATHS = ["dashboard/*", "backend/src/n_dashboard/*", "backend/scripts/ci/build_dashboard.py"]


def _match(path: str, patterns: List[str]) -> bool:
    # fnmatch's * also crosses "/", so "dir/*" covers everything below dir
    base = path.split("/")[-1]
    return any(fnmatch.fnmatch(path, p) if "/" in p else fnmatch.fnmatch(base.lower(), p.lower())
               for p in patterns)


def sensitive(files: List[dict]) -> List[str]:
    """Why this change needs Colin (empty = nothing sensitive). files: GitHub's PR files list (filename, patch)."""
    why = []
    for f in files:
        name = f.get("filename", "")
        old = f.get("previous_filename") or ""
        if _match(name, PROTECTED) or (old and _match(old, PROTECTED)):
            why.append(f"touches `{name}`")
            continue
        if f.get("patch") is None and f.get("status") != "removed":
            if not name.endswith((".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif", ".ico", ".enc", ".json")):
                why.append(f"`{name}` has no readable diff")
            continue
        for line in (f.get("patch") or "").splitlines():
            if line.startswith("+") and not line.startswith("+++") and SECRET_LINE.search(line):
                why.append(f"`{name}` adds a line about secrets or keys")
                break
    return why


def _ts(s: Optional[str]) -> Optional[datetime]:
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def panel_verdict(comment: Optional[dict]) -> Optional[str]:
    """The judge's verdict from a genuine panel comment's heading (posted by the Actions bot), else None."""
    if not comment or (comment.get("user") or {}).get("login") != BOT or PANEL_MARKER not in (comment.get("body") or ""):
        return None
    m = VERDICT.search(comment["body"])
    return m.group(1) if m else None


def codex_state(comments: List[dict]) -> Optional[dict]:
    """Codex's own review-state note (from its summary comment), or None when Codex left none."""
    for c in reversed(comments):
        if (c.get("user") or {}).get("login") != CODEX:
            continue
        m = CODEX_STATE.search(c.get("body") or "")
        if m:
            try:
                return json.loads(html.unescape(m.group(1))).get("code_review") or {}
            except ValueError:
                return {}
    return None


def readiness(pr: dict, checks: List[dict], threads_open: Optional[int], changes_requested: bool,
              head_time: datetime, panel: Optional[dict], now: datetime, codex: Optional[dict] = None) -> List[str]:
    """Why this PR is not ready yet (empty = ready). Not-ready PRs are simply looked at again next pass."""
    wait = []
    labels = {lb["name"] for lb in pr.get("labels", [])}
    if pr.get("state") != "open" or pr.get("draft"):
        wait.append("not open or still a draft")
    if (pr.get("head", {}).get("repo") or {}).get("full_name") != (pr.get("base", {}).get("repo") or {}).get("full_name"):
        wait.append("comes from a fork")
    if labels & HOLD_LABELS:
        wait.append("has a hold label: " + ", ".join(sorted(labels & HOLD_LABELS)))
    if pr.get("mergeable_state") != "clean":
        wait.append(f"GitHub says merge state is {pr.get('mergeable_state')!r}")
    runs = [c for c in checks if c.get("name") not in SELF_CHECKS]
    if not any(c.get("name") == "tests" and c.get("conclusion") == "success" for c in runs):
        wait.append("tests have not passed on the newest commit")
    for c in runs:
        if c.get("status") != "completed":
            wait.append(f"check `{c.get('name')}` still running")
        elif c.get("conclusion") not in OK_CONCLUSIONS:
            wait.append(f"check `{c.get('name')}` ended {c.get('conclusion')}")
    sha = (pr.get("head") or {}).get("sha")
    # Codex reviews when a PR opens (or on "@codex review"), not on every push: a finished review of the newest
    # commit skips the wait; a review still running always waits; otherwise the newest commit gets WAIT_MINUTES.
    reviewed_head = codex is not None and codex.get("commit_sha") == sha and codex.get("status") == "completed"
    if codex is not None and codex.get("status") not in ("completed", None):
        wait.append("Codex is still reviewing")
    elif not reviewed_head and (now - head_time).total_seconds() < WAIT_MINUTES * 60:
        wait.append(f"newest commit is under {WAIT_MINUTES} minutes old (time for Codex to review)")
    if threads_open is None:
        wait.append("could not read every review thread")
    elif threads_open:
        wait.append(f"{threads_open} review thread(s) unresolved")
    if changes_requested:
        wait.append("a review asks for changes")
    if "design-review" in labels:
        if not panel or panel_verdict(panel) is None:
            wait.append("design review has not answered yet")
        elif _ts(panel["created_at"]) < head_time:
            wait.append("design review has not looked at the newest commit")
        elif panel_verdict(panel) != "approve":
            wait.append(f"design review verdict is {panel_verdict(panel)!r}, not approve")
    return wait


# --------------------------------------------------------------------------------------------------- GitHub calls

def _req(url: str, method: str = "GET", body: Optional[dict] = None):
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
                                          "Accept": "application/vnd.github+json",
                                          "X-GitHub-Api-Version": "2022-11-28"})
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read().decode()
    return json.loads(raw) if raw else {}


def _gh(path: str, method: str = "GET", body: Optional[dict] = None):
    return _req(f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/{path}", method, body)


def _pages(path: str) -> list:
    out, page = [], 1
    sep = "&" if "?" in path else "?"
    while True:
        got = _gh(f"{path}{sep}per_page=100&page={page}")
        items = got.get("check_runs", []) if isinstance(got, dict) else got
        out += items
        if len(items) < 100:
            return out
        page += 1


def _open_threads(number: int) -> Optional[int]:
    """Unresolved review threads, every page read; None (= do not merge) if any page can't be read."""
    owner, name = os.environ["GITHUB_REPOSITORY"].split("/")
    q = ("query($o:String!,$n:String!,$p:Int!,$c:String){repository(owner:$o,name:$n){pullRequest(number:$p){"
         "reviewThreads(first:100,after:$c){nodes{isResolved} pageInfo{hasNextPage endCursor}}}}}")
    open_, cursor = 0, None
    for _ in range(50):
        got = _req("https://api.github.com/graphql", "POST",
                   {"query": q, "variables": {"o": owner, "n": name, "p": number, "c": cursor}})
        if got.get("errors"):
            return None
        conn = got["data"]["repository"]["pullRequest"]["reviewThreads"]
        open_ += sum(1 for t in conn["nodes"] if not t["isResolved"])
        if not conn["pageInfo"]["hasNextPage"]:
            return open_
        cursor = conn["pageInfo"]["endCursor"]
    return None


def _changes_requested(number: int) -> bool:
    last: Dict[str, str] = {}
    for r in _pages(f"pulls/{number}/reviews"):
        if r.get("state") in ("APPROVED", "CHANGES_REQUESTED", "DISMISSED"):
            last[r["user"]["login"]] = r["state"]
    return "CHANGES_REQUESTED" in last.values()


def _panel_comment(comments: List[dict]) -> Optional[dict]:
    ours = [c for c in comments if PANEL_MARKER in (c.get("body") or "") and (c.get("user") or {}).get("login") == BOT]
    return ours[-1] if ours else None


def _nightly_running() -> bool:
    for status in ("in_progress", "queued"):
        got = _gh(f"actions/workflows/nightly.yml/runs?status={status}&per_page=1")
        if got.get("total_count"):
            return True
    return False


def _flag(pr: dict, why: List[str]) -> None:
    number = pr["number"]
    if any(MARKER in (c.get("body") or "") for c in _pages(f"issues/{number}/comments")):
        return
    body = "\n".join([MARKER, "**Waiting for Colin.** Everything has passed, but this change is not one the robot may "
                      "merge on its own:", ""] + [f"- {w}" for w in why[:12]] +
                     ["", "Merge it yourself when you are happy with it.", "", "---",
                      "_Posted by the auto-merge workflow (`backend/scripts/ci/auto_merge.py`)._"])
    _gh(f"issues/{number}/comments", "POST", {"body": body})
    _gh(f"issues/{number}/labels", "POST", {"labels": ["needs-colin"]})


def run(dry: bool = False) -> int:
    now = datetime.now(timezone.utc)
    nightly = None
    for item in _pages("pulls?state=open"):
        number = item["number"]
        try:
            pr = _gh(f"pulls/{number}")
            sha = pr["head"]["sha"]
            commit = _gh(f"commits/{sha}")
            head_time = _ts(commit["commit"]["committer"]["date"])
            checks = _pages(f"commits/{sha}/check-runs")
            comments = _pages(f"issues/{number}/comments")
            wait = readiness(pr, checks, _open_threads(number), _changes_requested(number), head_time,
                             _panel_comment(comments), now, codex_state(comments))
        except (urllib.error.URLError, KeyError, TypeError) as e:   # unreadable PR: leave it for next pass
            print(f"#{number} skipped, could not read it: {getattr(e, 'url', '')} {e}")
            continue
        if wait:
            print(f"#{number} waits: " + "; ".join(wait))
            continue
        files = _pages(f"pulls/{number}/files")
        why = sensitive(files)
        if why:
            print(f"#{number} needs Colin: " + "; ".join(why))
            if not dry:
                _flag(pr, why)
            continue
        site = any(_match(f["filename"], SITE_PATHS) for f in files)
        if site:
            nightly = _nightly_running() if nightly is None else nightly
            if nightly:
                print(f"#{number} changes the site; waits until the nightly finishes")
                continue
        print(f"#{number} is safe and ready: merging")
        if dry:
            continue
        try:
            _gh(f"pulls/{number}/merge", "PUT", {"merge_method": "squash", "sha": sha,
                                                 "commit_title": f"{pr['title']} (#{number})"})
        except urllib.error.HTTPError as e:   # head moved or conflict: try again next pass
            print(f"#{number} merge refused: HTTP {e.code}")
            continue
        _gh(f"issues/{number}/comments", "POST", {"body": f"{MARKER}\nMerged on its own: every check passed, "
            "no open review threads, and it touches nothing sensitive.\n\n---\n"
            "_Posted by the auto-merge workflow (`backend/scripts/ci/auto_merge.py`)._"})
        if site:
            _gh("actions/workflows/dashboard.yml/dispatches", "POST", {"ref": pr["base"]["ref"]})
    return 0


if __name__ == "__main__":
    sys.exit(run(dry="--dry-run" in sys.argv))
