"""Write tonight's results to the GitHub job summary (ok / WARN / FAILED per check, no picks or P&L: the repo and its
logs are public) and exit 1 on any FAIL, so the run shows red.

The checks themselves live in src/n_dashboard/health.py: evening steps, Reddit collection (posts vs normal,
subreddits refusing), raw feed freshness and tonight's data checks. health_check.py ran them before the data push
(and emailed a heads-up on FAIL); this re-reads that result, or runs them again if that step didn't get to run.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))


def print_agent_digest() -> None:
    """The agent log's public half (counts and step names, no holdings, no returns), on one line between markers, for
    the daily review (scripts/review/nightly_facts.py): Claude's environment can read run logs but can't download
    artifacts."""
    from src.n_dashboard.agent_log import digest_path
    try:
        p = digest_path(public=True)
        if p.exists():
            print("AGENT-DIGEST " + json.dumps(json.loads(p.read_text(encoding="utf-8")), default=str))
    except Exception as ex:   # never the reason a night turns red
        print(f"agent digest not printed ({type(ex).__name__})")


def main() -> int:
    from src.n_dashboard import health
    started = os.getenv("RUN_STARTED", "")
    h = health.load_latest()
    if not h or (started and str(h.get("run_started", "")) != started):
        h = health.assess(started=started)
    lines = [f"### Nightly health: {h['level']}", "", "| check | result | detail |", "|---|---|---|"]
    for r in h["rows"]:
        lines.append(f"| {r['check']} | {r['level']} | {str(r['detail']).replace('|', '/')} |")
    text = "\n".join(lines)
    print(text)
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(text + "\n\nFull report: run `python scripts/ci/data_store.py pull` locally, then open data/reports/latest.md.\n")
    print_agent_digest()
    return 1 if h["level"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
