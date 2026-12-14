"""Nightly health check (src/n_dashboard/health.py): did tonight's run collect and process data?

Runs in nightly.yml after the collection + evening steps and BEFORE the data push, so the result is saved in the
snapshot (data/reports/health_latest.json) and the dashboard can show it. Prints a table (counts and step names
only: the repo and its logs are public) and emails a heads-up through the optional ALERT_* secrets only when
something needs Colin: a FAIL tonight, or something broken several nights running (src/n_dashboard/agent_log.py).
Everything else goes to the agent log (data/reports/agent_inbox.jsonl + agent_digest.json).
On Sundays it also writes (and emails) the short weekly summary: src/n_dashboard/digest.py.
Never fails the job itself: run_summary.py does that at the end.

    python scripts/ci/health_check.py [--no-email]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-email", action="store_true")
    a = ap.parse_args(argv)
    from src.n_dashboard import health
    h = health.assess(started=os.getenv("RUN_STARTED", ""))
    health.record(h)
    print(f"health: {h['level']}")
    for r in h["rows"]:
        print(f"  [{r['level']:4s}] {r['check']}: {r['detail']}")
    # email only what needs Colin (a FAIL tonight, or broken several nights running); the rest -> agent log
    from src.n_dashboard import agent_log
    try:
        streaks = agent_log.new_streaks()
        agent_log.record([{"source": "health", "kind": r["level"].lower(), "level": r["level"], "subject": r["check"],
                           "detail": r["detail"], "emailed": r["level"] == "FAIL" and not a.no_email}
                          for r in h.get("problems", [])])
    except Exception as ex:
        streaks = []
        print(f"::warning::agent log failed: {type(ex).__name__}: {str(ex)[:200]}")
    if not a.no_email:
        try:
            from build_dashboard import site_url
            res = health.alert(h, site_url(), streaks=streaks)
            print("heads-up: " + res)
            if streaks and res.startswith("emailed"):
                agent_log.mark_sent(streaks)
        except Exception as ex:
            print(f"::warning::health heads-up email failed: {type(ex).__name__}: {str(ex)[:200]}")
    # the weekly digest (src/n_dashboard/digest.py): Sundays, counts only, same optional ALERT_* email secrets
    try:
        from src.n_dashboard import digest
        try:
            from build_dashboard import site_url as _site
            url = _site()
        except Exception:
            url = ""
        print(digest.maybe_send(site_url=url, send=not a.no_email))
    except Exception as ex:
        print(f"::warning::weekly digest failed: {type(ex).__name__}: {str(ex)[:200]}")
    try:
        print(agent_log.write_digest(health=h))
    except Exception as ex:
        print(f"::warning::agent digest failed: {type(ex).__name__}: {str(ex)[:200]}")
    if h["level"] == "FAIL":
        print("::error::nightly health FAIL: " + "; ".join(r["check"] for r in h["problems"] if r["level"] == "FAIL"))
    elif h["level"] == "WARN":
        print("::warning::nightly health WARN: " + "; ".join(r["check"] for r in h["problems"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
