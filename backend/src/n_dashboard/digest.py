"""Weekly summary: a few lines on Sundays (Colin, Dec 11 2026; cut down Dec 14 2026: "email me only when something
needs me").

Sent by the first nightly health check on or after Sunday (scripts/ci/health_check.py), through the same optional
ALERT_* SMTP secrets as the failure heads-up; it is also written to data/reports/digest_latest.md. A bad night
still emails on its own the same evening (health.alert). The detail (rows per source, collector statuses, research
jobs like the Bluesky backfill, news bursts and big moves on holdings) is in the agent log
(src/n_dashboard/agent_log.py: data/reports/agent_digest.json), not in this email.

The email says: how many nights ran and whether any step failed, total rows stored, and "needs a look" only for
things broken several nights running (agent_log.streaks) or a night with 0 Reddit posts. Research jobs are never
"needs a look" (a rate-limited pause is how a long backfill normally ends). Counts only, no picks or P&L.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd

from src.i_pipeline import paths

SEND_WEEKDAY = 6           # Sunday
state_name = "digest_state.json"


def _state_path():
    return paths.reports_dir / state_name


def due(today: Optional[pd.Timestamp] = None) -> bool:
    today = (today or pd.Timestamp(datetime.now(timezone.utc).date())).normalize()
    p = _state_path()
    last = None
    if p.exists():
        try:
            last = pd.Timestamp(json.loads(p.read_text())["last_sent"])
        except Exception:
            last = None
    if last is not None and (today - last).days < 6:
        return False
    return today.weekday() == SEND_WEEKDAY or (last is not None and (today - last).days >= 8)


def _evening(since: pd.Timestamp) -> Dict[str, object]:
    p = paths.reports_dir / "evening_runs.csv"
    if not p.exists():
        return {"runs": 0, "failed": {}}
    d = pd.read_csv(p, dtype=str)
    t = pd.to_datetime(d["run_id"], format="%Y%m%d_%H%M%S", errors="coerce", utc=True)
    d = d[t >= since]
    failed: Dict[str, int] = {}
    for c in d.columns:
        if c == "run_id":
            continue
        n = int(d[c].fillna("").str.startswith("FAILED").sum())
        if n:
            failed[c] = n
    return {"runs": len(d), "failed": failed}


def _posts(since: pd.Timestamp) -> Dict[str, object]:
    from .health import history_path
    p = history_path()
    if not p.exists():
        return {}
    d = pd.read_csv(p)
    t = pd.to_datetime(d["run"], errors="coerce", utc=True, format="mixed")
    if t.isna().all():
        t = pd.to_datetime(d["run"], format="%Y%m%d_%H%M%S", errors="coerce", utc=True)
    d = d[t >= since]
    if d.empty:
        return {}
    x = pd.to_numeric(d["posts"], errors="coerce")
    return {"nights": int(len(d)), "total": int(x.sum()), "lowest": int(x.min())}


def _social(since: pd.Timestamp, today: pd.Timestamp) -> Dict[str, object]:
    from src.a_social import archive as A
    vol = A.volume(days=7, today=today.date().isoformat())
    by_kind = vol.groupby("kind")["rows"].sum().to_dict() if len(vol) else {}
    zero_days = vol[vol["rows"] == 0].groupby("kind").size().to_dict() if len(vol) else {}
    status: Dict[str, Dict[str, int]] = {}
    if A.log_path.exists():
        lg = pd.read_csv(A.log_path)
        lg = lg[pd.to_datetime(lg["run_utc"], utc=True, errors="coerce", format="mixed") >= since]
        for plat, g in lg.groupby("platform"):
            status[plat] = g["status"].value_counts().to_dict()
    return {"rows": by_kind, "zero_days": zero_days, "status": status}


def build(today: Optional[pd.Timestamp] = None) -> Dict[str, object]:
    from . import agent_log as AL
    today = (today or pd.Timestamp(datetime.now(timezone.utc).date())).normalize()
    since = (today - pd.Timedelta(days=7)).tz_localize("UTC")
    ev, posts, soc = _evening(since), _posts(since), _social(since, today)
    attention = [s["detail"] for s in AL.streaks()]
    if posts and posts.get("lowest", 1) == 0:
        attention.append("a night collected 0 Reddit posts")
    failed = ", ".join(f"{k} x{v}" for k, v in sorted(ev["failed"].items()))
    stored = int(sum(soc["rows"].values()))
    level = "attention" if attention else "ok"
    rows = [{"key": "Nights run", "value": f"{ev['runs']}"},
            {"key": "Steps that failed", "value": failed or "none", "tone": "bad" if failed else None},
            {"key": "Social rows stored", "value": f"{stored:,}", "note": "storage only, feeds nothing live yet"}]
    if posts:
        rows.insert(1, {"key": "Reddit posts", "value": f"{posts['total']:,}", "note": f"lowest night {posts['lowest']:,}"})
    model = {"status": "warning" if attention else "ok", "eyebrow": f"Week to {today:%b %d}",
             "title": "Nothing needs you this week" if not attention else
                      ("One thing needs a look" if len(attention) == 1 else f"{len(attention)} things need a look"),
             "sections": ([{"label": "Needs a look", "rows": [{"key": a, "value": ""} for a in attention[:3]]}] if attention else [])
                         + [{"label": "The week", "rows": rows}],
             "links": [], "footer": "Detail for an agent: data/reports/agent_digest.json and the nightly run's "
                                    "agent-digest artifact. Counts only, no picks or P&L."}
    lines = [f"Week to {today.date()}: {ev['runs']} nights ran, " + (f"failed steps: {failed}." if failed else "no step failed."),
             f"Stored {stored:,} social rows" + (f" and {posts['total']:,} Reddit posts" if posts else "") + ".",
             ("Needs a look: " + "; ".join(attention[:3])) if attention else "Nothing needs you.",
             "Detail for an agent: data/reports/agent_digest.json (and the run's agent-digest artifact)."]
    return {"subject": f"Scrip weekly: {'needs a look' if level != 'ok' else 'all fine'}",
            "lines": lines, "model": model, "level": level, "date": today.date().isoformat()}


def maybe_send(today: Optional[pd.Timestamp] = None, site_url: str = "", smtp_cls=None, force: bool = False,
               send: bool = True) -> str:
    """Write the digest when due; email it too unless send=False (health_check.py --no-email)."""
    today = (today or pd.Timestamp(datetime.now(timezone.utc).date())).normalize()
    if not force and not due(today):
        return "weekly digest not due"
    d = build(today)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    (paths.reports_dir / "digest_latest.md").write_text("# " + d["subject"] + "\n\n" + "\n".join(d["lines"]) + "\n",
                                                       encoding="utf-8")
    from . import email_html as E
    if site_url:
        d["model"]["links"] = [("Open Scrip", site_url), ("This run", E.run_url())]
    res = E.send(d["subject"], d["model"], smtp_cls) if send else "email skipped (--no-email)"
    _state_path().write_text(json.dumps({"last_sent": d["date"], "result": res}))
    return f"weekly digest written; {res}"
