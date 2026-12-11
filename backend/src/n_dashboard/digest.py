"""Weekly digest: one short email a week instead of pings (Colin, Dec 11 2026).

Sent by the first nightly health check on or after Sunday (scripts/ci/health_check.py), through the same optional
ALERT_* SMTP secrets as the failure heads-up; without them it is only written to data/reports/digest_latest.md.
A bad night still emails on its own the same evening (health.alert): the digest is for "how is the data piling up".

What it says, last 7 days:
  * nights      how many nightly runs, Reddit posts collected (total, lowest night), steps that FAILED
  * social      rows stored per source (wide Reddit posts + comments, Stocktwits, Bluesky), and any collector
                that was blocked or failed, with how many nights
  * worth a look  anything that went to zero, or a collector blocked every night
Counts only, no picks or P&L (same rule as the public log).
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
    today = (today or pd.Timestamp(datetime.now(timezone.utc).date())).normalize()
    since = (today - pd.Timedelta(days=7)).tz_localize("UTC")
    ev, posts, soc = _evening(since), _posts(since), _social(since, today)
    lines: List[str] = [f"Week to {today.date()}: what came in and what broke. Counts only.", ""]
    lines.append(f"Nights run: {ev['runs']}" + (f", Reddit posts {posts['total']:,} (lowest night {posts['lowest']:,})"
                                                if posts else ""))
    if ev["failed"]:
        lines.append("Steps that failed: " + ", ".join(f"{k} x{v}" for k, v in sorted(ev["failed"].items())))
    else:
        lines.append("Steps that failed: none")
    lines += ["", "Social archive (storage only, feeds nothing live yet):"]
    names = {"reddit_posts": "Reddit posts (wide)", "reddit_comments": "Reddit comments", "stocktwits": "Stocktwits",
             "bluesky": "Bluesky"}
    for k, label in names.items():
        lines.append(f"  {label}: {int(soc['rows'].get(k, 0)):,} rows")
    attention = []
    for plat, st in sorted(soc["status"].items()):
        bad = {s: n for s, n in st.items() if s not in ("ok", "partial", "skipped")}
        if bad:
            lines.append(f"  {plat}: " + ", ".join(f"{s} {n} night(s)" for s, n in bad.items()))
            if sum(bad.values()) >= sum(st.values()):
                attention.append(f"{plat} did not work any night this week ({', '.join(bad)})")
    for k, label in names.items():
        if soc["rows"].get(k, 0) == 0 and soc["status"]:
            attention.append(f"no {label} rows stored all week")
    if posts and posts.get("lowest", 1) == 0:
        attention.append("a night collected 0 Reddit posts")
    lines += ["", "Worth a look: " + ("; ".join(attention) if attention else "nothing")]
    level = "attention" if attention or ev["failed"] else "ok"
    return {"subject": f"SentimentTrader weekly: {'needs a look' if level != 'ok' else 'all collecting'}",
            "lines": lines, "level": level, "date": today.date().isoformat()}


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
    from .health import send_email
    res = send_email(d["subject"], d["lines"], site_url, smtp_cls) if send else "email skipped (--no-email)"
    _state_path().write_text(json.dumps({"last_sent": d["date"], "result": res}))
    return f"weekly digest written; {res}"
