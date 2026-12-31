"""The agent log: everything worth knowing that does NOT need Colin, written for an agent to read and act on
(Colin, Dec 14 2026: "email me only when something needs me").

Email goes out only for (see docs/ARCHITECTURE.md "Emails and the agent log"):
  * a red night               any health FAIL tonight (src/n_dashboard/health.py alert)
  * broken several nights     an evening step FAILED, or a nightly social collector failed / was blocked, on each of
                              the last STREAK_NIGHTS runs (new_streaks below; the same issue at most once a week)
  * a big issue in his account  concentration, or a holding >= BIG_MOVE_EMAIL_PCT vs SPY in 5 days (holdings.py)
  * a short weekly summary    Sundays (digest.py), a few lines

Everything else lands here instead:
  data/reports/agent_inbox.jsonl         one JSON object per item per night: {date, source, kind, level, subject,
                                         detail, emailed, private}. Kept INBOX_KEEP_DAYS days. Inside the encrypted
                                         data snapshot (holdings items are private).
  data/reports/agent_digest.json         rolling 7-day picture: nights, failed steps, social rows and collector
                                         statuses, research jobs (e.g. bluesky_backfill) with their last status,
                                         streaks, tonight's health problems, and the inbox items of the last 7 days.
  data/reports/agent_digest_public.json  the same without private items (holdings): counts and step names only, the
                                         same rule as the public Actions log. nightly.yml uploads it as the run's
                                         "agent-digest" artifact, so an agent without the data passphrase can read it:
                                         gh api repos/KirbysGit/sentimentTrader/actions/artifacts?name=agent-digest

Research jobs (manual or their own schedule, e.g. the Bluesky history backfill) are reported here, never as
"broken": a rate-limited pause is how a long backfill normally ends.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd

from src.i_pipeline import paths

STREAK_NIGHTS = 3
STREAK_RESEND_DAYS = 7
INBOX_KEEP_DAYS = 120
RESEARCH_JOBS = {"bluesky_backfill"}     # run by hand (nlp-bakeoff), not nightly: never a "broken" streak
BAD = {"failed", "blocked"}                                # "paused" (rate limit) and "partial" are fine


def _today(today: Optional[pd.Timestamp] = None) -> pd.Timestamp:
    return (today if today is not None else pd.Timestamp(datetime.now(timezone.utc).date())).normalize()


def inbox_path():
    return paths.reports_dir / "agent_inbox.jsonl"


def digest_path(public: bool = False):
    return paths.reports_dir / ("agent_digest_public.json" if public else "agent_digest.json")


def _sent_path():
    return paths.reports_dir / "needs_you_sent.json"


# ---- the inbox -----------------------------------------------------------------------------------------------

def read_inbox(days: int = 7, today: Optional[pd.Timestamp] = None) -> List[dict]:
    p = inbox_path()
    if not p.exists():
        return []
    cut = (_today(today) - pd.Timedelta(days=days)).date().isoformat()
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if str(r.get("date", "")) > cut:
            out.append(r)
    return out


def record(items: List[dict], today: Optional[pd.Timestamp] = None) -> int:
    """Append tonight's items; an item already logged today (same source, kind, subject) is updated, not doubled."""
    day = _today(today).date().isoformat()
    keep_from = (_today(today) - pd.Timedelta(days=INBOX_KEEP_DAYS)).date().isoformat()
    old = [r for r in read_inbox(days=INBOX_KEEP_DAYS + 1, today=today) if str(r.get("date", "")) >= keep_from]
    key = lambda r: (r.get("date"), r.get("source"), r.get("kind"), r.get("subject"))
    new = [{"date": day, "source": i.get("source", ""), "kind": i.get("kind", ""), "level": i.get("level", "INFO"),
            "subject": i.get("subject", ""), "detail": str(i.get("detail", ""))[:300],
            "emailed": bool(i.get("emailed", False)), "private": bool(i.get("private", False))} for i in items]
    replaced = {key(r) for r in new}
    rows = [r for r in old if key(r) not in replaced] + new
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    inbox_path().write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return len(new)


def record_holdings(alerts: List[dict], emailed: List[tuple], today: Optional[pd.Timestamp] = None) -> int:
    sent = set(emailed)
    return record([{"source": "holdings", "kind": a.get("kind", ""), "level": a.get("level", "INFO"),
                    "subject": a.get("ticker", ""), "detail": a.get("detail", ""), "private": True,
                    "emailed": (a.get("ticker"), a.get("kind")) in sent} for a in alerts or []], today)


# ---- streaks: broken several nights running ------------------------------------------------------------------

def _evening_runs() -> pd.DataFrame:
    p = paths.reports_dir / "evening_runs.csv"
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_csv(p, dtype=str)
    d["_t"] = pd.to_datetime(d["run_id"], format="%Y%m%d_%H%M%S", errors="coerce", utc=True)
    return d.dropna(subset=["_t"]).sort_values("_t")


def _social_log() -> pd.DataFrame:
    from src.a_social import archive as A
    if not A.log_path.exists():
        return pd.DataFrame()
    d = pd.read_csv(A.log_path, dtype=str)
    d["_t"] = pd.to_datetime(d["run_utc"], utc=True, errors="coerce", format="mixed")
    return d.dropna(subset=["_t"]).sort_values("_t")


def streaks(n: int = STREAK_NIGHTS) -> List[dict]:
    """Things broken on each of the last n runs: evening steps that FAILED, nightly social collectors failed/blocked
    or far below their usual rows, an earnings calendar that came only from the Yahoo fallback."""
    out: List[dict] = []
    ev = _evening_runs()
    if len(ev) >= n:
        last = ev.tail(n)
        for c in [c for c in ev.columns if c not in ("run_id", "_t")]:
            v = last[c].fillna("")
            if v.str.startswith("FAILED").all():
                out.append({"source": "evening", "subject": c, "nights": n,
                            "detail": f"evening step {c} FAILED {n} nights running: {v.iloc[-1][:120]}"})
    lg = _social_log()
    if len(lg):
        for plat, g in lg[~lg["platform"].isin(RESEARCH_JOBS)].groupby("platform"):
            last = g.tail(n)
            if len(last) >= n and last["status"].isin(BAD).all():
                out.append({"source": "social", "subject": plat, "nights": n,
                            "detail": f"{plat} collector {last['status'].iloc[-1]} {n} nights running: "
                                      f"{str(last['detail'].iloc[-1])[:120]}"})
    # quiet fades: still "ok"/"partial", but under a third of the usual rows every night (src/a_social/archive.py)
    try:
        from src.a_social import archive as A
        seen = {s["subject"] for s in out}
        for x in A.volume_drops(n):
            if x["platform"] not in seen:
                out.append({"source": "social", "subject": x["platform"], "nights": n,
                            "detail": f"{x['platform']} collected under a third of its usual rows {n} nights running "
                                      f"({x['rows']:,} vs ~{x['normal']:,}; {x['status']}: {x['detail'][:90]})"})
    except Exception:
        pass
    # earnings calendar from the Yahoo fallback only (Nasdaq and Alpha Vantage both down) n snapshots running
    try:
        files = sorted(paths.earnings_calendar_dir.glob("earnings_cal_*.csv"), key=lambda p: p.stat().st_mtime)[-n:]
        if len(files) >= n and all(str(pd.read_csv(f, usecols=["source"], nrows=1)["source"].iloc[0]) == "yfinance"
                                   for f in files):
            out.append({"source": "evening", "subject": "earnings calendar", "nights": n,
                        "detail": f"earnings calendar from Yahoo's dates only {n} nights running: Nasdaq and Alpha "
                                  "Vantage both unavailable (is the ALPHA_VANTAGE_API_KEY secret set?)"})
    except Exception:
        pass
    return out


def new_streaks(today: Optional[pd.Timestamp] = None) -> List[dict]:
    """Streaks not already emailed in the last STREAK_RESEND_DAYS days."""
    sent = _load_sent()
    t = _today(today)
    fresh = []
    for s in streaks():
        k = f"{s['source']}:{s['subject']}"
        if k in sent and (t - pd.Timestamp(sent[k])).days < STREAK_RESEND_DAYS:
            continue
        fresh.append(s)
    return fresh


def _load_sent() -> Dict[str, str]:
    p = _sent_path()
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        return {}


def mark_sent(items: List[dict], today: Optional[pd.Timestamp] = None) -> None:
    s = _load_sent()
    for i in items:
        s[f"{i['source']}:{i['subject']}"] = _today(today).date().isoformat()
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    _sent_path().write_text(json.dumps(s, indent=1), encoding="utf-8")


# ---- the digest --------------------------------------------------------------------------------------------------

def research_jobs(days: int = 7, today: Optional[pd.Timestamp] = None) -> Dict[str, dict]:
    lg = _social_log()
    if lg.empty:
        return {}
    since = (_today(today) - pd.Timedelta(days=days)).tz_localize("UTC")
    lg = lg[lg["platform"].isin(RESEARCH_JOBS) & (lg["_t"] >= since)]
    out = {}
    for plat, g in lg.groupby("platform"):
        last = g.iloc[-1]
        out[plat] = {"runs": int(len(g)), "statuses": g["status"].value_counts().to_dict(),
                     "rows": int(pd.to_numeric(g["rows"], errors="coerce").fillna(0).sum()),
                     "last_status": last["status"], "last_detail": str(last["detail"])[:200],
                     "last_run_utc": last["_t"].isoformat()}
    return out


def build(today: Optional[pd.Timestamp] = None, health: Optional[dict] = None) -> Dict[str, object]:
    from . import digest as D
    t = _today(today)
    since = (t - pd.Timedelta(days=7)).tz_localize("UTC")
    soc = D._social(since, t)
    nightly_status = {k: v for k, v in soc["status"].items() if k not in RESEARCH_JOBS}
    h = health or {}
    return {
        "schema": 1, "date": t.date().isoformat(), "window_days": 7,
        "how_to_read": "Items here do not need Colin; act on them or leave them. needs_colin lists what was emailed.",
        "nights": D._evening(since), "reddit_posts": D._posts(since),
        "social": {"rows": {k: int(v) for k, v in soc["rows"].items()}, "nightly_status": nightly_status,
                   "zero_days": soc["zero_days"]},
        "research_jobs": research_jobs(7, t),
        "streaks": streaks(),
        "tonight_health": {"level": h.get("level"), "problems": h.get("problems", [])} if h else None,
        "items": read_inbox(7, t),
    }


def write_digest(today: Optional[pd.Timestamp] = None, health: Optional[dict] = None) -> str:
    d = build(today, health)
    pub = dict(d, items=[i for i in d["items"] if not i.get("private")])
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    digest_path().write_text(json.dumps(d, indent=1, default=str), encoding="utf-8")
    digest_path(public=True).write_text(json.dumps(pub, indent=1, default=str), encoding="utf-8")
    return f"agent digest written ({len(d['items'])} items, {len(d['streaks'])} streaks)"
