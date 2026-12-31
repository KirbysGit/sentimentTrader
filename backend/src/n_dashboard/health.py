"""Nightly health: did tonight's run actually collect and process data? (so a bad night is never silent)

Checks, each a row {check, level OK/WARN/FAIL, detail} (details are safe for the public Actions log: counts and step
names, never picks, positions or P&L):
  * evening steps   evening_runs.csv has a row from this run, and no step FAILED
  * collection      the nightly log: Reddit + prices stages ran; how many posts came back vs the last 14 runs;
                    subreddits that errored (a login failure shows up as every subreddit refusing, e.g. 401)
  * data feeds      src/i_pipeline/checks.py raw feed checks (Reddit day, prices, news fresh), run again here so they
                    count even when the model step (where they normally run) crashed
  * data checks     tonight's pandera schema / quiet-input rows from the checks step (WARN if the step didn't run)
  * social          a collector that failed, or brought back under a third of its usual rows (archive.volume_drops)
  * earnings        tonight's earnings calendar came only from the Yahoo fallback (Nasdaq and Alpha Vantage down)

Where it goes:
  scripts/ci/health_check.py (a nightly.yml step before the data push) writes data/reports/health_latest.json and
  appends collection_history.csv, then emails a heads-up on any FAIL through the same optional ALERT_* SMTP secrets
  as the holdings heads-ups. The dashboard export shows it as a banner on every page; run_summary.py turns the
  run red on FAIL. A run that never starts or dies before these steps is caught by nightly-watchdog.yml.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.i_pipeline import paths

POSTS_LOW_RATIO = 0.25      # fewer posts than 25% of the recent median -> WARN (0 -> FAIL)
HISTORY_KEPT = 120
SUB_ERR = re.compile(r"issue w/ r/(\w+): (.*)")
TOTAL = re.compile(r"we got\D*(\d+)\D*total posts")


def _row(check: str, level: str, detail: str) -> dict:
    return {"check": check, "level": level, "detail": detail}


def latest_path() -> Path:
    return paths.reports_dir / "health_latest.json"


def history_path() -> Path:
    return paths.reports_dir / "collection_history.csv"


def _strip_ansi(s: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", s)


def newest_log() -> Optional[Path]:
    d = paths.data_dir / "logs"
    logs = sorted(d.glob("nightly_*.log")) if d.exists() else []
    return logs[-1] if logs else None


def collection_facts(txt: str) -> Dict[str, object]:
    """What the collection part of a nightly log says (None = the log has no collection: an evening-only run)."""
    txt = _strip_ansi(txt)
    ran = "stage 1" in txt or "reddit data collection" in txt
    if not ran:
        return {"ran": False}
    m = TOTAL.findall(txt)
    posts = int(m[-1]) if m else (0 if ("no posts from any subreddits" in txt or "no new reddit data" in txt) else None)
    errs = SUB_ERR.findall(txt)
    return {"ran": True, "posts": posts, "crashed": "collection crashed" in txt,
            "failed_stages": sorted(set(re.findall(r"FAIL stage (\d+)", txt))),
            "sub_errors": sorted({s for s, _ in errs}), "first_error": errs[0][1].strip()[:120] if errs else ""}


def _evening_rows(started: str) -> List[dict]:
    log = paths.reports_dir / "evening_runs.csv"
    if not log.exists():
        return [_row("evening steps", "FAIL", "no evening_runs.csv: the evening steps never ran")]
    row = pd.read_csv(log).iloc[-1].dropna()
    rid = str(row.get("run_id", ""))
    if started and rid < started:
        return [_row("evening steps", "FAIL", f"no result from this run (last one is {rid}): the evening steps did not run or crashed")]
    failed = [k for k, v in row.items() if k != "run_id" and str(v).startswith("FAILED")]
    if failed:
        return [_row(f"step {k}", "FAIL", str(row[k])[:160]) for k in failed]
    return [_row("evening steps", "OK", f"{len(row) - 1} steps ok ({rid})")]


def paper_rows(started: str = "") -> List[dict]:
    """Did tonight's paper orders go in before the open? (src/h_trade/timing.py) A run that was too late, missed its
    session or couldn't check the clock placed nothing and retries next run: a WARN (dashboard + run summary, no
    email), since the book simply waits a day; repeated WARNs mean the nightly keeps starting too late."""
    log = paths.trading_dir / "paper_runs.csv"
    if not log.exists():
        return []
    try:
        runs = pd.read_csv(log)
    except pd.errors.EmptyDataError:   # zero-byte file
        return []
    if runs.empty:                     # header only
        return []
    row = runs.iloc[-1]
    if started and str(row.get("run_id", "")) < started:
        return []   # the paper step didn't run tonight; the evening-steps row already says why
    win = str(row.get("order_window")) if pd.notna(row.get("order_window", None)) else ""
    tgt = row.get("target_session", "")
    if win in ("late", "missed", "unchecked"):
        return [_row("paper orders", "WARN", f"not sent ({win}) for the {tgt} open; the next run retries")]
    if str(row.get("status", "")) == "data_check_failed":
        return [_row("paper orders", "WARN", "rebalance held back: tonight's data checks failed; the next run retries")]
    if str(row.get("status", "")) == "exits_deferred":
        return [_row("paper orders", "WARN", f"exit(s) due but not sent before the {tgt} open; re-checked next run")]
    if str(row.get("status", "")) == "rebalance_incomplete":
        return [_row("paper orders", "WARN", f"rebalance for the {tgt} open incomplete (an order failed or the cutoff "
                                             "passed mid-batch); the next run retries")]
    if win:
        return [_row("paper orders", "OK", f"{row.get('status', '')}, window {win}, target {tgt}")]
    return []


def social_rows(started: str = "") -> List[dict]:
    """Storage-only social collectors (scripts/pipeline/run_social.py -> data/reports/social_latest.json). A collector
    that errored is a WARN (dashboard + run summary, no email); "blocked" (an optional source refusing us) stays OK
    and shows in the weekly digest. Nothing is said when the step did not run tonight (it is optional)."""
    p = paths.reports_dir / "social_latest.json"
    if not p.exists():
        return []
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return [_row("social collectors", "WARN", "social_latest.json unreadable")]
    if started and str(d.get("run_id", "")) < started:
        return []
    res = d.get("results", {})
    bad = {k: v for k, v in res.items() if v.get("status") == "failed"}
    detail = "; ".join(f"{k}: {v.get('rows', 0)} rows {v.get('status', '?')}" for k, v in res.items())
    try:
        from src.a_social import archive as A
        low = [x for x in A.volume_drops(1) if x["platform"] in res]
    except Exception:
        low = []
    if low:   # still "ok"/"partial", but far fewer rows than usual: the quiet fade nobody saw in Dec 2026
        detail = "; ".join(f"{x['platform']} {x['rows']:,} rows vs ~{x['normal']:,} usual ({x['status']}: "
                           f"{x['detail'][:70]})" for x in low) + " | " + detail
        return [_row("social collectors", "WARN", detail[:240])]
    return [_row("social collectors", "WARN" if bad else "OK", detail[:160])]


def earnings_rows(started: str = "") -> List[dict]:
    """Which source tonight's earnings calendar snapshot came from (src/i_pipeline/fetch.py). Nasdaq is the full
    record; Alpha Vantage is a full backup (no time of day on older answers); yfinance means both were down and the
    file holds only our universe's dates from the weekly Yahoo refresh: a WARN, since this record can't be rebuilt.
    No file written during this run (every source empty: the step logs "ok (0 rows)") is a WARN too, so last night's
    file can't stand in for tonight's (the paper book's earnings risk rule reads the newest one)."""
    d = paths.earnings_calendar_dir
    files = sorted(d.glob("earnings_cal_*.csv")) if d.exists() else []
    try:
        t0 = datetime.strptime(started, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).timestamp() if started else None
    except ValueError:
        t0 = None
    if t0 is None:
        t0 = datetime.now().timestamp() - 30 * 3600
    tonight = [p for p in files if p.stat().st_mtime >= t0]
    if not tonight:
        newest = max(files, key=lambda p: p.stat().st_mtime).stem[-8:] if files else "none"
        return [_row("earnings calendar", "WARN", f"no snapshot saved tonight (newest on disk: {newest})")]
    f = max(tonight, key=lambda p: p.stat().st_mtime)
    try:
        t = pd.read_csv(f, usecols=lambda c: c in ("source", "ticker"))
    except Exception:
        return [_row("earnings calendar", "WARN", f"{f.name} unreadable")]
    src = str(t["source"].iloc[0]) if "source" in t.columns and len(t) else "?"
    n = len(t)
    if src == "nasdaq":
        return [_row("earnings calendar", "OK", f"{n} reports (Nasdaq)")]
    if src == "alphavantage":
        return [_row("earnings calendar", "OK", f"{n} reports (Alpha Vantage backup; Nasdaq unavailable)")]
    return [_row("earnings calendar", "WARN", f"{n} reports from Yahoo dates on disk only: Nasdaq and Alpha Vantage "
                                              "both unavailable (is the ALPHA_VANTAGE_API_KEY secret set?)")]


def _collection_rows(facts: Dict[str, object], history: pd.DataFrame) -> List[dict]:
    if not facts.get("ran"):
        return [_row("collection", "OK", "not part of this run (evening steps only)")] if facts else \
               [_row("collection", "WARN", "no nightly log found")]
    out = []
    if facts.get("crashed") or facts.get("failed_stages"):
        st = ", ".join(facts.get("failed_stages") or [])
        out.append(_row("collection", "FAIL", "collection crashed" + (f"; failed stage(s) {st}" if st else "")))
    posts = facts.get("posts")
    prior = pd.to_numeric(history.get("posts", pd.Series(dtype=float)), errors="coerce").dropna().tail(14)
    normal = float(prior.median()) if len(prior) else np.nan
    subs = facts.get("sub_errors") or []
    why = f"; {len(subs)} subreddit(s) refused: {facts.get('first_error')}" if subs else ""
    if posts is None:
        out.append(_row("reddit posts", "WARN", "the log doesn't say how many posts came back" + why))
    elif posts == 0:
        out.append(_row("reddit posts", "FAIL", "Reddit returned 0 posts (login or API problem?)" + why))
    elif normal == normal and posts < POSTS_LOW_RATIO * normal:
        out.append(_row("reddit posts", "WARN", f"{posts} posts vs ~{normal:.0f} normally" + why))
    elif subs:
        out.append(_row("reddit posts", "WARN", f"{posts} posts{why}"))
    else:
        out.append(_row("reddit posts", "OK", f"{posts} posts" + (f" (normal ~{normal:.0f})" if normal == normal else "")))
    return out


def _feed_rows(today: Optional[pd.Timestamp]) -> List[dict]:
    from src.i_pipeline import checks
    rows = []
    try:
        rows += [_row(f"feed: {r['check']}", r["level"], r["detail"]) for r in checks.raw_feed_checks(today)]
    except Exception as ex:
        rows.append(_row("data feeds", "WARN", f"feed checks could not run: {type(ex).__name__}"))
    p = checks.latest_path
    if not p.exists() or (datetime.now().timestamp() - p.stat().st_mtime) > 30 * 3600:
        rows.append(_row("data checks", "WARN", "tonight's data checks did not run (model step failed or skipped?)"))
    else:
        t = pd.read_csv(p)
        t = t[~t["check"].str.endswith(" fresh") & ~t["check"].str.startswith("prices from")]   # already above
        for r in t.to_dict("records"):
            if r["level"] != "OK":
                rows.append(_row(f"check: {r['check']}", r["level"], str(r["detail"])[:160]))
    return rows


def assess(started: str = "", today: Optional[pd.Timestamp] = None, log_text: Optional[str] = None) -> Dict[str, object]:
    """Everything above -> {level, generated_at, rows, problems}. Never raises: a broken check is a WARN row."""
    rows: List[dict] = []
    facts: Dict[str, object] = {}
    for name, fn in (("evening steps", lambda: _evening_rows(started)),
                     ("collection", lambda: _collection_rows(facts, _history())),
                     ("data feeds", lambda: _feed_rows(today)),
                     ("social collectors", lambda: social_rows(started)),
                     ("earnings calendar", lambda: earnings_rows(started)),
                     ("paper orders", lambda: paper_rows(started))):
        if name == "collection":
            try:
                if log_text is None:
                    lg = newest_log()
                    log_text = lg.read_text(encoding="utf-8", errors="replace") if lg else None
                facts.update(collection_facts(log_text) if log_text is not None else {})
            except Exception:
                pass
        try:
            rows += fn()
        except Exception as ex:
            rows.append(_row(name, "WARN", f"check could not run: {type(ex).__name__}: {str(ex)[:120]}"))
    levels = [r["level"] for r in rows]
    level = "FAIL" if "FAIL" in levels else ("WARN" if "WARN" in levels else "OK")
    return {"level": level, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_started": started, "posts": facts.get("posts"), "rows": rows,
            "problems": [r for r in rows if r["level"] != "OK"]}


def _history() -> pd.DataFrame:
    p = history_path()
    return pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["run", "posts"])


def record(h: Dict[str, object]) -> None:
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    latest_path().write_text(json.dumps(h, indent=1, default=str), encoding="utf-8")
    if h.get("posts") is not None:
        old = _history()
        row = pd.DataFrame([{"run": h.get("run_started") or h["generated_at"], "posts": h["posts"]}])
        pd.concat([old, row], ignore_index=True).tail(HISTORY_KEPT).to_csv(history_path(), index=False)


def load_latest() -> Optional[Dict[str, object]]:
    p = latest_path()
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ---- the heads-up -------------------------------------------------------------------------------

def alert(h: Dict[str, object], site_url: str = "", smtp_cls=None, streaks: Optional[List[dict]] = None) -> str:
    """Email only when something needs Colin: a FAIL tonight, or something broken several nights running (streaks,
    from src/n_dashboard/agent_log.py). WARNs go to the dashboard, the run summary and the agent log, not email.
    Sent as a Cense email (src/n_dashboard/email_html.py)."""
    from . import email_html as E
    fails = [r for r in h.get("problems", []) if r["level"] == "FAIL"]
    streaks = streaks or []
    if not fails and not streaks:
        return "no heads-up needed" + (f" ({len(h.get('problems', []))} warning(s) on the dashboard)" if h.get("problems") else "")
    if fails:
        subject = f"Cense: nightly run problem ({fails[0]['check']}" + (f" +{len(fails) - 1} more" if len(fails) > 1 else "") + ")"
        title = "Tonight's run had a problem" if len(fails) == 1 else f"Tonight's run had {len(fails)} problems"
    else:
        subject = f"Cense: {streaks[0]['subject']} broken {streaks[0]['nights']} nights running" + (
            f" (+{len(streaks) - 1} more)" if len(streaks) > 1 else "")
        title = f"{streaks[0]['subject']} has been broken {streaks[0]['nights']} nights running" if len(streaks) == 1 \
            else f"{len(streaks)} things have been broken several nights running"
    sections = []
    if fails:
        sections.append({"label": "Tonight", "rows": [{"key": r["check"], "value": "failed", "tone": "bad", "note": r["detail"]}
                                                       for r in fails]})
    if streaks:
        sections.append({"label": "Broken several nights running",
                         "rows": [{"key": s["subject"], "value": f"{s['nights']} nights", "tone": "warn", "note": s["detail"]}
                                  for s in streaks]})
    day = str(h.get("generated_at", ""))[:10]
    model = {"status": "failed" if fails else "warning",
             "eyebrow": f"Nightly run, {pd.Timestamp(day):%b %d}" if day else "Nightly run",
             "title": title, "lead": "Nothing was traded because of this email. The run carried on where it could.",
             "sections": sections,
             "links": [("Open Cense", f"{site_url}#runs" if site_url else ""), ("This run", E.run_url())],
             "footer": "You get email only when something needs you. Everything else is in the agent log "
                       "(data/reports/agent_digest.json)."}
    return E.send(subject, model, smtp_cls)
