"""Raw social archive: store everything we collect, decide later what it means.

Storage only. Nothing here feeds the live model, the ledger or the paper book (feature freeze, locked holdout
2026-12-07 .. 2027-06-07). Research reads it through src/l_nlp/variants.py.

Layout (one folder per month, so each month can live in its own encrypted release asset and the nightly data
snapshot does not grow with it; scripts/ci/data_store.py social-pull / social-push):

    data/social_archive/<YYYY-MM>/<kind>/<YYYY-MM-DD>.csv.gz     day = the UTC day WE collected the rows
    data/social_state/<name>.json                                cursors (in the normal nightly snapshot)
    data/social_state/collection_log.csv                         one row per collector per night (weekly digest)

kinds: reddit_posts, reddit_comments, stocktwits, bluesky. Every row has the same core columns (COLUMNS), so a
post from any platform reads the same way downstream:

    platform, id, author_id, author_name, created_utc, collected_utc, community, text, tickers, tags, tag_version

created_utc is when the platform says it was posted; collected_utc is when we first saw it (the honest
"known at" time for anything that can be edited or back-dated). Engagement numbers (likes, score) are as of
collected_utc only: never the later, bigger number. A row is written once: if a later night sees the same id
again it is skipped, so the first-seen version is what stays.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

from src.i_pipeline import paths as P

archive_dir = P.data_dir / "social_archive"
state_dir = P.data_dir / "social_state"
log_path = state_dir / "collection_log.csv"

KINDS = ("reddit_posts", "reddit_comments", "stocktwits", "bluesky", "reddit_images")   # reddit_images: text read off post images (image_reader.py)
COLUMNS = ["platform", "id", "author_id", "author_name", "created_utc", "collected_utc", "community", "text",
           "tickers", "tags", "tag_version"]

CASHTAG_RX = re.compile(r"(?<![A-Za-z0-9$])\$([A-Za-z]{1,5}(?:\.[A-Za-z])?)(?![A-Za-z0-9])")


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def iso(ts) -> str:
    """Any timestamp (datetime, epoch seconds, ISO string) -> ISO 8601 UTC string, '' if unknown."""
    if ts is None or ts == "":
        return ""
    try:
        if isinstance(ts, (int, float)):
            return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()
        t = pd.Timestamp(ts)
        t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        return t.isoformat()
    except Exception:
        return ""


def cashtags(text: str) -> List[str]:
    """$AAPL / $brk.b style tags in a text, upper-case, de-duplicated in order."""
    out: List[str] = []
    for m in CASHTAG_RX.findall(text or ""):
        t = m.upper().replace(".", "-")
        if t not in out:
            out.append(t)
    return out


# ---- state -------------------------------------------------------------------------------------------------

def load_state(name: str) -> dict:
    p = state_dir / f"{name}.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def save_state(name: str, state: dict) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    p = state_dir / f"{name}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(p)


def log_run(platform: str, rows: int, status: str, seconds: float, detail: str = "",
            when: Optional[datetime] = None) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{"run_utc": (when or now_utc()).isoformat(), "platform": platform, "rows": int(rows),
                         "status": status, "seconds": round(float(seconds), 1), "detail": str(detail)[:300]}])
    if log_path.exists():
        try:
            row = pd.concat([pd.read_csv(log_path), row], ignore_index=True)
        except Exception:
            pass
    row.to_csv(log_path, index=False)


# ---- writing / reading -------------------------------------------------------------------------------------

def day_path(kind: str, day: str) -> Path:
    return archive_dir / day[:7] / kind / f"{day}.csv.gz"


_KNOWN: Dict[str, set] = {}


def known_ids(kind: str) -> set:
    """Every id of `kind` already stored in the months on disk (the nightly pulls this + last month, research pulls
    all), read once per process and kept up to date by write_rows: first-seen wins across the whole span, not just a
    few days. Collectors also read forward from cursors, so a repeat older than that is rare."""
    key = f"{archive_dir}|{kind}"
    if key not in _KNOWN:
        out: set = set()
        for p in archive_dir.glob(f"*/{kind}/*.csv.gz"):
            try:
                out |= set(pd.read_csv(p, usecols=["id"], dtype={"id": str})["id"])
            except Exception:
                pass
        _KNOWN[key] = out
    return _KNOWN[key]


def write_rows(kind: str, rows: Iterable[Dict], collected: Optional[datetime] = None, tag: bool = True) -> int:
    """Append rows to today's file for `kind`; ids already stored in any month on disk are skipped, so the
    first-seen version wins (read_kind also keeps only the earliest copy, which covers months not on disk).
    Returns the number of new rows written."""
    if kind not in KINDS:
        raise ValueError(f"unknown archive kind {kind}")
    df = pd.DataFrame(list(rows))
    if df.empty:
        return 0
    collected = collected or now_utc()
    day = collected.date().isoformat()
    if "collected_utc" not in df.columns:
        df["collected_utc"] = collected.isoformat()
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = ""
    df["id"] = df["id"].astype(str)
    df = df.drop_duplicates("id", keep="first")
    seen = known_ids(kind)
    df = df[~df["id"].isin(seen)]
    if df.empty:
        return 0
    if tag:
        from .tags import TAG_VERSION, tag_text
        df["tags"] = [tag_text(t) for t in df["text"].fillna("").astype(str)]
        df["tag_version"] = TAG_VERSION
    path = day_path(kind, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = COLUMNS + [c for c in df.columns if c not in COLUMNS]
    df = df[cols]
    n_old = 0
    if path.exists():
        old = pd.read_csv(path, dtype={"id": str})
        n_old = len(old)
        df = pd.concat([old, df], ignore_index=True).drop_duplicates("id", keep="first")
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(path)
    _note_rows(path, len(df))
    seen |= set(df["id"])
    return int(len(df) - n_old)


MANIFEST = "manifest.json"


def _note_rows(path: Path, n: int) -> None:
    """Row count per day file in <month>/manifest.json: data_store.py social-push refuses to upload a month in
    which any file has fewer rows than when it was pulled (a size check alone can let rows go missing)."""
    month = path.parent.parent
    mf = month / MANIFEST
    try:
        d = json.loads(mf.read_text()) if mf.exists() else {}
    except Exception:
        d = {}
    d[f"{path.parent.name}/{path.name}"] = int(n)
    tmp = mf.with_name(MANIFEST + ".tmp")
    tmp.write_text(json.dumps(d, sort_keys=True))
    tmp.replace(mf)


def read_kind(kind: str, start: Optional[str] = None, end: Optional[str] = None,
              columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Every stored row of one kind with collected day in [start, end] (strings YYYY-MM-DD, inclusive). Files are
    read oldest first and only the first copy of an id is kept, so first-seen holds across months even though the
    nightly only has this and last month on disk when it writes."""
    if not archive_dir.exists():
        return pd.DataFrame(columns=columns or COLUMNS)
    parts = []
    for p in sorted(archive_dir.glob(f"*/{kind}/*.csv.gz")):
        d = p.name[:10]
        if (start and d < start) or (end and d > end):
            continue
        try:
            parts.append(pd.read_csv(p, dtype={"id": str, "author_id": str}, usecols=columns))
        except Exception:
            continue
    if not parts:
        return pd.DataFrame(columns=columns or COLUMNS)
    return pd.concat(parts, ignore_index=True).drop_duplicates("id", keep="first")


def volume(days: int = 7, today: Optional[str] = None) -> pd.DataFrame:
    """Rows stored per kind per collected day for the last `days` days (weekly digest)."""
    end = pd.Timestamp(today or now_utc().date().isoformat())
    rows = []
    for i in range(days):
        d = (end - pd.Timedelta(days=i)).date().isoformat()
        for k in KINDS:
            p = day_path(k, d)
            n = 0
            if p.exists():
                try:
                    n = len(pd.read_csv(p, usecols=["id"]))
                except Exception:
                    n = 0
            rows.append({"day": d, "kind": k, "rows": n})
    return pd.DataFrame(rows)


# ---- quiet fades: a collector that still "works" but brings back far less than usual ------------------------

LOW_RATIO = 1 / 3          # under a third of the usual rows counts as low
LOW_MIN_NORMAL = 50        # collectors that usually bring back fewer rows than this are never "low"
NORMAL_RUNS = 14           # "usual" = median of the last 14 earlier runs (ok runs only, when there are 3+)
NOT_NIGHTLY = {"bluesky_backfill"}   # research jobs end on a rate-limit pause by design


def volume_drops(nights: int = 1) -> List[Dict]:
    """Nightly collectors whose last `nights` runs each stored < LOW_RATIO of their usual rows (Dec 2026: Bluesky
    fell from ~1,700 rows a night to under 100 while every run stayed green as "partial"). One dict per collector:
    platform, rows (last run), normal, status and detail of the last run. Used by the nightly health check (1 night ->
    WARN) and the agent log's streaks (3 nights -> email)."""
    if not log_path.exists():
        return []
    try:
        lg = pd.read_csv(log_path, dtype={"detail": str})
    except Exception:
        return []
    lg["_t"] = pd.to_datetime(lg["run_utc"], utc=True, errors="coerce", format="mixed")
    lg["rows"] = pd.to_numeric(lg["rows"], errors="coerce")
    lg = lg.dropna(subset=["_t", "rows"]).sort_values("_t")
    out: List[Dict] = []
    for plat, g in lg[~lg["platform"].isin(NOT_NIGHTLY)].groupby("platform"):
        g = g.reset_index(drop=True)
        if len(g) < nights + 3:
            continue
        normal = None
        for i in range(len(g) - nights, len(g)):
            before = g.iloc[max(0, i - 3 * NORMAL_RUNS):i]
            good = before[before["status"] == "ok"]
            base = (good if len(good) >= 3 else before)["rows"].tail(NORMAL_RUNS)
            if len(base) < 3:
                break
            n = float(base.median())
            if n < LOW_MIN_NORMAL or g["rows"].iloc[i] >= LOW_RATIO * n:
                break
            normal = n if normal is None else normal
        else:
            last = g.iloc[-1]
            out.append({"platform": plat, "rows": int(last["rows"]), "normal": int(round(normal)),
                        "status": str(last["status"]), "detail": "" if pd.isna(last["detail"]) else str(last["detail"])})
    return out
