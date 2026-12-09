"""
Fill old holes in the Reddit history from a free public archive (Arctic Shift).

Reddit's own API can't do this: listings stop at ~1000 posts and date-range search was removed in 2023,
which is why backfill "never worked". Arctic Shift (arctic-shift.photon-reddit.com, free, no key) keeps
an archive of public posts and comments that can be queried by subreddit and date.

From rtsa/backend:

  python scripts/quality/backfill_reddit_archive.py --find-gaps                 # list days with no/low data
  python scripts/quality/backfill_reddit_archive.py --gaps-only                 # download posts for those days
  python scripts/quality/backfill_reddit_archive.py --start 2026-03-01 --end 2026-03-05
  python scripts/quality/backfill_reddit_archive.py --gaps-only --process       # + run them through the processor
  python scripts/quality/backfill_reddit_archive.py --process-existing          # process archive files already downloaded
  python scripts/quality/backfill_reddit_archive.py --process-pending --budget-min 45   # fold in, a day at a time

--process-pending is the resumable, append-only way (used by the reddit-archive cloud workflow): it folds in
archive days one at a time, oldest first, and records each finished day in data/reddit_archive_folded.json.
It stops when the time budget is used up; the next run picks up at the next unfolded day. Because the ledger
lives in data/ with the results, a run whose snapshot is discarded (e.g. the nightly pushed first) just redoes
those days next time, and a day is never folded in twice.

Downloaded posts are written in the collector's raw format to data/raw/reddit/YYYY/MM/DD/
reddit_posts_archive_<day>.csv (collected_via = "arctic_shift"). --process then runs the normal
RedditProcessor on them (needs the sentiment models, same as the daily job), which adds them to
post_tickers_all.csv and recomputes those days in reddit_daily_all.csv.

Caveat: the archive captures score/comment counts shortly after posting, so engagement on backfilled
days is lower than on days we collected live. Mention counts and sentiment are comparable.
"""
import argparse
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))

from src.utils.config import max_comments_chars, max_comments_per_post, subreddits  # noqa: E402
from src.utils.path_config import data_dir, processed_reddit_by_day_dir, raw_reddit_dir  # noqa: E402

API = "https://arctic-shift.photon-reddit.com/api"
UA = {"User-Agent": "rtsa-research-backfill/1.0"}
MIN_POSTS_PER_DAY = 30   # a day with fewer stored posts than this counts as a gap
LEDGER = "reddit_archive_folded.json"   # under data/: archive files already folded in, with when and how many posts


def _get(path, params, tries=6):
    # the archive sometimes answers 422/5xx for a moment under load; back off and retry before giving up.
    for i in range(tries):
        try:
            r = requests.get(f"{API}/{path}", params=params, headers=UA, timeout=30)
            if r.status_code == 429:
                time.sleep(5 * (i + 1))
                continue
            r.raise_for_status()
            return r.json().get("data") or []
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(min(60, 5 * 2 ** i))
    return []


def posts_for_day(sub: str, day: datetime):
    start, end = int(day.timestamp()), int((day + timedelta(days=1)).timestamp())
    out, after = [], start
    while True:
        batch = _get("posts/search", {"subreddit": sub, "after": after, "before": end, "limit": 100, "sort": "asc"})
        if not batch:
            break
        out.extend(batch)
        last = max(int(p.get("created_utc", 0)) for p in batch)
        if len(batch) < 100 or last <= after:
            break
        after = last
        time.sleep(0.5)
    return out


def top_comments(post_id: str) -> str:
    try:
        cs = _get("comments/search", {"link_id": post_id, "limit": 100})
    except Exception:
        return ""
    cs = [c for c in cs if (c.get("body") or "").strip() not in ("", "[deleted]", "[removed]")]
    cs.sort(key=lambda c: c.get("score") or 0, reverse=True)
    parts, n = [], 0
    for c in cs[: int(max_comments_per_post)]:
        b = " ".join((c.get("body") or "").split())
        parts.append(b)
        n += len(b)
        if n >= int(max_comments_chars):
            break
    return "\n".join(parts)[: int(max_comments_chars)]


def to_row(p: dict, sub: str, comments: str) -> dict:
    created = datetime.fromtimestamp(int(p.get("created_utc", 0)), tz=timezone.utc)
    return {
        "created_at": created.isoformat(), "id": p.get("id"), "subreddit": sub,
        "flair": (p.get("link_flair_text") or "").strip().lower(), "score": p.get("score", 0),
        "upvote_ratio": p.get("upvote_ratio", 0.0), "num_comments": p.get("num_comments", 0),
        "title": p.get("title", ""), "text": p.get("selftext", "") or "", "comments_text": comments,
        "link": f"https://www.reddit.com{p.get('permalink', '')}", "collected_via": "arctic_shift",
    }


def stored_posts_per_day() -> pd.Series:
    counts = {}
    for f in raw_reddit_dir.rglob("reddit_posts_*.csv"):
        try:
            d = pd.read_csv(f, usecols=["id", "created_at"])
        except Exception:
            continue
        for day, n in pd.to_datetime(d["created_at"], utc=True, errors="coerce").dt.date.value_counts().items():
            counts[day] = counts.get(day, 0) + n
    return pd.Series(counts).sort_index()


def find_gaps(start=None, end=None):
    per_day = stored_posts_per_day()
    if per_day.empty:
        return []
    start = start or per_day.index.min()
    end = end or (datetime.now(timezone.utc).date() - timedelta(days=1))
    days = pd.date_range(start, end, freq="D").date
    return [d for d in days if per_day.get(d, 0) < MIN_POSTS_PER_DAY]


def archive_path(day):
    return raw_reddit_dir / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}" / f"reddit_posts_archive_{day:%Y%m%d}.csv"


def backfill_day(day, subs, with_comments=True, refetch=False):
    if archive_path(day).exists() and not refetch:
        print(f"  {day}: already downloaded ({archive_path(day).name}), reusing it (--refetch to download again)")
        return archive_path(day)
    dt = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    rows = []
    for sub in subs:
        try:
            ps = posts_for_day(sub, dt)
        except requests.RequestException as ex:
            # don't save a partial day (a saved file is never refetched); the next run sees it as a gap again.
            print(f"  {day} r/{sub}: archive request failed ({ex}); skipping {day}, rerun to retry it")
            return None
        for p in ps:
            rows.append(to_row(p, sub, top_comments(p.get("id", "")) if with_comments else ""))
        print(f"  {day} r/{sub}: {len(ps)} posts")
    if not rows:
        return None
    path = archive_path(day)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).drop_duplicates("id")
    df.to_csv(path, index=False)
    return path


def _ledger_path():
    return data_dir / LEDGER


def load_ledger() -> dict:
    import json
    p = _ledger_path()
    return json.loads(p.read_text()) if p.exists() else {}


def save_ledger(led: dict) -> None:
    import json
    p = _ledger_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(led, indent=1, sort_keys=True))
    tmp.replace(p)


def pending_files(start=None, end=None):
    led = load_ledger()
    out = []
    for f in sorted(raw_reddit_dir.rglob("reddit_posts_archive_*.csv"), key=lambda p: p.name):
        try:
            d = datetime.strptime(f.stem.rsplit("_", 1)[-1], "%Y%m%d").date()
        except ValueError:
            continue
        if f.name in led or (start and d < start) or (end and d > end):
            continue
        out.append(f)
    return out


def process_pending(budget_min: float = 45, start=None, end=None, processor=None) -> str:
    """Fold in unfolded archive days one at a time until the time budget is used. Returns a one-line summary."""
    t0 = time.time()
    todo = pending_files(start, end)
    if not todo:
        return "nothing pending"
    if processor is None:
        from src.b_analysis.reddit_processor import RedditProcessor
        processor = RedditProcessor()
    done = 0
    for f in todo:
        if done and (time.time() - t0) / 60 >= budget_min:
            break
        df = pd.read_csv(f)
        run_id = datetime.now(timezone.utc).strftime("archive_%Y%m%d_%H%M%S")
        if len(df):
            processor.process(df=df, run_id=run_id, full_days=True, strict=True)
        led = load_ledger()
        led[f.name] = {"posts": int(len(df)), "folded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        save_ledger(led)
        done += 1
        print(f"  folded {f.name}: {len(df)} posts ({(time.time() - t0) / 60:.0f} min so far)")
    left = len(todo) - done
    return f"folded {done} day(s), {left} left"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--find-gaps", action="store_true", help="only list days with fewer than %d stored posts" % MIN_POSTS_PER_DAY)
    ap.add_argument("--gaps-only", action="store_true", help="download only the gap days")
    ap.add_argument("--no-comments", action="store_true", help="skip top comments (much faster)")
    ap.add_argument("--process", action="store_true", help="run the downloaded posts through RedditProcessor")
    ap.add_argument("--process-existing", action="store_true",
                    help="skip downloading; process every archive file already on disk (within --start/--end if given)")
    ap.add_argument("--process-pending", action="store_true",
                    help="fold in archive days not yet in the ledger, one at a time, until --budget-min is used")
    ap.add_argument("--budget-min", type=float, default=45, help="time budget for --process-pending (minutes)")
    ap.add_argument("--refetch", action="store_true", help="download again even if the day's archive file exists")
    a = ap.parse_args()
    start = pd.Timestamp(a.start).date() if a.start else None
    end = pd.Timestamp(a.end).date() if a.end else None

    if a.process_pending:
        print(process_pending(a.budget_min, start, end))
        return

    written = []
    if a.process_existing:
        written = sorted(raw_reddit_dir.rglob("reddit_posts_archive_*.csv"))
        if start or end:
            def _day(p):
                return datetime.strptime(p.stem.rsplit("_", 1)[-1], "%Y%m%d").date()
            written = [p for p in written if (not start or _day(p) >= start) and (not end or _day(p) <= end)]
        print(f"{len(written)} archive file(s) on disk to process")
        a.process = True
    elif a.find_gaps or a.gaps_only:
        days = find_gaps(start, end)
        print(f"{len(days)} day(s) with fewer than {MIN_POSTS_PER_DAY} stored posts: " + ", ".join(map(str, days)))
        if a.find_gaps:
            return
    else:
        if not (start and end):
            ap.error("give --start and --end, or --gaps-only")
        days = list(pd.date_range(start, end, freq="D").date)

    skipped = []
    for d in ([] if a.process_existing else days):
        p = backfill_day(d, subreddits, with_comments=not a.no_comments, refetch=a.refetch)
        if p:
            written.append(p)
        elif not archive_path(d).exists():
            skipped.append(d)
    if not a.process_existing:
        print(f"wrote {len(written)} file(s)")
    if skipped:
        print(f"{len(skipped)} day(s) not saved, rerun to retry: " + ", ".join(map(str, skipped)))

    if a.process and written:
        from src.b_analysis.reddit_processor import RedditProcessor
        df = pd.concat([pd.read_csv(p) for p in written], ignore_index=True)
        run_id = datetime.now(timezone.utc).strftime("archive_%Y%m%d_%H%M%S")
        # each archive file is a whole UTC day, so those days are rebuilt from it outright.
        RedditProcessor().process(df=df, run_id=run_id, full_days=True)
        print(f"processed {len(df)} archived posts into {processed_reddit_by_day_dir}")


if __name__ == "__main__":
    main()
