"""
Audit the PRAW/Reddit data the daily runner has collected. From rtsa/backend:

    python scripts/quality/audit_reddit_data.py

Checks: collection gaps, posts/day per subreddit, duplicate posts, ticker false positives,
timing vs market hours (lookahead risk), and how much engagement grows after first capture.
Prints a plain-text report; writes nothing.
"""
import glob
import os
import sys
from pathlib import Path

import pandas as pd

backend = Path(__file__).resolve().parents[2]
data = backend / "data"
sys.path.insert(0, str(backend))

# symbols that are common words/abbreviations; heavy counts on these are extractor false positives.
SUSPECT = ["TGT", "GOLD", "NDAQ", "IMO", "AWRE", "SWCH", "DCF", "MSCI", "GPS", "DOW", "TTM", "SPXC",
           "QMCO", "CRSP", "IVZ", "CD", "OUT", "BIG", "TOP", "PATH", "RSU", "ETH", "CAN", "HOLD", "IRR",
           "EOD", "BULL", "MAX", "IG", "FA", "VS", "MA", "ALL", "IT", "ON", "NOW", "A", "AI", "DD"]


def main():
    files = sorted(glob.glob(str(data / "raw" / "reddit" / "*" / "*" / "*" / "*.csv")))
    if not files:
        print("no raw reddit files found under data/raw/reddit"); return
    frames = []
    for f in files:
        d = pd.read_csv(f)
        d["run_ts"] = pd.to_datetime(os.path.basename(f)[13:28], format="%Y%m%d_%H%M%S", utc=True)
        frames.append(d)
    r = pd.concat(frames, ignore_index=True)
    r["created_at"] = pd.to_datetime(r["created_at"], utc=True, format="ISO8601")
    print(f"raw runs: {len(files)}  rows: {len(r):,}  unique posts: {r['id'].nunique():,}  "
          f"duplicate rows across runs: {len(r) - r['id'].nunique():,}")

    ny = r["created_at"].dt.tz_convert("America/New_York")
    per_day = r.drop_duplicates("id").groupby(ny.dt.date).size()
    span = pd.date_range(per_day.index.min(), per_day.index.max()).date
    per_day = per_day.reindex(span, fill_value=0)
    print(f"\ncoverage {span[0]} -> {span[-1]}: {len(span)} days, {int((per_day == 0).sum())} days with ZERO posts, "
          f"{int((per_day < 50).sum())} days under 50 posts; median {per_day.median():.0f} posts/day")
    print("posts per run by subreddit (median):")
    print(r.groupby([r["run_ts"], "subreddit"]).size().groupby("subreddit").median().to_string())

    wk = ny.dt.dayofweek < 5
    after = wk & (ny.dt.hour >= 16)
    print(f"\ntiming: {after.sum() / wk.sum():.0%} of weekday posts are after the 4 PM close; "
          f"{(r['created_at'].dt.date != ny.dt.date).mean():.0%} land on a different UTC date than New York date")

    posts_all = data / "processed" / "reddit" / "by_day" / "posts_all.csv"
    if posts_all.exists():
        p = pd.read_csv(posts_all)
        first = r.sort_values("run_ts").drop_duplicates("id")
        first["eng0"] = first["score"] + 3 * first["num_comments"]
        m = p.merge(first[["id", "eng0"]], left_on="post_id", right_on="id")
        print(f"engagement refresh: {1 - m['eng0'].sum() / m['engagement'].sum():.0%} of stored engagement "
              f"arrived after the first capture (stored values are not point-in-time)")

    daily_path = data / "processed" / "reddit" / "by_day" / "reddit_daily_all.csv"
    if daily_path.exists():
        d = pd.read_csv(daily_path)
        tot = d.groupby("ticker")["mention_count"].sum().sort_values(ascending=False)
        top = tot.head(100)
        sus = [t for t in top.index if t in SUSPECT]
        print(f"\ntickers: {len(tot):,} distinct; {int((tot == 1).sum()):,} seen only once")
        print(f"likely false positives in the top 100 ({len(sus)}): " + ", ".join(f"{t}({int(top[t])})" for t in sus))
        print(f"they account for {top[sus].sum() / top.sum():.0%} of top-100 mentions")
        print(f"duplicate (date, ticker) rows: {int(d.duplicated(['date', 'ticker']).sum())}")


if __name__ == "__main__":
    main()
