"""Does version 2 give every S&P 500 stock a score? Counts only, on days before the locked window. From backend/:

  python scripts/eval/version2_coverage.py --fetch    # download the SEC financials and splits first

It reads version 1's feature store without its label columns and never computes a return, so running it can't show how
the picks would have done (docs/VERSION2_PREREG.md: the first look is the February experiments).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))

from src.i_pipeline import paths  # noqa: E402
from src.i_pipeline.holdout import HOLDOUT_START  # noqa: E402
from src.i_pipeline.membership import load_membership  # noqa: E402
from src.o_version2 import blend, financials  # noqa: E402


def load_members(path, start) -> pd.DataFrame:
    """The signal columns only, before the locked window."""
    wanted = {m for g in blend.GROUPS.values() for m in g}
    d = pd.read_csv(path, usecols=lambda c: c in wanted or c in ("date", "ticker"), parse_dates=["date"])
    return d[(d["date"] >= pd.Timestamp(start)) & (d["date"] < pd.Timestamp(HOLDOUT_START))].reset_index(drop=True)


def report(members: pd.DataFrame, fin: pd.DataFrame, listed: int) -> str:
    """`listed`: index members on the last day, with or without a price."""
    wide = blend.measures(members, fin)
    groups = blend.group_scores(wide)
    sc = blend.score(groups)
    last = sc.index[-1]
    on_day = members.loc[members["date"] == last, "ticker"]
    per_day = sc.notna().sum(axis=1)
    have = sum(g.loc[last, on_day].notna().astype(int) for g in groups.values())
    days = pd.Series({n: int(w.loc[last, on_day].notna().sum()) for n, w in wide.items()})
    grp = pd.Series({n: int(w.loc[last, on_day].notna().sum()) for n, w in groups.items()})
    held = blend.holdings(sc)
    unscored = sorted(t for t in on_day if pd.isna(sc.loc[last, t]))
    return "\n".join([
        f"days {sc.index[0].date()} to {last.date()} ({len(sc)}); no returns are read or computed",
        "\nShare of member-days (members with a price) with each group and with a score, by year:",
        blend.coverage(groups, members).round(3).T.to_string(),
        f"\nLast day: {listed} index members, {len(on_day)} with a price, {int(sc.loc[last, on_day].notna().sum())} scored",
        "no score: " + (", ".join(unscored) or "none"),
        "\nStocks with each measure on the last day:", days.to_string(),
        "\nStocks with each group on the last day:", grp.to_string(),
        "\nStocks by number of groups on the last day:", have.value_counts().sort_index().to_string(),
        "\nStocks scored per day, by year (min, median, max):",
        per_day.groupby(per_day.index.year).agg(["min", "median", "max"]).to_string(),
        f"\nHolding rule: {len(held)} checks, {sum(not h for h in held.values())} of them with nothing held",
    ])


def why_no_value(members: pd.DataFrame, fin: pd.DataFrame, splits: pd.DataFrame) -> str:
    """Member-days without any Value measure, by year and the first reason that applies."""
    d = members[["date", "ticker"]].merge(fin, on=["date", "ticker"], how="left")
    d = d[d[blend_cols("value")].isna().all(axis=1)]
    why = pd.Series("shares or profit missing, stale or refused", index=d.index)
    why[~d["ticker"].isin(splits["ticker"])] = "no split history"
    why[~d["ticker"].isin(fin["ticker"])] = "no financials at all"
    out = ["\nStock-years without Value, by reason (days / 252):",
           (d.groupby([why, d["date"].dt.year]).size().unstack(fill_value=0) / 252).round(1).to_string()]
    for r, g in d.groupby(why):
        top = g["ticker"].value_counts()
        out.append(f"{r}: {len(top)} stocks, most days first: {', '.join(top.index[:40])}")
    return "\n".join(out)


def blend_cols(group: str) -> list:
    return list(blend.GROUPS[group])


def split_check(splits: pd.DataFrame, since: str) -> str:
    """Price file around recent splits: a file that only adds new days keeps the old days at the old scale, which shows
    as one move of about 1/ratio up to two weeks before the split (the nightly refetches the last ~10 days)."""
    px = pd.read_csv(paths.prices_path, usecols=["date", "ticker", "close"])
    px["date"] = pd.to_datetime(px["date"], utc=True).dt.tz_localize(None).dt.normalize()
    out = [f"\nRecent splits (since {since}): split ratio, and the biggest one-day move in the 30 days around it:"]
    for s in splits[(splits["date"] >= since) & (splits["ratio"] != 1)].itertuples():
        c = px[px["ticker"] == s.ticker].set_index("date")["close"].sort_index()
        move = c.pct_change()[abs(c.index - s.date).days <= 30].dropna()
        if len(move):
            day = move.abs().idxmax()
            out.append(f"  {s.ticker} {s.date.date()} ratio {s.ratio:g}: {move[day]:+.1%} on {day.date()}")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--start", default="2019-01-01")
    a = ap.parse_args()
    members = load_members(paths.features_path, a.start)
    fin = financials.load_table(a.start, fetch=a.fetch)
    listed = load_membership()
    listed = listed[listed["date"] == listed.loc[listed["date"] <= members["date"].max(), "date"].max()]
    print(report(members, fin, listed["symbol"].nunique()))
    splits = pd.read_csv(financials.data_dir / "splits.csv", parse_dates=["date"])
    print(why_no_value(members, fin, splits))
    print(split_check(splits, "2026-11-15"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
