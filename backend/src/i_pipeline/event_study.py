"""Event studies for sparse inputs (insider buys, congressional trades).

Rank-correlation scoring (evaluate.py) asks "does a higher value rank stocks better every day?", which is
a hard test for an input that is zero for 95% of stocks. An event study asks the direct question a
follower cares about: after the event became PUBLIC, did the stock beat SPY over the next 5, 20, 60
trading days? Nothing is fitted, so there is nothing to overfit; the risk is only in choosing which
event groups to look at, so we fix the groups up front and report every one of them.

Entry: next open after the evening the event became known (same as the main label). Exit: the open h
trading days later. Excess = stock return minus SPY return over the same window.
t-stats average events within each calendar week first (events in the same week aren't independent).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

HORIZONS = (5, 20, 60)


def forward_excess(open_: pd.DataFrame, bench_open: pd.Series, h: int) -> pd.DataFrame:
    """Excess return from the open after D to the open h trading days later (indexed by D)."""
    o = open_
    stock = o.shift(-(h + 1)) / o.shift(-1) - 1
    spy = bench_open.shift(-(h + 1)) / bench_open.shift(-1) - 1
    return stock.sub(spy, axis=0)


def _week_t(x: pd.Series, days: pd.Series) -> Dict[str, float]:
    x = x.dropna()
    if len(x) < 5:
        return {"n": len(x), "mean_%": np.nan, "event_mean_%": np.nan, "hit_%": np.nan, "t": np.nan, "weeks": 0}
    wk = pd.to_datetime(days.loc[x.index]).dt.to_period("W")
    b = x.groupby(wk.values).mean()
    t = b.mean() / b.std(ddof=1) * np.sqrt(len(b)) if len(b) > 2 and b.std(ddof=1) > 0 else np.nan
    # mean_% is the average of WEEKLY averages (each week counts once, like the t-stat), so a week with 200
    # filings doesn't outweigh 20 quiet weeks; event_mean_% is the plain average over every event.
    return {"n": int(len(x)), "mean_%": 100 * float(b.mean()), "event_mean_%": 100 * float(x.mean()),
            "hit_%": 100 * float((x > 0).mean()), "t": float(t), "weeks": int(len(b))}


def study(events: pd.DataFrame, open_: pd.DataFrame, bench_open: pd.Series, member: Optional[pd.DataFrame] = None,
          horizons=HORIZONS, group_col: str = "group") -> pd.DataFrame:
    """events: columns day (trading day known), ticker, group. One row per (group, horizon, period)."""
    ev = events.dropna(subset=["day"]).drop_duplicates([group_col, "day", "ticker"]).copy()
    ev = ev[ev["ticker"].isin(open_.columns)]
    if member is not None:
        m = member.reindex(index=open_.index, columns=open_.columns).fillna(False)
        ok = [bool(m.at[d, t]) if d in m.index else False for d, t in zip(ev["day"], ev["ticker"])]
        ev = ev[np.array(ok, dtype=bool)]
    rows = []
    for h in horizons:
        fx = forward_excess(open_, bench_open, h)
        pos_d = {d: i for i, d in enumerate(fx.index)}
        col = {t: j for j, t in enumerate(fx.columns)}
        arr = fx.to_numpy()
        ev[f"x{h}"] = [arr[pos_d[d], col[t]] if d in pos_d else np.nan for d, t in zip(ev["day"], ev["ticker"])]
        for g, gg in ev.groupby(group_col):
            years = pd.to_datetime(gg["day"]).dt.year
            for label, sel in [("all", slice(None))] + [(str(y), years == y) for y in sorted(years.unique())]:
                part = gg.loc[sel] if not isinstance(sel, slice) else gg
                st = _week_t(part[f"x{h}"], part["day"])
                rows.append({"group": g, "horizon_days": h, "period": label, **st})
    return pd.DataFrame(rows)


def summary_table(res: pd.DataFrame) -> pd.DataFrame:
    """One row per group: all-period results at each horizon, plus how many calendar years were positive."""
    out = []
    for g, gg in res.groupby("group", sort=False):
        row = {"group": g}
        for h in sorted(gg["horizon_days"].unique()):
            a = gg[(gg["horizon_days"] == h) & (gg["period"] == "all")]
            if a.empty:
                continue
            a = a.iloc[0]
            row[f"n"] = a["n"]
            row[f"{h}d_mean_%"] = a["mean_%"]
            row[f"{h}d_t"] = a["t"]
            yrs = gg[(gg["horizon_days"] == h) & (gg["period"] != "all") & (gg["n"] >= 10)]
            row[f"{h}d_years_pos"] = f"{int((yrs['mean_%'] > 0).sum())}/{len(yrs)}"
        out.append(row)
    return pd.DataFrame(out)
