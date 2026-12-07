"""Earnings-calendar inputs (free via yfinance get_earnings_dates).

Timing: a report is "known" on decision day D only if its timestamp is at or before 6 PM New York
time on D (pre-market and after-close reports on D both count, matching the evening run).
Scheduled future dates are public weeks ahead, so days_to_next uses them directly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import paths
from ..registry import BuildContext, Source, register


def load_earnings(path=None) -> pd.DataFrame:
    e = pd.read_csv(path or paths.earnings_path)
    ts = pd.to_datetime(e["earnings_ts"], utc=True, errors="coerce")
    e["ts_ny"] = ts.dt.tz_convert("America/New_York").dt.tz_localize(None)
    for c in ("eps_estimate", "reported_eps", "surprisepct"):
        if c in e.columns:
            e[c] = pd.to_numeric(e[c], errors="coerce")
    if "surprisepct" not in e.columns:
        e["surprisepct"] = np.nan
    return e.dropna(subset=["ts_ny"]).drop_duplicates(["ticker", "ts_ny"])


@register
class EarningsSource(Source):
    name = "earnings"
    kind = "earnings"
    description = "Days to/since earnings and the last EPS surprise (post-earnings drift)."
    min_history_months = 12
    data_source = "Yahoo earnings dates + EPS surprise, Nasdaq calendar"
    history = "~10 years of reports per stock"
    timing = "report timestamp at or before 6 PM on D"
    cadence = "weekly refresh"
    features = {
        "days_to_next": "trading days until the next scheduled report (capped at 70)",
        "days_since_last": "trading days since the last report (capped at 70)",
        "in_hold_window": "1 if a report falls inside the next 5 trading days (holding period)",
        "last_surprise": "last EPS surprise %, clipped to +-100, only once reported",
        "drift_signal": "sign(last surprise) * max(0, 1 - days_since_last/40): fresh beats vs misses",
    }

    def available(self, ctx: BuildContext) -> bool:
        return paths.earnings_path.exists()

    def build(self, ctx: BuildContext) -> pd.DataFrame:
        e = load_earnings()
        dates = ctx.dates
        # decision cut-off for day D is D 18:00 New York time.
        cutoffs = dates + pd.Timedelta(hours=18)
        tpos = np.arange(len(dates))
        future = pd.bdate_range(dates[-1] + pd.Timedelta(days=1), periods=260)  # weekdays; holidays ignored
        cutoffs_ext = (dates.append(future) + pd.Timedelta(hours=18)).to_numpy()
        to_next = pd.DataFrame(np.nan, index=dates, columns=ctx.tickers)
        since = to_next.copy(); surprise = to_next.copy()
        for t, g in e[e["ticker"].isin(ctx.tickers)].groupby("ticker"):
            g = g.sort_values("ts_ny")
            ts = g["ts_ny"].to_numpy()
            # index of first report strictly after the cutoff of each D
            nxt = np.searchsorted(ts, cutoffs.to_numpy(), side="right")
            has_next = nxt < len(ts)
            # trading-day index of each report = first trading day whose cutoff >= report ts
            # use a calendar extended past the last price date so upcoming reports get their real distance
            rep_tpos = np.searchsorted(cutoffs_ext, ts, side="left")
            col_next = np.full(len(dates), np.nan)
            col_next[has_next] = rep_tpos[nxt[has_next]] - tpos[has_next]
            has_prev = nxt > 0
            col_since = np.full(len(dates), np.nan)
            col_since[has_prev] = tpos[has_prev] - rep_tpos[nxt[has_prev] - 1]
            col_sur = np.full(len(dates), np.nan)
            sur = g["surprisepct"].to_numpy()
            col_sur[has_prev] = sur[nxt[has_prev] - 1]
            to_next[t] = col_next; since[t] = col_since; surprise[t] = col_sur

        # outside the span of the earnings file we know nothing -> leave NaN (no fake zeros).
        to_next = to_next.clip(upper=70)
        since = since.clip(upper=70)
        surprise = surprise.clip(-100, 100)
        fresh = (1 - since / 40).clip(lower=0)
        wide = {
            "days_to_next": to_next,
            "days_since_last": since,
            "in_hold_window": ((to_next >= 1) & (to_next <= 5)).astype(float).where(to_next.notna()),
            "last_surprise": surprise,
            "drift_signal": np.sign(surprise) * fresh,
        }
        return ctx.to_long({f"{self.name}.{k}": w for k, w in wide.items()})
