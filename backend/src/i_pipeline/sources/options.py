"""Options inputs from our own daily snapshots (free via yfinance option chains).

There is no free options *history*, so this source starts empty and grows one row per ticker per
day from the snapshots saved by `fetch.snapshot_options()`. The evaluator ignores it until it has
`min_history_months` of data; nothing needs to change when it becomes usable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import paths
from ..registry import BuildContext, Source, register


def load_snapshots() -> pd.DataFrame:
    files = sorted(paths.options_dir.glob("options_*.csv"))
    if not files:
        return pd.DataFrame()
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["date"] = pd.to_datetime(d["date"])
    return d.drop_duplicates(["date", "ticker"], keep="last")


@register
class OptionsSource(Source):
    name = "options"
    kind = "options"
    description = "ATM implied vol, IV vs realized vol, put/call ratios from daily chain snapshots."
    min_history_months = 4
    data_source = "Yahoo option chains, our own nightly snapshots"
    history = "since 2026-12 (no free history)"
    timing = "snapshot taken at the nightly run, filed under the market day it follows (fetch.session_day)"
    cadence = "daily"
    features = {
        "atm_iv": "average ATM implied vol of the nearest expiry >= 7 days out",
        "iv_minus_rv": "atm_iv - annualized 20d realized vol (fear premium)",
        "pc_volume": "put volume / call volume (log ratio)",
        "pc_oi": "put open interest / call open interest (log ratio)",
        "iv_chg5": "5-day change in atm_iv",
        "skew_30d": "~30-day IV at the 90% put minus the 110% call (price of crash protection)",
        "iv_term": "~30-day ATM IV minus nearest-expiry ATM IV (negative = near-term stress)",
    }

    def available(self, ctx: BuildContext) -> bool:
        return any(paths.options_dir.glob("options_*.csv"))

    def build(self, ctx: BuildContext) -> pd.DataFrame:
        d = load_snapshots()
        if d.empty:
            return None

        def wide(col):
            if col not in d.columns:  # older snapshots didn't have the 30-day columns yet
                return pd.DataFrame(np.nan, index=ctx.dates, columns=ctx.tickers)
            return d.pivot_table(index="date", columns="ticker", values=col).reindex(index=ctx.dates, columns=ctx.tickers)

        iv = wide("atm_iv")
        rv = ctx.extras["vol_20d"] * np.sqrt(252)
        out = {
            "atm_iv": iv,
            "iv_minus_rv": iv - rv,
            "pc_volume": np.log((wide("put_volume") + 1) / (wide("call_volume") + 1)),
            "pc_oi": np.log((wide("put_oi") + 1) / (wide("call_oi") + 1)),
            "iv_chg5": iv - iv.shift(5),
            "skew_30d": wide("skew_30d"),
            "iv_term": wide("iv_30d") - iv,
        }
        return ctx.to_long({f"{self.name}.{k}": w for k, w in out.items()})
