"""The target: 5-trading-day return in excess of SPY, entered at the next open.

For decision day D (features known by D's evening run):
    entry = adjusted open on D+1, exit = adjusted open on D+1+horizon
    fwd_ret   = exit / entry - 1
    label     = fwd_ret - SPY's fwd_ret over the same window   ("did it beat the market?")
Entering at the next open (not D's close) is what a 6 PM run can actually trade.
The last horizon+1 days have no label yet, which is expected.
1- and 2-day versions (EXTRA_HORIZONS) use the same entry; they exist for research on fast crowd moves.
"""
from __future__ import annotations

import pandas as pd

HORIZON = 5
# shorter horizons stored next to the main label (y_excess_1d, y_excess_2d) so fast crowd/meme moves can be
# checked too. Research only: the live PASS/PARKED status and the ledger still use the 5-day label.
EXTRA_HORIZONS = (1, 2)


def forward_returns(open_adj: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    entry = open_adj.shift(-1)
    exit_ = open_adj.shift(-(1 + horizon))
    return exit_ / entry - 1


def excess_labels(open_adj: pd.DataFrame, bench_open: pd.Series, horizon: int = HORIZON) -> pd.DataFrame:
    fwd = forward_returns(open_adj, horizon)
    bench = forward_returns(bench_open.to_frame("b"), horizon)["b"]
    return fwd.sub(bench, axis=0)
