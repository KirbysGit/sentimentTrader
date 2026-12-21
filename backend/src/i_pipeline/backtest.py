"""Walk-forward backtest of the combined score against simple baselines.

Every 5 trading days (non-overlapping holding periods) we buy the TOP_N highest-scored names, hold
from the next open for 5 days, and measure the return in excess of SPY, net of trading costs.
All scores for month M only use information from before M (see evaluate/combine).
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from . import holdout
from .evaluate import block_stats, daily_rank_ic

TOP_N = 10
COST_BPS_PER_SIDE = 5.0
REBALANCE_EVERY = 5


def run_portfolio(score: pd.DataFrame, y: pd.DataFrame, top_n: int = TOP_N, ascending: bool = False,
                  start=None) -> pd.DataFrame:
    s = score.copy()
    if start is not None:
        s = s[s.index >= pd.Timestamp(start)]
    holdout.assert_research_safe(y.reindex(s.index), "a backtest")
    valid = [d for d in s.index if y.loc[d].notna().sum() >= top_n * 2]
    rebal = valid[::REBALANCE_EVERY]
    prev = set()
    rows = []
    for d in rebal:
        row = s.loc[d].dropna()
        row = row[y.loc[d, row.index].notna()]
        if len(row) < top_n * 2:
            # nothing to act on (no input passes yet): sit in SPY, i.e. 0 excess, and say so.
            cost = 2 * COST_BPS_PER_SIDE / 1e4 if prev else 0.0
            rows.append({"date": d, "excess_gross": 0.0, "cost": cost, "excess": -cost,
                         "universe_excess": float(y.loc[d].mean()), "picks": "SPY (no passing inputs)"})
            prev = set()
            continue
        picks = list(row.sort_values(ascending=ascending).index[:top_n])
        ex = float(y.loc[d, picks].mean())
        turnover = 1.0 if not prev else len(set(picks) - prev) / top_n
        cost = 2 * turnover * COST_BPS_PER_SIDE / 1e4
        rows.append({"date": d, "excess_gross": ex, "cost": cost, "excess": ex - cost,
                     "universe_excess": float(y.loc[d].mean()), "picks": " ".join(picks)})
        prev = set(picks)
    return pd.DataFrame(rows)


def worst_month(p: pd.DataFrame):
    """(month, excess %) of the calendar month with the lowest compounded excess vs SPY, net of costs.

    Reporting only: each week counts in the month of its rebalance date. Not part of the frozen procedure."""
    if p.empty or "excess" not in p:
        return "", np.nan
    m = (1 + p["excess"]).groupby(pd.to_datetime(p["date"]).dt.to_period("M")).prod() - 1
    return str(m.idxmin()), 100 * float(m.min())


def summarize(p: pd.DataFrame, name: str) -> Dict[str, float]:
    if p.empty:
        return {"strategy": name, "weeks": 0}
    e = p["excess"]
    # weeks actually invested (not parked in SPY because no input passed)
    active = p[~p["picks"].astype(str).str.startswith("SPY")] if "picks" in p else p
    per_year = 252 / REBALANCE_EVERY
    sd = e.std(ddof=1)
    return {
        "strategy": name, "weeks": len(p),
        "start": p["date"].min().date().isoformat(), "end": p["date"].max().date().isoformat(),
        "avg_weekly_excess_%": 100 * e.mean(),
        "annual_excess_%": 100 * e.mean() * per_year,
        "hit_rate_%": 100 * (active["excess"] > 0).mean() if len(active) else np.nan,
        "annual_vs_universe_%": 100 * (active["excess"] - active["universe_excess"]).mean() * per_year if len(active) else np.nan,
        "sharpe_of_excess": e.mean() / sd * np.sqrt(per_year) if sd > 0 else np.nan,
        "t_stat": e.mean() / sd * np.sqrt(len(e)) if sd > 0 else np.nan,
        "cum_excess_%": 100 * (np.prod(1 + e) - 1),
        "avg_turnover_%": 100 * (p["cost"] / (2 * COST_BPS_PER_SIDE / 1e4)).mean(),
        "weeks_in_spy": int(p["picks"].astype(str).str.startswith("SPY").sum()) if "picks" in p else 0,
        "worst_month": worst_month(p)[0],
        "worst_month_excess_%": worst_month(p)[1],
    }


def random_baseline(y: pd.DataFrame, dates, top_n: int = TOP_N, sims: int = 500, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(sims):
        ex = []
        for d in dates:
            row = y.loc[d].dropna()
            if len(row) < top_n:
                continue
            ex.append(row.sample(top_n, random_state=int(rng.integers(1e9))).mean() - 2 * COST_BPS_PER_SIDE / 1e4)
        out.append(np.mean(ex))
    return np.array(out)


def score_ic(score: pd.DataFrame, y: pd.DataFrame) -> Dict[str, float]:
    holdout.assert_research_safe(y.reindex(score.index), "an IC check")
    ic = daily_rank_ic(score, y.reindex(index=score.index, columns=score.columns))
    return block_stats(ic)
