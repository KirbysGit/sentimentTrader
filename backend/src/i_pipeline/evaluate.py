"""Score every input on its own, out of sample, month by month.

For each feature and each month M:
  1. TRAIN: on dates before M (minus a 6-trading-day embargo so no label overlaps M), compute the daily
     cross-sectional rank IC (Spearman corr of feature vs next-5-day excess return across the
     universe). Its sign tells us which direction the feature works (e.g. reversal is negative).
  2. TEST: apply that sign during month M and record the daily IC. This is truly out of sample.
  3. STATUS for month M is decided from OOS results of *earlier* months only:
       PASS    trailing-12-month OOS IC > 0 with t >= pass_bar(number of inputs tested), i.e. 2.0 for
               one input, ~2.8 for the ~37 we test today (non-overlapping 5-day blocks),
               and its full OOS record so far is positive too
       PARKED  enough history, but it didn't pass. Kept in the store and re-checked monthly.
       NEW     not enough OOS history to judge yet.
Parked inputs are never deleted: they're re-scored every month and come back if they start working.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from statistics import NormalDist
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import paths
from .labels import HORIZON
from .registry import catalog

EMBARGO = HORIZON + 1
TRAIN_LOOKBACK_MONTHS = 36
STATUS_WINDOW_MONTHS = 12
T_PASS = 2.0   # the floor; the real bar rises with the number of inputs tested (pass_bar below)
FAMILY_ALPHA = 0.10     # accepted chance that *any* of the tested inputs passes by pure luck
MIN_BLOCKS = 8          # ~2 months of non-overlapping weeks before an input can be judged
MIN_NAMES = 10          # need at least this many tickers with data on a day to compute an IC
LABEL = "y_excess_5d"


def pass_bar(n_tested: int, floor: float = T_PASS) -> float:
    """t-stat an input (or ledger signal) must reach when n_tested things are being tested at once.
    Bonferroni, one-sided: with 1 test this is the floor (2.0); with ~37 inputs ~2.8; with 100 ~3.1.
    The more ideas we try, the more of them look good by luck, so the bar goes up.
    RTSA_PASS_BAR=fixed keeps the old flat 2.0."""
    if os.getenv("RTSA_PASS_BAR", "adaptive").strip().lower() == "fixed" or n_tested <= 1:
        return floor
    return max(floor, NormalDist().inv_cdf(1 - FAMILY_ALPHA / n_tested))


def to_wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.pivot_table(index="date", columns="ticker", values=col, dropna=False).sort_index()


def daily_rank_ic(x: pd.DataFrame, y: pd.DataFrame, min_names: int = MIN_NAMES) -> pd.Series:
    m = x.notna() & y.notna()
    xr = x.where(m).rank(axis=1)
    yr = y.where(m).rank(axis=1)
    xd = xr.sub(xr.mean(axis=1), axis=0)
    yd = yr.sub(yr.mean(axis=1), axis=0)
    num = (xd * yd).sum(axis=1)
    den = np.sqrt((xd ** 2).sum(axis=1) * (yd ** 2).sum(axis=1))
    ic = num / den.replace(0, np.nan)
    ic[m.sum(axis=1) < min_names] = np.nan
    return ic


def block_stats(ic: pd.Series, block: int = HORIZON) -> Dict[str, float]:
    """Mean/t of IC using non-overlapping blocks so overlapping 5-day labels don't inflate t."""
    ic = ic.dropna()
    if ic.empty:
        return {"ic_mean": np.nan, "ic_t": np.nan, "n_blocks": 0}
    b = ic.groupby(np.arange(len(ic)) // block).mean()
    n = len(b)
    sd = b.std(ddof=1) if n > 1 else np.nan
    t = b.mean() / sd * np.sqrt(n) if sd and sd > 0 else np.nan
    return {"ic_mean": float(b.mean()), "ic_t": float(t) if t == t else np.nan, "n_blocks": int(n)}


def month_starts(dates: pd.DatetimeIndex) -> List[pd.Timestamp]:
    s = pd.Series(dates, index=dates)
    return list(s.groupby([dates.year, dates.month]).min())


def _all_oos_positive(oos: pd.DataFrame, f: str, before: pd.Timestamp) -> bool:
    """Consistency check: the input's whole OOS record (not just the last year) must be positive too."""
    v = oos.loc[oos.index < before, f].dropna()
    return bool(len(v) and v.mean() > 0)


@dataclass
class EvalResult:
    monthly: pd.DataFrame      # feature, month, sign, train_ic, oos_ic, status, weight ...
    oos_daily: pd.DataFrame    # date x feature signed OOS IC
    status_now: pd.DataFrame   # status per feature for the month after the last evaluated month


def walk_forward_eval(feats: pd.DataFrame, features: Optional[List[str]] = None, first_test: str = "2020-01-01",
                      verbose: bool = True, live: bool = False, label: str = LABEL, horizon: int = HORIZON,
                      n_tested: Optional[int] = None, meta: Optional[pd.DataFrame] = None) -> EvalResult:
    """live=True only for the evening job, which must use every day to make tonight's picks. Anything else
    (research, notebooks, scripts) is refused labels from the locked holdout window: see holdout.py.
    label/horizon: research can score another horizon (e.g. y_excess_1d, horizon=1); the embargo and the
    non-overlapping blocks follow the horizon. n_tested: count for the pass bar when several horizons or
    feature sets are tested together (default: the number of features). meta: research features that are not
    registered sources (e.g. src/l_nlp/variants.py) pass their own catalog rows (feature, source, kind,
    min_history_months, cross_sectional, description); registered inputs never need it."""
    if not live:
        from . import holdout
        holdout.assert_research_safe(feats[["date"] + sorted({LABEL, label} & set(feats.columns))], "walk_forward_eval")
    cat = (meta if meta is not None else catalog()).set_index("feature")
    if features is None:
        features = [f for f in cat.index if f in feats.columns and bool(cat.loc[f, "cross_sectional"])]
    y = to_wide(feats, label)
    embargo = horizon + 1
    dates = y.index
    months = [m for m in month_starts(dates) if m >= pd.Timestamp(first_test)]
    months_next = months[1:] + [dates[-1] + pd.Timedelta(days=1)]
    pos = {d: i for i, d in enumerate(dates)}

    ic_all = {}
    for f in features:
        ic_all[f] = daily_rank_ic(to_wide(feats, f).reindex(index=dates, columns=y.columns), y)
    ic_all = pd.DataFrame(ic_all)

    bar = pass_bar(n_tested or len(features))
    rows = []
    oos = pd.DataFrame(np.nan, index=dates, columns=features)
    for ms, me in zip(months, months_next):
        i0 = pos[ms]
        train_end = dates[max(0, i0 - embargo)]
        train_start = ms - pd.DateOffset(months=TRAIN_LOOKBACK_MONTHS)
        tr = ic_all[(ic_all.index >= train_start) & (ic_all.index < train_end)]
        te_mask = (ic_all.index >= ms) & (ic_all.index < me)
        # labels of the last EMBARGO days before M aren't realized yet when M starts -> exclude them.
        known_before = train_end
        prior = oos[(oos.index < known_before) & (oos.index >= ms - pd.DateOffset(months=STATUS_WINDOW_MONTHS))]
        for f in features:
            min_m = int(cat.loc[f, "min_history_months"])
            n_train_days = int(tr[f].notna().sum())
            st_tr = block_stats(tr[f], horizon)
            sign = np.sign(st_tr["ic_mean"]) if n_train_days >= 21 * min_m and st_tr["ic_mean"] == st_tr["ic_mean"] else 0.0
            if sign != 0:
                oos.loc[te_mask, f] = sign * ic_all.loc[te_mask, f]
            st_prior = block_stats(prior[f], horizon)
            if st_prior["n_blocks"] < MIN_BLOCKS:
                status = "NEW"
            elif st_prior["ic_mean"] > 0 and (st_prior["ic_t"] or 0) >= bar and _all_oos_positive(oos, f, known_before):
                status = "PASS"
            else:
                status = "PARKED"
            st_te = block_stats(oos.loc[te_mask, f], horizon)
            rows.append({
                "month": ms.strftime("%Y-%m"), "feature": f, "source": cat.loc[f, "source"], "kind": cat.loc[f, "kind"],
                "sign": sign, "train_ic": st_tr["ic_mean"], "train_t": st_tr["ic_t"], "train_days": n_train_days,
                "status": status, "prior_oos_ic": st_prior["ic_mean"], "prior_oos_t": st_prior["ic_t"],
                "prior_oos_blocks": st_prior["n_blocks"], "oos_ic": st_te["ic_mean"],
            })
        if verbose and ms.month == 1:
            print(f"  evaluated through {ms.strftime('%Y-%m')}")
    monthly = pd.DataFrame(rows)

    # status as of *now* (for the next month), using the latest 12 months of OOS ICs.
    now = []
    last = dates[-1]
    recent = oos[oos.index >= last - pd.DateOffset(months=STATUS_WINDOW_MONTHS)]
    full_tr = ic_all[ic_all.index >= last - pd.DateOffset(months=TRAIN_LOOKBACK_MONTHS)]
    for f in features:
        st = block_stats(recent[f], horizon); st_all = block_stats(oos[f], horizon); st_tr = block_stats(full_tr[f], horizon)
        if st["n_blocks"] < MIN_BLOCKS:
            status = "NEW"
        elif st["ic_mean"] > 0 and (st["ic_t"] or 0) >= bar and (st_all["ic_mean"] or 0) > 0:
            status = "PASS"
        else:
            status = "PARKED"
        now.append({"feature": f, "source": cat.loc[f, "source"], "kind": cat.loc[f, "kind"], "status": status,
                    "sign": np.sign(st_tr["ic_mean"]) if st_tr["ic_mean"] == st_tr["ic_mean"] else 0.0,
                    "oos_ic_12m": st["ic_mean"], "oos_t_12m": st["ic_t"], "oos_blocks_12m": st["n_blocks"],
                    "oos_ic_all": st_all["ic_mean"], "oos_t_all": st_all["ic_t"], "oos_blocks_all": st_all["n_blocks"],
                    "coverage": float(feats[f].notna().mean()), "as_of": last.date().isoformat(),
                    "pass_bar": round(bar, 2), "n_tested": n_tested or len(features), "label": label,
                    "description": cat.loc[f, "description"]})
    status_now = pd.DataFrame(now).sort_values(["status", "oos_t_12m"], ascending=[True, False])
    return EvalResult(monthly=monthly, oos_daily=oos, status_now=status_now)


def save_status(res: EvalResult) -> None:
    paths.ensure_dirs()
    res.status_now.to_csv(paths.input_status_path, index=False)
    res.monthly.to_csv(paths.input_status_history_path, index=False)
