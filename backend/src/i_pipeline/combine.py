"""Combine only the inputs that PASS into one score per (date, ticker).

For month M the recipe is fixed at the start of M using past data only:
  - candidates = features whose status for M is PASS
  - weight     = trailing OOS IC (better inputs count more; decaying inputs fade out on their own)
  - redundancy = if two passing inputs are basically the same signal (avg cross-sectional rank corr
                 > MAX_CORR, e.g. ret_5d vs rel_ret_5d), keep only the stronger one
  - score      = sum_f weight_f * sign_f * cross-sectional z-score(feature_f); missing -> 0 (neutral)
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .evaluate import EvalResult, to_wide

MAX_CORR = 0.7
CORR_LOOKBACK_DAYS = 250


def _cs_rank_z(w: pd.DataFrame) -> pd.DataFrame:
    r = w.rank(axis=1, pct=True)
    return r.sub(r.mean(axis=1), axis=0).div(r.std(axis=1).replace(0, np.nan), axis=0)


def _cs_corr(a: pd.DataFrame, b: pd.DataFrame) -> float:
    m = a.notna() & b.notna()
    x = a.where(m).to_numpy().ravel(); y = b.where(m).to_numpy().ravel()
    ok = ~np.isnan(x) & ~np.isnan(y)
    if ok.sum() < 200:
        return 0.0
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def recipes(res: EvalResult, z: Dict[str, pd.DataFrame], sources: Optional[List[str]] = None) -> pd.DataFrame:
    """One row per (month, feature) actually used, with its weight and sign."""
    out = []
    m = res.monthly
    if sources is not None:
        m = m[m["source"].isin(sources)]
    for month, g in m.groupby("month"):
        g = g[(g["status"] == "PASS") & (g["sign"] != 0)].sort_values("prior_oos_ic", ascending=False)
        ms = pd.Timestamp(month + "-01")
        chosen = []
        for _, r in g.iterrows():
            f = r["feature"]
            zf = z[f]
            win = zf[(zf.index < ms)].tail(CORR_LOOKBACK_DAYS)
            redundant = False
            for c in chosen:
                zc = z[c["feature"]]
                corr = _cs_corr(win, zc.reindex(win.index)) * r["sign"] * c["sign"]
                if corr > MAX_CORR:
                    redundant = True
                    break
            if not redundant:
                chosen.append({"month": month, "feature": f, "sign": r["sign"], "weight": max(r["prior_oos_ic"], 0.0)})
        tot = sum(c["weight"] for c in chosen)
        for c in chosen:
            c["weight"] = c["weight"] / tot if tot > 0 else 1.0 / len(chosen)
        out.extend(chosen)
    return pd.DataFrame(out, columns=["month", "feature", "sign", "weight"])


def composite(feats: pd.DataFrame, rec: pd.DataFrame, z: Dict[str, pd.DataFrame], dates: pd.DatetimeIndex,
              tickers: List[str]) -> pd.DataFrame:
    score = pd.DataFrame(np.nan, index=dates, columns=tickers)
    month_key = pd.Series(dates.strftime("%Y-%m"), index=dates)
    for month, g in rec.groupby("month"):
        rows = month_key.index[month_key == month]
        if len(rows) == 0:
            continue
        if g.empty:
            continue  # no passing inputs this month -> score stays NaN -> backtest sits in SPY
        acc = pd.DataFrame(0.0, index=rows, columns=tickers)
        for _, r in g.iterrows():
            acc += r["weight"] * r["sign"] * z[r["feature"]].reindex(index=rows, columns=tickers).fillna(0.0)
        score.loc[rows] = acc
    return score


def zscores(feats: pd.DataFrame, features: List[str]) -> Dict[str, pd.DataFrame]:
    return {f: _cs_rank_z(to_wide(feats, f)) for f in features}
