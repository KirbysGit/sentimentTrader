"""Correlation layer: stocks whose market-adjusted daily moves went together recently.

Refit at every month start on the 126 trading days BEFORE that month (nothing from the month itself), using
idiosyncratic returns (return minus beta x SPY return) so the market's own swings don't link everything to
everything. Each stock keeps its top K partners with correlation >= MIN_RHO, weighted by the correlation.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

WINDOW = 126
MIN_OBS = 90
TOP_K = 10
MIN_RHO = 0.3


def corr_matrix(r: np.ndarray, min_obs: int = MIN_OBS) -> np.ndarray:
    """Pairwise-ish correlation of the columns of r (days x stocks, NaN = no data). Columns with fewer than
    min_obs observations get no links. Missing days are filled with the column mean (0 after demeaning)."""
    m = ~np.isnan(r)
    ok = m.sum(axis=0) >= min_obs
    x = np.where(m, r, np.nan)
    mu = np.nanmean(np.where(ok, x, 0.0), axis=0)
    x = np.where(m, x - mu, 0.0)
    sd = np.sqrt((x ** 2).sum(axis=0) / np.maximum(m.sum(axis=0) - 1, 1))
    z = x / np.where(sd > 0, sd, np.nan)
    z = np.nan_to_num(z)
    cnt = m.astype(float).T @ m.astype(float)
    c = (z.T @ z) / np.maximum(cnt - 1, 1)
    c[~ok, :] = 0.0
    c[:, ~ok] = 0.0
    c[cnt < min_obs] = 0.0
    np.fill_diagonal(c, 0.0)
    return c


def top_k(c: np.ndarray, k: int = TOP_K, min_rho: float = MIN_RHO) -> np.ndarray:
    """Keep each row's k largest correlations above min_rho (weights = correlation); the rest 0."""
    W = np.zeros_like(c)
    if c.shape[0] == 0:
        return W
    k = min(k, c.shape[1] - 1) if c.shape[1] > 1 else 0
    if k <= 0:
        return W
    idx = np.argpartition(-c, k - 1, axis=1)[:, :k]
    rows = np.arange(c.shape[0])[:, None]
    vals = c[rows, idx]
    keep = vals >= min_rho
    W[np.broadcast_to(rows, idx.shape)[keep], idx[keep]] = vals[keep]
    return W


def monthly(idio: pd.DataFrame, month_starts: List[pd.Timestamp], window: int = WINDOW) -> Dict[pd.Timestamp, np.ndarray]:
    """month start -> W (stocks in idio's column order), fitted on the `window` trading days before it."""
    out = {}
    arr = idio.to_numpy(dtype=float)
    idx = idio.index
    for ms in month_starts:
        end = idx.searchsorted(ms, side="left")   # rows strictly before the month
        if end < MIN_OBS:
            continue
        out[ms] = top_k(corr_matrix(arr[max(0, end - window):end]))
    return out
