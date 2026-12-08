"""Graph inputs: what a stock's NEIGHBORS did (src/m_graph has the graph itself).

Idea: stocks don't move alone. When NVDA jumps, other chip names often follow, sometimes a day or two later
(lead-lag); a customer's news spills over to its suppliers; a stock that lagged its group may catch up.
For every layer of the graph we measure, for each stock on each day D:

  <layer>_nbr_ret_1d / 5d / 20d   neighbors' weighted average market-adjusted return to D's close
  <layer>_catchup_5d              neighbors' 5-day market-adjusted return minus the stock's own (laggard of a moving group)
  <layer>_nbr_hype                neighbors' average abnormal attention (Reddit mentions z-score and news count z-score)
  <layer>_leader_ret_1d           market-adjusted return on D of the biggest neighbor (by dollar volume), for stocks
                                  that are not themselves the biggest: does the leader's move reach the followers?

Layers: industry (GICS sub-industry), corr (recent co-movement, refit monthly), supply (customers, suppliers and
partners named in 10-Ks), people (shared directors / officers from SEC Forms 3/4/5).

Timing: neighbors' returns use D's close (known by the 6 PM run); the trade enters at D+1's open. The graph used
in month M is the graph known before M starts (correlations on the 126 days before M; 10-K and Form 3/4/5 links
public before M), so a link learned mid-month only counts from the next month. A stock with no neighbors on a
layer is missing (NaN), not zero.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from ..registry import BuildContext, Source, register

LAYERS = ("industry", "corr", "supply", "people")


def month_starts(dates: pd.DatetimeIndex) -> List[pd.Timestamp]:
    s = pd.Series(dates, index=dates)
    return list(s.groupby([dates.year, dates.month]).min())


def nbr_mean(W_by_month: Dict[pd.Timestamp, np.ndarray], x: pd.DataFrame) -> pd.DataFrame:
    """Weighted mean of neighbors' values, day by day, with each month's W. Neighbors without a value that
    day are left out of the average; no neighbors with a value -> NaN."""
    out = np.full(x.shape, np.nan)
    arr = x.to_numpy(dtype=float)
    have = ~np.isnan(arr)
    a0 = np.where(have, arr, 0.0)
    idx = x.index
    starts = sorted(W_by_month)
    for k, ms in enumerate(starts):
        lo = idx.searchsorted(ms, side="left")
        hi = idx.searchsorted(starts[k + 1], side="left") if k + 1 < len(starts) else len(idx)
        if hi <= lo:
            continue
        W = W_by_month[ms]
        if not W.any():
            continue
        num = a0[lo:hi] @ W.T
        den = have[lo:hi].astype(float) @ W.T
        with np.errstate(invalid="ignore", divide="ignore"):
            out[lo:hi] = np.where(den > 0, num / den, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def leader_value(W_by_month: Dict[pd.Timestamp, np.ndarray], size: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    """x of each stock's biggest neighbor (size measured on the last day before the month), only for stocks
    whose biggest neighbor is bigger than themselves."""
    out = np.full(x.shape, np.nan)
    arr = x.to_numpy(dtype=float)
    idx = x.index
    starts = sorted(W_by_month)
    for k, ms in enumerate(starts):
        lo = idx.searchsorted(ms, side="left")
        hi = idx.searchsorted(starts[k + 1], side="left") if k + 1 < len(starts) else len(idx)
        if hi <= lo or lo == 0:
            continue
        W = W_by_month[ms]
        sz = size.iloc[lo - 1].to_numpy(dtype=float)
        sz = np.where(np.isnan(sz), -np.inf, sz)
        cand = np.where(W > 0, sz[None, :], -np.inf)
        j = cand.argmax(axis=1)
        best = cand[np.arange(len(j)), j]
        follower = np.isfinite(best) & (best > sz)
        rows = np.where(follower)[0]
        if len(rows):
            out[lo:hi, rows] = arr[lo:hi, j[rows]]
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def stored_layer_W(layer: str, tickers: List[str], starts: List[pd.Timestamp], edges: pd.DataFrame) -> Dict[pd.Timestamp, np.ndarray]:
    from src.m_graph import store
    out = {}
    if edges is None or edges.empty or not (edges["layer"] == layer).any():
        return out
    e = edges[edges["layer"] == layer]
    prev_key, prev_W = None, None
    for ms in starts:
        # links valid on the month's first day and public before it
        links = store.links_as_of(e, ms, layer, tickers)
        key = (len(links), float(links["weight"].sum()) if len(links) else 0.0, tuple(links["a"].head(3)) if len(links) else ())
        if key == prev_key and prev_W is not None:
            out[ms] = prev_W
            continue
        W = store.adjacency(links, tickers)
        out[ms] = W
        prev_key, prev_W = key, W
    return out


@register
class GraphSource(Source):
    name = "graph"
    kind = "graph"
    description = "What a stock's neighbors did: same industry, recent co-movers, 10-K supply chain, shared directors."
    min_history_months = 12
    feature_min_history = {f"{l}_nbr_hype": 3 for l in LAYERS}
    data_source = ("GICS list (free S&P 500 constituents file), Yahoo prices (co-movement), SEC 10-K text (supply chain), "
                   "SEC Forms 3/4/5 data sets (directors and officers)")
    history = "prices since 2017; 10-K and Form 3/4/5 links since 2018; GICS is today's list (not point in time)"
    timing = "neighbors' returns to D's close; graph known before the month started"
    cadence = "daily (graph refit monthly)"
    features = {}
    for _l, _desc in (("industry", "same GICS sub-industry"), ("corr", "top-10 co-movers of the last 126 days"),
                      ("supply", "customers / suppliers / partners named in 10-Ks"), ("people", "companies sharing a director or officer")):
        features[f"{_l}_nbr_ret_1d"] = f"neighbors ({_desc}): weighted mean market-adjusted return on D"
        features[f"{_l}_nbr_ret_5d"] = f"neighbors ({_desc}): weighted mean market-adjusted 5-day return"
        features[f"{_l}_nbr_ret_20d"] = f"neighbors ({_desc}): weighted mean market-adjusted 20-day return"
        features[f"{_l}_catchup_5d"] = f"neighbors' 5-day market-adjusted return minus the stock's own ({_desc})"
        features[f"{_l}_nbr_hype"] = f"neighbors' mean abnormal attention: Reddit mentions z and news count z ({_desc})"
        if _l in ("industry", "corr"):
            features[f"{_l}_leader_ret_1d"] = f"market-adjusted return on D of the biggest neighbor, for followers ({_desc})"
    del _l, _desc

    def build(self, ctx: BuildContext) -> pd.DataFrame:
        from src.m_graph import correlation, store
        c = ctx.close
        tickers = list(c.columns)
        r = c.pct_change(fill_method=None)
        spy_r = ctx.extras["benchmark_close"].pct_change(fill_method=None)
        beta = ctx.extras.get("beta_60d")
        if beta is not None:
            idio1 = r - beta.reindex(index=c.index, columns=c.columns).fillna(1.0).mul(spy_r, axis=0)
        else:
            idio1 = r.sub(spy_r, axis=0)
        idio5 = idio1.rolling(5, min_periods=4).sum()
        idio20 = idio1.rolling(20, min_periods=16).sum()
        size = np.log((c * ctx.volume).rolling(20, min_periods=15).mean())
        hype_parts = [h.reindex(index=c.index, columns=c.columns) for h in
                      (ctx.extras.get("reddit_mentions_z20"), ctx.extras.get("news_count_z20")) if h is not None]
        hype = pd.concat(hype_parts).groupby(level=0).mean().reindex(index=c.index, columns=c.columns) if hype_parts else None

        starts = [m for m in month_starts(c.index) if m >= pd.Timestamp(ctx.extras.get("start", c.index[0])) - pd.DateOffset(months=1)]
        edges = store.load_edges(["industry", "supply", "people"])
        W = {"corr": correlation.monthly(idio1, starts)}
        for layer in ("industry", "supply", "people"):
            W[layer] = stored_layer_W(layer, tickers, starts, edges)
        ctx.extras["graph_W"] = W

        out = {}
        nan = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
        for layer in LAYERS:
            Wl = W.get(layer) or {}
            if not Wl:
                for f in self.features:
                    if f.startswith(layer + "_"):
                        out[f] = nan
                continue
            n1, n5 = nbr_mean(Wl, idio1), nbr_mean(Wl, idio5)
            out[f"{layer}_nbr_ret_1d"] = n1
            out[f"{layer}_nbr_ret_5d"] = n5
            out[f"{layer}_nbr_ret_20d"] = nbr_mean(Wl, idio20)
            out[f"{layer}_catchup_5d"] = n5 - idio5
            out[f"{layer}_nbr_hype"] = nbr_mean(Wl, hype) if hype is not None else nan
            if f"{layer}_leader_ret_1d" in self.features:
                out[f"{layer}_leader_ret_1d"] = leader_value(Wl, size, idio1)
        return ctx.to_long({f"{self.name}.{k}": out[k] for k in self.features})
