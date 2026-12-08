"""Domain inputs: track whole sectors and sub-sectors ("tech", "banks", "semiconductors") as their own series.

Where the `graph` inputs ask "what did this stock's closest neighbors do?", these ask "how is the stock's whole
domain doing, and how is the stock doing inside it?". Two levels from the free GICS list (src/m_graph/industry.py):
sector (11, e.g. Information Technology, Financials) and sub-industry (~130, e.g. Semiconductors, Diversified Banks).

Each domain is an equal-weight index of the S&P 500 members in it ON THAT DAY (point-in-time membership).
For a stock on day D, for each level:
  <lvl>_ret_5d / 20d / 60d   the domain's return minus SPY's (domain momentum; ranking domains by it = rotation)
  <lvl>_accel_20d            last 20 days minus the 20 before (is the domain's run speeding up or turning?)
  <lvl>_rel_20d              the stock's 20-day return minus its domain's (leader or laggard inside its domain)
  <lvl>_breadth_20d          share of the domain's members up vs SPY over 20 days (a broad move vs one name)
  <lvl>_hype                 the domain's average abnormal attention (Reddit mentions z, news count z)

Timing: closes up to D (known by the 6 PM run). Caveat: GICS labels are today's, not point in time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..registry import BuildContext, Source, register

LEVELS = {"sector": "sector", "subind": "sub_industry"}
MIN_MEMBERS = 3


def domain_returns(r: pd.DataFrame, labels: pd.Series, member: pd.DataFrame, min_members: int = MIN_MEMBERS) -> pd.DataFrame:
    """Equal-weight daily return of each domain from its members that day (dates x domain)."""
    rr = r.where(member)
    lab = labels.reindex(r.columns)
    out = {}
    for d, cols in lab.dropna().groupby(lab.dropna()).groups.items():
        sub = rr[list(cols)]
        n = sub.notna().sum(axis=1)
        out[d] = sub.mean(axis=1).where(n >= min_members)
    return pd.DataFrame(out, index=r.index)


def to_stock(dom: pd.DataFrame, labels: pd.Series, columns) -> pd.DataFrame:
    """Domain-level frame -> stock-level frame (each stock gets its domain's value)."""
    lab = labels.reindex(columns)
    out = pd.DataFrame(np.nan, index=dom.index, columns=columns)
    for d, cols in lab.dropna().groupby(lab.dropna()).groups.items():
        if d in dom.columns:
            out[list(cols)] = np.repeat(dom[d].to_numpy()[:, None], len(cols), axis=1)
    return out


def membership(ctx: BuildContext) -> pd.DataFrame:
    """Point-in-time S&P 500 membership when available, else every stock with a price."""
    c = ctx.close
    try:
        from .. import paths
        if paths.membership_path.exists():
            from ..membership import membership_mask
            m = membership_mask(ctx.dates, set(c.columns)).reindex(index=c.index, columns=c.columns).fillna(False)
            if m.to_numpy().any():
                return m.astype(bool) & c.notna()
    except Exception:
        pass
    return c.notna()


@register
class DomainSource(Source):
    name = "domain"
    kind = "graph"
    description = "Sector and sub-industry as their own series: domain momentum vs SPY, acceleration, breadth, hype, stock vs domain."
    min_history_months = 12
    feature_min_history = {f"{l}_hype": 3 for l in LEVELS}
    data_source = "GICS sector / sub-industry (free S&P 500 constituents file) + Yahoo prices"
    history = "prices since 2017; GICS is today's list (not point in time)"
    timing = "closes to D, members of the S&P 500 on D"
    cadence = "daily"
    features = {}
    for _l, _n in (("sector", "GICS sector"), ("subind", "GICS sub-industry")):
        features[f"{_l}_ret_5d"] = f"{_n} equal-weight 5-day return minus SPY"
        features[f"{_l}_ret_20d"] = f"{_n} equal-weight 20-day return minus SPY (domain momentum / rotation)"
        features[f"{_l}_ret_60d"] = f"{_n} equal-weight 60-day return minus SPY"
        features[f"{_l}_accel_20d"] = f"{_n}: last 20 days' return minus the 20 days before"
        features[f"{_l}_rel_20d"] = f"stock's 20-day return minus its {_n}'s"
        features[f"{_l}_breadth_20d"] = f"share of the {_n}'s members that beat SPY over 20 days"
        features[f"{_l}_hype"] = f"{_n}'s average abnormal attention (Reddit mentions z, news count z)"
    del _l, _n

    def build(self, ctx: BuildContext) -> pd.DataFrame:
        from src.m_graph import industry
        c = ctx.close
        nan = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
        ind = industry.load()
        if ind.empty:
            return ctx.to_long({f"{self.name}.{k}": nan for k in self.features})
        ind = ind.drop_duplicates("ticker").set_index("ticker")
        r = c.pct_change(fill_method=None)
        spy = ctx.extras["benchmark_close"].reindex(c.index)
        member = membership(ctx)
        hype_parts = [h.reindex(index=c.index, columns=c.columns) for h in
                      (ctx.extras.get("reddit_mentions_z20"), ctx.extras.get("news_count_z20")) if h is not None]
        hype = pd.concat(hype_parts).groupby(level=0).mean().reindex(index=c.index, columns=c.columns) if hype_parts else None

        def cum(x, n):
            return np.exp(np.log1p(x).rolling(n, min_periods=int(n * 0.8)).sum()) - 1

        spy_n = {n: spy / spy.shift(n) - 1 for n in (5, 20, 40, 60)}
        stock20 = c / c.shift(20) - 1
        beat = (stock20.sub(spy_n[20], axis=0) > 0).astype(float).where(stock20.notna() & member)
        out = {}
        ctx.extras["domain_series"] = {}
        for lvl, col in LEVELS.items():
            labels = ind[col].astype(str).where(ind[col].notna())
            dr = domain_returns(r, labels, member)
            ctx.extras["domain_series"][lvl] = dr
            d = {n: cum(dr, n) for n in (5, 20, 40, 60)}
            prev20 = (1 + d[40]) / (1 + d[20]) - 1
            out[f"{lvl}_ret_5d"] = to_stock(d[5].sub(spy_n[5], axis=0), labels, c.columns)
            out[f"{lvl}_ret_20d"] = to_stock(d[20].sub(spy_n[20], axis=0), labels, c.columns)
            out[f"{lvl}_ret_60d"] = to_stock(d[60].sub(spy_n[60], axis=0), labels, c.columns)
            out[f"{lvl}_accel_20d"] = to_stock(d[20] - prev20, labels, c.columns)
            out[f"{lvl}_rel_20d"] = stock20 - to_stock(d[20], labels, c.columns)
            lab = labels.reindex(c.columns)
            br = {g: beat[list(cols)].mean(axis=1) for g, cols in lab.dropna().groupby(lab.dropna()).groups.items()}
            out[f"{lvl}_breadth_20d"] = to_stock(pd.DataFrame(br, index=c.index), labels, c.columns)
            if hype is not None:
                hm = {g: hype[list(cols)].where(member[list(cols)]).mean(axis=1) for g, cols in lab.dropna().groupby(lab.dropna()).groups.items()}
                out[f"{lvl}_hype"] = to_stock(pd.DataFrame(hm, index=c.index), labels, c.columns)
            else:
                out[f"{lvl}_hype"] = nan
        return ctx.to_long({f"{self.name}.{k}": out[k] for k in self.features})
