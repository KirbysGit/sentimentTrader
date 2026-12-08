"""Graph re-test: do neighbors' moves and attention predict a stock's next 1 / 2 / 5 days vs SPY?

Research only: the feature store is clipped with holdout.clip_for_research, so nothing here sees the locked
window (2026-12-07 .. 2027-06-07). Parts:
  1. the graph: stored edges and links per layer, how many stocks have neighbors, example neighborhoods
  2. every graph.* input at 1 / 2 / 5 days: whole-sample daily rank IC + t (non-overlapping blocks),
     top-minus-bottom fifth spread, and the walk-forward status against a pass bar that counts every
     input at every horizon
  2b. the domain inputs (sector and sub-industry as their own series) on the same test, and a family table:
     which works better, closest neighbors or whole domains?
  3. "is it just the stock's own move?": neighbors' return inputs with the stock's own return over the same
     window removed (cross-sectional residual), at 5 days
Report: data/pipeline/graph/latest.md.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.i_pipeline import paths

HORIZONS = (1, 2, 5)
out_dir = paths.pipeline_dir / "graph"
EXAMPLES = ("NVDA", "AAPL", "JPM", "XOM", "LLY")


def _cs_resid(y: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    from src.i_pipeline.sources.reaction import _cs_resid as r
    return r(y, x)


def feature_tests(feats: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    from src.i_pipeline.evaluate import pass_bar, walk_forward_eval
    from src.l_nlp.meme_eval import horizon_table
    n_tested = len(cols) * len(HORIZONS)
    tabs = []
    for h in HORIZONS:
        t = horizon_table(feats, cols, h)
        if t.empty:
            continue
        try:
            ok = [c for c in cols if feats[c].notna().any()]
            res = walk_forward_eval(feats, features=ok, first_test="2020-01-01", verbose=False,
                                    label=f"y_excess_{h}d", horizon=h, n_tested=n_tested)
            s = res.status_now[["feature", "status", "oos_ic_all", "oos_t_all", "oos_t_12m"]].rename(
                columns={"oos_ic_all": "oos_ic", "oos_t_all": "oos_t"})
            t = t.merge(s, on="feature", how="left")
        except Exception as ex:
            print(f"  walk-forward h={h} skipped: {type(ex).__name__}: {ex}")
        tabs.append(t)
    if not tabs:
        return pd.DataFrame()
    out = pd.concat(tabs, ignore_index=True)
    out["pass_bar"] = pass_bar(n_tested)
    return out.sort_values("t", key=lambda s: -s.abs(), na_position="last").reset_index(drop=True)


def own_move_removed(feats: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    from src.i_pipeline.evaluate import block_stats, daily_rank_ic, to_wide
    own = {"1d": "price.ret_1d", "5d": "price.ret_5d", "20d": "price.ret_20d"}
    y = to_wide(feats, "y_excess_5d")
    rows = []
    for c in cols:
        k = next((k for k in own if c.endswith(f"nbr_ret_{k}")), None)
        if k is None or own[k] not in feats.columns or not feats[c].notna().any():
            continue
        x = to_wide(feats, c).reindex(index=y.index, columns=y.columns)
        o = to_wide(feats, own[k]).reindex(index=y.index, columns=y.columns)
        st = block_stats(daily_rank_ic(_cs_resid(x, o), y), 5)
        rows.append({"feature": c, "minus_own": own[k], "ic": st["ic_mean"], "t": st["ic_t"], "blocks": st["n_blocks"]})
    return pd.DataFrame(rows)


def families(tests: pd.DataFrame) -> pd.DataFrame:
    if tests is None or tests.empty:
        return pd.DataFrame()
    t = tests.copy()
    t["family"] = t["feature"].str.replace(r"^graph\.", "neighbors: ", regex=True).str.replace(r"^domain\.", "domain: ", regex=True)
    t["family"] = t["family"].str.replace(r"_(nbr|catchup|leader|ret|accel|rel|breadth|hype).*$", "", regex=True)
    rows = []
    for f, g in t.groupby("family"):
        oos = g["oos_t"] if "oos_t" in g.columns else pd.Series(dtype=float)
        rows.append({"family": f, "inputs": g["feature"].nunique(), "tests": len(g),
                     "best_t": g.loc[g["t"].abs().idxmax(), "t"] if g["t"].notna().any() else np.nan,
                     "best_oos_t": oos.max() if oos.notna().any() else np.nan,
                     "passing": int((g.get("status") == "PASS").sum()) if "status" in g.columns else 0})
    return pd.DataFrame(rows).sort_values("best_oos_t", ascending=False)


def domain_board(feats: pd.DataFrame) -> pd.DataFrame:
    from . import industry
    ind = industry.load()
    if ind.empty or "domain.sector_ret_20d" not in feats.columns:
        return pd.DataFrame()
    last = feats.loc[feats["domain.sector_ret_20d"].notna(), "date"].max()
    x = feats[feats["date"] == last].merge(ind[["ticker", "sector"]], on="ticker", how="inner")
    cols = {"domain.sector_ret_5d": "ret_5d_%", "domain.sector_ret_20d": "ret_20d_%", "domain.sector_ret_60d": "ret_60d_%",
            "domain.sector_breadth_20d": "breadth", "domain.sector_hype": "hype"}
    g = x.groupby("sector")[[c for c in cols if c in x.columns]].first().rename(columns=cols)
    for c in ("ret_5d_%", "ret_20d_%", "ret_60d_%"):
        if c in g.columns:
            g[c] = g[c] * 100
    g = g.sort_values("ret_20d_%", ascending=False).reset_index()
    g.insert(0, "as_of", str(pd.Timestamp(last).date()))
    return g


def coverage(feats: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    rows = []
    for layer in ("industry", "corr", "supply", "people"):
        c = f"graph.{layer}_nbr_ret_1d"
        if c not in feats.columns:
            continue
        has = feats[c].notna()
        by_year = feats.assign(h=has).groupby(pd.to_datetime(feats["date"]).dt.year)["h"].mean()
        rows.append({"layer": layer, "member_days_with_neighbors_%": 100 * has.mean(),
                     **{f"{y}_%": 100 * v for y, v in by_year.items() if y >= 2019}})
    return pd.DataFrame(rows)


def examples(prices: pd.DataFrame, as_of: pd.Timestamp, tickers=EXAMPLES, top: int = 6) -> pd.DataFrame:
    from . import correlation, store
    e = store.load_edges()
    rows = []
    c = prices.pivot_table(index="date", columns="ticker", values="close").sort_index()
    c = c[c.index < as_of]
    spy = c["SPY"].pct_change(fill_method=None) if "SPY" in c.columns else None
    r = c.pct_change(fill_method=None)
    r = r.iloc[-correlation.WINDOW:]
    if spy is not None:   # market-adjusted like the input: minus beta x SPY, beta fitted on the same window
        s = spy.iloc[-correlation.WINDOW:]
        beta = r.apply(lambda col: col.cov(s)) / s.var()
        idio = r - np.outer(s.fillna(0).to_numpy(), beta.fillna(1.0).to_numpy())
    else:
        idio = r
    idio = idio.drop(columns=["SPY"], errors="ignore")
    W = correlation.top_k(correlation.corr_matrix(idio.to_numpy(dtype=float)))
    cols = list(idio.columns)
    for t in tickers:
        parts = {}
        if t in cols:
            i = cols.index(t)
            j = np.argsort(-W[i])[:top]
            parts["corr"] = ", ".join(f"{cols[k]} {W[i, k]:.2f}" for k in j if W[i, k] > 0)
        nb = store.neighbors(t, as_of=as_of, e=e, layers=[l for l in ("industry", "supply", "competitor", "people") if (e["layer"] == l).any()], top=top)
        for layer, g in nb.groupby("layer"):
            parts[layer] = ", ".join(f"{b}" + (f" {w:.1f}" if layer in ("supply", "competitor") else "") for b, w in zip(g["neighbor"], g["weight"]))
        rows.append({"stock": t, **{k: parts.get(k, "") for k in ("industry", "corr", "supply", "competitor", "people")}})
    return pd.DataFrame(rows)


def tenk_stats() -> pd.DataFrame:
    from . import tenk
    if not tenk.done_path.exists():
        return pd.DataFrame()
    d = pd.read_csv(tenk.done_path)
    d["year"] = pd.to_datetime(d["filing_date"]).dt.year
    g = d.groupby("year").agg(filings=("accession", "size"), ok=("status", lambda s: int((s == "ok").sum())),
                              with_links=("links", lambda s: int((s > 0).sum())), links=("links", "sum"))
    return g.reset_index()


def top_supply_links(n: int = 15) -> pd.DataFrame:
    from . import store
    e = store.load_edges(["supply"])
    if e.empty:
        return pd.DataFrame()
    e = e.sort_values("known_from").groupby(["src", "dst", "relation"], as_index=False).agg(
        filings=("weight", "size"), weight=("weight", "mean"), last=("known_from", "max"), evidence=("evidence", "last"))
    e = e.sort_values(["filings", "weight"], ascending=False).head(n)
    e["evidence"] = e["evidence"].astype(str).str.slice(0, 140)
    e["last"] = pd.to_datetime(e["last"]).dt.date
    return e


def run(fetch: bool = False, budget_min: float = 150.0, save: bool = True, verbose: bool = True, start: str = "2019-01-01") -> Dict:
    from src.i_pipeline import holdout
    from src.i_pipeline.build import build_features, load_prices
    from src.l_nlp.bakeoff import _md
    from . import refresh as R, store
    notes = []
    if fetch:
        notes.append("refresh: " + R.refresh(tenk_budget_min=budget_min, verbose=verbose))
    prices = load_prices()
    feats = build_features(prices=prices, only=["price", "reddit", "news", "graph", "domain"], save=False, start=start, verbose=verbose)
    feats = holdout.clip_for_research(feats)
    cols = [c for c in feats.columns if c.startswith("graph.") or c.startswith("domain.")]
    tests = feature_tests(feats, cols)
    resid = own_move_removed(feats, cols)
    cov = coverage(feats, cols)
    last_month = (holdout.start() - pd.offsets.MonthBegin(1)).normalize()
    ex = examples(prices, last_month)
    summ = store.summary(as_of=last_month)
    tk, sup = tenk_stats(), top_supply_links()
    fam = families(tests)
    board = domain_board(feats)

    lab = feats.dropna(subset=["y_excess_5d"])
    period = f"{lab['date'].min().date()} to {lab['date'].max().date()}" if len(lab) else "no labelled days"
    bar = float(tests["pass_bar"].iloc[0]) if len(tests) else float("nan")
    passing = tests[tests.get("status") == "PASS"] if len(tests) and "status" in tests.columns else pd.DataFrame()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    md = [f"# Stock graph re-test, {now}\n",
          f"Universe: point-in-time S&P 500. Labelled sample (pre-holdout): {period}. Pass bar t >= {bar:.2f} "
          f"({len(tests)} input x horizon tests). {len(passing)} pass. Hype inputs only have 2026 data: small sample.\n",
          "## Which works better: closest neighbors or whole domains?\n",
          "One row per family (a graph layer or a domain level), over its inputs at 1/2/5 days. best_t: strongest whole-sample "
          "t; best_oos_t: strongest walk-forward t with the learned sign; passing: inputs that clear the bar.\n", _md(fam, 2),
          "## Domains now (sector, last labelled day before the holdout)\n",
          "ret_*: the sector's equal-weight return minus SPY, %. breadth: share of members beating SPY over 20 days. hype: average abnormal attention.\n",
          _md(board, 2)]
    md += [f"- {n}" for n in notes] + [""]
    md += ["## The graph (links valid on " + str(last_month.date()) + ")\n", _md(summ, 0),
           "## Share of member-days where the stock has neighbors\n", _md(cov, 0),
           "## Example neighborhoods\n", "corr: top co-movers of the last 126 days (correlation of market-adjusted returns). "
           "supply/competitor: named in either company's 10-K (weight grows with mentions). people: shared director or officer.\n",
           _md(ex), "## 10-K mining\n", _md(tk, 0), "### Most persistent supply-chain links\n", _md(sup, 2),
           "## Every graph input at 1 / 2 / 5 days vs SPY\n",
           "ic/t: daily rank IC, t from non-overlapping blocks (whole sample). spread: top minus bottom fifth, % per horizon. "
           "status/oos_*: monthly walk-forward (sign learned on the past only).\n", _md(tests),
           "## Neighbors' returns with the stock's own move removed (5 days)\n",
           "If these keep their t, the group carries information the stock's own price doesn't.\n", _md(resid)]
    report = "\n".join(md)
    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"report_{now}.md").write_text(report, encoding="utf-8")
        (out_dir / "latest.md").write_text(report, encoding="utf-8")
        if len(tests):
            tests.to_csv(out_dir / f"features_{now}.csv", index=False)
    return {"report": report, "tests": tests, "resid": resid, "coverage": cov, "examples": ex}
