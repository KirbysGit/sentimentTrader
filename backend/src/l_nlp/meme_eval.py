"""Meme language + crowd spread report: do meme intensity, meme direction and how fast talk spreads say anything
about the next 1, 2 or 5 trading days vs SPY?

Research only: everything runs on holdout.clip_for_research(feats), so nothing from the locked window
(2026-12-07 .. 2027-06-07) is looked at. The nightly ledger keeps scoring nlp_meme and crowd live.

Parts:
  1. inside the S&P 500 universe: for every crowd.* and nlp_meme.* feature (and the old reddit inputs as a
     yardstick), at horizons 1, 2 and 5 days:
        ic / t      whole-sample daily rank IC (no fitting) and t from non-overlapping blocks of the horizon
        spread      top-fifth minus bottom-fifth average excess return, % per horizon
        oos_ic / t  walk-forward (sign learned on earlier months only), status vs a pass bar that counts
                    every feature at every horizon (more horizons tried = higher bar)
  2. outside it: the discovery names (small caps the crowd found; their prices are already stored). Too few a
     day for a daily cross-section, so pooled: mean excess return when a feature is in its top vs bottom third.
  3. sanity checks with no prices: meme intensity by subreddit, which lexicon phrases fire most, how meme
     intensity relates to hype_rules' "is this BS" score on the same posts.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.i_pipeline import paths as P
from src.i_pipeline.evaluate import block_stats, daily_rank_ic, pass_bar, to_wide, walk_forward_eval
from .bakeoff import _md, spread

HORIZONS = (1, 2, 5)
REFERENCE = ["reddit.mentions_z20", "reddit.sentiment_w_5d", "reddit.sentiment_x_attention",
             "reddit.subreddit_breadth", "nlp_hype_rules.reddit_hype_5d", "nlp_hype_rules.reddit_hype_x_attention"]
out_dir = P.pipeline_dir / "meme_eval"
REDDIT_ERA = "2026-02-01"


def label_for(h: int) -> str:
    return f"y_excess_{h}d"


def horizon_table(feats: pd.DataFrame, features: List[str], h: int) -> pd.DataFrame:
    lab = label_for(h)
    if lab not in feats.columns:
        return pd.DataFrame()
    y = to_wide(feats, lab)
    rows = []
    for f in features:
        x = to_wide(feats, f).reindex(index=y.index, columns=y.columns)
        names = x.notna().sum(axis=1)
        ic = daily_rank_ic(x, y)
        st = block_stats(ic, h)
        rows.append({"feature": f, "horizon": h, "days": int(ic.notna().sum()),
                     "names_per_day": float(names[names > 0].median()) if (names > 0).any() else 0.0,
                     "ic": st["ic_mean"], "t": st["ic_t"], "blocks": st["n_blocks"], "spread_pct": spread(x, y)})
    return pd.DataFrame(rows)


def oos_status(feats: pd.DataFrame, features: List[str], h: int, n_tested: int) -> pd.DataFrame:
    feats_ok = [f for f in features if feats[f].notna().any()]
    if not feats_ok:
        return pd.DataFrame()
    first = max(pd.Timestamp(REDDIT_ERA), pd.to_datetime(feats.loc[feats[feats_ok].notna().any(axis=1), "date"]).min()
                + pd.DateOffset(months=2))
    res = walk_forward_eval(feats, features=feats_ok, first_test=str(first.date()), verbose=False,
                            label=label_for(h), horizon=h, n_tested=n_tested)
    s = res.status_now[["feature", "status", "oos_ic_all", "oos_t_all", "oos_blocks_all"]].copy()
    return s.rename(columns={"oos_ic_all": "oos_ic", "oos_t_all": "oos_t", "oos_blocks_all": "oos_blocks"}).assign(horizon=h)


# ---- outside the S&P 500: discovery names --------------------------------------------------------

def outside_universe(max_date: pd.Timestamp) -> pd.DataFrame:
    """Pooled check on discovery-sleeve tickers (prices in data/discovery/prices.csv)."""
    from src.i_pipeline.labels import excess_labels
    from src.i_pipeline import news as N
    from src.i_pipeline.sources.crowd import attach_slang, crowd_features
    from src.k_discovery import discovery as D
    from .texts import load_posts, post_tickers
    dp = D.load_prices()
    if dp.empty:
        return pd.DataFrame()
    spy = D._spy_prices()
    if spy.empty:
        return pd.DataFrame()
    spy = spy.copy()
    spy["date"] = pd.to_datetime(spy["date"]).dt.normalize()
    spy = spy.drop_duplicates("date").set_index("date").sort_index()
    cal = pd.DatetimeIndex(spy.index)
    cal = cal[cal < max_date]
    dp = D._adjust(dp)
    dp["date"] = pd.to_datetime(dp["date"]).dt.normalize()
    dp = dp[~dp["ticker"].isin(D.core_symbols())]
    op = dp.pivot_table(index="date", columns="ticker", values="open").reindex(cal)
    tickers = list(op.columns)
    posts = load_posts()
    if posts.empty or not tickers:
        return pd.DataFrame()
    pt = post_tickers(posts, backfill=False)
    pt = pt[pt["ticker"].isin(set(tickers))]
    r = posts.merge(pt, on="post_id", how="inner")
    if r.empty:
        return pd.DataFrame()
    r["decision_day"] = N.assign_days(r["created_at"], cal)["decision_day"].values
    r = r.dropna(subset=["decision_day"])
    w = crowd_features(attach_slang(r), cal, tickers, extras=True)
    if not w:
        return pd.DataFrame()
    spy_open = spy["open"].reindex(cal)     # already split/dividend adjusted by discovery._spy_prices
    rows = []
    for h in HORIZONS:
        y = excess_labels(op, spy_open, h)
        # only days where Reddit mentioned the stock in the last 5 days: that's when the crowd is "on" it.
        on = w["sarcasm_share_5d"].notna()
        for f in w:
            x = w[f].where(on)
            df = pd.DataFrame({"x": x.stack(), "y": y.reindex_like(x).stack()}).dropna()
            if len(df) < 30:
                rows.append({"feature": f"crowd.{f}", "horizon": h, "obs": len(df)})
                continue
            q = df["x"].rank(pct=True)
            top, bot = df.loc[q > 2 / 3, "y"], df.loc[q <= 1 / 3, "y"]
            rho = df["x"].rank().corr(df["y"].rank())
            # rough t: daily (top - bottom) gap on days with both, non-overlapping blocks of the horizon.
            g = df.assign(side=np.where(q > 2 / 3, 1, np.where(q <= 1 / 3, -1, 0)))
            day = g[g["side"] != 0].groupby([g.index.get_level_values(0)[g["side"] != 0], "side"])["y"].mean().unstack()
            gap = (day.get(1) - day.get(-1)).dropna() if day.shape[1] == 2 else pd.Series(dtype=float)
            st = block_stats(gap, h)
            rows.append({"feature": f"crowd.{f}", "horizon": h, "obs": len(df),
                         "tickers": int(df.index.get_level_values(1).nunique()), "spearman": rho,
                         "top_third_pct": 100 * top.mean(), "bottom_third_pct": 100 * bot.mean(),
                         "top_minus_bottom_pct": 100 * (top.mean() - bot.mean()), "gap_t": st["ic_t"],
                         "gap_days": int(len(gap))})
    return pd.DataFrame(rows)


# ---- sanity checks without prices ---------------------------------------------------------------

def sanity() -> Dict[str, pd.DataFrame]:
    from .slang import phrase_counts
    from .store import load_scores
    from .texts import load_posts
    from src.i_pipeline.sources.crowd import post_slang
    posts = load_posts()
    if posts.empty:
        return {}
    s = post_slang(posts)
    m = posts.join(s, on="text_id")
    by_sub = (m.groupby("subreddit")
              .agg(posts=("text_id", "count"), meme_intensity=("meme_intensity", "mean"),
                   any_meme=("meme_intensity", lambda v: float((v > 0.2).mean())),
                   sarcasm=("sarcasm", "mean"), dd=("dd", "mean"),
                   direction=("meme_direction", "mean"))
              .sort_values("meme_intensity", ascending=False).reset_index())
    sample = posts.sample(min(len(posts), 20000), random_state=0)["text"]
    pc = phrase_counts(sample)
    top = pd.DataFrame(pc.most_common(30), columns=["phrase", "hits_in_20k_posts"])
    out = {"by_subreddit": by_sub, "top_phrases": top}
    hr = load_scores("hype_rules")
    if len(hr):
        j = m.merge(hr[["text_id", "hype"]], on="text_id", how="inner").dropna(subset=["hype"])
        if len(j) > 100:
            j["meme_band"] = pd.cut(j["meme_intensity"], [-0.01, 0.2, 0.5, 0.8, 1.0], labels=["none", "some", "heavy", "wall"])
            out["meme_vs_bs"] = (j.groupby("meme_band", observed=True)
                                 .agg(posts=("hype", "size"), hype_rules_bs=("hype", "mean"), dd_share=("dd", "mean"))
                                 .reset_index())
            out["meme_vs_bs_corr"] = pd.DataFrame({"spearman_meme_vs_hype_rules": [j["meme_intensity"].corr(j["hype"], method="spearman")],
                                                   "posts": [len(j)]})
    return out


def examples(n: int = 8) -> str:
    from .texts import load_posts
    from src.i_pipeline.sources.crowd import post_slang
    posts = load_posts()
    if posts.empty:
        return ""
    m = posts.join(post_slang(posts), on="text_id")
    lines = []
    for label, part in (("most meme (popular posts)", m[m["meme_intensity"] > 0.8].nlargest(n, "engagement")),
                        ("meme + DD", m[(m["meme_intensity"] > 0.5) & (m["dd"] > 0)].nlargest(n, "engagement")),
                        ("sarcastic", m[m["sarcasm"] > 0].nlargest(n, "engagement"))):
        lines.append(f"\n**{label}**\n")
        for _, r in part.iterrows():
            t = str(r["text"])[:160].replace("\n", " / ").replace("|", "/")
            lines.append(f"- int {r['meme_intensity']:.2f} dir {r['meme_direction']:+.2f} r/{r['subreddit']}: {t}")
    return "\n".join(lines)


def run(feats: Optional[pd.DataFrame] = None, save: bool = True, verbose: bool = True) -> Dict:
    from src.i_pipeline import holdout
    from src.i_pipeline.build import build_features
    if feats is None:
        feats = build_features(only=["reddit", "crowd", "nlp_meme", "nlp_hype_rules"], save=False, verbose=verbose,
                               start="2025-10-01")
    feats = holdout.clip_for_research(feats)
    cols = [c for c in feats.columns if c.startswith("crowd.") or c.startswith("nlp_meme.")]
    cols = [c for c in cols if feats[c].notna().any()] + [c for c in REFERENCE if c in feats.columns]
    n_tested = len(cols) * len(HORIZONS)
    bar = pass_bar(n_tested)
    tables, oos = [], []
    for h in HORIZONS:
        t = horizon_table(feats, cols, h)
        if len(t):
            tables.append(t)
        try:
            o = oos_status(feats, cols, h, n_tested)
            if len(o):
                oos.append(o)
        except Exception as ex:
            if verbose:
                print(f"  walk-forward h={h} skipped: {type(ex).__name__}: {ex}")
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    if len(table) and oos:
        table = table.merge(pd.concat(oos, ignore_index=True), on=["feature", "horizon"], how="left")
    if len(table):
        table = table.sort_values("t", key=lambda s: -s.abs(), na_position="last").reset_index(drop=True)
    best = (table.assign(abs_t=table["t"].abs()).sort_values("abs_t", ascending=False)
            .groupby("horizon").head(3)[["horizon", "feature", "ic", "t", "spread_pct"]].sort_values(["horizon"])
            if len(table) else pd.DataFrame())
    lab = feats.dropna(subset=["y_excess_5d"])
    period = f"{lab['date'].min().date()} to {lab['date'].max().date()}" if len(lab) else "no labelled days"
    try:
        outside = outside_universe(holdout.label_cutoff())
    except Exception as ex:
        outside = pd.DataFrame()
        if verbose:
            print(f"  outside-universe check skipped: {type(ex).__name__}: {ex}")
    try:
        san = sanity()
    except Exception as ex:
        san = {}
        if verbose:
            print(f"  sanity checks skipped: {type(ex).__name__}: {ex}")

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    md = [f"# Meme language + crowd spread, {now}\n",
          f"Pre-holdout sample: {period}. {len(cols)} features x {len(HORIZONS)} horizons = {n_tested} tests, so the "
          f"pass bar is t >= {bar:.2f}. Small sample: leads to watch, not verdicts.\n",
          "## Best three per horizon (by |t|)\n", _md(best),
          "## Every feature, every horizon\n",
          "ic/t: whole-sample daily rank IC vs the excess return over the horizon (no fitting), t from "
          "non-overlapping blocks. spread: top-fifth minus bottom-fifth, % per horizon. oos_*: walk-forward.\n",
          _md(table),
          "## Outside the S&P 500: discovery names (pooled, small)\n",
          "Mean excess return over the horizon when the feature is in its top vs bottom third, days the crowd was "
          "talking about the stock only. gap_t: t of the daily top-minus-bottom gap (non-overlapping blocks). "
          "These names are discovery candidates, i.e. already picked for rising attention: a biased sample.\n", _md(outside)]
    for k, title in (("by_subreddit", "Meme language by subreddit"), ("meme_vs_bs", "Meme intensity vs hype_rules 'BS' score"),
                     ("meme_vs_bs_corr", "Correlation"), ("top_phrases", "Most frequent lexicon hits (20k-post sample)")):
        if k in san:
            md += [f"## {title}\n", _md(san[k], 2)]
    report = "\n".join(md)
    full = report
    try:
        full += "\n## Examples (private)\n" + examples()
    except Exception:
        pass
    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        if len(table):
            table.to_csv(out_dir / f"features_{now}.csv", index=False)
        (out_dir / f"report_{now}.md").write_text(full, encoding="utf-8")
        (out_dir / "latest.md").write_text(full, encoding="utf-8")
    return {"table": table, "outside": outside, "sanity": san, "report": report, "full_report": full, "bar": bar}
