"""The bake-off report: which judge's numbers actually say something about the next 5 days vs SPY?

Research only, so it runs on holdout.clip_for_research(feats): nothing from the locked window
(2026-12-07 .. 2027-06-07) is ever looked at here. The live ledger keeps scoring every judge nightly anyway.

For each judge feature (and the existing Reddit/news inputs as a yardstick):
  ic / t        daily rank IC vs the 5-day excess return over the whole pre-holdout sample, t from
                non-overlapping weeks. Descriptive: no sign was fitted, so it is honest but small-sample.
  oos_ic / t    walk-forward: sign learned on earlier months only, applied to the next month.
  spread        top-fifth minus bottom-fifth average 5-day excess return (% per week).
  names/day     how many stocks the judge had an opinion on, on a typical day.
Plus sanity checks that need no prices at all:
  agreement     how often the judges agree with each other on the same texts (tone and hype correlations)
  hype by sub   mean hype per subreddit: a judge that can't tell r/wallstreetbets from r/SecurityAnalysis
                is not detecting BS
  examples      the texts each judge found most hype / most substantive (kept in the private report only)
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.i_pipeline import paths as P
from src.i_pipeline.evaluate import LABEL, block_stats, daily_rank_ic, to_wide, walk_forward_eval
from . import judges as J
from .store import load_scores

REFERENCE = ["reddit.sentiment_w_5d", "reddit.sentiment_x_attention", "reddit.mentions_z20",
             "news.pred_reaction_5d", "news.surprise_5d", "news.count_z20"]
out_dir = P.pipeline_dir / "nlp_bakeoff"


def spread(x: pd.DataFrame, y: pd.DataFrame, q: float = 0.2, min_names: int = 10) -> float:
    m = x.notna() & y.notna()
    r = x.where(m).rank(axis=1, pct=True)
    ok = m.sum(axis=1) >= min_names
    top = y.where(r >= 1 - q).mean(axis=1)[ok]
    bot = y.where(r <= q).mean(axis=1)[ok]
    d = (top - bot).dropna()
    return float(d.mean() * 100) if len(d) else np.nan


def feature_table(feats: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    y = to_wide(feats, LABEL)
    rows = []
    for f in features:
        if f not in feats.columns:
            continue
        x = to_wide(feats, f).reindex(index=y.index, columns=y.columns)
        names = x.notna().sum(axis=1)
        ic = daily_rank_ic(x, y)
        st = block_stats(ic)
        rows.append({"feature": f, "judge": f.split(".")[0].replace("nlp_", "") if f.startswith("nlp_") else "(existing)",
                     "days": int(ic.notna().sum()), "names_per_day": float(names[names > 0].median()) if (names > 0).any() else 0.0,
                     "ic": st["ic_mean"], "t": st["ic_t"], "weeks": st["n_blocks"], "spread_pct_5d": spread(x, y)})
    return pd.DataFrame(rows)


def oos_table(feats: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    features = [f for f in features if f in feats.columns and feats[f].notna().any()]
    if not features:
        return pd.DataFrame()
    first = pd.to_datetime(feats.loc[feats[features].notna().any(axis=1), "date"]).min() + pd.DateOffset(months=2)
    res = walk_forward_eval(feats, features=features, first_test=str(first.date()), verbose=False)
    s = res.status_now[["feature", "status", "oos_ic_all", "oos_t_all", "oos_blocks_all"]]
    return s.rename(columns={"oos_ic_all": "oos_ic", "oos_t_all": "oos_t", "oos_blocks_all": "oos_weeks"})


def agreement(judges: List[str]) -> Dict[str, pd.DataFrame]:
    out = {}
    for ax in ("tone", "hype"):
        cols = {}
        for j in judges:
            s = load_scores(j)
            if len(s) and s[ax].notna().any():
                cols[j] = s.set_index("text_id")[ax]
        if len(cols) >= 2:
            df = pd.DataFrame(cols)
            out[ax] = df.corr(method="spearman", min_periods=50).round(2)
            out[ax + "_n"] = df.notna().sum()
    return out


def hype_by_subreddit(judges: List[str]) -> pd.DataFrame:
    from .texts import load_posts
    posts = load_posts()[["text_id", "subreddit"]]
    cols = {}
    for j in judges:
        s = load_scores(j)
        if len(s) and s["hype"].notna().any():
            m = posts.merge(s[["text_id", "hype"]], on="text_id")
            cols[j] = m.groupby("subreddit")["hype"].mean()
    news = {j: load_scores(j).query("kind == 'news'")["hype"].mean() for j in cols}
    df = pd.DataFrame(cols)
    if len(df):
        df.loc["(news headlines)"] = pd.Series(news)
    return df.round(2)


def examples(judges: List[str], n: int = 5) -> str:
    from .texts import all_texts
    texts = all_texts().set_index("text_id")["text"]
    lines = []
    for j in judges:
        s = load_scores(j)
        for ax, hi, lo in (("hype", "most hype", "most substance"), ("tone", "most bullish", "most bearish")):
            if not len(s) or not s[ax].notna().any():
                continue
            v = s.dropna(subset=[ax]).query("kind == 'reddit'").sort_values(ax)
            for label, part in ((hi, v.tail(n)[::-1]), (lo, v.head(n))):
                lines.append(f"\n**{j}: {label} (Reddit)**\n")
                for _, r in part.iterrows():
                    t = str(texts.get(r["text_id"], ""))[:160].replace("\n", " / ").replace("|", "/")
                    lines.append(f"- {r[ax]:+.2f}  {t}")
    return "\n".join(lines)


def _md(df: pd.DataFrame, floatfmt: int = 3) -> str:
    if df is None or df.empty:
        return "(nothing yet)\n"
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if v != v else f"{v:.{floatfmt}f}")
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "---|" * len(d.columns)
    body = ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep] + body) + "\n"


def run(feats: Optional[pd.DataFrame] = None, judges: Optional[List[str]] = None, save: bool = True,
        verbose: bool = True) -> Dict:
    from src.i_pipeline import holdout
    from src.i_pipeline.build import build_features
    judges = judges or J.default_judges()
    judges = [j for j in judges if not load_scores(j).empty]
    if feats is None:
        import os
        only = ["reddit", "news"] + [f"nlp_{j}" for j in judges]
        # an explicit --judges list (benched judges included) decides which judge sources are built here.
        prev = os.environ.get("RTSA_NLP_JUDGES")
        os.environ["RTSA_NLP_JUDGES"] = ",".join(judges)
        try:
            feats = build_features(only=only, save=False, verbose=verbose, start="2025-10-01")
        finally:
            if prev is None:
                os.environ.pop("RTSA_NLP_JUDGES", None)
            else:
                os.environ["RTSA_NLP_JUDGES"] = prev
    feats = holdout.clip_for_research(feats)
    nlp_cols = [c for c in feats.columns if c.startswith("nlp_")]
    table = feature_table(feats, nlp_cols + REFERENCE)
    try:
        oos = oos_table(feats, nlp_cols + REFERENCE)
        if len(oos):
            table = table.merge(oos, on="feature", how="left")
    except Exception as ex:
        if verbose:
            print(f"  walk-forward skipped: {type(ex).__name__}: {ex}")
    table = table.sort_values("t", key=lambda s: -s.abs(), na_position="last").reset_index(drop=True)

    # one line per judge: its best feature and how many of its features clear |t| >= 2 (before any multiple-testing bar).
    per_judge = (table[table["judge"] != "(existing)"].groupby("judge")
                 .agg(features=("feature", "count"), best_abs_t=("t", lambda s: s.abs().max()),
                      n_abs_t_over_2=("t", lambda s: int((s.abs() >= 2).sum())),
                      texts_scored=("judge", lambda s: len(load_scores(s.iloc[0])) if len(s) else 0))
                 .sort_values("best_abs_t", ascending=False).reset_index())
    agree = agreement(judges)
    subs = hype_by_subreddit(judges)
    lab = feats.dropna(subset=[LABEL])
    period = f"{lab['date'].min().date()} to {lab['date'].max().date()}" if len(lab) else "no labelled days"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    md = [f"# NLP bake-off, {now}\n",
          f"Pre-holdout sample: {period}. Small sample: treat every number as a lead to keep watching, not a verdict. "
          "The live ledger keeps scoring each judge every night.\n",
          "## Judges\n", _md(per_judge, 2),
          "## Every feature (sorted by |t|)\n",
          "ic/t: whole-sample rank IC vs 5-day excess return (no fitting). oos_*: walk-forward, sign from earlier months only. "
          "spread: top-fifth minus bottom-fifth, % per 5 days.\n",
          _md(table), "## Do the judges agree? (Spearman, same texts)\n"]
    for ax in ("tone", "hype"):
        if ax in agree:
            md += [f"**{ax}**\n", _md(agree[ax].reset_index().rename(columns={"index": "judge"}), 2)]
    md += ["## Hype by subreddit (does it tell r/wallstreetbets from r/SecurityAnalysis?)\n",
           _md(subs.reset_index().rename(columns={"index": "subreddit"}), 2)]
    report = "\n".join(md)
    full = report + "\n## Examples\n" + examples(judges)
    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_dir / f"features_{now}.csv", index=False)
        per_judge.to_csv(out_dir / f"judges_{now}.csv", index=False)
        (out_dir / f"report_{now}.md").write_text(full, encoding="utf-8")
        (out_dir / "latest.md").write_text(full, encoding="utf-8")
    return {"table": table, "per_judge": per_judge, "agreement": agree, "subreddits": subs, "report": report,
            "full_report": full}
