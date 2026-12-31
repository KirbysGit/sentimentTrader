"""The 20-day crowd target (research only): one goal every input is graded and combined toward.

Pre-registered in docs/TARGET_20D_PREREG.md (2026-12-15). Nothing here changes the live system: the nightly status,
ledger, picks and the locked holdout's decision rule still use the 5-day label until Colin confirms the switch.

Three parts, all on tradable small caps (where crowd effects live) and all before the locked holdout:

  1. Point-in-time check of the viral-peak lead. `crowd.top_post_5d` uses the HIGHEST engagement ever stored for a
     post (posts_all.csv keeps the max of every refresh), so a post that blew up two days later counts as viral on the
     day it was posted. Here engagement is the FIRST observation of each post instead: the raw file of the run that
     first collected it (data/raw/reddit/YYYY/MM/DD/reddit_posts_<UTC run id>.csv). That is what was visible at the
     latest by that run, so it can only understate popularity, never borrow it from the future. A count first seen
     after the entry open, or never stored, is unknown (the post still counts for mentions and spread). Arctic Shift
     archive copies keep no capture time, so they are only used in a sensitivity row, never in the families.
     Every engagement-weighted heat member is recomputed this way (top post, viral meme, meme x accel, meme hype).
  2. The label: 20 trading days from the next open, minus the size benchmark (IWM for small caps; SPY for S&P 500
     names when the core universe is added). Labels whose exit falls inside the holdout are blanked here.
  3. Family scores: a few fixed, equal-weighted groups of existing features with directions written down before the
     run (FAMILIES). Each family, and one combined score, faces the pass bar for len(FAMILIES) + 1 tests; members are
     shown for diagnosis only. t-stats use non-overlapping 20-day blocks, so a year has only ~12 of them: small sample.
"""
from __future__ import annotations

import re
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import paths

HORIZON = 20
LABEL = f"y_excess_{HORIZON}d"
EVENT_HORIZONS = (2, 5, 20, 60)
COMMENT_WEIGHT = 3.0           # same weight as the live engagement number (src/utils/config.py comment_weight)
ENTRY_CUTOFF_UTC_HOUR = 14     # an observation counts for decision day D only if made before ~9-10 AM ET on D+1
out_dir = paths.pipeline_dir / "target20"

# Pre-registered 2026-12-15 (docs/TARGET_20D_PREREG.md). member sign: +1 means "more of this = more of the family".
# family direction: the expected sign of the family score vs the 20-day label; 0 = not set in advance (two-sided).
# Amended 2026-12-16 (Colin): spread joins heat as a fade, and heat is a top-10% FLAG ("style": "flag"): for each member,
# 1 when the stock is in the top 10% of that day's names with a positive value, else 0; the family is the share of its
# members that flag. The pre-holdout run behind this change is therefore in-sample for heat; only the holdout tests it.
FAMILIES: Dict[str, Dict] = {
    "heat": {"direction": -1, "style": "flag", "why": "viral peaks, loud meme talk and fast spread mark a top that fades",
             "members": {"crowd.top_post_5d": 1, "crowd.viral_meme_5d": 1, "crowd.meme_x_accel": 1,
                         "nlp_meme.reddit_hype_5d": 1, "crowd.new_subs_3d": 1, "crowd.sub_breadth_3d": 1}},
    "attention": {"direction": 0, "why": "plain attention level; direction not set in advance",
                  "members": {"reddit.mentions_z20": 1, "reddit.mention_share": 1, "crowd.posts_accel": 1,
                              "price.volume_z20": 1}},
    "news_reaction": {"direction": 1, "why": "news the market shrugged at is under-priced",
                      "members": {"reaction.news_shrug_5d": 1, "reaction.volume_shrug": 1}},
    "price_context": {"direction": 1, "why": "control: 12-1 momentum up, last month's move reverses",
                      "members": {"price.mom_12_1": 1, "price.ret_20d": -1}},
}
COMBINED = "combined"   # mean of the families with a set direction (each rank-z scored), each times its direction
FLAG_PCT = 0.90         # top 10%, the same cut as the viral_top lead
FLAG_MIN_NAMES = 20


# ---- 1. first-seen (point-in-time) engagement -------------------------------------------------------------------

_RUN = re.compile(r"reddit_posts_(\d{8})_(\d{6})\.csv$")
_ARCHIVE = re.compile(r"reddit_posts_archive_(\d{8})\.csv$")


def first_seen_engagement(raw_dir: Optional[Path] = None) -> pd.DataFrame:
    """post_id, obs_utc, engagement, via: each post's earliest stored observation.
    Live runs are stamped with their UTC run id; archive copies with the post's own time (captured shortly after)."""
    from src.utils.path_config import raw_reddit_dir
    raw_dir = Path(raw_dir or raw_reddit_dir)
    parts = []
    for f in sorted(raw_dir.rglob("reddit_posts_*.csv")):
        m, a = _RUN.search(f.name), _ARCHIVE.search(f.name)
        if not (m or a):
            continue
        try:
            d = pd.read_csv(f, usecols=lambda c: c in ("id", "created_at", "score", "num_comments"), dtype={"id": str})
        except Exception:
            continue
        if d.empty or "id" not in d.columns:
            continue
        score = pd.to_numeric(d.get("score", 0), errors="coerce").fillna(0)
        com = pd.to_numeric(d.get("num_comments", 0), errors="coerce").fillna(0)
        if m:
            obs = pd.Series(pd.Timestamp(datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S"), tz="UTC"), index=d.index)
            via = "live"
        else:
            obs = pd.to_datetime(d.get("created_at"), utc=True, errors="coerce", format="mixed")
            via = "archive"
        parts.append(pd.DataFrame({"post_id": d["id"].astype(str), "obs_utc": obs,
                                   "engagement": (score + COMMENT_WEIGHT * com).clip(lower=0), "via": via}))
    if not parts:
        return pd.DataFrame(columns=["post_id", "obs_utc", "engagement", "via"])
    o = pd.concat(parts, ignore_index=True).dropna(subset=["obs_utc"])
    # a live observation (with a real capture time) wins over an archive copy, whose capture time isn't stored.
    o["_arch"] = (o["via"] == "archive").astype(int)
    o = o.sort_values(["post_id", "_arch", "obs_utc"]).drop_duplicates("post_id", keep="first")
    return o.drop(columns="_arch").reset_index(drop=True)


def entry_deadline(decision_day: pd.Series, cal: pd.DatetimeIndex) -> pd.Series:
    """UTC time (naive) of the next trading day's open (approx.: ENTRY_CUTOFF_UTC_HOUR) after each decision day."""
    pos = cal.searchsorted(pd.DatetimeIndex(decision_day), side="right")
    nxt = pd.Series(pd.NaT, index=decision_day.index, dtype="datetime64[ns]")
    ok = pos < len(cal)
    nxt[ok] = cal[pos[ok]]
    return nxt + pd.Timedelta(hours=ENTRY_CUTOFF_UTC_HOUR)   # naive, in UTC


def pit_posts(reddit: pd.DataFrame, first: pd.DataFrame, cal: pd.DatetimeIndex, archive: bool = False) -> (pd.DataFrame, Dict):
    """The (post, ticker) frame with engagement swapped for the first observation. Every post is kept (counts and
    spread need them); engagement is NaN (unknown, skipped by sums, max and weights) when the post has no stored
    observation, when that observation came after the entry open, or when it is an archive copy and archive=False:
    the archive keeps no capture time, so whether its count was visible before the decision can't be shown."""
    r = reddit.drop(columns=["engagement"]).merge(first[["post_id", "obs_utc", "engagement", "via"]], on="post_id", how="left")
    no_obs = r["engagement"].isna()
    is_arch = (r["via"] == "archive").fillna(False)
    obs = pd.to_datetime(r["obs_utc"], utc=True).dt.tz_convert(None)
    late = ((obs > entry_deadline(pd.to_datetime(r["decision_day"]), cal)) & ~is_arch).fillna(False)
    unknown = no_obs | late | (is_arch if not archive else False)
    r.loc[unknown.to_numpy(), "engagement"] = np.nan
    known = ~unknown
    lag_h = (obs[known & ~is_arch] - pd.to_datetime(r.loc[known & ~is_arch, "created_at"], utc=True).dt.tz_convert(None)).dt.total_seconds() / 3600
    info = {"post_rows": int(len(r)), "no_observation": int(no_obs.sum()), "observed_after_entry": int(late.sum()),
            "archive_rows": int(is_arch.sum()), "archive_used": bool(archive), "engagement_known": int(known.sum()),
            "median_hours_to_first_obs": float(lag_h.median()) if len(lag_h) else float("nan")}
    return r.drop(columns=["obs_utc", "via"]), info


def max_vs_first(reddit: pd.DataFrame, first: pd.DataFrame) -> Dict:
    """How much the stored (max-ever) engagement exceeds the first observation, per post."""
    m = reddit.drop_duplicates("post_id")[["post_id", "engagement"]].merge(
        first[["post_id", "engagement"]].rename(columns={"engagement": "first"}), on="post_id")
    if m.empty:
        return {}
    ratio = (m["engagement"] + 1) / (m["first"] + 1)
    top_max = m["engagement"] >= m["engagement"].quantile(0.9)
    top_first = m["first"] >= m["first"].quantile(0.9)
    return {"posts": len(m), "median_ratio_max_over_first": float(ratio.median()),
            "share_grew_10x": float((ratio >= 10).mean()),
            "top10pct_overlap": float((top_max & top_first).sum() / max(top_max.sum(), 1))}


# ---- 2. the label ----------------------------------------------------------------------------------------------

def size_excess(open_: pd.DataFrame, bench_open: pd.Series, horizon: int = HORIZON) -> pd.DataFrame:
    """Return from the next open to the open `horizon` days later, minus the benchmark; blank when the exit is on or
    after the holdout start (research must never see the window)."""
    from . import holdout
    from .labels import excess_labels
    y = excess_labels(open_, bench_open, horizon)
    idx = open_.index
    exit_day = pd.Series(idx, index=idx).shift(-(1 + horizon))
    bad = exit_day.isna() | (exit_day >= holdout.start())
    y.loc[bad.values] = np.nan
    return y


# ---- 3. family scores ------------------------------------------------------------------------------------------

def _rank_z(w: pd.DataFrame) -> pd.DataFrame:
    r = w.rank(axis=1, pct=True)
    return r.sub(r.mean(axis=1), axis=0).div(r.std(axis=1).replace(0, np.nan), axis=0)


def _flag(w: pd.DataFrame) -> pd.DataFrame:
    """1.0 in the top (1 - FLAG_PCT) of the day's names with a positive value, 0.0 otherwise; NaN where missing."""
    x = w.where(w > 0)
    r = x.rank(axis=1, pct=True)
    n = x.notna().sum(axis=1)
    f = ((r >= FLAG_PCT) & n.ge(FLAG_MIN_NAMES).to_numpy()[:, None]).astype(float)
    return f.where(w.notna())


def family_scores(feats: pd.DataFrame, families: Dict[str, Dict] = FAMILIES) -> Dict[str, pd.DataFrame]:
    """{family: wide frame}: equal-weighted mean of the members' daily rank z-scores (member signs applied), over the
    members that have a value for that stock that day. Plus COMBINED from the families with a set direction."""
    from .evaluate import to_wide
    out = {}
    for fam, spec in families.items():
        conv = _flag if spec.get("style") == "flag" else _rank_z
        zs = [conv(s * to_wide(feats, f)) for f, s in spec["members"].items() if f in feats.columns and feats[f].notna().any()]
        if not zs:
            continue
        stack = np.stack([z.reindex_like(zs[0]).to_numpy() for z in zs])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # a stock with no member that day stays NaN
            mean = np.nanmean(stack, axis=0)
        out[fam] = pd.DataFrame(mean, index=zs[0].index, columns=zs[0].columns)
    directed = [(out[f], families[f]["direction"]) for f in out if families[f]["direction"] != 0]
    if directed:
        directed = [(_rank_z(w), d) for w, d in directed]   # flag shares and z-means on one scale
        base = directed[0][0]
        acc = sum(d * w.reindex_like(base).fillna(0.0) for w, d in directed)
        have = sum(w.reindex_like(base).notna().astype(int) for w, _ in directed)
        out[COMBINED] = acc.where(have > 0) / len(directed)
    return out


def grade(scores: Dict[str, pd.DataFrame], y: pd.DataFrame, families: Dict[str, Dict] = FAMILIES) -> pd.DataFrame:
    """Each family (and the combined score) vs the 20-day label: daily rank IC, t over non-overlapping 20-day blocks,
    top-minus-bottom fifth spread, and whether it went the pre-registered way and cleared the bar."""
    from src.l_nlp.bakeoff import spread
    from .evaluate import block_stats, daily_rank_ic, pass_bar
    bar = pass_bar(len(scores))
    rows = []
    for name, x in scores.items():
        x = x.reindex(index=y.index, columns=y.columns)
        ic = daily_rank_ic(x, y)
        st = block_stats(ic, HORIZON)
        d = 1 if name == COMBINED else families[name]["direction"]
        t = st["ic_t"]
        ok = (t * d >= bar) if d != 0 else (abs(t) >= bar if t == t else False)
        rows.append({"score": name, "expected": {1: "+", -1: "-", 0: "either"}[d], "ic": st["ic_mean"], "t": t,
                     "blocks": st["n_blocks"], "days": int(ic.notna().sum()), "spread_pct": spread(x, y),
                     "pass_bar": bar, "verdict": "PASS" if ok else ("wrong way" if d and t == t and t * d < 0 else "not yet")})
    return pd.DataFrame(rows)


def member_table(feats: pd.DataFrame, y: pd.DataFrame, families: Dict[str, Dict] = FAMILIES) -> pd.DataFrame:
    """Diagnostics only (members never face the bar on their own)."""
    from .evaluate import block_stats, daily_rank_ic, to_wide
    rows = []
    for fam, spec in families.items():
        for f, s in spec["members"].items():
            if f not in feats.columns or not feats[f].notna().any():
                rows.append({"family": fam, "member": f, "sign": s, "ic": np.nan, "t": np.nan, "note": "no data"})
                continue
            x = s * to_wide(feats, f).reindex(index=y.index, columns=y.columns)
            st = block_stats(daily_rank_ic(x, y), HORIZON)
            rows.append({"family": fam, "member": f, "sign": s, "ic": st["ic_mean"], "t": st["ic_t"], "note": ""})
    return pd.DataFrame(rows)


# ---- the run -----------------------------------------------------------------------------------------------------

def _reddit_frame(feats: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """(post, ticker) rows for the small-cap names in feats, mapped to decision days (same rules as the nlp/crowd inputs)."""
    from . import news as N
    from .universe import REDDIT_ALIASES, REDDIT_AMBIGUOUS
    from src.l_nlp.texts import load_posts, post_tickers
    from .sources.crowd import attach_slang
    posts = load_posts()
    if posts.empty:
        return posts
    pt = post_tickers(posts, backfill=False)
    pt["ticker"] = pt["ticker"].replace(REDDIT_ALIASES)
    pt = pt[pt["ticker"].isin(set(feats["ticker"])) & ~pt["ticker"].isin(REDDIT_AMBIGUOUS)]
    r = posts.merge(pt, on="post_id", how="inner")
    if r.empty:
        return r
    r["decision_day"] = N.assign_days(r["created_at"], dates)["decision_day"].values
    return attach_slang(r.dropna(subset=["decision_day"]))


# only the features that read engagement are swapped; counts and spread keep every post (a post with no stored
# observation still happened, we just don't know how popular it was at the time).
ENGAGEMENT_FEATURES = ("top_post_5d", "viral_meme_5d", "meme_x_accel")
# nlp_meme.reddit_hype_5d is the engagement-weighted 5-day meme intensity (crowd_features extras=True gives the same
# number as meme_intensity_5d), so it is swapped too.
EXTRA_SWAPS = {"meme_intensity_5d": "nlp_meme.reddit_hype_5d"}


def _swap_crowd(feats: pd.DataFrame, crowd: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Engagement features replaced by the point-in-time ones. A feature missing from `crowd` (no point-in-time data)
    becomes NaN, never the stored max-ever value."""
    out = feats.copy()
    d = pd.to_datetime(out["date"])
    cols = {f"crowd.{k}": k for k in ENGAGEMENT_FEATURES}
    cols.update({v: k for k, v in EXTRA_SWAPS.items()})
    for col, k in cols.items():
        if col not in out.columns:
            continue
        w = crowd.get(k)
        if w is None:
            out[col] = np.nan
            continue
        ri = w.index.get_indexer(pd.DatetimeIndex(d))
        ci = w.columns.get_indexer(out["ticker"])
        arr = w.to_numpy(dtype=float)
        ok = (ri >= 0) & (ci >= 0)
        vals = np.full(len(out), np.nan)
        vals[ok] = arr[ri[ok], ci[ok]]
        out[col] = vals
    return out


def _viral_events(feats: pd.DataFrame, dates, last_real) -> pd.DataFrame:
    from .smallcap_eval import drop_unenterable, lead_events
    ev = lead_events(feats, None, dates)
    ev = ev[ev["group"] == "viral_top"]
    return drop_unenterable(ev, last_real) if last_real is not None else ev


def run(save: bool = True, verbose: bool = True, fetch: bool = True) -> Dict:
    from . import smallcap_eval as SE
    from .event_study import study
    from .sources.crowd import crowd_features
    from src.l_nlp.bakeoff import _md
    from . import holdout

    base = SE.run(fetch=fetch, save=False, verbose=verbose)
    if "feats" not in base:
        return {"report": base.get("report", "small-cap data missing")}
    feats, op, spy, iwm = base["feats"], base["open"], base["spy"], base["iwm"]
    last_real = base.get("last_real")
    dates = pd.DatetimeIndex(op.index)
    notes = []

    # 1. viral peak, stored (max-ever) vs first-seen engagement
    reddit = _reddit_frame(feats, dates)
    first = first_seen_engagement()
    growth = max_vs_first(reddit, first) if len(reddit) else {}
    fdates = pd.DatetimeIndex(sorted(pd.to_datetime(feats["date"]).unique()))
    tickers = sorted(feats["ticker"].unique())

    def pit_feats(archive: bool):
        if not len(reddit):
            return _swap_crowd(feats, {}), {}
        p, inf = pit_posts(reddit, first, dates, archive=archive)
        if not p["engagement"].notna().any():
            notes.append(f"no point-in-time engagement passed the timing check (archive={archive}): engagement features left blank")
            return _swap_crowd(feats, {}), inf
        return _swap_crowd(feats, crowd_features(p, fdates, tickers, extras=True)), inf

    feats_pit, info = pit_feats(archive=False)          # strict: live runs only (the families use this)
    feats_arch, info_arch = pit_feats(archive=True)     # sensitivity: archive copies assumed captured before entry
    ev_rows = []
    for label, fr in (("stored (max ever)", feats), ("first seen, live runs only", feats_pit),
                      ("first seen, archive assumed early", feats_arch)):
        ev = _viral_events(fr, dates, last_real)
        hs = holdout.start()
        o = op[op.index < hs]
        for bench, b in (("SPY", spy), ("IWM", iwm)):
            if b is None or not len(ev):
                continue
            r = study(ev, o, b[b.index < hs], horizons=EVENT_HORIZONS)
            r = r[r["period"] == "all"]
            for x in r.to_dict("records"):
                ev_rows.append({"engagement": label, "benchmark": bench, "horizon_days": x["horizon_days"],
                                "n": x.get("n"), "mean_%": x.get("mean_%"), "t": x.get("t")})
    viral = pd.DataFrame(ev_rows)

    # 2 + 3. label and families (point-in-time crowd features)
    tradable = feats_pit[feats_pit["tradable"].astype(bool)] if "tradable" in feats_pit.columns else feats_pit
    bench = iwm if iwm is not None and iwm.notna().any() else spy
    if bench is iwm:
        notes.append("benchmark: IWM (small caps)")
    else:
        notes.append("IWM missing: benchmark fell back to SPY")
    y_all = size_excess(op, bench)
    from .evaluate import to_wide
    keep = to_wide(tradable.assign(_one=1.0), "_one").notna()
    y = y_all.reindex(index=keep.index, columns=keep.columns).where(keep)
    # a delisted name's last real day can't be entered (the next "open" is a held last close): same rule as smallcap_eval.
    if last_real is not None and len(last_real):
        for t, lim in last_real.items():
            if t in y.columns:
                y.loc[y.index >= pd.Timestamp(lim), t] = np.nan
    holdout.assert_research_safe(y, "target20")
    scores = family_scores(tradable)
    fam = grade(scores, y)
    mem = member_table(tradable, y)
    lab_days = y.dropna(how="all").index
    period = f"{lab_days.min().date()} to {lab_days.max().date()}" if len(lab_days) else "no labelled days"

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    passing = fam[fam["verdict"] == "PASS"] if len(fam) else fam
    md = [f"# 20-day crowd target, research run {now}\n",
          "Pre-registered in docs/TARGET_20D_PREREG.md. Tradable small caps, decisions before the locked holdout, "
          f"labels: 20 trading days from the next open minus IWM, exits before {holdout.start().date()}. "
          f"Labelled days: {period}. Small sample: about one independent 20-day block a month.\n"]
    md += [f"- {n}" for n in notes] + [""]
    md += ["## 1. Viral peak with point-in-time engagement\n",
           "The live lead uses the highest engagement ever stored for a post. 'first seen' uses the first observation "
           "of the run that first collected it; a count first seen after the entry open, or with no stored observation, is "
           "unknown (left out of engagement features, post still counted). Archive copies keep no capture time, so they "
           "are used only in the sensitivity row. The families use the strict version.\n",
           _md(pd.DataFrame([{"version": "live runs only", **info, **growth}, {"version": "archive assumed early", **info_arch}]), 2) if (info or growth) else "No post data.\n",
           _md(viral, 2) if len(viral) else "No viral-peak events.\n",
           "## 2. Family scores vs the 20-day target\n",
           f"Pass bar t >= {fam['pass_bar'].iloc[0]:.2f} ({len(fam)} tests: {len(fam) - 1} families + combined). "
           f"{len(passing)} pass. Heat (flag, incl. spread) and combined were amended on 2026-12-16 after the first "
           "pre-holdout run, so on this sample they are in-sample; only the holdout tests them fairly.\n" if len(fam) else "No family scores.\n",
           _md(fam, 3) if len(fam) else "",
           "## Members (diagnostics only, never tested on their own)\n", _md(mem, 3) if len(mem) else ""]
    report = "\n".join(md)
    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"report_{now}.md").write_text(report, encoding="utf-8")
        (out_dir / "latest.md").write_text(report, encoding="utf-8")
        for name, df in (("viral_pit", viral), ("families", fam), ("members", mem)):
            if len(df):
                df.to_csv(out_dir / f"{name}_{now}.csv", index=False)
    return {"report": report, "viral": viral, "families": fam, "members": mem, "pit_info": info, "growth": growth, "y": y,
            "feats_pit": tradable, "benchmark": "IWM" if bench is iwm else "SPY"}
