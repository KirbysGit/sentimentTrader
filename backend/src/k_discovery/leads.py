"""Leads watchlist: the four "near-miss" inputs combined into one nightly small-cap shortlist, each pick with a
confidence, traded in the paper book's discovery sleeve, and every lead re-weighted by its own live record.

None of these passed the multiple-testing bar on its own (see docs/ARCHITECTURE.md). They are leads: the point
of trading them small is to learn from real picks, and to let the record shrink a lead that keeps losing.

The leads (all known by the 6 PM run on day D; entry at D+1's open like every other signal):

    insider_cluster  2+ different insiders bought the stock on the open market within ~2 months (42 trading
                     days), the 2nd filing in the last FRESH_DAYS trading days. Research: +1.23% vs SPY at 60
                     days, t 1.7 (S&P 500 + others, 2017-2026). Home horizon here 20 days (the book holds 4 weeks max).
    crowd_spread     Reddit talk about the stock reached at least SPREAD_MIN_NEW_SUBS subreddit(s) that hadn't
                     mentioned it in the 20 days before (crowd.new_subs_3d). Research: +0.75%/5d, t 1.7 (discovery names).
    news_shrug       big unusual news that got a small price move (reaction.news_shrug_5d, top 10% that day).
                     Research: t ~2.1 on 12 months of S&P 500 data.
    viral_top        its single most popular post in the last 5 days is in the top 10% that day (crowd.top_post_5d).
                     Research: a short-term TOP, t -2.3 at 2 days. Used as an AVOID flag: a name at its viral
                     peak is never bought, whatever else it has.

How a lead's weight moves (the self-correcting part):
    every night every flagged tradable small cap (not only the picks) is recorded per lead, and resolved at the
    lead's home horizon vs SPY (and vs IWM, the small-cap index, to see the size effect). A lead's expected excess
    return is its research prior blended with its live record:
        est = (n_live * live_mean + PRIOR_N * prior_mean) / (n_live + PRIOR_N)
    so after ~PRIOR_N live flags the live record counts as much as the research, and it takes over from there.
    A lead whose live record reaches BENCH_N flags with t <= BENCH_T is benched (weight 0) until it recovers.
    Every change in a lead's weight or status is written to leads_adjustments.csv with the numbers behind it.

Confidence of a pick: expected 5-day excess = sum over its leads of est (scaled to 5 days), uncertainty = the
leads' standard errors combined; confidence = P(excess > 0) under a normal approximation. Picks need
confidence >= MIN_CONFIDENCE; at most MAX_PICKS a night. They go to tonight's signals file with sleeve=discovery
(ranked ahead of the attention-acceleration picks), so the paper book's discovery rules size them (max 20% of
the book, $40 a name, $5 price, $300M cap, 25% stop, out before earnings). RTSA_LEADS=0 turns the step off;
RTSA_LEADS_PAPER=0 keeps the record but sends nothing to the paper book.

Files (data/discovery/): leads_watchlist.csv (tonight's full shortlist + avoid list), leads_picks.csv,
leads_flags.csv (every flag, the lead's record), leads_outcomes.csv, leads_weights.csv, leads_adjustments.csv.
"""
from __future__ import annotations

import os
from math import erf, sqrt
from typing import Dict, Iterable, List, Optional, Set

import numpy as np
import pandas as pd

from src.i_pipeline import paths

RULES_VERSION = "1"
SIGNAL_PREFIX = "leads:"
FRESH_DAYS = 5               # an insider cluster counts for this many trading days after the 2nd filing
CLUSTER_WINDOW = 42          # trading days in which 2+ distinct insiders must buy
SPREAD_MIN_NEW_SUBS = 1
TOP_PCT = 0.90               # news_shrug / viral_top: top 10% of the day's names with a value
MIN_NAMES_FOR_PCT = 10
MAX_FLAGS_PER_LEAD = 60      # per night, so one noisy night can't swamp a lead's record
MAX_PICKS = 3
MIN_CONFIDENCE = 0.55
PRIOR_N = 30                 # live flags it takes for the live record to weigh as much as the research prior
BENCH_N = 40
BENCH_T = -1.0
LOOKBACK_DAYS = 120          # calendar days of features built each night

# lead -> research prior (excess vs SPY per home horizon, as a fraction), and the evidence it came from.
# Priors are HALVED from the research numbers (near-misses overstate: winner's curse). smallcap_eval.py writes
# data/pipeline/smallcap/lead_priors.csv from the small-cap re-test; when that file exists it replaces these.
LEADS: Dict[str, Dict] = {
    "insider_cluster": {"direction": 1, "horizon": 20, "prior": 0.5 * 0.0123 * 20 / 60, "sd": 0.12,
                        "evidence": "insider cluster buys +1.23%/60d t 1.7 (alt inputs, Dec 7)"},
    "crowd_spread": {"direction": 1, "horizon": 5, "prior": 0.5 * 0.0075, "sd": 0.08,
                     "evidence": "spread to new subreddits +0.75%/5d t 1.7 (discovery names, PR #13)"},
    "news_shrug": {"direction": 1, "horizon": 5, "prior": 0.5 * 0.004, "sd": 0.07,
                   "evidence": "news that gets a shrug, t ~2.1 on 12 months (S&P 500, PR #10)"},
    "viral_top": {"direction": -1, "horizon": 2, "prior": -0.5 * 0.006, "sd": 0.06,
                  "evidence": "most viral post = short-term top, t -2.3 at 2 days (discovery names, PR #13)"},
}
LONG_LEADS = [k for k, v in LEADS.items() if v["direction"] > 0]

FLAG_COLS = ["date", "ticker", "lead", "value", "origin"]
OUT_COLS = ["date", "ticker", "lead", "horizon", "entry_date", "exit_date", "ret", "excess_spy", "excess_iwm", "resolved_on"]
PICK_COLS = ["date", "ticker", "leads", "expected_excess_5d_%", "confidence", "band", "origin", "rules"]
WEIGHT_COLS = ["lead", "horizon", "prior_mean_%", "prior_source", "n_live", "live_mean_%", "live_t", "est_mean_%",
               "est_se_%", "weight", "status", "updated"]
ADJ_COLS = ["date", "lead", "old_weight", "new_weight", "old_status", "new_status", "n_live", "live_mean_%", "live_t", "reason"]


def _p(name: str):
    return paths.discovery_dir / name


def files() -> Dict[str, object]:
    return {k: _p(f"leads_{k}.csv") for k in ("watchlist", "picks", "flags", "outcomes", "weights", "adjustments")}


def enabled() -> bool:
    return os.getenv("RTSA_LEADS", "1").strip().lower() not in ("0", "false", "no", "off")


def paper_enabled() -> bool:
    return os.getenv("RTSA_LEADS_PAPER", "1").strip().lower() not in ("0", "false", "no", "off")


def _read(path, cols) -> pd.DataFrame:
    if path.exists():
        d = pd.read_csv(path)
        if len(d):
            for c in ("date", "entry_date", "exit_date", "resolved_on"):
                if c in d.columns:
                    d[c] = pd.to_datetime(d[c])
            return d
    return pd.DataFrame(columns=cols)


def _write(df: pd.DataFrame, path) -> None:
    d = df.copy()
    for c in ("date", "entry_date", "exit_date", "resolved_on"):
        if c in d.columns:
            d[c] = pd.to_datetime(d[c]).dt.strftime("%Y-%m-%d")
    paths.ensure_dirs()
    d.to_csv(path, index=False, float_format="%.6g")


# ---- 1. flags --------------------------------------------------------------------------------------

def insider_clusters(dates: pd.DatetimeIndex, insider: pd.DataFrame, tickers: Optional[Iterable[str]] = None,
                     window: int = CLUSTER_WINDOW) -> pd.DataFrame:
    """Cluster events (day, ticker): the filing day on which a 2nd distinct insider's open-market purchase
    within `window` trading days became public. One event per ticker per window."""
    from src.i_pipeline.registry import known_day
    if insider is None or insider.empty:
        return pd.DataFrame(columns=["day", "ticker"])
    d = insider[(insider["code"] == "P") & (insider["value"].fillna(0) > 0)].copy()
    if tickers is not None:
        d = d[d["ticker"].isin(set(tickers))]
    if d.empty:
        return pd.DataFrame(columns=["day", "ticker"])
    d["day"] = known_day(dates, d["filing_date"])
    pos = {x: i for i, x in enumerate(dates)}
    d["p"] = d["day"].map(pos)
    d = d.dropna(subset=["p"]).sort_values("p")
    who_col = d["owner_cik"].where(d["owner_cik"].notna(), d.get("owner_name"))
    d = d.assign(who=who_col.astype(str))
    rows = []
    for t, g in d.groupby("ticker"):
        ps, who = g["p"].to_numpy().astype(int), g["who"].to_numpy()
        last = -10 ** 9
        for i in range(len(g)):
            win = (ps >= ps[i] - window) & (ps <= ps[i])
            if len(set(who[win])) >= 2 and ps[i] - last > window:
                rows.append({"day": dates[ps[i]], "ticker": t})
                last = ps[i]
    return pd.DataFrame(rows, columns=["day", "ticker"])


def _top_pct(w: pd.DataFrame, q: float = TOP_PCT, positive_only: bool = True) -> pd.DataFrame:
    """Wide bool: value in the top (1-q) of that day's names that have a value (and > 0)."""
    x = w.where(w > 0) if positive_only else w
    n = x.notna().sum(axis=1)
    r = x.rank(axis=1, pct=True)
    return (r >= q) & n.ge(MIN_NAMES_FOR_PCT).to_numpy()[:, None]


def lead_flags(feats: pd.DataFrame, clusters: Optional[pd.DataFrame] = None, dates: Optional[pd.DatetimeIndex] = None,
               blocked: Optional[Set[str]] = None) -> pd.DataFrame:
    """Long frame (date, ticker, lead, value) of every lead that fires, from a feature frame with
    crowd.new_subs_3d, crowd.top_post_5d, reaction.news_shrug_5d (missing columns = that lead is off)."""
    out = []
    blocked = blocked or set()

    def wide(col):
        return feats.pivot_table(index="date", columns="ticker", values=col) if col in feats.columns else None

    ns = wide("crowd.new_subs_3d")
    if ns is not None:
        f = ns >= SPREAD_MIN_NEW_SUBS
        out.append(_stack(f, ns, "crowd_spread"))
    tp = wide("crowd.top_post_5d")
    if tp is not None:
        out.append(_stack(_top_pct(tp), tp, "viral_top"))
    sh = wide("reaction.news_shrug_5d")
    if sh is not None:
        out.append(_stack(_top_pct(sh), sh, "news_shrug"))
    if clusters is not None and len(clusters):
        cal = pd.DatetimeIndex(dates if dates is not None else sorted(feats["date"].unique()))
        pos = {x: i for i, x in enumerate(cal)}
        rows = []
        for r in clusters.itertuples():
            i = pos.get(pd.Timestamp(r.day))
            if i is None:
                continue
            for k in range(FRESH_DAYS):
                if i + k < len(cal):
                    rows.append({"date": cal[i + k], "ticker": r.ticker, "lead": "insider_cluster", "value": float(k)})
        out.append(pd.DataFrame(rows, columns=["date", "ticker", "lead", "value"]))
    out = [o for o in out if o is not None and len(o)]
    if not out:
        return pd.DataFrame(columns=["date", "ticker", "lead", "value"])
    fl = pd.concat(out, ignore_index=True)
    fl["date"] = pd.to_datetime(fl["date"])
    fl = fl[~fl["ticker"].isin(blocked)]
    # only (date, ticker) rows that are in the feature frame (point-in-time member, tradable when that column exists)
    keep = feats
    if "tradable" in feats.columns:
        keep = feats[feats["tradable"].astype(bool)]
    idx = pd.MultiIndex.from_frame(keep[["date", "ticker"]].assign(date=pd.to_datetime(keep["date"])))
    fl = fl[pd.MultiIndex.from_frame(fl[["date", "ticker"]]).isin(idx)]
    return fl.drop_duplicates(["date", "ticker", "lead"]).reset_index(drop=True)


def _stack(flag: pd.DataFrame, val: pd.DataFrame, lead: str) -> pd.DataFrame:
    s = val.where(flag.reindex_like(val).fillna(False).astype(bool)).stack().dropna()
    if s.empty:
        return None
    d = s.reset_index()
    d.columns = ["date", "ticker", "value"]
    d["lead"] = lead
    return d[["date", "ticker", "lead", "value"]]


# ---- 2. weights (prior + live record) --------------------------------------------------------------

def priors() -> pd.DataFrame:
    """Prior per lead: lead_priors.csv from the small-cap re-test if present (halved), else LEADS defaults."""
    rows = {k: {"lead": k, "horizon": v["horizon"], "prior": v["prior"], "sd": v["sd"], "prior_source": "defaults: " + v["evidence"]}
            for k, v in LEADS.items()}
    f = paths.pipeline_dir / "smallcap" / "lead_priors.csv"
    if f.exists():
        try:
            p = pd.read_csv(f)
            for r in p.itertuples():
                if r.lead in rows and r.horizon == rows[r.lead]["horizon"] and r.n >= 30 and r.mean == r.mean:
                    rows[r.lead]["prior"] = 0.5 * float(r.mean)
                    if getattr(r, "sd", np.nan) == getattr(r, "sd", np.nan) and r.sd > 0:
                        rows[r.lead]["sd"] = float(r.sd)
                    rows[r.lead]["prior_source"] = f"small-cap re-test {getattr(r, 'period', '')}: {100 * r.mean:+.2f}% t {r.t:.1f} n {int(r.n)} (halved)"
        except Exception as ex:
            print(f"  leads: lead_priors.csv unreadable ({ex}); using defaults")
    return pd.DataFrame(rows.values())


def _t(x: pd.Series) -> float:
    x = x.dropna()
    if len(x) < 3 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / x.std(ddof=1) * sqrt(len(x)))


def compute_weights(outcomes: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """One row per lead: prior, live record, blended estimate, weight and status."""
    pr = priors()
    rows = []
    for r in pr.itertuples():
        o = outcomes[(outcomes["lead"] == r.lead)] if len(outcomes) else pd.DataFrame(columns=OUT_COLS)
        x = pd.to_numeric(o["excess_spy"], errors="coerce").dropna() if len(o) else pd.Series(dtype=float)
        # flags on the same night aren't independent: t from nightly averages.
        nightly = o.assign(x=pd.to_numeric(o["excess_spy"], errors="coerce")).groupby("date")["x"].mean() if len(o) else pd.Series(dtype=float)
        n = int(len(x))
        live_mean = float(x.mean()) if n else float("nan")
        live_t = _t(nightly)
        est = (n * (live_mean if n else 0.0) + PRIOR_N * r.prior) / (n + PRIOR_N)
        se = r.sd / sqrt(n + PRIOR_N)
        status = "active"
        if n >= BENCH_N and live_t == live_t and live_t * np.sign(LEADS[r.lead]["direction"]) <= BENCH_T:
            status = "benched"
        if np.sign(est) != np.sign(LEADS[r.lead]["direction"]) and np.sign(est) != 0:
            status = "benched"     # the blend now points the other way: stop using it until it flips back
        w = est if status == "active" else 0.0
        rows.append({"lead": r.lead, "horizon": int(r.horizon), "prior_mean_%": 100 * r.prior, "prior_source": r.prior_source,
                     "n_live": n, "live_mean_%": 100 * live_mean if n else np.nan, "live_t": live_t, "est_mean_%": 100 * est,
                     "est_se_%": 100 * se, "weight": w, "status": status, "updated": pd.Timestamp(today).date().isoformat()})
    return pd.DataFrame(rows, columns=WEIGHT_COLS)


def log_adjustments(old: pd.DataFrame, new: pd.DataFrame, today: pd.Timestamp) -> int:
    """Append a row for every lead whose weight moved (>= 5% relative) or whose status changed."""
    fs = files()
    prev = {r["lead"]: r for r in old.to_dict("records")} if len(old) else {}
    rows = []
    for r in new.to_dict("records"):
        o = prev.get(r["lead"])
        ow = float(o["weight"]) if o is not None else np.nan
        os_ = str(o["status"]) if o is not None else "new"
        moved = o is None or (abs(r["weight"] - ow) > 0.05 * max(abs(ow), 1e-6))
        if not moved and os_ == r["status"]:
            continue
        lm, lt = r["live_mean_%"], r["live_t"]
        if o is None:
            reason = f"first weight, from prior ({r['prior_source']})"
        elif os_ != r["status"]:
            reason = (f"{os_} -> {r['status']}: live record {r['n_live']} flags, mean {lm:+.2f}%, t {lt:.1f}"
                      if r["n_live"] else f"{os_} -> {r['status']}")
        else:
            reason = f"live record now {r['n_live']} flags, mean {lm:+.2f}% (blended with prior {r['prior_mean_%']:+.2f}%)"
        rows.append({"date": pd.Timestamp(today), "lead": r["lead"], "old_weight": ow, "new_weight": r["weight"],
                     "old_status": os_, "new_status": r["status"], "n_live": r["n_live"], "live_mean_%": lm,
                     "live_t": lt, "reason": reason})
    if rows:
        log = _read(fs["adjustments"], ADJ_COLS)
        log = pd.concat([log, pd.DataFrame(rows)], ignore_index=True) if len(log) else pd.DataFrame(rows)
        _write(log, fs["adjustments"])
    return len(rows)


# ---- 3. tonight's shortlist -------------------------------------------------------------------------

def _phi(z: float) -> float:
    return 0.5 * (1 + erf(z / sqrt(2)))


def band(conf: float) -> str:
    return "high" if conf >= 0.70 else "medium" if conf >= 0.60 else "low"


def shortlist(flags_today: pd.DataFrame, weights: pd.DataFrame, held: Set[str], exclude: Set[str]) -> pd.DataFrame:
    """Every long candidate tonight with its expected 5-day excess and confidence; avoid-flagged names marked."""
    if flags_today.empty:
        return pd.DataFrame(columns=["ticker", "leads", "expected_excess_5d_%", "confidence", "band", "avoid", "status"])
    w = weights.set_index("lead")
    rows = []
    for t, g in flags_today.groupby("ticker"):
        leads = sorted(set(g["lead"]))
        avoid = "viral_top" in leads
        exp = se2 = 0.0
        used = []
        for ld in leads:
            if ld not in w.index or LEADS[ld]["direction"] < 0:
                continue
            r = w.loc[ld]
            if r["status"] != "active":
                continue
            scale = 5.0 / float(r["horizon"])          # per-5-day equivalent of the lead's home-horizon edge
            exp += float(r["est_mean_%"]) * scale
            se2 += (float(r["est_se_%"]) * sqrt(scale)) ** 2
            used.append(ld)
        if not used and not avoid:
            continue
        conf = _phi(exp / sqrt(se2)) if se2 > 0 else 0.5
        status = ("avoid: viral peak" if avoid else "held" if t in held else "core universe" if t in exclude
                  else "pick" if conf >= MIN_CONFIDENCE else "below confidence bar")
        rows.append({"ticker": t, "leads": "+".join(leads), "expected_excess_5d_%": exp, "confidence": conf,
                     "band": band(conf), "avoid": avoid, "status": status})
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=["ticker", "leads", "expected_excess_5d_%", "confidence", "band", "avoid", "status"])
    return out.sort_values(["avoid", "confidence"], ascending=[True, False]).reset_index(drop=True)


def picks_from(sl: pd.DataFrame) -> pd.DataFrame:
    """The top MAX_PICKS by confidence; the rest of the would-be picks are marked "over nightly cap" in `sl`."""
    is_pick = sl.index[sl["status"] == "pick"]
    sl.loc[is_pick[MAX_PICKS:], "status"] = "over nightly cap"
    return sl.loc[is_pick[:MAX_PICKS]]


# ---- 4. record + resolve ----------------------------------------------------------------------------

def record_flags(flags: pd.DataFrame, origin: str) -> int:
    """Append tonight's flags (capped per lead, strongest first) to the lead record."""
    if flags.empty:
        return 0
    f = files()["flags"]
    parts = []
    for ld, g in flags.groupby("lead"):
        asc = ld == "insider_cluster"          # value = days since the cluster: fresher first
        parts.append(g.sort_values("value", ascending=asc).head(MAX_FLAGS_PER_LEAD))
    new = pd.concat(parts, ignore_index=True).assign(origin=origin)[FLAG_COLS]
    old = _read(f, FLAG_COLS)
    if len(old):
        days = set(pd.to_datetime(new["date"]))
        old = old[~old["date"].isin(days)]
        new = pd.concat([old, new], ignore_index=True)
    _write(new.sort_values(["date", "lead", "ticker"]), f)
    return int(sum(len(x) for x in parts))


def resolve(open_: pd.DataFrame, spy_open: pd.Series, iwm_open: Optional[pd.Series], today: pd.Timestamp) -> pd.DataFrame:
    """Score every recorded flag whose exit open (entry + lead horizon) is in the data."""
    fs = files()
    flags = _read(fs["flags"], FLAG_COLS)
    if flags.empty:
        return pd.DataFrame(columns=OUT_COLS)
    outs = _read(fs["outcomes"], OUT_COLS)
    done = set(zip(outs["date"], outs["ticker"], outs["lead"])) if len(outs) else set()
    cal = pd.DatetimeIndex(open_.index)
    rows = []
    for r in flags.itertuples():
        if (r.date, r.ticker, r.lead) in done or r.ticker not in open_.columns:
            continue
        h = int(LEADS.get(r.lead, {"horizon": 5})["horizon"])
        i = cal.searchsorted(r.date)
        if i >= len(cal) or cal[i] != r.date or i + 1 + h >= len(cal):
            continue
        e, x = cal[i + 1], cal[i + 1 + h]
        if x > today:
            continue
        oe, ox = open_.at[e, r.ticker], open_.at[x, r.ticker]
        if not (oe == oe and ox == ox) or oe <= 0:
            continue
        ret = ox / oe - 1
        s = spy_open.get(x, np.nan) / spy_open.get(e, np.nan) - 1
        iw = (iwm_open.get(x, np.nan) / iwm_open.get(e, np.nan) - 1) if iwm_open is not None else np.nan
        rows.append({"date": r.date, "ticker": r.ticker, "lead": r.lead, "horizon": h, "entry_date": e, "exit_date": x,
                     "ret": ret, "excess_spy": ret - s, "excess_iwm": ret - iw, "resolved_on": today})
    new = pd.DataFrame(rows, columns=OUT_COLS)
    if len(new):
        out = pd.concat([outs, new], ignore_index=True) if len(outs) else new
        _write(out.sort_values(["date", "lead", "ticker"]), fs["outcomes"])
    return new


def record_picks(picks: pd.DataFrame, day: pd.Timestamp, origin: str = "live") -> int:
    f = files()["picks"]
    old = _read(f, PICK_COLS)
    if len(old):
        old = old[old["date"] != day]
    new = picks.assign(date=day, origin=origin, rules=RULES_VERSION)[PICK_COLS] if len(picks) else pd.DataFrame(columns=PICK_COLS)
    out = pd.concat([old, new], ignore_index=True) if len(old) else new
    if len(out):
        _write(out, f)
    return len(new)


def held_since(day: pd.Timestamp, cal: pd.DatetimeIndex, n: int = 5) -> Set[str]:
    p = _read(files()["picks"], PICK_COLS)
    if p.empty:
        return set()
    i = cal.searchsorted(day)
    lo = cal[max(0, i - n)]
    return set(p.loc[(p["date"] >= lo) & (p["date"] < day), "ticker"])


def publish_to_signals(picks: pd.DataFrame, day: pd.Timestamp) -> int:
    """Put tonight's lead picks into tonight's signals file as sleeve=discovery rows, ranked ahead of the
    attention-acceleration picks (they carry research evidence; the acceleration rule has none yet)."""
    if not paper_enabled():
        return 0
    paths.ensure_dirs()
    f = paths.signals_dir / f"signals_{day:%Y%m%d}.csv"
    sig = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["ticker", "date", "score", "rank", "pick", "inputs_used", "sleeve"])
    if "sleeve" not in sig.columns:
        sig["sleeve"] = "core"
    sig["sleeve"] = sig["sleeve"].fillna("core")
    iu = sig["inputs_used"].astype(str)
    mine = (sig["sleeve"] == "discovery") & iu.str.startswith(SIGNAL_PREFIX)
    sig = sig[~mine]
    core = sig[sig["sleeve"] != "discovery"]
    disc = sig[sig["sleeve"] == "discovery"]
    if picks is not None and len(picks):
        disc = disc[~disc["ticker"].isin(set(picks["ticker"]))]
    base = int(pd.to_numeric(core["rank"], errors="coerce").max()) if len(core) and core["rank"].notna().any() else 0
    rows = pd.DataFrame({"ticker": picks["ticker"].values if len(picks) else [], "date": day.date().isoformat(),
                         "score": picks["confidence"].values if len(picks) else [],
                         "pick": True, "inputs_used": [SIGNAL_PREFIX + x for x in picks["leads"]] if len(picks) else [],
                         "sleeve": "discovery"})
    disc = pd.concat([rows, disc.drop(columns=["rank"], errors="ignore")], ignore_index=True)
    disc["rank"] = base + np.arange(1, len(disc) + 1)
    out = pd.concat([core, disc], ignore_index=True)
    if len(out) or f.exists():
        out.to_csv(f, index=False)
    return len(rows)


def summary() -> dict:
    o = _read(files()["outcomes"], OUT_COLS)
    w = _read(files()["weights"], WEIGHT_COLS)
    p = _read(files()["picks"], PICK_COLS)
    s = {"n_flags_resolved": int(len(o)), "n_picks": int(len(p))}
    if len(o) and len(p):
        po = o.merge(p[["date", "ticker"]], on=["date", "ticker"])
        s["picks_resolved"] = int(po[["date", "ticker"]].drop_duplicates().shape[0])
        s["picks_mean_excess_%"] = 100 * float(po["excess_spy"].mean()) if len(po) else np.nan
    if len(w):
        s["weights"] = {r["lead"]: (r["status"], round(float(r["est_mean_%"]), 3)) for r in w.to_dict("records")}
    return s


# ---- evening entry point ----------------------------------------------------------------------------

def _price_frames(start: pd.Timestamp):
    """Adjusted open prices (wide) for small caps + discovery names + SPY / IWM."""
    from src.i_pipeline import smallcap
    from src.i_pipeline.build import load_prices
    from src.k_discovery import discovery as D
    core = load_prices()
    core = core[core["date"] >= start]
    sc = smallcap.load_prices(start=str(start.date()))
    frames = [core, sc]
    dp = D.load_prices()
    if len(dp):
        dp = D._adjust(dp)
        dp["date"] = pd.to_datetime(dp["date"]).dt.normalize()
        frames.append(dp[dp["date"] >= start])
    p = pd.concat([f for f in frames if len(f)], ignore_index=True).drop_duplicates(["date", "ticker"], keep="first")
    op = p.pivot_table(index="date", columns="ticker", values="open")
    spy = op["SPY"] if "SPY" in op.columns else pd.Series(dtype=float)
    iwm = op["IWM"] if "IWM" in op.columns else None
    return op, spy, iwm


def update(feats: Optional[pd.DataFrame] = None, today: Optional[pd.Timestamp] = None, insider: Optional[pd.DataFrame] = None,
           price_frames=None) -> dict:
    """Tonight: flags -> record -> resolve old flags -> re-weight leads (logged) -> shortlist -> picks -> paper."""
    from src.k_discovery import discovery as D
    paths.ensure_dirs()
    fs = files()
    if feats is None:
        from src.i_pipeline.build import build_features
        start = (pd.Timestamp.today().normalize() - pd.Timedelta(days=LOOKBACK_DAYS)).date().isoformat()
        feats = build_features(universe="smallcap", only=["price", "news", "reaction", "crowd"], start=start, verbose=False)
    if feats is None or feats.empty:
        return {"status": "no small-cap features (universe or prices missing)"}
    feats = feats.assign(date=pd.to_datetime(feats["date"]))
    cal = pd.DatetimeIndex(sorted(feats["date"].unique()))
    today = pd.Timestamp(today) if today is not None else cal[-1]
    if insider is None:
        try:
            from src.i_pipeline.alt.insider import load_insider
            insider = load_insider()
        except Exception as ex:
            print(f"  leads: insider data unavailable ({type(ex).__name__}); insider_cluster off tonight")
            insider = pd.DataFrame()
    cl = insider_clusters(cal, insider, tickers=set(feats["ticker"]))
    flags = lead_flags(feats[feats["date"] == today], cl, dates=cal, blocked=D.blocked_words())
    n_flags = record_flags(flags, origin="live")

    if price_frames is None:
        price_frames = _price_frames(cal[0] - pd.Timedelta(days=10))
    op, spy, iwm = price_frames
    new_out = resolve(op, spy, iwm, today)

    old_w = _read(fs["weights"], WEIGHT_COLS)
    w = compute_weights(_read(fs["outcomes"], OUT_COLS), today)
    n_adj = log_adjustments(old_w, w, today)
    _write(w, fs["weights"])

    sl = shortlist(flags, w, held=held_since(today, cal), exclude=D.core_symbols())
    picks = picks_from(sl)
    _write(sl.assign(date=today), fs["watchlist"])
    record_picks(picks, today)
    n_paper = 0
    try:
        n_paper = publish_to_signals(picks, today)
    except Exception as ex:
        print(f"  leads: could not add picks to tonight's signals ({ex})")
    by_lead = flags["lead"].value_counts().to_dict() if len(flags) else {}
    print(f"  leads: flags {by_lead}; shortlist {len(sl)}, picks {', '.join(picks['ticker']) or 'none'}; "
          f"{len(new_out)} flags resolved; {n_adj} weight changes logged")
    return {"as_of": today.date().isoformat(), "flags": by_lead, "shortlist": int(len(sl)),
            "picks": list(picks["ticker"]), "resolved": int(len(new_out)), "adjustments": n_adj, "to_paper": n_paper,
            "weights": {r["lead"]: f"{r['status']} {r['est_mean_%']:+.2f}%" for r in w.to_dict("records")}}
