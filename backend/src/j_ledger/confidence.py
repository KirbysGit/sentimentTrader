"""Confidence: how sure are we that a signal (and so each of its picks) really beats SPY, and how much?

For every signal (each ledger signal's current version, the model's picks, the discovery sleeve):

  1. edge estimate   its resolved 5-day results vs SPY, in non-overlapping weekly blocks (daily 5-day results
                     overlap). mean m, standard error se (block spread floored at SD_FLOOR = 2%, so a few
                     calm weeks can't make a signal look precise).
  2. shrink to zero  we start from a sceptical prior: true edges are small, centered on 0 with spread
                     PRIOR_SD (0.5% per 5 days). Few results -> the estimate stays near 0 and the range stays
                     wide; a long, steady record moves it. This is the "sample size" part.
                       edge_mid = m * prior_var / (prior_var + se^2)       (weighted between 0 and m)
                       edge_sd  = sqrt(1 / (1/prior_var + 1/se^2))
  3. range           80% range of the true 5-day edge: edge_mid +/- 1.28 * edge_sd.
  4. confidence      chance the true edge is above 0, measured against the multiple-testing bar: the more
                     signals we test, the more evidence we demand (pass_bar is 2.0 for one test, ~2.8 for 37).
                       confidence = Phi(edge_mid / edge_sd - (bar - 2.0))
                     So no evidence at all reads as "probably noise" (< 50%), not as a coin flip.
  5. band            HIGH >= 80%, MEDIUM >= 55%, else LOW.

Every pick tonight gets its signal's confidence and range (data/ledger/pick_confidence.csv).

The confidence LOG (data/ledger/confidence_log.csv) gets a row whenever a signal's confidence moves by
>= LOG_STEP, changes band, or the signal gets a new version, with WHY (new results and their average,
a higher multiple-testing bar, a sign flip). 5+ trading days later the same row gets the OUTCOME: how the
signal's picks made right after the change actually did, and whether the change was right in hindsight.
Calibration (report): do 80%-confidence days actually beat SPY more often than 55% days?
"""
from __future__ import annotations

from statistics import NormalDist
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.i_pipeline import paths
from src.i_pipeline.labels import HORIZON

PRIOR_SD = 0.005        # sceptical prior: true 5-day edges are usually well under +/-0.5%
SD_FLOOR = 0.02         # weekly 5-day basket results vary at least ~2% around their mean
RANGE_Z = 1.2816        # 80% range
HIGH, MEDIUM = 0.80, 0.55
LOG_STEP = 0.10
BASE_BAR = 2.0
_N = NormalDist()

hist_path = paths.ledger_dir / "confidence_history.csv"
log_path = paths.ledger_dir / "confidence_log.csv"
picks_path = paths.ledger_dir / "pick_confidence.csv"

HIST_COLS = ["date", "subject", "version", "n_results", "n_blocks", "raw_mean_5d_%", "edge_mid_%", "edge_low_%",
             "edge_high_%", "confidence", "band", "n_tested", "bar_t"]
LOG_COLS = ["date", "subject", "version", "from_conf", "to_conf", "from_band", "to_band", "why",
            "outcome_5d_%", "outcome_n", "verdict"]


def band(c: float) -> str:
    return "HIGH" if c >= HIGH else "MEDIUM" if c >= MEDIUM else "LOW"


def estimate(x: pd.Series, bar_t: float = BASE_BAR) -> Dict[str, float]:
    """Shrunk edge estimate + confidence from a series of 5-day excess returns (in time order)."""
    v = pd.Series(x).dropna().astype(float).to_numpy()
    prior_var = PRIOR_SD ** 2
    nb = len(v) // HORIZON
    m = float(v.mean()) if len(v) else 0.0
    if nb >= 2:
        b = pd.Series(v[: nb * HORIZON]).groupby(np.arange(nb * HORIZON) // HORIZON).mean()
        sd = max(float(b.std(ddof=1)), SD_FLOOR)   # a handful of calm weeks can't make us overconfident
        se2 = (sd ** 2) / nb
        post_var = 1.0 / (1.0 / prior_var + 1.0 / se2)
        mid = post_var * (float(b.mean()) / se2)
    else:
        post_var, mid = prior_var, 0.0
    sd_post = float(np.sqrt(post_var))
    conf = _N.cdf(mid / sd_post - max(bar_t - BASE_BAR, 0.0))
    return {"n_results": int(len(v)), "n_blocks": int(nb), "raw_mean_5d_%": 100 * m, "edge_mid_%": 100 * mid,
            "edge_low_%": 100 * (mid - RANGE_Z * sd_post), "edge_high_%": 100 * (mid + RANGE_Z * sd_post),
            "confidence": round(float(conf), 4), "band": band(conf)}


def _read(p, cols) -> pd.DataFrame:
    if p.exists():
        d = pd.read_csv(p)
        if not d.empty:
            return d
    return pd.DataFrame(columns=cols)


# ---- subjects ----------------------------------------------------------------------------------

def subjects(today: pd.Timestamp) -> Dict[tuple, pd.Series]:
    """(subject, version) -> its resolved 5-day excess results in date order, for every subject we score."""
    from src.j_ledger import ledger as L
    out: Dict[tuple, pd.Series] = {}
    outs = _read(L.outcomes_path, L.OUT_COLS)
    cur = L.current_card() if L.predictions_path.exists() else pd.DataFrame()
    if not cur.empty:
        for r in cur.itertuples():
            g = outs[(outs["signal_id"] == r.signal_id) & (outs["version"] == r.version)] if not outs.empty else outs
            out[(r.signal_id, r.version)] = g.sort_values("date")["excess_5d"].astype(float) if not g.empty else pd.Series(dtype=float)
    try:
        from src.k_discovery import discovery as D
        d = _read(D.files()["outcomes"], D.OUT_COLS)
        if not d.empty:
            daily = d.groupby("date")["excess_5d"].mean().sort_index()
            out[(D.SIGNAL_ID, D.RULES_VERSION)] = daily.astype(float)
        elif D.files()["picks"].exists():
            out[(D.SIGNAL_ID, D.RULES_VERSION)] = pd.Series(dtype=float)
    except Exception:
        pass
    return out


def n_tested_and_bar() -> tuple:
    from src.i_pipeline.evaluate import pass_bar
    from src.j_ledger import ledger as L
    card = _read(L.scorecard_path, [])
    n = int((card["n_resolved"] >= L.MIN_RESOLVED).sum()) if not card.empty and "n_resolved" in card.columns else 0
    return n, pass_bar(max(n, 1))


# ---- history + log -----------------------------------------------------------------------------

def snapshot(today: pd.Timestamp) -> pd.DataFrame:
    n, bar = n_tested_and_bar()
    rows = []
    for (sub, ver), x in subjects(today).items():
        e = estimate(x, bar)
        rows.append({"date": today.date().isoformat(), "subject": sub, "version": ver, **e, "n_tested": n, "bar_t": round(bar, 2)})
    snap = pd.DataFrame(rows, columns=HIST_COLS)
    hist = _read(hist_path, HIST_COLS)
    if not hist.empty:
        hist = hist[hist["date"] != today.date().isoformat()]
    paths.ensure_dirs()
    out = pd.concat([hist, snap], ignore_index=True) if not hist.empty else snap
    out.to_csv(hist_path, index=False, float_format="%.5g")
    return snap


def _why(sub, ver, prev: Optional[pd.Series], now: pd.Series, results: pd.Series) -> str:
    if prev is None:
        return f"first score: {int(now['n_results'])} results so far, average {now['raw_mean_5d_%']:+.2f}% vs SPY per 5 days"
    if str(prev["version"]) != str(ver):
        return "new version (learned sign flipped or recipe changed): its record starts over"
    parts = []
    k = int(now["n_results"]) - int(prev["n_results"])
    if k > 0:
        new = results.tail(k)
        parts.append(f"{k} new result(s) averaging {100 * new.mean():+.2f}% vs SPY (hit {100 * (new > 0).mean():.0f}%)")
    if float(now["bar_t"]) > float(prev["bar_t"]) + 1e-9:
        parts.append(f"more signals tested ({int(prev['n_tested'])} -> {int(now['n_tested'])}), bar t {prev['bar_t']:.2f} -> {now['bar_t']:.2f}")
    elif float(now["bar_t"]) < float(prev["bar_t"]) - 1e-9:
        parts.append(f"fewer signals judged, bar t {prev['bar_t']:.2f} -> {now['bar_t']:.2f}")
    return "; ".join(parts) or "older results rolled out of the record"


def log_changes(snap: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """Append a row per subject whose confidence moved enough since its last logged value."""
    from src.j_ledger import ledger as L
    log = _read(log_path, LOG_COLS)
    hist = _read(hist_path, HIST_COLS)
    last_logged = log.sort_values("date").groupby("subject").tail(1).set_index("subject") if not log.empty else pd.DataFrame()
    outs = _read(L.outcomes_path, L.OUT_COLS)
    subs = subjects(today)
    rows = []
    for _, now in snap.iterrows():
        r = now
        prev = None
        if not last_logged.empty and r["subject"] in last_logged.index:
            lg = last_logged.loc[r["subject"]]
            h = hist[(hist["subject"] == r["subject"]) & (hist["date"].astype(str) == str(lg["date"]))]
            prev = h.iloc[-1] if not h.empty else None
        if prev is not None:
            moved = abs(float(r["confidence"]) - float(prev["confidence"])) >= LOG_STEP
            if not (moved or band(float(prev["confidence"])) != r["band"] or str(prev["version"]) != str(r["version"])):
                continue
        res = subs.get((r["subject"], r["version"]), pd.Series(dtype=float))
        rows.append({"date": r["date"], "subject": r["subject"], "version": r["version"],
                     "from_conf": None if prev is None else round(float(prev["confidence"]), 3),
                     "to_conf": round(float(r["confidence"]), 3), "from_band": "" if prev is None else band(float(prev["confidence"])),
                     "to_band": r["band"], "why": _why(r["subject"], r["version"], prev, now, res),
                     "outcome_5d_%": np.nan, "outcome_n": np.nan, "verdict": ""})
    new = pd.DataFrame(rows, columns=LOG_COLS)
    out = pd.concat([log, new], ignore_index=True) if not log.empty else new
    out = fill_outcomes(out, today, outs)
    paths.ensure_dirs()
    out.to_csv(log_path, index=False, float_format="%.4g")
    return new


def fill_outcomes(log: pd.DataFrame, today: pd.Timestamp, outs: pd.DataFrame) -> pd.DataFrame:
    """For log rows old enough: how did the subject's picks from the HORIZON trading days after the change do?"""
    if log.empty:
        return log
    log = log.copy()
    disc = pd.DataFrame()
    try:
        from src.k_discovery import discovery as D
        d = _read(D.files()["outcomes"], D.OUT_COLS)
        if not d.empty:
            disc = d.groupby("date", as_index=False)["excess_5d"].mean().assign(signal_id=D.SIGNAL_ID, version=D.RULES_VERSION)
    except Exception:
        pass
    allo = pd.concat([o for o in (outs[["date", "signal_id", "version", "excess_5d"]] if not outs.empty else None, disc) if o is not None and not o.empty],
                     ignore_index=True) if (not outs.empty or not disc.empty) else pd.DataFrame(columns=["date", "signal_id", "version", "excess_5d"])
    allo["version"] = allo["version"].astype(str)
    if allo.empty:
        return log
    allo["date"] = pd.to_datetime(allo["date"])
    for i, r in log[log["verdict"].fillna("") == ""].iterrows():
        d0 = pd.Timestamp(r["date"])
        # same version only: after a sign flip the new version is a different strategy and can't judge the old one.
        win = allo[(allo["signal_id"] == r["subject"]) & (allo["version"] == str(r["version"])) & (allo["date"] > d0)]
        win = win.sort_values("date").head(HORIZON)
        if len(win) < HORIZON:
            continue
        o = float(win["excess_5d"].mean())
        log.at[i, "outcome_5d_%"] = 100 * o
        log.at[i, "outcome_n"] = len(win)
        up = r["from_conf"] != r["from_conf"] or r["from_conf"] is None or float(r["to_conf"]) >= float(r["from_conf"])
        if up:
            log.at[i, "verdict"] = "right (raised, then beat SPY)" if o > 0 else "wrong (raised, then lagged SPY)"
        else:
            log.at[i, "verdict"] = "right (lowered, then lagged SPY)" if o <= 0 else "wrong (lowered, then beat SPY)"
    return log


# ---- picks + calibration -----------------------------------------------------------------------

def pick_confidence(snap: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """Tonight's picks from every source, each with its signal's confidence and range."""
    from src.j_ledger import ledger as L
    s = snap.set_index("subject") if not snap.empty else pd.DataFrame()
    rows = []
    preds = _read(L.predictions_path, L.PRED_COLS)
    if not preds.empty:
        last = preds["date"].max()
        for r in preds[preds["date"] == last].itertuples():
            if r.signal_id not in s.index:
                continue
            c = s.loc[r.signal_id]
            rows.append({"date": last, "source": "ledger", "signal_id": r.signal_id, "ticker": r.ticker, "rank": r.rank,
                         **{k: c[k] for k in ("confidence", "band", "edge_mid_%", "edge_low_%", "edge_high_%", "n_results")}})
    # the model's picks: its own record once it has one, else the average of the inputs it used.
    sig_files = sorted(paths.signals_dir.glob("signals_*.csv"))
    if sig_files:
        sig = pd.read_csv(sig_files[-1])
        if "sleeve" in sig.columns:
            sig = sig[sig["sleeve"].fillna("core") != "discovery"]
        if "pick" in sig.columns and sig["pick"].astype(bool).any():
            p = sig[sig["pick"].astype(bool)]
            c = _model_conf(s, str(p["inputs_used"].iloc[0]) if "inputs_used" in p.columns else "")
            for r in p.itertuples():
                rows.append({"date": r.date, "source": "model", "signal_id": "model.combined", "ticker": r.ticker, "rank": r.rank, **c})
    try:
        from src.k_discovery import discovery as D
        dp = _read(D.files()["picks"], D.PICK_COLS)
        if not dp.empty and D.SIGNAL_ID in s.index:
            dp = dp[dp["date"] == dp["date"].max()]
            c = s.loc[D.SIGNAL_ID]
            for i, r in enumerate(dp.itertuples(), start=1):
                rows.append({"date": r.date, "source": "discovery", "signal_id": D.SIGNAL_ID, "ticker": r.ticker, "rank": i,
                             **{k: c[k] for k in ("confidence", "band", "edge_mid_%", "edge_low_%", "edge_high_%", "n_results")}})
    except Exception:
        pass
    out = pd.DataFrame(rows)
    if not out.empty:
        old = _read(picks_path, [])
        if not old.empty:
            old = old[~old["date"].astype(str).isin(set(out["date"].astype(str)))]
            out = pd.concat([old, out], ignore_index=True)
        out.to_csv(picks_path, index=False, float_format="%.4g")
    return out


def _model_conf(s: pd.DataFrame, inputs_used: str) -> dict:
    keys = ("confidence", "band", "edge_mid_%", "edge_low_%", "edge_high_%", "n_results")
    from src.j_ledger.ledger import MIN_RESOLVED
    if "model.combined" in s.index and int(s.loc["model.combined", "n_results"]) >= MIN_RESOLVED:
        return {k: s.loc["model.combined", k] for k in keys}
    feats = [f"input.{x.split('(')[0].strip()}" for x in inputs_used.split(",") if x.strip()]
    feats = [f for f in feats if f in s.index]
    if not feats:
        return {"confidence": np.nan, "band": "LOW", "edge_mid_%": np.nan, "edge_low_%": np.nan, "edge_high_%": np.nan, "n_results": 0}
    g = s.loc[feats]
    c = float(g["confidence"].mean())
    return {"confidence": round(c, 4), "band": band(c), "edge_mid_%": float(g["edge_mid_%"].mean()),
            "edge_low_%": float(g["edge_low_%"].mean()), "edge_high_%": float(g["edge_high_%"].mean()),
            "n_results": int(g["n_results"].min())}


def calibration() -> pd.DataFrame:
    """By confidence band at prediction time: how often the signal's picks actually beat SPY."""
    from src.j_ledger import ledger as L
    hist = _read(hist_path, HIST_COLS)
    outs = _read(L.outcomes_path, L.OUT_COLS)
    if hist.empty or outs.empty:
        return pd.DataFrame()
    hist["date"] = hist["date"].astype(str)
    outs["date"] = pd.to_datetime(outs["date"]).dt.strftime("%Y-%m-%d")
    m = outs.merge(hist, left_on=["date", "signal_id", "version"], right_on=["date", "subject", "version"], how="inner")
    if m.empty:
        return pd.DataFrame()
    g = m.groupby("band").agg(predictions=("excess_5d", "size"), avg_confidence=("confidence", "mean"),
                              beat_spy=("excess_5d", lambda x: (x > 0).mean()), mean_excess_5d=("excess_5d", "mean"))
    g["avg_confidence_%"] = 100 * g.pop("avg_confidence")
    g["beat_spy_%"] = 100 * g.pop("beat_spy")
    g["mean_excess_5d_%"] = 100 * g.pop("mean_excess_5d")
    return g.reindex([b for b in ("HIGH", "MEDIUM", "LOW") if b in g.index]).reset_index()


# ---- evening entry point -----------------------------------------------------------------------

def update(today: Optional[pd.Timestamp] = None) -> dict:
    from src.j_ledger import ledger as L
    if today is None:
        p = _read(L.predictions_path, L.PRED_COLS)
        today = pd.Timestamp(p["date"].max()) if not p.empty else pd.Timestamp.now().normalize()
    today = pd.Timestamp(today)
    snap = snapshot(today)
    new = log_changes(snap, today)
    picks = pick_confidence(snap, today)
    bands = snap["band"].value_counts().to_dict() if not snap.empty else {}
    bar = float(snap["bar_t"].iloc[0]) if not snap.empty else BASE_BAR
    print(f"  confidence: {len(snap)} signals scored {bands}, bar t {bar:.2f}; {len(new)} logged changes")
    return {"scored": len(snap), "bands": bands, "bar_t": round(bar, 2), "logged": len(new), "picks": len(picks)}
