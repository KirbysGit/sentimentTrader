"""Signal ledger: every signal's own live paper record, and the self-correcting weights that come from it.

A *signal* is one way of picking stocks:
  input.<feature>    each cross-sectional input in the feature store (e.g. input.price.mom_12_1):
                     rank the universe by sign * feature, buy the top N. The sign is the one the
                     walk-forward evaluator learned for that month, so nothing here peeks ahead.
  model.combined     the evening model's picks (only on days when at least one input passes).

Each signal has an ID and a VERSION. The version is a short hash of everything that defines it (the
feature, the learned sign, the rule, LEDGER_RULES_VERSION), so when a sign flips or the model's recipe
changes, the new version starts a fresh record and the old one stays in the books.

Every evening:
  1. record   today's picks for every signal                        -> data/ledger/predictions.csv
  2. resolve  picks made >= 6 trading days ago, now that their 5-day
              result is known: basket return minus SPY (same label
              the backtest uses: next open -> open 5 days later)    -> data/ledger/outcomes.csv
  3. score    each (signal, version): count, mean 5-day excess,
              hit rate, t-stat, running P&L                         -> data/ledger/scorecard.csv
  4. weigh    weight multiplier from the recent record; signals
              that keep losing are DOWNWEIGHTED or PARKED, and come
              back once their record turns positive again           -> data/ledger/status.csv, events.csv
  5. guard    evidence tier (UNPROVEN / PROMISING / CONFIRMED) against a t-stat bar that rises
              with the number of signals tested (multiple-testing guard, add_evidence)

The model (run.daily) multiplies each passing input's weight by its ledger multiplier and drops PARKED
ones. That's the loop: a backtest gets an input in the door, its live record decides whether it stays.

Paper P&L: each daily prediction is a 5-day position, so a signal holds 5 overlapping baskets. Its
running P&L is the sum of (5-day excess / 5) over resolved predictions, i.e. the excess return of
putting 1/5 of the money into each day's basket.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.i_pipeline import paths
from src.i_pipeline.evaluate import LABEL
from src.i_pipeline.labels import HORIZON

LEDGER_RULES_VERSION = "1"
TOP_N = 10
MIN_NAMES = 30            # skip a day if fewer names have a value (too thin to rank)
RECENT_N = 60             # predictions in the "recent record" window (~3 months of trading days)
MIN_RESOLVED = 20         # below this a signal is WARMING_UP and its weight is left alone
PARK_T = -1.5             # recent t-stat at or below this -> PARKED (weight 0)
RETURN_T = 0.0            # a PARKED signal needs its recent t back above this to return

PRED_COLS = ["date", "signal_id", "version", "origin", "sign", "ticker", "rank", "score"]
OUT_COLS = ["date", "signal_id", "version", "origin", "n_picks", "excess_5d", "universe_excess_5d",
            "vs_universe_5d", "hit_rate", "resolved_on"]

predictions_path = paths.ledger_dir / "predictions.csv"
outcomes_path = paths.ledger_dir / "outcomes.csv"
scorecard_path = paths.ledger_dir / "scorecard.csv"
status_path = paths.ledger_dir / "status.csv"
events_path = paths.ledger_dir / "events.csv"


def version_of(signal_id: str, definition: str) -> str:
    raw = f"{signal_id}|{definition}|rules={LEDGER_RULES_VERSION}|top={TOP_N}"
    return hashlib.sha1(raw.encode()).hexdigest()[:8]


def _read(path, cols) -> pd.DataFrame:
    if path.exists():
        d = pd.read_csv(path)
        if not d.empty:
            d["date"] = pd.to_datetime(d["date"])
            return d
    return pd.DataFrame(columns=cols)


# ---- 1. record ---------------------------------------------------------------------------------

def _signs_for(dates: List[pd.Timestamp], status_now: Optional[pd.DataFrame],
               history: Optional[pd.DataFrame]) -> Dict[pd.Timestamp, Dict[str, float]]:
    """Feature sign per date: the walk-forward month's sign from input_status_history.csv (learned on
    data before that month), else the current input_status.csv sign for the latest month."""
    out = {}
    hist = {}
    if history is not None and not history.empty:
        for m, g in history.groupby("month"):
            hist[str(m)] = dict(zip(g["feature"], g["sign"]))
    now = dict(zip(status_now["feature"], status_now["sign"])) if status_now is not None and not status_now.empty else {}
    for d in dates:
        out[d] = hist.get(d.strftime("%Y-%m"), now)
    return out


def _sparse_features() -> set:
    try:
        from src.i_pipeline import sources  # noqa: F401  (registers sources)
        from src.i_pipeline.registry import catalog
        c = catalog()
        return set(c.loc[c["sparse"], "feature"])
    except Exception:
        return set()


def input_predictions(feats: pd.DataFrame, dates: List[pd.Timestamp], signs: Dict[pd.Timestamp, Dict[str, float]],
                      origin: str = "live") -> pd.DataFrame:
    """Top-N picks per (date, input). Rank is by sign * feature within that day's universe."""
    sparse = _sparse_features()
    rows = []
    for d in dates:
        day = feats[feats["date"] == d]
        if day.empty:
            continue
        for f, sgn in signs.get(d, {}).items():
            if f not in day.columns or not sgn or sgn != sgn:
                continue
            v = pd.to_numeric(day[f], errors="coerce")
            ok = v.notna()
            if ok.sum() < MIN_NAMES:
                continue
            s = (sgn * v[ok]).rank(pct=True)
            if f in sparse:   # event inputs: only stocks that actually had the event, never zero-padding
                s = s[(sgn * v[ok]) > 0]
            top = s.sort_values(ascending=False).head(TOP_N)
            sid = f"input.{f}"
            ver = version_of(sid, f"sign={int(sgn)}")
            for rank, (i, sc) in enumerate(top.items(), start=1):
                rows.append({"date": d, "signal_id": sid, "version": ver, "origin": origin, "sign": int(sgn),
                             "ticker": day.at[i, "ticker"], "rank": rank, "score": round(float(sc), 4)})
    return pd.DataFrame(rows, columns=PRED_COLS)


def model_predictions(signals: Optional[pd.DataFrame]) -> pd.DataFrame:
    """The evening model's own picks (signals_YYYYMMDD.csv). No picks (nothing passes) -> no rows: the
    live strategy is holding SPY that day, which by definition has zero excess."""
    if signals is None or signals.empty or "pick" not in signals.columns:
        return pd.DataFrame(columns=PRED_COLS)
    if "sleeve" in signals.columns:   # discovery rows have their own record (src/k_discovery)
        signals = signals[signals["sleeve"].fillna("core") != "discovery"]
    p = signals[signals["pick"].astype(bool)].copy()
    if p.empty:
        return pd.DataFrame(columns=PRED_COLS)
    recipe = str(p["inputs_used"].iloc[0]) if "inputs_used" in p.columns else ""
    sid = "model.combined"
    return pd.DataFrame({"date": pd.to_datetime(p["date"]), "signal_id": sid, "version": version_of(sid, recipe),
                         "origin": "live", "sign": 1, "ticker": p["ticker"], "rank": p["rank"],
                         "score": p["score"].round(4)})[PRED_COLS]


def record(preds: pd.DataFrame) -> int:
    """Append predictions; re-recording the same (date, signal) replaces it (re-runs are safe). A live
    record also replaces a replayed one for the same day."""
    if preds.empty:
        return 0
    paths.ensure_dirs()
    old = _read(predictions_path, PRED_COLS)
    key_new = set(zip(preds["date"], preds["signal_id"]))
    if not old.empty:
        keep = ~pd.Series(list(zip(old["date"], old["signal_id"])), index=old.index).isin(key_new)
        old = old[keep]
    out = (pd.concat([old, preds], ignore_index=True) if not old.empty else preds.copy()).sort_values(["date", "signal_id", "rank"])
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(predictions_path, index=False)
    return len(preds)


# ---- 2. resolve --------------------------------------------------------------------------------

def resolve(feats: pd.DataFrame, today: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Score every (date, signal, version) whose 5-day label is now known. Returns the newly resolved rows."""
    preds = _read(predictions_path, PRED_COLS)
    if preds.empty:
        return pd.DataFrame(columns=OUT_COLS)
    outs = _read(outcomes_path, OUT_COLS)
    done = set(zip(outs["date"], outs["signal_id"], outs["version"])) if not outs.empty else set()
    lab = feats[["date", "ticker", LABEL]].dropna(subset=[LABEL])
    if lab.empty:
        return pd.DataFrame(columns=OUT_COLS)
    known_dates = set(lab["date"].unique())
    univ = lab.groupby("date")[LABEL].mean()
    lab_idx = lab.set_index(["date", "ticker"])[LABEL]
    today = today or feats["date"].max()
    rows = []
    for (d, sid, ver), g in preds.groupby(["date", "signal_id", "version"]):
        if (d, sid, ver) in done or d not in known_dates:
            continue
        r = lab_idx.reindex(list(zip([d] * len(g), g["ticker"]))).to_numpy(dtype=float)
        r = r[~np.isnan(r)]
        if len(r) == 0:
            continue
        ex = float(r.mean())
        ue = float(univ.get(d, np.nan))
        rows.append({"date": d, "signal_id": sid, "version": ver, "origin": g["origin"].iloc[0], "n_picks": len(r),
                     "excess_5d": ex, "universe_excess_5d": ue, "vs_universe_5d": ex - ue,
                     "hit_rate": float((r > 0).mean()), "resolved_on": pd.Timestamp(today).strftime("%Y-%m-%d")})
    new = pd.DataFrame(rows, columns=OUT_COLS)
    if not new.empty:
        out = (pd.concat([outs, new], ignore_index=True) if not outs.empty else new.copy()).sort_values(["date", "signal_id"])
        out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
        out.to_csv(outcomes_path, index=False, float_format="%.6g")
    return new


# ---- 3. score + 4. weigh -----------------------------------------------------------------------

def _t_stat(x: pd.Series) -> float:
    """t of the mean using non-overlapping 5-prediction blocks (daily 5-day results overlap)."""
    x = x.dropna().to_numpy()
    if len(x) < 2 * HORIZON:
        return np.nan
    b = pd.Series(x).groupby(np.arange(len(x)) // HORIZON).mean()
    sd = b.std(ddof=1)
    return float(b.mean() / sd * np.sqrt(len(b))) if sd and sd > 0 else np.nan


def multiplier(t_recent: float, n: int, was_parked: bool) -> tuple:
    """(status, weight multiplier) from the recent record.
        n < MIN_RESOLVED      WARMING_UP    1.0   (too early to judge; the backtest's verdict stands)
        t <= PARK_T           PARKED        0.0
        t < 0                 DOWNWEIGHTED  1 + t/|PARK_T| ... linear from 1 at t=0 to 0 at PARK_T
        t >= 0                ACTIVE        1.0
    A PARKED signal stays parked until its recent t is back above RETURN_T (no flapping)."""
    if n < MIN_RESOLVED or t_recent != t_recent:
        return "WARMING_UP", 1.0
    if t_recent <= PARK_T or (was_parked and t_recent <= RETURN_T):
        return "PARKED", 0.0
    if t_recent < 0:
        return "DOWNWEIGHTED", round(float(1 + t_recent / abs(PARK_T)), 3)
    return "ACTIVE", 1.0


def scorecard(today: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    outs = _read(outcomes_path, OUT_COLS)
    if outs.empty:
        return pd.DataFrame()
    prev = pd.read_csv(status_path) if status_path.exists() else pd.DataFrame(columns=["signal_id", "version", "status"])
    prev_status = {(r.signal_id, r.version): r.status for r in prev.itertuples()}
    preds = _read(predictions_path, PRED_COLS)
    first_seen = preds.groupby(["signal_id", "version"])["date"].min() if not preds.empty else pd.Series(dtype="datetime64[ns]")
    last_pred = preds.groupby(["signal_id", "version"])["date"].max() if not preds.empty else pd.Series(dtype="datetime64[ns]")
    rows = []
    for (sid, ver), g in outs.sort_values("date").groupby(["signal_id", "version"]):
        x = g["excess_5d"].astype(float)
        rec = x.tail(RECENT_N)
        live = g[g["origin"] == "live"]["excess_5d"].astype(float)
        t_rec = _t_stat(rec)
        status, mult = multiplier(t_rec, len(g), prev_status.get((sid, ver)) == "PARKED")
        rows.append({
            "signal_id": sid, "version": ver, "status": status, "weight_mult": mult,
            "n_resolved": len(g), "n_live": len(live),
            "first_pred": pd.Timestamp(first_seen.get((sid, ver), g["date"].min())).date().isoformat(),
            "last_pred": pd.Timestamp(last_pred.get((sid, ver), g["date"].max())).date().isoformat(),
            "mean_excess_5d_%": 100 * x.mean(), "hit_rate_%": 100 * float((x > 0).mean()),
            "paper_pnl_%": 100 * x.sum() / HORIZON, "t_all": _t_stat(x),
            "recent_mean_5d_%": 100 * rec.mean(), "t_recent": t_rec,
            "live_pnl_%": 100 * live.sum() / HORIZON if len(live) else 0.0,
            "vs_universe_5d_%": 100 * g["vs_universe_5d"].astype(float).mean(),
        })
    card = pd.DataFrame(rows)
    card = add_evidence(card)
    card = card.sort_values(["status", "t_recent"], ascending=[True, False])
    paths.ensure_dirs()
    card.to_csv(scorecard_path, index=False, float_format="%.4g")
    _log_events(prev, card, today)
    card[["signal_id", "version", "status", "weight_mult", "n_resolved", "t_recent"]].to_csv(status_path, index=False)
    return card


def add_evidence(card: pd.DataFrame) -> pd.DataFrame:
    """Multiple-testing guard. The more signal versions the ledger has judged, the higher the t-stat a
    signal's whole record needs before we call it CONFIRMED (pass_bar: 2.0 for one test, ~2.8 for 37,
    ~3.1 for 100). Below that it is at most PROMISING (t >= 2) however good it looks: with dozens of
    signals, a few will look great by luck alone. Weights are unaffected; the report and the confidence
    scores use this tier."""
    from src.i_pipeline.evaluate import T_PASS, pass_bar
    if card.empty:
        return card
    judged = card["n_resolved"] >= MIN_RESOLVED
    n = int(judged.sum())
    bar = pass_bar(max(n, 1))
    t = card["t_all"].astype(float)
    card["n_tested"] = n
    card["hurdle_t"] = round(bar, 2)
    card["evidence"] = np.where(~judged, "UNPROVEN", np.where(t >= bar, "CONFIRMED", np.where(t >= T_PASS, "PROMISING", "UNPROVEN")))
    return card


def _log_events(prev: pd.DataFrame, card: pd.DataFrame, today) -> None:
    when = pd.Timestamp(today or pd.Timestamp.now()).strftime("%Y-%m-%d")
    p = {(r.signal_id, r.version): r.status for r in prev.itertuples()}
    known_ids = set(prev["signal_id"]) if not prev.empty else set()
    ev = []
    for r in card.itertuples():
        old = p.get((r.signal_id, r.version))
        if old is None:
            what = "new version" if r.signal_id in known_ids else "new signal"
            if r.signal_id in known_ids or not prev.empty:
                ev.append({"date": when, "signal_id": r.signal_id, "version": r.version, "from": "", "to": r.status,
                           "reason": f"{what}, {r.n_resolved} resolved predictions"})
        elif old != r.status:
            ev.append({"date": when, "signal_id": r.signal_id, "version": r.version, "from": old, "to": r.status,
                       "reason": f"recent t {r.t_recent:+.2f} over {min(r.n_resolved, RECENT_N)} predictions, "
                                 f"weight x{r.weight_mult:.2f}"})
    if ev:
        new = pd.DataFrame(ev)
        if events_path.exists():
            new = pd.concat([pd.read_csv(events_path), new], ignore_index=True)
        new.to_csv(events_path, index=False)


def multipliers() -> Dict[str, float]:
    """feature name -> weight multiplier for the model, for the version that matches the feature's *current*
    learned sign. A version with no resolved record yet (e.g. right after a sign flip) is WARMING_UP -> 1.0."""
    if not scorecard_path.exists():
        return {}
    card = pd.read_csv(scorecard_path)
    if card.empty:
        return {}
    by_ver = {(r.signal_id, r.version): float(r.weight_mult) for r in card.itertuples()}
    now, _ = _load_status()
    if now is None or now.empty:
        return {}
    out = {}
    for f, sgn in zip(now["feature"], now["sign"]):
        if not sgn or sgn != sgn:
            continue
        sid = f"input.{f}"
        out[f] = by_ver.get((sid, version_of(sid, f"sign={int(sgn)}")), 1.0)
    return out


def current_card(card: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One row per signal: the version of its most recent prediction (the one the model uses tonight).
    A current version with no resolved record yet shows as WARMING_UP with weight 1."""
    card = pd.read_csv(scorecard_path) if card is None and scorecard_path.exists() else card
    preds = _read(predictions_path, PRED_COLS)
    if preds.empty:
        return pd.DataFrame() if card is None else card.iloc[0:0]
    cur = preds.sort_values("date").groupby("signal_id").tail(1)[["signal_id", "version"]]
    if card is None or card.empty:
        out = cur.copy()
    else:
        out = cur.merge(card, on=["signal_id", "version"], how="left")
    if "status" not in out.columns:
        out["status"], out["weight_mult"], out["n_resolved"] = np.nan, np.nan, np.nan
    out["status"] = out["status"].fillna("WARMING_UP")
    out["weight_mult"] = out["weight_mult"].fillna(1.0)
    out["n_resolved"] = out["n_resolved"].fillna(0).astype(int)
    return out


def todays_events(today) -> pd.DataFrame:
    if not events_path.exists():
        return pd.DataFrame()
    e = pd.read_csv(events_path)
    return e[e["date"] == pd.Timestamp(today).strftime("%Y-%m-%d")]


# ---- evening entry point -----------------------------------------------------------------------

def _load_status():
    now = pd.read_csv(paths.input_status_path) if paths.input_status_path.exists() else None
    hist = pd.read_csv(paths.input_status_history_path) if paths.input_status_history_path.exists() else None
    return now, hist


NEW_SIGNAL_REPLAY_DAYS = 120   # a newly added input gets the same ~6-month replayed record the first run got


def _backfill_new_signals(feats: pd.DataFrame, now, hist) -> int:
    """Inputs added after the ledger started (e.g. insider, congress) have no record. Replay them alone
    over the last NEW_SIGNAL_REPLAY_DAYS so they don't sit in WARMING_UP for a month."""
    have = _read(predictions_path, PRED_COLS)
    if have.empty or now is None or now.empty:
        return 0
    known = set(have["signal_id"])
    new = [f for f in now["feature"] if f"input.{f}" not in known and f in feats.columns]
    if not new:
        return 0
    dates = [pd.Timestamp(d) for d in sorted(feats["date"].unique())[-(NEW_SIGNAL_REPLAY_DAYS + 1):-1]]
    signs = {d: {f: s for f, s in sg.items() if f in new} for d, sg in _signs_for(dates, now, hist).items()}
    n = record(input_predictions(feats, dates, signs, origin="replay"))
    print(f"  ledger: replayed {len(new)} new input(s) over {len(dates)} days ({n} picks)")
    return n


def update(feats: Optional[pd.DataFrame] = None, signals: Optional[pd.DataFrame] = None,
           replay_days: int = 0) -> dict:
    """Record today's predictions for every signal, resolve old ones, rescore, reweigh.
    replay_days > 0 also (re)builds the record for that many past trading days from the walk-forward
    signs (origin='replay'), so the ledger has a track record from day one."""
    from src.i_pipeline.build import load_features
    feats = load_features() if feats is None else feats
    feats = feats.copy()
    feats["date"] = pd.to_datetime(feats["date"])
    last = feats["date"].max()
    now, hist = _load_status()
    n = 0
    if replay_days:
        dates = sorted(feats["date"].unique())[-(replay_days + 1):-1]
        have = _read(predictions_path, PRED_COLS)
        live_dates = set(have.loc[have["origin"] == "live", "date"]) if not have.empty else set()
        dates = [pd.Timestamp(d) for d in dates if pd.Timestamp(d) not in live_dates]
        n += record(input_predictions(feats, dates, _signs_for(dates, now, hist), origin="replay"))
    n += _backfill_new_signals(feats, now, hist)
    n += record(input_predictions(feats, [last], _signs_for([last], now, None), origin="live"))
    if signals is None:
        sp = paths.signals_dir / f"signals_{last:%Y%m%d}.csv"
        signals = pd.read_csv(sp) if sp.exists() else None
    n += record(model_predictions(signals))
    new = resolve(feats, today=last)
    card = scorecard(today=last)
    cur = current_card(card if not card.empty else None)
    counts = cur["status"].value_counts().to_dict() if not cur.empty else {}
    print(f"  ledger: recorded {n} picks, resolved {len(new)} predictions; signals by status {counts}")
    return {"recorded": n, "resolved": len(new), "status_counts": counts, "as_of": last.date().isoformat()}
