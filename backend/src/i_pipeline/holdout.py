"""Locked holdout: a stretch of future market days that no research, tuning or input selection may look at.

Why: we test 30+ inputs against only weeks of Reddit/options history, so some will look good by luck, and every
backtest we have already run has been "seen" by whoever tuned the rules. The only data nobody has looked at yet
is data that hasn't happened. So the holdout is the 26 weeks starting HOLDOUT_START. When it is over, the
frozen procedure is scored on it once, and that one number is the honest answer to "does this beat SPY?".

What is enforced in code:
  * research / backtests (run.research, backtest.run_portfolio, backtest.score_ic, evaluate.walk_forward_eval
    unless live=True) raise HoldoutViolation if they are handed a label that falls in the window.
    clip_for_research() cuts a feature store so it is safe: holdout dates dropped, and the labels of the last
    days before the window (whose 5-day return reaches into it) blanked.
  * the live evening job is allowed to use every day (it has to, to make tonight's picks); that is the
    procedure running, not research. Treat the live status table / ledger as monitoring, never as a reason to
    change a rule during the window.
  * data/holdout/lock.json records the window and a fingerprint of the procedure (pass bar, windows, max
    correlation, top N, list of inputs) the first time anything runs. Moving the window raises. Changing the
    procedure during the window is allowed but logged to data/holdout/changes.csv and printed in the final
    test, since it means the holdout no longer tests the procedure as it was locked.
  * final_test() runs once, only after the window's labels are all known, and writes final_result.json.
    A second run needs force=True and is marked as a re-run.
  * tests/test_holdout.py pins the dates, so moving them also shows up as a changed test in review.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import paths

HOLDOUT_START = "2026-12-07"   # first Monday after the holdout was set up (Dec 3 2026): nothing from here on was seen
HOLDOUT_END = "2027-06-07"     # exclusive. 26 weeks = 26 non-overlapping 5-day labels.
FINAL_TEST_READY = "2027-06-17"  # the last label in the window needs ~5 trading days + the next open to resolve

holdout_dir = paths.data_dir / "holdout"
lock_path = holdout_dir / "lock.json"
changes_path = holdout_dir / "changes.csv"
final_result_path = holdout_dir / "final_result.json"
final_report_path = holdout_dir / "final_report.md"

_final_test_active = False


class HoldoutViolation(RuntimeError):
    pass


def start() -> pd.Timestamp:
    return pd.Timestamp(HOLDOUT_START)


def end() -> pd.Timestamp:
    return pd.Timestamp(HOLDOUT_END)


def in_window(dates) -> np.ndarray:
    d = pd.DatetimeIndex(pd.to_datetime(dates))
    return np.asarray((d >= start()) & (d < end()))


def _label_cols(df: pd.DataFrame):
    return [c for c in df.columns if c.startswith("y_")]


def label_cutoff() -> pd.Timestamp:
    """First date whose label may reach into the window. A label runs from the next open to the open HORIZON
    days later (HORIZON + 1 trading days); 2 extra business days cover market holidays."""
    from .labels import HORIZON
    return start() - pd.offsets.BDay(HORIZON + 3)


def clip_for_research(feats: pd.DataFrame) -> pd.DataFrame:
    """A copy of the feature store that research may use: rows on/after HOLDOUT_START dropped, and labels
    blanked from label_cutoff() on (their 5-day return is measured inside the window)."""
    out = feats[pd.to_datetime(feats["date"]) < start()].copy()
    mask = pd.to_datetime(out["date"]) >= label_cutoff()
    for c in _label_cols(out):
        out.loc[mask, c] = np.nan
    return out


def assert_research_safe(labels, what: str = "research") -> None:
    """Raise if labels (a date-indexed wide frame, or a long frame with date + y_ columns) reveal anything in
    the window or the days just before it whose label reaches into it."""
    if _final_test_active:
        return
    if isinstance(labels, pd.DataFrame) and "date" in labels.columns:
        ycols = _label_cols(labels)
        if not ycols:
            return
        known = labels[ycols].notna().any(axis=1)
        dates = pd.to_datetime(labels.loc[known, "date"])
    elif isinstance(labels, (pd.DataFrame, pd.Series)):
        known = labels.notna().any(axis=1) if isinstance(labels, pd.DataFrame) else labels.notna()
        dates = pd.to_datetime(labels.index[known.values])
    else:
        return
    if len(dates) and (dates >= label_cutoff()).any():
        first = pd.Timestamp(dates[dates >= label_cutoff()].min()).date()
        raise HoldoutViolation(
            f"{what} was given labels from {first}, which reach into the locked holdout ({HOLDOUT_START} to {HOLDOUT_END}). "
            "Use holdout.clip_for_research(feats) first. Only holdout.final_test() may score the window.")


# ---------- lock + procedure fingerprint ----------

def procedure() -> Dict:
    """Everything that defines the frozen procedure. A change here during the window gets logged."""
    from . import backtest, combine, evaluate
    from .registry import catalog
    return {
        "T_PASS": evaluate.T_PASS, "MIN_BLOCKS": evaluate.MIN_BLOCKS,
        "FAMILY_ALPHA": getattr(evaluate, "FAMILY_ALPHA", None),
        "PASS_BAR_MODE": os.getenv("RTSA_PASS_BAR", "adaptive").strip().lower(), "EMBARGO": evaluate.EMBARGO,
        "TRAIN_LOOKBACK_MONTHS": evaluate.TRAIN_LOOKBACK_MONTHS, "STATUS_WINDOW_MONTHS": evaluate.STATUS_WINDOW_MONTHS,
        "MAX_CORR": combine.MAX_CORR, "TOP_N": backtest.TOP_N, "COST_BPS_PER_SIDE": backtest.COST_BPS_PER_SIDE,
        "inputs": tested_inputs(catalog()),
    }


def tested_inputs(cat: pd.DataFrame) -> list:
    """Inputs the procedure actually tests: every registered feature, minus the NLP judges on the bench (their
    sources say unavailable, so they never reach the feature store or the pass bar)."""
    try:
        from src.l_nlp.judges import JUDGES, default_judges
        on = set(default_judges())
        off = {f"nlp_{j}" for j in JUDGES if j not in on}
    except Exception:
        off = set()
    return sorted(cat.loc[~cat["source"].isin(off), "feature"].tolist())


# Deliberate procedure changes made during the window, with the reason. check_lock() writes each one to changes.csv
# once (the first time the procedure fingerprint moves after it), so the final test lists them next to the result.
KNOWN_CHANGES = [
    ("2026-12-09", "benched the `conviction` NLP judge: its 8 nlp_conviction.* inputs left the tested set (it rates "
                   "r/SecurityAnalysis as more hype than r/wallstreetbets, so it misreads today's posts). Code kept; "
                   "the fingerprint also stops counting the already-benched zeroshot/llm judges."),
]


def fingerprint(proc: Optional[Dict] = None) -> str:
    return hashlib.sha256(json.dumps(proc or procedure(), sort_keys=True).encode()).hexdigest()[:12]


def check_lock(note: str = "") -> Dict:
    """Create the lock on first use; afterwards refuse a moved window and log procedure changes."""
    holdout_dir.mkdir(parents=True, exist_ok=True)
    proc = procedure()
    fp = fingerprint(proc)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if not lock_path.exists():
        lock = {"start": HOLDOUT_START, "end": HOLDOUT_END, "locked_at": now, "fingerprint": fp, "procedure": proc}
        lock_path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
        print(f"  holdout locked: {HOLDOUT_START} to {HOLDOUT_END} (procedure {fp})")
        return lock
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if (lock["start"], lock["end"]) != (HOLDOUT_START, HOLDOUT_END):
        raise HoldoutViolation(
            f"holdout window in code ({HOLDOUT_START} to {HOLDOUT_END}) differs from the lock "
            f"({lock['start']} to {lock['end']}, set {lock['locked_at']}). The window can't be moved.")
    last_fp = lock["fingerprint"]
    if changes_path.exists():
        prev = pd.read_csv(changes_path)
        if not prev.empty:
            last_fp = str(prev["fingerprint"].iloc[-1])
    if fp != last_fp and pd.Timestamp.now() < end():
        before = lock["procedure"]
        diff = sorted(k for k in set(before) | set(proc) if before.get(k) != proc.get(k))
        if "inputs" in diff:
            gone = sorted(set(before.get("inputs", [])) - set(proc.get("inputs", [])))
            added = sorted(set(proc.get("inputs", [])) - set(before.get("inputs", [])))
            diff = [d for d in diff if d != "inputs"] + [f"inputs (-{len(gone)} +{len(added)})"]
        logged = " || ".join(pd.read_csv(changes_path)["note"].astype(str)) if changes_path.exists() else ""
        known = [f"{d}: {txt}" for d, txt in KNOWN_CHANGES if f"{d}: {txt}" not in logged]
        note = " | ".join([n for n in [note] + known if n])
        row = pd.DataFrame([{"at": now, "fingerprint": fp, "changed": ", ".join(diff), "note": note}])
        if changes_path.exists():
            row = pd.concat([pd.read_csv(changes_path), row], ignore_index=True)
        row.to_csv(changes_path, index=False)
        print(f"  holdout: procedure changed during the window ({', '.join(diff)}); logged to {changes_path.name}")
    return lock


# ---------- the one final test ----------

def _check_coverage(feats: pd.DataFrame, label: str) -> None:
    """Refuse (without using up the one clean run) unless the store has resolved labels across the window."""
    d = pd.to_datetime(feats.loc[feats[label].notna(), "date"])
    have = pd.DatetimeIndex(d[(d >= start()) & (d < end())].unique())
    expected = pd.bdate_range(start(), end() - pd.Timedelta(days=1))
    last_needed = end() - pd.offsets.BDay(3)
    if len(have) < 0.9 * len(expected) or (len(have) and have.max() < last_needed) or not len(have):
        last = have.max().date() if len(have) else "none"
        raise HoldoutViolation(
            f"the feature store has resolved labels on {len(have)} of ~{len(expected)} window days (last: {last}). "
            "Refresh the data (daily run / build_features) first; the final test was NOT used up.")


def final_test(force: bool = False, feats: Optional[pd.DataFrame] = None, today: Optional[pd.Timestamp] = None) -> Dict:
    """Score the frozen walk-forward procedure on the holdout window. Runs once."""
    global _final_test_active
    today = pd.Timestamp(today or pd.Timestamp.now().normalize())
    if today < pd.Timestamp(FINAL_TEST_READY):
        raise HoldoutViolation(f"the holdout runs until {HOLDOUT_END}; the final test opens on {FINAL_TEST_READY}.")
    if final_result_path.exists() and not force:
        raise HoldoutViolation(f"the final test already ran ({final_result_path}). Re-running is force=True and is "
                               "recorded as a re-run: a second look is no longer a clean test.")
    lock = check_lock("final test")
    from .backtest import random_baseline, run_portfolio, summarize
    from .build import load_features
    from .evaluate import LABEL, block_stats, to_wide, walk_forward_eval
    from .run import _strategies

    feats = load_features() if feats is None else feats
    _check_coverage(feats, LABEL)
    _final_test_active = True
    try:
        res = walk_forward_eval(feats, verbose=False, live=True)
        strategies, _, y = _strategies(feats, res)
        win = y[(y.index >= start()) & (y.index < end())]
        rows = []
        main = None
        for name, score in strategies.items():
            s = score[(score.index >= start()) & (score.index < end())]
            p = run_portfolio(s, win)
            if name == "combined: all passing inputs":
                main = p
            rows.append(summarize(p, name))
        if main is not None and not main.empty:
            rows.append(summarize(main[["date", "universe_excess"]].assign(excess=main["universe_excess"], cost=0.0),
                                  "baseline: buy the whole universe"))
            rnd = random_baseline(win, list(main["date"]))
            pct = float((rnd < main["excess"].mean()).mean() * 100)
        else:
            pct = float("nan")
        # each input's own OOS IC inside the window, for the ones that were PASS when the window opened.
        hist = res.monthly
        opening = hist[hist["month"] == start().strftime("%Y-%m")]
        passing = list(opening.loc[opening["status"] == "PASS", "feature"])
        oos = res.oos_daily[(res.oos_daily.index >= start()) & (res.oos_daily.index < end())]
        inputs = [{"feature": f, **block_stats(oos[f])} for f in passing if f in oos.columns]
    finally:
        _final_test_active = False

    changes = pd.read_csv(changes_path).to_dict("records") if changes_path.exists() else []
    result = {
        "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rerun": final_result_path.exists(),
        "window": [HOLDOUT_START, HOLDOUT_END],
        "locked_procedure": lock["fingerprint"], "procedure_now": fingerprint(),
        "procedure_changes_during_window": changes,
        "strategies": rows, "model_beats_random_pct": pct,
        "inputs_passing_at_open": inputs,
    }
    holdout_dir.mkdir(parents=True, exist_ok=True)
    final_result_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    lines = [f"# Holdout final test ({HOLDOUT_START} to {HOLDOUT_END})", "",
             f"Ran {result['ran_at']}{' (RE-RUN: not a clean test any more)' if result['rerun'] else ''}. "
             f"Procedure locked as {lock['fingerprint']}, now {result['procedure_now']}.", ""]
    if changes:
        lines += [f"**The procedure changed {len(changes)} time(s) during the window**, so this tests a mix of versions:", ""]
        lines += [f"* {c['at']}: {c['changed']}" for c in changes] + [""]
    lines += ["| strategy | weeks | annual excess vs SPY % | t | hit rate % | worst month | worst month excess % |",
              "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r.get('strategy')} | {r.get('weeks', '')} | {r.get('annual_excess_%', float('nan')):.2f} | "
                     f"{r.get('t_stat', float('nan')):.2f} | {r.get('hit_rate_%', float('nan')):.0f} | "
                     f"{r.get('worst_month', '')} | {r.get('worst_month_excess_%', float('nan')):.2f} |")
    lines += ["", f"Combined model beats {pct:.0f}% of random 10-stock portfolios on the same weeks.", ""]
    final_report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  wrote {final_result_path} and {final_report_path}")
    return result
