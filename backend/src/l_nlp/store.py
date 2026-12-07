"""Score cache + the nightly scoring step.

data/nlp/scores_<judge>.csv.gz holds one row per text the judge has read:
    text_id, kind, created_at, tone, hype, model, scored_at
A text is never re-scored unless the judge's model name changes (then the old rows are kept aside under
scores_<judge>__<old model>.csv.gz, so a model swap is its own experiment).

The nightly step goes newest text first, so today's posts and headlines are always judged before any
backfill, and stops at its time budget (RTSA_NLP_BUDGET_MIN, default 20 minutes for all judges together).
The heavy judges share whatever the cheap ones leave. History fills in a bit more every night.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import judges as J
from .texts import all_texts, nlp_dir

COLS = ["text_id", "kind", "created_at", "tone", "hype", "model", "scored_at"]
DEFAULT_BUDGET_MIN = 20.0


def scores_path(judge: str):
    return nlp_dir / f"scores_{judge}.csv.gz"


def load_scores(judge: str) -> pd.DataFrame:
    p = scores_path(judge)
    if not p.exists():
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(p, dtype={"text_id": str, "model": str})
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce", format="mixed")
    return df


def save_scores(judge: str, df: pd.DataFrame) -> None:
    nlp_dir.mkdir(parents=True, exist_ok=True)
    df = df.drop_duplicates("text_id", keep="last").copy()
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce", format="mixed")
    df = df.sort_values("created_at")
    df.to_csv(scores_path(judge), index=False, compression="gzip", float_format="%.4f")


def _universe() -> Optional[List[str]]:
    """Tickers worth judging news for: recent S&P 500 members plus the legacy list (ETFs, Reddit favourites)."""
    from src.i_pipeline import paths as P
    from src.i_pipeline.universe import TRADABLE
    uni = set(TRADABLE)
    try:
        if P.membership_path.exists():
            m = pd.read_csv(P.membership_path).tail(500)
            for s in m["tickers"].astype(str):
                uni.update(t.strip().upper().replace(".", "-") for t in s.split(","))
    except Exception:
        pass
    return sorted(uni)


def score_judge(judge: J.Judge, texts: pd.DataFrame, budget_s: float, max_texts: Optional[int] = None,
                verbose: bool = True) -> Dict:
    """Score texts (newest first) this judge hasn't read yet, until the budget runs out. Saves as it goes."""
    old = load_scores(judge.name)
    if len(old) and "model" in old.columns:
        stale = old["model"].astype(str) != judge.model
        if stale.any():
            for mdl, g in old[stale].groupby("model"):
                g.to_csv(nlp_dir / f"scores_{judge.name}__{str(mdl).replace('/', '_')}.csv.gz", index=False,
                         compression="gzip")
            old = old[~stale]
    todo = texts[~texts["text_id"].isin(set(old["text_id"]))]
    if max_texts is not None:
        todo = todo.head(max_texts)
    t0 = time.time()
    done, new_rows, failures = 0, [], 0
    bs = judge.batch_size
    last_save = t0
    for i in range(0, len(todo), bs):
        if time.time() - t0 > budget_s:
            break
        chunk = todo.iloc[i:i + bs]
        judge.last_failed = None
        sc = judge.score(list(chunk["text"]))
        if judge.last_failed is not None and judge.last_failed.any():
            # failed requests stay pending for the next run instead of being saved as "no opinion".
            keep = ~judge.last_failed
            chunk, sc = chunk[keep], sc[keep]
            failures += int((~keep).sum())
            if not len(chunk):
                continue
        new_rows.append(pd.DataFrame({
            "text_id": chunk["text_id"].values, "kind": chunk["kind"].values, "created_at": pd.to_datetime(chunk["created_at"], utc=True).values,
            "tone": sc[:, 0], "hype": sc[:, 1], "model": judge.model,
            "scored_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }))
        done += len(chunk)
        if time.time() - last_save > 300:      # save every 5 minutes so a killed job keeps its work
            save_scores(judge.name, pd.concat([old] + new_rows, ignore_index=True))
            last_save = time.time()
    if new_rows:
        save_scores(judge.name, pd.concat([old] + new_rows, ignore_index=True))
    left = len(texts) - len(old) - done
    r = {"judge": judge.name, "scored": done, "total_scored": len(old) + done, "left": max(left, 0),
         "failed": failures, "seconds": round(time.time() - t0, 1)}
    if verbose:
        rate = done / max(r["seconds"], 0.1)
        print(f"  nlp {judge.name:10s} +{done:,} texts ({rate:.1f}/s), {r['total_scored']:,} scored, {r['left']:,} left")
    return r


def run(judges: Optional[List[str]] = None, budget_min: Optional[float] = None, max_texts: Optional[int] = None,
        backfill_tickers: bool = True, verbose: bool = True) -> Dict[str, Dict]:
    """Nightly step: score new texts with every available judge inside one time budget."""
    from .texts import load_posts, post_tickers
    budget_min = float(os.getenv("RTSA_NLP_BUDGET_MIN", DEFAULT_BUDGET_MIN)) if budget_min is None else budget_min
    t_end = time.time() + budget_min * 60
    names = judges or J.default_judges()
    texts = all_texts(_universe())
    # keep the post -> ticker mapping complete (one-off backfill, then only new posts).
    try:
        post_tickers(load_posts(), backfill=backfill_tickers)
    except Exception as ex:
        if verbose:
            print(f"  nlp: post ticker backfill failed ({type(ex).__name__}: {ex})")
    out = {}
    avail = []
    for n in names:
        j = J.get(n)
        if not j.available():
            out[n] = {"judge": n, "skipped": "not available (package, model or API key missing)"}
            continue
        avail.append(j)
    light = [j for j in avail if not j.heavy]
    heavy = [j for j in avail if j.heavy]
    for j in light:
        out[j.name] = _safe(j, texts, max(t_end - time.time(), 0), max_texts, verbose)
    for k, j in enumerate(heavy):
        share = max(t_end - time.time(), 0) / max(len(heavy) - k, 1)   # even split of what's left
        out[j.name] = _safe(j, texts, share, max_texts, verbose)
    return out


def _safe(j, texts, budget_s, max_texts, verbose):
    try:
        return score_judge(j, texts, budget_s, max_texts, verbose)
    except Exception as ex:   # one broken model (download blocked, OOM) must not stop the others
        if verbose:
            print(f"  nlp {j.name}: FAILED {type(ex).__name__}: {str(ex)[:200]}")
        return {"judge": j.name, "error": f"{type(ex).__name__}: {str(ex)[:150]}"}


def summary(res: Dict[str, Dict]) -> str:
    parts = []
    for n, r in res.items():
        if "skipped" in r:
            continue
        if "error" in r:
            parts.append(f"{n} FAILED")
        else:
            parts.append(f"{n} +{r['scored']} ({r['left']} left)")
    return ", ".join(parts) or "no judge available"
