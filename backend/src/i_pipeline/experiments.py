"""The weekly experiments (research only). Rules, register and results: docs/review/EXPERIMENTS.md.

Each experiment is written down and committed BEFORE it runs, uses only existing inputs and data from before the locked
holdout, and faces one bar set in advance for the whole budget: BUDGET tests, so t >= BAR whatever number this one is.
A pass makes an idea a candidate for the next locked test. It never changes the live system by itself.

Run: Actions > nlp-bakeoff > task `experiment`, or  python scripts/eval/experiment.py --id exp01
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import pandas as pd

from . import target20 as T
from .evaluate import block_stats, pass_bar, to_wide

BUDGET = 24                        # one a week from 2026-12-31 to 2027-06-17; not to be raised
BAR = pass_bar(BUDGET)             # about 2.64
COSTS_EACH_WAY = (0.0005, 0.0025, 0.005)
MAIN_COST = 0.0025                 # what exp01 is judged at: a realistic small-cap cost, not the backtest's 0.05%
MIN_BASKET = 20                    # fewer talked-about names than this on a day -> the day is skipped


# ---- exp01: is the viral-peak warning worth money? ---------------------------------------------------------------

def viral_basket_daily(y: pd.DataFrame, talked: pd.DataFrame, flagged: pd.DataFrame, min_names: int = MIN_BASKET) -> pd.DataFrame:
    """Per decision day: mean 20-day excess return of every talked-about name ("all"), of the same basket without the
    flagged names ("clean"), and of the flagged names alone. A day with nothing flagged has all == clean."""
    y = y.sort_index()
    t = talked.reindex(index=y.index, columns=y.columns).fillna(False).astype(bool) & y.notna()
    f = flagged.reindex(index=y.index, columns=y.columns).fillna(False).astype(bool) & t
    clean = t & ~f
    out = pd.DataFrame({"all": y.where(t).mean(axis=1), "clean": y.where(clean).mean(axis=1), "flagged": y.where(f).mean(axis=1),
                        "n": t.sum(axis=1), "n_flagged": f.sum(axis=1)})
    out = out[(out["n"] >= min_names) & (out["n_flagged"] < out["n"])]
    out["gain"] = out["clean"] - out["all"]
    return out


def judge_viral_basket(d: pd.DataFrame) -> Dict[str, object]:
    """PASS needs both: dropping the flagged names helps (t >= BAR), and what is left beats IWM after MAIN_COST."""
    gain = block_stats(d["gain"], T.HORIZON)
    rows = []
    for c in COSTS_EACH_WAY:
        for k in ("all", "clean"):
            st = block_stats(d[k] - 2 * c, T.HORIZON)       # one round trip per 20-day hold
            rows.append({"basket": "every talked-about name" if k == "all" else "without viral peaks", "cost_each_way_%": 100 * c,
                         "mean_20d_vs_IWM_%": 100 * st["ic_mean"], "t": st["ic_t"], "blocks": st["n_blocks"]})
    table = pd.DataFrame(rows)
    left = table[(table["basket"] == "without viral peaks") & np.isclose(table["cost_each_way_%"], 100 * MAIN_COST)].iloc[0]
    helps = bool(gain["ic_t"] == gain["ic_t"] and gain["ic_t"] >= BAR)
    beats = bool(left["mean_20d_vs_IWM_%"] > 0)
    verdict = "PASS" if helps and beats else "FAIL"
    why = ("dropping the flagged names helps, and what is left beats IWM after costs" if helps and beats else
           "dropping the flagged names helps, but what is left still trails IWM after costs: an avoid rule, not a way to make money" if helps else
           "dropping the flagged names does not help by more than luck could explain")
    return {"verdict": verdict, "why": why, "gain_20d_%": 100 * gain["ic_mean"], "gain_t": gain["ic_t"], "blocks": gain["n_blocks"],
            "table": table}


def exp01(fetch: bool = False, verbose: bool = True) -> Dict[str, object]:
    from src.l_nlp.bakeoff import _md
    from . import holdout
    base = T.run(save=False, verbose=verbose, fetch=fetch)
    if "feats_pit" not in base:
        return {"verdict": "NOT RUN", "report": base.get("report", "small-cap data missing")}
    if base["benchmark"] != "IWM":
        return {"verdict": "NOT RUN", "report": "IWM prices missing: the experiment is defined against IWM"}
    feats, y = base["feats_pit"], base["y"]
    holdout.assert_research_safe(y, "exp01")
    need = ("crowd.dd_share_5d", "crowd.top_post_5d")
    gone = [c for c in need if c not in feats.columns or not feats[c].notna().any()]
    if gone:
        return {"verdict": "NOT RUN", "report": f"missing point-in-time data: {', '.join(gone)}"}
    talked = to_wide(feats, need[0]).notna()                  # defined only when the name had a post in the last 5 days
    flagged = T._flag(to_wide(feats, need[1])) == 1.0         # top 10% most popular post, as first seen
    d = viral_basket_daily(y, talked, flagged)
    if d.empty:
        return {"verdict": "NOT RUN", "report": f"no day has {MIN_BASKET} talked-about names with a result"}
    r = judge_viral_basket(d)
    r["report"] = "\n".join([
        "# exp01: is the viral-peak warning worth money?\n",
        f"Decision days {d.index.min().date()} to {d.index.max().date()} ({len(d)} days, {r['blocks']} independent 20-day blocks). "
        f"Typical day: {d['n'].median():.0f} talked-about small caps, {d['n_flagged'].median():.0f} at a viral peak.\n",
        f"**{r['verdict']}**: {r['why']}.\n",
        f"Gain from dropping them: {r['gain_20d_%']:+.2f}% per 20 days, t {r['gain_t']:.2f} (bar {BAR:.2f}).",
        f"Flagged names alone: {100 * d['flagged'].mean():+.2f}% per 20 days vs IWM, before costs.\n",
        _md(r["table"], 2),
        "In-sample: the viral-peak effect was found on this same stretch of data, so a pass here is a candidate, not proof."])
    return r


EXPERIMENTS: Dict[str, Callable[..., Dict[str, object]]] = {"exp01": exp01}
