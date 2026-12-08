"""Luck tests: a second opinion on the pass bar, from two standard free libraries.

The pass bar (evaluate.pass_bar) is a Bonferroni-style t threshold that rises with the number of inputs tested.
It answers "could ANY of these have passed by luck?" and is deliberately strict. Two extra views, side by side:

  1. False discovery rate (statsmodels, Benjamini-Hochberg). Each test's t becomes a one-sided p-value, then a
     q-value: "if we accept every input with q at or below this one, about q of them are flukes". q <= FDR_Q
     (10%) is the line. Less strict than the bar when several inputs look good at once; never looser than
     chance when nothing works.
  2. Data-snooping test across the whole family (arch, Hansen's SPA and Romano-Wolf StepM). It resamples
     whole weeks of every input's results at once (a block bootstrap, so streaks and the fact that inputs move
     together are kept) and asks: is the BEST of these really better than doing nothing (zero edge, i.e. SPY)?
     spa_p is that chance-of-a-fluke for the family; StepM names the inputs that individually survive at 10%.

Inputs: a table of per-period results (rows = non-overlapping periods, e.g. 5-day blocks of OOS rank IC or
weekly average excess returns; columns = candidates; higher = better). A period where a candidate had no
data counts as 0 (no edge), which is the honest default for sparse inputs.

None of this changes PASS / PARKED. It is reported next to the bar (evening report, input_luck.csv) and in
the research re-rank (luck_eval.py). Research use must already be clipped before the locked holdout window.
"""
from __future__ import annotations

from statistics import NormalDist
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

from . import paths

FDR_Q = 0.10          # accepted share of flukes among the inputs we call real
STEPM_SIZE = 0.10     # family-wise error rate for StepM (same 10% as evaluate.FAMILY_ALPHA)
REPS = 1000
SEED = 7
_N = NormalDist()

luck_path = paths.pipeline_dir / "input_luck.csv"


def p_from_t(t, two_sided: bool = False) -> np.ndarray:
    """Normal-approximation p-value of a t-stat. One-sided (t > 0 is good) unless two_sided."""
    t = np.asarray(t, dtype=float)
    p = np.array([1 - _N.cdf(x) if x == x else np.nan for x in (np.abs(t) if two_sided else t)])
    return np.minimum(1.0, 2 * p) if two_sided else p


def bh_qvalues(p: Iterable[float]) -> np.ndarray:
    """Benjamini-Hochberg q-values (statsmodels). NaN p-values stay NaN and don't count as tests."""
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(list(p), dtype=float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        q[ok] = multipletests(p[ok], alpha=FDR_Q, method="fdr_bh")[1]
    return q


def add_fdr(df: pd.DataFrame, t_col: str = "t", two_sided: bool = False, prefix: str = "") -> pd.DataFrame:
    """Adds p, q_bh and bh_pass columns for the t-stats in t_col (every row is one test of the same family)."""
    out = df.copy()
    out[f"{prefix}p"] = p_from_t(out[t_col], two_sided=two_sided)
    out[f"{prefix}q_bh"] = bh_qvalues(out[f"{prefix}p"])
    out[f"{prefix}bh_pass"] = out[f"{prefix}q_bh"] <= FDR_Q
    return out


def block_means(daily: pd.DataFrame, block: int) -> pd.DataFrame:
    """Daily (overlapping-label) series -> means over consecutive non-overlapping blocks of `block` rows."""
    d = daily.sort_index()
    return d.groupby(np.arange(len(d)) // max(int(block), 1)).mean()


def snooping_test(perf: pd.DataFrame, block_size: int = 4, reps: int = REPS, seed: int = SEED,
                  size: float = STEPM_SIZE) -> Dict[str, object]:
    """SPA p-value for 'the best candidate beats zero' and the StepM survivors. perf: periods x candidates,
    higher = better (a missing period counts as 0). Columns with no variation are dropped (nothing to test)."""
    from arch.bootstrap import SPA, StepM
    x = perf.astype(float).fillna(0.0)
    x = x.loc[:, x.std(ddof=1) > 0]
    if x.shape[1] == 0 or len(x) < 10:
        return {"spa_p": np.nan, "spa_p_lower": np.nan, "best": None, "survivors": [], "n_candidates": int(x.shape[1]),
                "n_periods": int(len(x))}
    losses = -x                                    # arch wants losses: lower is better
    bench = pd.Series(0.0, index=x.index)          # the benchmark: no edge (hold SPY)
    spa = SPA(bench, losses, block_size=block_size, reps=reps, seed=seed)
    spa.compute()
    st = StepM(bench, losses, size=size, block_size=block_size, reps=reps, seed=seed)
    st.compute()
    pv = spa.pvalues
    return {"spa_p": float(pv["consistent"]), "spa_p_lower": float(pv["lower"]),
            "best": str(x.mean().idxmax()), "survivors": [str(s) for s in st.superior_models],
            "n_candidates": int(x.shape[1]), "n_periods": int(len(x))}


def inputs_luck(status_now: pd.DataFrame, oos_daily: pd.DataFrame, horizon: int = 5,
                window_months: int = 12) -> pd.DataFrame:
    """Luck columns for every input of a walk-forward evaluation (evaluate.EvalResult): BH q-value of its
    12-month OOS t, and whether StepM keeps it on the last `window_months` of signed OOS IC (5-day blocks)."""
    s = add_fdr(status_now[["feature", "status", "oos_ic_12m", "oos_t_12m", "oos_blocks_12m"]].copy(), "oos_t_12m")
    last = oos_daily.index.max()
    recent = oos_daily[oos_daily.index >= last - pd.DateOffset(months=window_months)]
    recent = recent.dropna(axis=1, how="all")
    test = snooping_test(block_means(recent, horizon)) if recent.shape[1] else {"spa_p": np.nan, "survivors": []}
    s["stepm_keep"] = s["feature"].isin(test.get("survivors") or [])
    s["family_spa_p"] = test.get("spa_p")
    s["family_best"] = test.get("best")
    s["as_of"] = last.date().isoformat() if last == last else None
    return s.sort_values("p", na_position="last").reset_index(drop=True)


def save_inputs_luck(res) -> Optional[pd.DataFrame]:
    """Evening (monthly re-check): write input_luck.csv. Never raises: the luck view must not stop picks."""
    try:
        t = inputs_luck(res.status_now, res.oos_daily)
        paths.ensure_dirs()
        t.to_csv(luck_path, index=False)
        n_bh, n_st = int(t["bh_pass"].sum()), int(t["stepm_keep"].sum())
        print(f"  luck tests: {n_bh} input(s) with q <= {FDR_Q:.0%}, {n_st} kept by StepM, "
              f"family SPA p {t['family_spa_p'].iloc[0] if len(t) else float('nan'):.2f}")
        return t
    except Exception as ex:
        print(f"  luck tests skipped ({type(ex).__name__}: {ex})")
        return None


def load_inputs_luck() -> pd.DataFrame:
    return pd.read_csv(luck_path) if luck_path.exists() else pd.DataFrame()
