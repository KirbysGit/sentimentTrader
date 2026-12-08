"""Evening step `graph`: keep the stored layers of the stock graph up to date. Each part catches its own
errors (a site being down costs that layer one evening; the inputs keep using the last stored edges).

  industry   GICS sectors / sub-industries (free constituents list, weekly)
  people     SEC Form 3/4/5 data sets: directors and officers per company (new quarters only)
  tenk       SEC 10-K text: customers / suppliers / partners / competitors (RTSA_GRAPH_10K_MIN minutes a night,
             default 6; the backfill of past years runs from Actions > nlp-bakeoff > graph_eval)

RTSA_GRAPH=0 turns the step off. The correlation layer needs no download: it is computed from prices when the
feature store is built.
"""
from __future__ import annotations

import json
import os

import pandas as pd

from . import industry, people, store, tenk


def enabled() -> bool:
    return os.getenv("RTSA_GRAPH", "1").strip().lower() not in ("0", "false", "no", "off")


def refresh(tenk_budget_min: float | None = None, verbose: bool = True) -> str:
    if tenk_budget_min is None:
        tenk_budget_min = float(os.getenv("RTSA_GRAPH_10K_MIN", "6"))
    status = {}
    for name, fn in (("industry", industry.refresh), ("people", lambda: people.refresh(verbose=verbose)),
                     ("tenk", lambda: tenk.refresh(budget_min=tenk_budget_min, verbose=verbose))):
        try:
            status[name] = fn()
        except Exception as ex:
            status[name] = f"failed: {type(ex).__name__}: {str(ex)[:120]}"
            if verbose:
                print(f"  graph {name} failed: {ex}")
    try:
        s = store.summary()
        status["layers"] = ", ".join(f"{r.layer} {r.stock_links:,} links" for r in s.itertuples())
        store.graph_dir.mkdir(parents=True, exist_ok=True)
        (store.graph_dir / "status.json").write_text(json.dumps({"as_of": str(pd.Timestamp.now()), **status}, indent=1))
    except Exception as ex:
        status["layers"] = f"summary failed: {ex}"
    return "; ".join(f"{k}: {v}" for k, v in status.items())
