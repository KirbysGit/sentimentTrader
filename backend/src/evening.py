"""The evening steps that follow the 6 PM Reddit/price collection (src/orchestrator.py).

    1. snapshots   options chains + earnings calendar (no free history: a missed evening is lost for good)
    2. model       free data refresh, feature store, monthly input re-check, tonight's ranked signals
    3. ledger      every signal's picks recorded, old picks scored vs SPY, weights updated
    4. paper       Alpaca PAPER account: model picks, or the SPY-hold baseline when nothing passes
    5. shadow      exit-rule options A / B / C simulated on the same picks (src/h_trade/shadow.py)
    6. report      data/reports/evening_YYYYMMDD.md: predicted / happened / changed

Each step is wrapped on its own: one failing never stops the next, and none of them can break the data
collection that ran before. Run by hand from backend/:  python scripts/pipeline/run_evening.py
Turn the whole thing off for the scheduled run with RTSA_EVENING=0 in .env / the environment.
"""
from __future__ import annotations

import os
import time
import traceback
from datetime import datetime, timezone
from typing import Dict, Optional

import pandas as pd

FIRST_RUN_REPLAY_DAYS = 120   # first ledger run rebuilds ~6 months of record from walk-forward signs


def enabled() -> bool:
    try:
        from dotenv import load_dotenv
        from src.i_pipeline import paths
        load_dotenv(paths.backend_dir.parent / ".env")
        load_dotenv(paths.backend_dir / ".env")
    except Exception:
        pass
    return os.getenv("RTSA_EVENING", "1").strip().lower() not in ("0", "false", "no", "off")


def _step(results: Dict[str, str], name: str, fn):
    t0 = time.time()
    print(f"\n--- evening: {name} ---")
    try:
        out = fn()
        results[name] = f"ok{'' if out is None else f' ({out})'} [{time.time() - t0:.0f}s]"
        return out
    except Exception as ex:
        results[name] = f"FAILED: {type(ex).__name__}: {str(ex)[:150]} [{time.time() - t0:.0f}s]"
        print(f"  evening step {name} failed:")
        traceback.print_exc()
        return None


def run_evening(run_id: Optional[str] = None, snapshots: bool = True, model: bool = True, ledger: bool = True,
                paper: bool = True, shadow: bool = True, report: bool = True, fetch: bool = True, replay_days: Optional[int] = None,
                dry_run: bool = False) -> Dict[str, str]:
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    results: Dict[str, str] = {}
    state = {}

    if snapshots:
        def _snap():
            from src.i_pipeline.fetch import snapshot_all
            return "; ".join(f"{k}: {v}" for k, v in snapshot_all().items())
        _step(results, "snapshots", _snap)

    if model:
        def _model():
            from src.i_pipeline.run import daily
            out, feats = daily(fetch=fetch, options=False, return_feats=True)
            state["feats"] = feats
            n = int(out["pick"].sum()) if "pick" in out.columns else 0
            return f"{n} picks" if n else "no input passes -> hold SPY"
        _step(results, "model", _model)

    if ledger:
        def _ledger():
            from src.j_ledger import ledger as L
            rd = replay_days
            if rd is None:
                rd = 0 if L.predictions_path.exists() else FIRST_RUN_REPLAY_DAYS
            r = L.update(feats=state.get("feats"), replay_days=rd)
            return f"{r['recorded']} picks recorded, {r['resolved']} resolved, {r['status_counts']}"
        _step(results, "ledger", _ledger)

    if paper:
        def _paper():
            from src.h_trade.config import paper_trading as cfg
            if not cfg.get("enabled", True):
                return "disabled in src/h_trade/config.py"
            from src.h_trade.paper_trader import run_paper_trading
            s = run_paper_trading(run_id=run_id, dry_run=dry_run)
            return f"{s.get('status')} ({s.get('mode')}), {s.get('orders', 0)} orders, book ${s.get('book_value', '?')}"
        _step(results, "paper", _paper)

    if shadow and not dry_run:
        def _shadow():
            from src.h_trade.shadow import run_shadow
            r = run_shadow()
            return ", ".join(f"{k}: {v}" for k, v in r.items())
        _step(results, "shadow", _shadow)

    if report:
        def _report():
            from src.j_ledger.report import build_report
            return build_report(steps=dict(results))
        _step(results, "report", _report)

    try:
        from src.i_pipeline import paths
        paths.ensure_dirs()
        log = paths.reports_dir / "evening_runs.csv"
        row = pd.DataFrame([{"run_id": run_id, **results}])
        if log.exists():
            row = pd.concat([pd.read_csv(log), row], ignore_index=True)
        row.to_csv(log, index=False)
    except Exception:
        pass
    print("\n--- evening summary ---")
    for k, v in results.items():
        print(f"  {k:10s} {v}")
    return results
