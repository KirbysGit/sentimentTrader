"""The evening steps that follow the 6 PM Reddit/price collection (src/orchestrator.py).

    1. snapshots   options chains + earnings calendar (no free history: a missed evening is lost for good)
    1a. social     storage-only social archive: wide Reddit (whole posts + comments, author ids, more subreddits),
                   Stocktwits public streams, Bluesky search (src/a_social/collect.py). Feeds nothing live.
    1b. nlp        NLP bake-off: every judge (vader, hype rules, FinBERT, zero-shot, small LLM) reads new Reddit
                   posts + headlines within a time budget (src/l_nlp); each judge becomes its own input
    1c. altdata    insider Form 4, congress trades, Wikipedia views, FINRA short interest (each on its own)
    1d. graph      stock relationship graph: GICS industries, shared directors/officers (SEC Forms 3/4/5) and
                   10-K supply-chain links (src/m_graph); the model step turns it into graph.* inputs
    2. model       free data refresh, feature store, monthly input re-check (+ luck tests: false discovery rate
                   and data-snooping test, src/i_pipeline/luck.py), tonight's ranked signals
    2b. checks     pandera data checks: feature store shape, raw feeds fresh, inputs that went quiet
                   (src/i_pipeline/checks.py); WARN/FAIL go to the top of the report, the run carries on
    3. segments    monthly: each input's weight by size / sector / market regime, shrunk when data is thin
    4. ledger      every signal's picks recorded, old picks scored vs SPY, weights updated
    4b. smallcap   point-in-time Russell 2000 list (monthly, free iShares files) + small-cap prices (Yahoo)
    5. discovery   lesser-known names with accelerating Reddit/news attention, in their own simulated sleeve
    5b. leads      small-cap leads watchlist: insider clusters, spread to new subreddits, news shrugs, viral-top
                   avoid flag; confidence per pick, each lead re-weighted by its own record (src/k_discovery/leads.py)
    6. confidence  confidence + range for every signal and pick, confidence log, multiple-testing bar
    7. paper       Alpaca PAPER account: model picks, or the SPY-hold baseline when nothing passes
    8. shadow      exit-rule options A / B / C simulated on the same picks (src/h_trade/shadow.py)
    9. report      data/reports/evening_YYYYMMDD.md: predicted / happened / changed

The full picture, in plain language: docs/ARCHITECTURE.md (repo root).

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
                dry_run: bool = False, segments: Optional[bool] = None, discovery: Optional[bool] = None,
                confidence: Optional[bool] = None, nlp: Optional[bool] = None,
                altdata: Optional[bool] = None, leads: Optional[bool] = None,
                social: Optional[bool] = None) -> Dict[str, str]:
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    results: Dict[str, str] = {}
    state = {}
    # the new steps follow the step they extend unless set explicitly.
    segments = model if segments is None else segments
    discovery = ledger if discovery is None else discovery
    confidence = ledger if confidence is None else confidence
    if leads is None:
        from src.k_discovery.leads import enabled as _leads_on
        leads = ledger and _leads_on()
    nlp = (model and os.getenv("RTSA_NLP", "1").strip().lower() not in ("0", "false", "no", "off")) if nlp is None else nlp

    if snapshots:
        def _snap():
            from src.i_pipeline.fetch import snapshot_all
            return "; ".join(f"{k}: {v}" for k, v in snapshot_all().items())
        _step(results, "snapshots", _snap)

    if social is None:
        from src.a_social.collect import enabled as _social_on
        social = fetch and _social_on()
    if social:
        def _social():
            # storage only (feature freeze): fills data/social_archive/, never the feature store or the book
            from src.a_social.collect import run as social_run, summary as social_summary
            return social_summary(social_run())
        _step(results, "social", _social)

    if nlp:
        def _nlp():
            from src.l_nlp.store import run, summary
            if fetch:
                # tonight's headlines first, so they are judged before the model builds tonight's features
                # (the model step's own fetch then finds nothing new). A failed fetch must not stop the scoring.
                try:
                    from src.i_pipeline.fetch import fetch_alpaca_news
                    fetch_alpaca_news()
                except Exception as ex:
                    print(f"  nlp: news fetch failed ({type(ex).__name__}: {ex}), scoring what is on disk")
            return summary(run())
        _step(results, "nlp", _nlp)

    if altdata is None:
        altdata = model and fetch
    if altdata:
        def _alt():
            from src.i_pipeline.fetch import fetch_alt
            return "; ".join(f"{k}: {v}" for k, v in fetch_alt().items())
        _step(results, "altdata", _alt)

        def _graph():
            # stock relationship graph: GICS industries, directors/officers (SEC Forms 3/4/5), 10-K supply links
            # (src/m_graph). The model step then builds the graph.* inputs from it. RTSA_GRAPH=0 turns it off.
            from src.m_graph.refresh import enabled as graph_on, refresh
            return refresh() if graph_on() else "off (RTSA_GRAPH=0)"
        _step(results, "graph", _graph)

    if model:
        def _model():
            from src.i_pipeline.run import daily
            out, feats = daily(fetch=fetch, options=False, return_feats=True)
            state["feats"] = feats
            n = int(out["pick"].sum()) if "pick" in out.columns else 0
            return f"{n} picks" if n else "no input passes -> hold SPY"
        _step(results, "model", _model)

    if model:
        def _dictionary():
            from src.i_pipeline import dictionary
            d = dictionary.build(state.get("feats"))
            dictionary.save(d)
            return f"{len(d)} inputs, {int((d['backtest_status'] == 'PASS').sum())} passing"
        _step(results, "dictionary", _dictionary)

    if model and os.getenv("RTSA_CHECKS", "1").strip().lower() not in ("0", "false", "no", "off"):
        def _checks():
            # pandera checks on tonight's feature store + raw feed freshness; problems go to the report, never stop the run
            from src.i_pipeline import checks
            return checks.summary(checks.run(state.get("feats")))
        _step(results, "checks", _checks)

    if segments:
        def _segments():
            from src.j_ledger.segments import refresh
            return refresh(feats=state.get("feats"))
        _step(results, "segments", _segments)

    if ledger:
        def _ledger():
            from src.j_ledger import ledger as L
            rd = replay_days
            if rd is None:
                rd = 0 if L.predictions_path.exists() else FIRST_RUN_REPLAY_DAYS
            r = L.update(feats=state.get("feats"), replay_days=rd)
            return f"{r['recorded']} picks recorded, {r['resolved']} resolved, {r['status_counts']}"
        _step(results, "ledger", _ledger)

    if discovery:
        def _discovery():
            from src.k_discovery.discovery import update
            r = update(replay_days=replay_days)
            sl = r["sleeve"]
            rec = (f"sleeve {sl['n_picks']} resolved, {sl['mean_excess_5d_%']:+.2f}%/5d vs SPY" if sl.get("n_picks") else "sleeve has no results yet")
            return f"{r['candidates']} accelerating, picks: {', '.join(r['picks']) or 'none'}; {rec}"
        _step(results, "discovery", _discovery)

    if leads and fetch:
        def _smallcap():
            from src.i_pipeline.smallcap import refresh
            return refresh()
        _step(results, "smallcap", _smallcap)

    if leads:
        def _leads():
            from src.k_discovery.leads import update
            r = update()
            if "status" in r:
                return r["status"]
            return (f"flags {r['flags']}, picks: {', '.join(r['picks']) or 'none'}, {r['resolved']} resolved, "
                    f"{r['adjustments']} weight changes")
        _step(results, "leads", _leads)

    if confidence:
        def _confidence():
            from src.j_ledger.confidence import update
            r = update()
            return f"{r['scored']} signals {r['bands']}, bar t {r['bar_t']}, {r['logged']} changes logged"
        _step(results, "confidence", _confidence)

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
