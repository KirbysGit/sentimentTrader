"""
Storage-only social archive (src/a_social/collect.py): wide Reddit (whole posts + comments with author ids),
Stocktwits public streams, Bluesky search. Feeds nothing live (feature freeze until the holdout ends).

Runs as its OWN step of the nightly workflow, after collection and the evening steps, so it can never delay or
break them. From backend/:

  python scripts/pipeline/run_social.py                 # all collectors, RTSA_SOCIAL_BUDGET_MIN (25) minutes in total
  python scripts/pipeline/run_social.py --budget-min 5  # shorter

Prints counts only, plus why a collector stopped early (rate limit, HTTP status; the Actions log is public) and writes data/reports/social_latest.json for the nightly health
check. Always exits 0: a collector that fails is reported, never fatal.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget-min", type=float, default=None)
    a = ap.parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv(backend_dir.parent / ".env")
        load_dotenv(backend_dir / ".env")
    except Exception:
        pass
    from src.a_social import collect
    from src.i_pipeline import paths
    if not collect.enabled():
        print("social archive off (RTSA_SOCIAL=0)")
        return 0
    run_id = os.getenv("RUN_STARTED") or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    try:
        res = collect.run(budget_min=a.budget_min)
    except Exception as ex:      # collect.run already catches per collector; this is the last net
        res = {"all": {"rows": 0, "status": "failed", "detail": f"{type(ex).__name__}: {str(ex)[:150]}"}}
    for k, v in res.items():
        why = f"  ({str(v.get('detail', ''))[:110]})" if v.get("status") != "ok" and v.get("detail") else ""
        print(f"  {k:15s} {v.get('status', '?'):8s} {v.get('rows', 0):6d} rows  {v.get('seconds', '')}s{why}")
    try:
        paths.reports_dir.mkdir(parents=True, exist_ok=True)
        (paths.reports_dir / "social_latest.json").write_text(json.dumps(
            {"run_id": run_id, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "results": res}, indent=1, default=str), encoding="utf-8")
    except Exception as ex:
        print(f"could not write social_latest.json: {ex}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
