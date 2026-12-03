"""
Evening steps by hand (the 6 PM orchestrator runs them automatically after collection). From backend/:

  python scripts/pipeline/run_evening.py                  # snapshots, model, ledger, paper trading, report
  python scripts/pipeline/run_evening.py --snapshots-only # just the options + earnings calendar snapshots
  python scripts/pipeline/run_evening.py --no-fetch       # skip downloads, use data on disk
  python scripts/pipeline/run_evening.py --dry-run        # paper step only logs what it would do
  python scripts/pipeline/run_evening.py --replay 120     # (re)build 120 days of ledger record from walk-forward signs
  python scripts/pipeline/run_evening.py --report-only    # rewrite tonight's report from files on disk
  python scripts/pipeline/run_evening.py --discovery-only # just the discovery watchlist + its sleeve
  python scripts/pipeline/run_evening.py --segments-now   # recompute segment weights now (normally monthly)

Report: data/reports/latest.md
"""
import argparse
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))

from src.evening import run_evening  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshots-only", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--no-snapshots", action="store_true")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--no-paper", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--replay", type=int, default=None, help="ledger + discovery: rebuild this many past days of record")
    ap.add_argument("--discovery-only", action="store_true")
    ap.add_argument("--segments-now", action="store_true")
    a = ap.parse_args()
    if a.segments_now:
        from src.j_ledger.segments import refresh
        print(refresh(force=True))
    elif a.discovery_only:
        run_evening(snapshots=False, model=False, ledger=False, paper=False, report=False, discovery=True,
                    confidence=True, replay_days=a.replay)
    elif a.snapshots_only:
        run_evening(model=False, ledger=False, paper=False, report=False)
    elif a.report_only:
        run_evening(snapshots=False, model=False, ledger=False, paper=False)
    else:
        run_evening(snapshots=not a.no_snapshots, fetch=not a.no_fetch, paper=not a.no_paper,
                    replay_days=a.replay, dry_run=a.dry_run)


if __name__ == "__main__":
    main()
