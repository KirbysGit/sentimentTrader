"""
Input pipeline CLI (stage i). From rtsa/backend:

  python scripts/pipeline/run_input_pipeline.py fetch      # download free data (prices, FRED, earnings, options/reddit snapshots)
  python scripts/pipeline/run_input_pipeline.py research   # rebuild store, score every input, backtest, write report
  python scripts/pipeline/run_input_pipeline.py daily      # fetch + build + monthly re-check + today's ranked signals

Outputs land in data/market/ and data/pipeline/ (both git-ignored). Does not touch the reddit collector
or paper trading.
"""
import argparse
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))

from src.i_pipeline import run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fetch", "research", "daily"])
    ap.add_argument("--no-fetch", action="store_true", help="daily: skip downloads, use data on disk")
    ap.add_argument("--no-options", action="store_true", help="fetch: skip the options snapshot (slowest step)")
    a = ap.parse_args()
    if a.cmd == "fetch":
        from src.i_pipeline.fetch import fetch_all
        fetch_all(options=not a.no_options)
    elif a.cmd == "research":
        print(run.research())
    else:
        run.daily(fetch=not a.no_fetch)


if __name__ == "__main__":
    main()
