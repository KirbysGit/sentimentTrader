"""
Paper trading step on its own (Alpaca PAPER account, fake money only). From backend/:

  python scripts/pipeline/run_paper_trade.py            # trade tonight's signals (model picks or SPY baseline)
  python scripts/pipeline/run_paper_trade.py --dry-run  # only log what it would do
  python scripts/pipeline/run_paper_trade.py --status   # account, positions, kill switch, book
  python scripts/pipeline/run_paper_trade.py --kill     # kill switch on + close everything
  python scripts/pipeline/run_paper_trade.py --resume   # kill switch off (trading resumes next run)

Rules: src/h_trade/config.py. Logs: data/trading/paper_decisions.csv, paper_runs.csv, paper_equity.csv.
"""
import argparse
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))

from src.h_trade import paper_trader  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="log decisions, place no orders")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--kill", action="store_true", help="kill switch on, cancel orders, close all positions")
    ap.add_argument("--resume", action="store_true", help="kill switch off")
    a = ap.parse_args()
    if a.status:
        for k, v in paper_trader.status().items():
            print(f"{k}: {v}")
    elif a.kill:
        print(paper_trader.kill_now())
    elif a.resume:
        print("kill switch cleared." if paper_trader.clear_kill_switch() else "kill switch was already off.")
    else:
        print(paper_trader.run_paper_trading(dry_run=a.dry_run))


if __name__ == "__main__":
    main()
