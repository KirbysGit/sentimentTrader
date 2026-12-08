"""
Luck re-rank: every input and lead we have tried, judged together with a false-discovery-rate check
(statsmodels, Benjamini-Hochberg) and a block-bootstrap data-snooping test (arch SPA / StepM).
Research only: never looks at the locked holdout window. From backend/:

  python scripts/eval/luck_eval.py             # core S&P 500 inputs + small-cap inputs + the four leads
  python scripts/eval/luck_eval.py --no-smallcap
  python scripts/eval/luck_eval.py --public    # print the report only

Report: data/pipeline/luck/latest.md (+ tests_YYYY-MM-DD.csv with every test).
"""
import argparse
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))

from src.i_pipeline import luck_eval  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-smallcap", action="store_true")
    ap.add_argument("--fetch", action="store_true", help="refresh the small-cap universe + prices first")
    ap.add_argument("--public", action="store_true")
    a = ap.parse_args()
    res = luck_eval.run(verbose=not a.public, smallcap=not a.no_smallcap, fetch=a.fetch)
    print(res["report"])


if __name__ == "__main__":
    main()
