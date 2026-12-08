"""
Meme language + crowd spread report (WSB slang reader, spread/virality features, 1/2/5-day horizons).
Research only: never looks at the locked holdout window. From backend/:

  python scripts/eval/meme_eval.py              # score new posts with the meme + hype_rules judges, then report
  python scripts/eval/meme_eval.py --no-score   # report only
  python scripts/eval/meme_eval.py --public     # print only number tables (for public CI logs)

Report: data/pipeline/meme_eval/latest.md (the private copy also has example posts).
"""
import argparse
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))

from src.l_nlp import meme_eval, store  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--budget-min", type=float, default=30.0)
    ap.add_argument("--public", action="store_true", help="print tables only, no example posts")
    a = ap.parse_args()
    if not a.no_score:
        print(store.summary(store.run(judges=["meme", "hype_rules"], budget_min=a.budget_min)))
    res = meme_eval.run()
    print(res["report"] if a.public else res["full_report"])


if __name__ == "__main__":
    main()
