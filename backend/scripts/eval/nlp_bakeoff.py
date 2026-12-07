"""
NLP bake-off: score Reddit posts + headlines with every judge, then compare the judges on the pre-holdout
sample. From backend/:

  python scripts/eval/nlp_bakeoff.py                         # score (20 min budget) + report
  python scripts/eval/nlp_bakeoff.py --budget-min 240        # longer scoring run (backfill history)
  python scripts/eval/nlp_bakeoff.py --judges vader,hype_rules --no-score
  python scripts/eval/nlp_bakeoff.py --public                # print only the number tables (for public CI logs)

Report: data/pipeline/nlp_bakeoff/latest.md (includes example texts; the --public print leaves them out).
"""
import argparse
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))

from src.l_nlp import bakeoff, store  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judges", default="", help="comma list (default: all available)")
    ap.add_argument("--budget-min", type=float, default=None)
    ap.add_argument("--max-texts", type=int, default=None, help="cap per judge (quick tries)")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--public", action="store_true", help="print tables only, no example texts")
    a = ap.parse_args()
    judges = [j for j in a.judges.split(",") if j] or None
    if not a.no_score:
        print(store.summary(store.run(judges=judges, budget_min=a.budget_min, max_texts=a.max_texts)))
    res = bakeoff.run(judges=judges)
    print(res["report"] if a.public else res["full_report"])


if __name__ == "__main__":
    main()
