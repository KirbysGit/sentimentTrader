"""
20-day crowd target (research only, pre-registered in docs/TARGET_20D_PREREG.md): re-tests the viral-peak lead with
point-in-time (first-seen) engagement and grades the pre-registered family scores against 20 trading days from the
next open minus IWM, on tradable small caps, before the locked holdout. From backend/:

  python scripts/eval/target20_eval.py            # refresh the small-cap universe/prices, then test
  python scripts/eval/target20_eval.py --no-fetch # test what is on disk
  python scripts/eval/target20_eval.py --public   # print the report only (number tables)

Report: data/pipeline/target20/latest.md. Run on GitHub: Actions > nlp-bakeoff > task target20.
"""
import argparse
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))

from src.i_pipeline import target20  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--public", action="store_true")
    a = ap.parse_args()
    res = target20.run(fetch=not a.no_fetch, verbose=not a.public)
    print(res["report"])


if __name__ == "__main__":
    main()
