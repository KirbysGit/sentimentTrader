"""
Small-cap re-test: point-in-time Russell 2000 universe (free iShares IWM holdings), crowd / meme / reaction
inputs at 1/2/5 days, and the four leads of the nightly watchlist as event studies vs SPY and IWM.
Research only: never looks at the locked holdout window. From backend/:

  python scripts/eval/smallcap_eval.py --fetch     # download the member list + small-cap prices, then test
  python scripts/eval/smallcap_eval.py             # test what is on disk
  python scripts/eval/smallcap_eval.py --public    # print the report only (number tables, no tickers' posts)

Report: data/pipeline/smallcap/latest.md. Priors for the leads watchlist: data/pipeline/smallcap/lead_priors.csv.
"""
import argparse
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))

from src.i_pipeline import smallcap_eval  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--start", default=smallcap_eval.FEATURE_START, help="first feature date")
    a = ap.parse_args()
    res = smallcap_eval.run(fetch=a.fetch, verbose=not a.public, feature_start=a.start)
    print(res["report"])


if __name__ == "__main__":
    main()
