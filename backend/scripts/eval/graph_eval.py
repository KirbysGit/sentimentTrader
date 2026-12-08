"""
Stock relationship graph re-test: refresh the graph's stored layers (GICS industries, directors/officers from
SEC Forms 3/4/5, supply-chain links from 10-Ks), build the graph inputs and score them at 1/2/5 days vs SPY.
Research only: never looks at the locked holdout window. From backend/:

  python scripts/eval/graph_eval.py --fetch --budget-min 150   # refresh layers (10-K mining up to 150 min), then test
  python scripts/eval/graph_eval.py                            # test what is on disk
  python scripts/eval/graph_eval.py --public                   # print the report only

Needs RTSA_SEC_USER_AGENT for the SEC parts. Report: data/pipeline/graph/latest.md.
"""
import argparse
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))

from src.m_graph import graph_eval  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--budget-min", type=float, default=150.0, help="minutes of 10-K mining when --fetch")
    ap.add_argument("--start", default="2019-01-01", help="first feature date")
    a = ap.parse_args()
    res = graph_eval.run(fetch=a.fetch, budget_min=a.budget_min, verbose=not a.public, start=a.start)
    print(res["report"])


if __name__ == "__main__":
    main()
