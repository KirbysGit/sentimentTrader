"""Run one registered weekly experiment (docs/review/EXPERIMENTS.md) on pre-holdout data. From backend/:

  python scripts/eval/experiment.py --id exp01            # use the prices on disk
  python scripts/eval/experiment.py --id exp01 --public   # print the report only (number tables, no tickers)

Refuses an id that isn't written down in the register: the plan is committed before the result exists.
"""
import argparse
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))

from src.i_pipeline.experiments import EXPERIMENTS  # noqa: E402

REGISTER = backend_dir.parent / "docs" / "review" / "EXPERIMENTS.md"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--public", action="store_true")
    a = ap.parse_args()
    if f"## {a.id}:" not in REGISTER.read_text(encoding="utf-8"):
        print(f"{a.id} is not in {REGISTER.name}: write the plan down first")
        return 2
    r = EXPERIMENTS[a.id](fetch=a.fetch, verbose=not a.public)
    print(r["report"])
    return 1 if r["verdict"] == "NOT RUN" else 0


if __name__ == "__main__":
    sys.exit(main())
