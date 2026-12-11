"""
Social variant bake-off: plain mentions vs attention/focus vs tone vs tone relative to the author, all through
the same funnel (src/l_nlp/variants.py). Research only: never looks at the locked holdout window. From backend/:

  python scripts/eval/social_variants.py                       # author backfill (20 min) + core universe report
  python scripts/eval/social_variants.py --universe both       # + the small-cap universe (needs its prices on disk)
  python scripts/eval/social_variants.py --authors-min 0       # skip the author backfill
  python scripts/eval/social_variants.py --bluesky-backfill-min 120   # first walk Bluesky history (resumable)

Reports: data/pipeline/social_variants/latest_<universe>.md (tables only, no post texts, so the public log
prints the same thing).
"""
import argparse
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))

from src.l_nlp import variants  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", choices=["core", "smallcap", "both"], default="core")
    ap.add_argument("--authors-min", type=float, default=20.0, help="minutes of Reddit author backfill (Arctic Shift)")
    ap.add_argument("--bluesky-backfill-min", type=float, default=0.0, help="minutes of Bluesky history backfill")
    ap.add_argument("--bluesky-start", default="2026-02-01")
    ap.add_argument("--public", action="store_true", help="kept for symmetry with the other eval scripts")
    a = ap.parse_args()
    if a.authors_min > 0:
        from src.a_social.reddit_authors import backfill
        try:
            print("reddit authors:", backfill(budget_s=60 * a.authors_min))
        except Exception as ex:
            print(f"reddit author backfill stopped: {type(ex).__name__}: {str(ex)[:150]}")
    if a.bluesky_backfill_min > 0:
        from src.a_social.bluesky import backfill as bsky_backfill
        from src.a_social.watchlist import universe
        from src.i_pipeline.holdout import start
        end = (start() - __import__("pandas").Timedelta(days=1)).date().isoformat()
        print("bluesky backfill:", bsky_backfill(a.bluesky_start, end, universe(), budget_s=60 * a.bluesky_backfill_min))
    unis = ["core", "smallcap"] if a.universe == "both" else [a.universe]
    tables = {}
    for u in unis:
        try:
            # every universe searched counts in the same multiple-testing family (bar + walk-forward count)
            res = variants.run(universe=u, family_mult=len(unis))
            tables[u] = res["table"]
            print(res["report"])
        except Exception as ex:
            print(f"{u} universe skipped: {type(ex).__name__}: {str(ex)[:200]}")
    if len(unis) > 1 and tables:
        from src.l_nlp.bakeoff import _md
        allt = variants.combine_family(tables)
        if len(allt):
            allt.to_csv(variants.out_dir / "all_universes_latest.csv", index=False)
            top = allt.reindex(allt["t"].abs().sort_values(ascending=False).index).head(12)
            print(f"\n# One family across {len(tables)} universes ({len(allt)} tests, bar |t| >= {allt['bar'].iloc[0]})\n")
            print(_md(top[["universe", "feature", "horizon", "t", "resid_t", "q_bh", "bh_pass", "clears_bar"]
                          + [c for c in ("status",) if c in top]]))


if __name__ == "__main__":
    main()
