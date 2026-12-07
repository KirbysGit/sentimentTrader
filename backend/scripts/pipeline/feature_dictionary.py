"""Regenerate the feature dictionary (docs/FEATURES.md + data/pipeline/feature_dictionary.csv).

    python scripts/pipeline/feature_dictionary.py          # uses the feature store on disk if there is one
Run it in any pull request that adds or changes an input (CLAUDE.md rule)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.i_pipeline import dictionary, paths  # noqa: E402

feats = None
if paths.features_path.exists():
    from src.i_pipeline.build import load_features
    feats = load_features()
d = dictionary.build(feats)
dictionary.save(d)
print(f"wrote {dictionary.write_markdown(d)} ({len(d)} inputs)")
