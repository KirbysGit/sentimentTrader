import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

# tests never reach the real social sites (src/a_social/collect.py): the evening step's social collectors are off
# unless a test turns them on explicitly with social=True and fakes the network.
os.environ.setdefault("RTSA_SOCIAL", "0")
