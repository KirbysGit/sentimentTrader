import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

# tests never reach the real social sites (src/a_social/collect.py): the evening step's social collectors are off
# unless a test turns them on explicitly with social=True and fakes the network.
os.environ.setdefault("RTSA_SOCIAL", "0")


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _open_order_window(monkeypatch):
    """Fake Alpaca clients without a market clock are treated as running inside the order window (src/h_trade/timing.py),
    so the paper-trading tests test the trading rules; tests/test_order_timing.py tests the window itself."""
    from src.h_trade import timing
    real = timing.check

    def check(client, signal_day, cutoff_min=15.0, now=None):
        if hasattr(client, "clock"):
            return real(client, signal_day, cutoff_min=cutoff_min, now=now)
        return timing.Window(True, "open_window", "test client without a clock", timing.simulated(signal_day).target)
    monkeypatch.setattr(timing, "check", check)
