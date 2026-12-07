from pathlib import Path

import pandas as pd

TICKERS = Path(__file__).resolve().parents[1] / "tickers"


def test_ticker_lists_are_committed():
    # The nightly cloud run starts from a fresh checkout: these must be in git, not only on someone's PC.
    for name, col in (("etfs.csv", "symbol"), ("equities.csv", "symbol")):
        df = pd.read_csv(TICKERS / name)
        assert col in df.columns and len(df) > 1000
