"""Trading universe.

Default (RTSA_UNIVERSE=sp500): point-in-time S&P 500 members, see membership.py. A stock is only ranked
on dates it was actually in the index, which removes most of the hindsight bias of a hand-picked list.
Legacy (RTSA_UNIVERSE=legacy): the fixed list below, kept for comparison.

The fixed list: The model ranks these every day whether or not Reddit talks about them,
so a ticker can't enter the dataset *because* it was trending (that was a selection bias in the
old setup, where the universe was whatever Reddit mentioned)."""

import os

BENCHMARK = "SPY"

# "sp500" (point-in-time, default) or "legacy" (the fixed 2026 list below).
UNIVERSE_MODE = os.getenv("RTSA_UNIVERSE", "sp500").strip().lower()

ETFS = [
    "SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB",
    "XLRE", "XLC", "SMH", "GLD", "SLV", "TLT", "HYG",
]

STOCKS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "BRK-B", "JPM", "LLY", "V", "MA",
    "UNH", "XOM", "JNJ", "WMT", "PG", "HD", "COST", "ORCL", "NFLX", "AMD", "CRM", "ADBE", "INTC",
    "QCOM", "MU", "TXN", "AMAT", "LRCX", "ASML", "TSM", "ARM", "PLTR", "SNOW", "CRWD", "PANW", "NOW",
    "SHOP", "UBER", "ABNB", "PYPL", "XYZ", "COIN", "HOOD", "SOFI", "BAC", "WFC", "GS", "MS", "C",
    "SCHW", "BLK", "AXP", "KO", "PEP", "MCD", "SBUX", "NKE", "LULU", "TGT", "DIS", "CMCSA", "T", "VZ",
    "PFE", "MRK", "ABBV", "NVO", "BMY", "CVS", "CVX", "COP", "OXY", "BA", "CAT", "DE", "GE", "LMT",
    "RTX", "F", "GM", "RIVN", "GME", "RDDT", "RKLB", "SMCI", "DELL", "IBM", "MSTR", "NBIS", "SNDK",
]

# what we rank and trade (benchmark excluded: its excess return vs itself is always 0).
TRADABLE = [t for t in ETFS + STOCKS if t != BENCHMARK]
ALL_SYMBOLS = ETFS + STOCKS

# tickers whose symbol is also a common word/abbreviation, so reddit mention counts for them are
# mostly false positives ("target", "MA" = moving average, "C", "T", "F", "NOW", "ALL" ...).
# reddit features are set to missing for these instead of trusting the extractor.
REDDIT_AMBIGUOUS = {"TGT", "MA", "C", "T", "F", "V", "NOW", "GE", "DE", "BA", "MS", "GS", "KO", "HD", "ARM", "PG"}

# reddit extractor aliases -> universe symbol.
REDDIT_ALIASES = {"BRK.B": "BRK-B", "BRK/B": "BRK-B", "GOOG": "GOOGL", "SQ": "XYZ"}


def price_symbols() -> list:
    """Everything we download prices for: the legacy list plus every S&P 500 member since 2017 (if the
    membership file is on disk). Ranking still only uses members as of each date."""
    syms = list(ALL_SYMBOLS)
    try:
        from . import paths
        from .membership import symbols_since
        if paths.membership_path.exists():
            syms += [s for s in symbols_since() if s not in set(syms)]
    except Exception as ex:  # membership file unreadable -> fall back to the legacy list
        print(f"  universe: membership unavailable ({ex}); using legacy list only")
    return syms


def current_stock_symbols() -> list:
    """Stocks we track *today*: the legacy list plus the latest S&P 500 members (for earnings/options/news)."""
    syms = [s for s in STOCKS]
    try:
        from . import paths
        from .membership import load_membership
        if paths.membership_path.exists():
            m = load_membership()
            latest = m.loc[m["date"] == m["date"].max(), "symbol"]
            syms += [s for s in sorted(latest) if s not in set(syms)]
    except Exception:
        pass
    return syms
