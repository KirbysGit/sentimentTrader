"""Fixed trading universe. The model ranks these every day whether or not Reddit talks about them,
so a ticker can't enter the dataset *because* it was trending (that was a selection bias in the
old setup, where the universe was whatever Reddit mentioned)."""

BENCHMARK = "SPY"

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
