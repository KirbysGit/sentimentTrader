"""The collision gate: real stock mentions pass, words/acronyms that happen to be symbols don't."""
import pytest

from src.utils.ticker_resolver import TickerResolver

ALIASES = {"target": "TGT", "target hospitality": "TH", "nasdaq": "NDAQ", "aware": "AWRE", "costco wholesale": "COST",
           "nvidia": "NVDA", "caterpillar": "CAT", "gold": "GOLD", "c": "C"}
R = TickerResolver(ALIASES)


@pytest.mark.parametrize("sym,text", [
    ("TGT", "Analysts raised their price target on NVDA to $200"),        # "target" is a word
    ("NDAQ", "The Nasdaq closed up 1% today"),                            # index, not the exchange stock
    ("AWRE", "Be aware that rates are going up"),
    ("IMO", "IMO this market is overheated"),                             # acronym
    ("DCF", "Ran a DCF on MSFT and it looks fair"),
    ("CEO", "The CEO sold shares last week"),
    ("GOLD", "GOLD is the only real money, buy physical"),               # word in caps, no stock context
    ("COST", "The COST of living keeps rising"),
    ("C", "Plan C is to hold cash"),                                       # single letter
    ("ALL", "ALL IN on calls"),
])
def test_rejects_collisions(sym, text):
    assert not R.accept(sym, text), R.reason(sym, text)


@pytest.mark.parametrize("sym,text,why", [
    ("TGT", "Loaded up on $TGT before earnings", "cashtag"),
    ("IMO", "$IMO (Imperial Oil) looks cheap", "cashtag"),
    ("NVDA", "NVDA is ripping again", "symbol"),
    ("NVDA", "nvidia guidance was strong", "name"),
    ("COST", "COST earnings beat, stock up 4% after hours", "symbol+context"),
    ("CAT", "bought CAT calls this morning", "symbol+context"),
    ("CAT", "Caterpillar is getting a lot of data center demand", "name"),
    ("GOLD", "Barrick: GOLD shares up 6% on the quarter", "symbol+context"),
    ("COST", "COST up 3.5% today", "symbol+context"),
])
def test_accepts_real_mentions(sym, text, why):
    assert R.reason(sym, text) == why


def test_name_only_needs_a_distinctive_name():
    # "target" alone can't make TGT, but the longer distinctive name for another company still works.
    assert not R.accept("TGT", "my target is 5000")
    assert R.accept("TH", "Target Hospitality signed a new contract")


def test_title_case_brand_counts_for_plain_symbols_only():
    assert R.reason("META", "I think Meta has further to drop") == "name"
    assert not R.accept("COST", "Cost of living is up")          # word-tier symbols don't get this
