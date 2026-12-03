"""Last gate before a ticker counts as "mentioned in this post": does the post really talk about the stock?

The old extractor counted any uppercase token or company name that matched a symbol. That made common
words and acronyms look like stocks: "price target" -> TGT, "IMO" -> IMO, "DCF model" -> DCF, "GOLD" -> GOLD,
"Nasdaq" -> NDAQ, "aware" -> AWRE. About 17% of the top-100 mentions were collisions like these.

Rules (evidence found anywhere in title + body + comments):
  1. A cashtag ($TGT) always counts. It's the one unambiguous signal.
  2. ACRONYMS (CEO, EPS, IPO, DD, AI, IMO, DCF, ATH, USD ...) need a cashtag. Plain "IMO" is never a stock.
  3. Single letters and symbols that are everyday English words (COST, TEAM, NOW, ALL, CAT, ARM ...) need a
     cashtag, a distinctive company name in the post, or stock words right next to the symbol
     ("COST earnings", "bought CAT calls", "ARM stock"), unless the post is SHOUTING around it.
  4. A company *name* only counts if it is distinctive. Single-word names that are ordinary words
     ("target", "gold", "aware", "nasdaq", "dow", "visa", "square") never count on their own.
  5. Everything else (NVDA, MSFT, VOO, PLTR ...) counts on the uppercase symbol alone.

The word lists are generated from the ticker files + English word frequencies; regenerate with
scripts/quality/build_ticker_collisions.py.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, Optional

from src.utils.ticker_collisions import COMMON_WORD_NAMES, COMMON_WORD_SYMBOLS

# symbols whose uppercase form is a common acronym/abbreviation in finance or internet talk.
ACRONYMS = frozenset({
    "AI", "AGI", "API", "ATH", "ATL", "ATM", "ARR", "BTC", "CAGR", "CAPE", "CD", "CEO", "CFO", "COO", "CPI", "CRSP", "CTO",
    "DC", "DCA", "DCF", "DD", "DTE", "EBIT", "EM", "EMA", "EOD", "EOY", "EPS", "ETF", "ETH", "EU", "EUR", "EV",
    "FCF", "FED", "FOMC", "FOMO", "FTC", "FX", "GAAP", "GPS", "GBP", "GDP", "GLP", "HODL", "HR", "HYSA", "IMHO", "IMO",
    "IP", "IPO", "IRA", "IRS", "ITM", "IV", "JP", "JPY", "LMAO", "LOL", "MACD", "MOASS", "MSCI", "NAV", "NFA",
    "NYC", "NYSE", "OP", "OTC", "OTM", "PC", "PE", "PEG", "PM", "PPI", "PR", "PT", "QE", "QOQ", "REIT", "ROE",
    "ROI", "ROIC", "RSI", "SBC", "SEC", "SMA", "SP", "SPAC", "TA", "TACO", "TFSA", "TL", "TLDR", "TTM", "TV",
    "UAE", "UI", "UK", "US", "USA", "USD", "VC", "WSB", "WTF", "WTI", "YOLO", "YOY", "YTD",
})

# words that, right next to a symbol, say "this is a stock".
_STOCK_WORDS = (
    r"stock|stocks|shares?|calls?|puts?|options?|leaps?|earnings|ticker|position|positions|bought|buying|sold|"
    r"selling|long|short|shorting|dividend|guidance|revenue|eps|pt|price target|bagholder|bagholding|yolo|"
    r"strike|nyse|nasdaq|ipo|er|q[1-4]"
)
_CTX_AFTER = r"(?:\s+(?:\w+\s+){0,2}?)(?:%s)\b" % _STOCK_WORDS
_CTX_BEFORE = r"\b(?:%s)\b(?:\s+\w+){0,2}?\s+" % _STOCK_WORDS
_NUM_MOVE = r"\s+(?:is\s+|was\s+)?(?:up|down)?\s*[+-]?\d+(?:\.\d+)?\s?%"


def _cashtag(sym: str, text: str) -> bool:
    return re.search(r"(?<![A-Za-z0-9])\$%s(?![A-Za-z0-9])" % re.escape(sym), text, flags=re.IGNORECASE) is not None


def _upper_hits(sym: str, text: str):
    return list(re.finditer(r"(?<![A-Za-z0-9\$/'])%s(?![A-Za-z0-9])" % re.escape(sym), text))


def _shouting(sym: str, text: str) -> bool:
    """True if every uppercase hit of `sym` sits next to another ALL-CAPS word ("ALL IN on calls",
    "COST OF LIVING"): in shouted text a capitalized word is no evidence of a ticker."""
    hits = _upper_hits(sym, text)
    if not hits:
        return False
    for m in hits:
        before = re.findall(r"[A-Za-z]+", text[max(0, m.start() - 20):m.start()])
        after = re.findall(r"[A-Za-z]+", text[m.end():m.end() + 20])
        nb = [w for w in (before[-1:] + after[:1]) if len(w) >= 2]
        if not any(w.isupper() for w in nb):
            return False
    return True


def _has_stock_context(sym: str, text: str) -> bool:
    s = re.escape(sym)
    pats = (
        r"(?<![A-Za-z0-9\$/'])%s%s" % (s, _CTX_AFTER),           # "CAT calls", "COST earnings beat"
        r"%s%s(?![A-Za-z0-9])" % (_CTX_BEFORE, s),               # "bought CAT", "shares of COST"
        r"(?<![A-Za-z0-9\$/'])%s%s" % (s, _NUM_MOVE),            # "COST up 4%"
        r"\((?:nyse|nasdaq)\s*:\s*%s\)" % s,                     # "(NYSE: CAT)"
    )
    # stock words are matched case-insensitively, the symbol must stay uppercase.
    for p in pats:
        for m in re.finditer(p, text, flags=re.IGNORECASE):
            if sym in m.group(0):
                return True
    return False


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s&]", " ", s.lower()).split())


class TickerResolver:
    """`accept(sym, text)` -> True if the post really mentions the stock. `reason(...)` says why (for audits)."""

    def __init__(self, aliases: Optional[Dict[str, str]] = None):
        # name/alias (normalized lowercase) -> symbol, only the distinctive ones.
        self.names_by_symbol: Dict[str, list] = {}
        for name, sym in (aliases or {}).items():
            n = _norm(name)
            if not n or n in COMMON_WORD_NAMES:
                continue
            if n.replace(" ", "") == str(sym).lower().replace(".", "").replace("-", ""):
                continue                       # the symbol itself ("c", "ma", "gs") is not a name
            self.names_by_symbol.setdefault(str(sym).upper(), []).append(n)

    def tier(self, sym: str) -> str:
        if sym in ACRONYMS:
            return "acronym"
        if len(sym) == 1 or sym in COMMON_WORD_SYMBOLS:
            return "word"
        return "plain"

    def _name_hit(self, sym: str, text_norm: str) -> bool:
        for n in self.names_by_symbol.get(sym, []):
            if re.search(r"(?<!\w)%s(?!\w)" % re.escape(n), text_norm):
                return True
        return False

    def reason(self, sym: str, text: str, text_norm: Optional[str] = None) -> str:
        sym = sym.lstrip("$").upper()
        if _cashtag(sym, text):
            return "cashtag"
        tier = self.tier(sym)
        if tier == "acronym":
            return "reject:acronym"
        text_norm = _norm(text) if text_norm is None else text_norm
        named = self._name_hit(sym, text_norm)
        upper = bool(_upper_hits(sym, text))
        if tier == "word":
            if named:
                return "name"
            if upper and not _shouting(sym, text) and _has_stock_context(sym, text):
                return "symbol+context"
            return "reject:common_word"
        if upper:
            return "symbol"
        if named:
            return "name"
        # brand-style mention of a 4+ letter symbol that isn't a common word: "Meta", "Uber", "Nvda".
        if len(sym) >= 4 and sym.isalpha() and re.search(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % sym.capitalize(), text):
            return "name"
        return "reject:no_evidence"   # e.g. only matched through a common-word company name

    def accept(self, sym: str, text: str, text_norm: Optional[str] = None) -> bool:
        return not self.reason(sym, text, text_norm).startswith("reject")

    def filter(self, syms: Iterable[str], text: str) -> Dict[str, str]:
        tn = _norm(text)
        out = {}
        for s in syms:
            r = self.reason(s, text, tn)
            if not r.startswith("reject"):
                out[s] = r
        return out
