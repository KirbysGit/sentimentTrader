"""Themes the crowd talks about without naming a ticker ("nuclear is the next AI trade", "rate cuts are coming"),
each mapped to a fund that holds the theme, so talk about a narrative can be lined up against something tradable.

The list is FROZEN on 2026-12-14 (THEMES_VERSION) before anything is tested, so it can't be tuned on hindsight:
add a theme only with a new version and a dated note, never by looking at which themes would have worked.
Display and research only: nothing here feeds the model (feature freeze; locked holdout to 2027-06-07).
"""
from __future__ import annotations

import re
from typing import Dict, List

THEMES_VERSION = "themes-2026-12-14"

# key: (label, fund it lines up with, pattern). Patterns are matched on title + the start of the body, case-insensitive.
THEMES: Dict[str, tuple] = {
    "ai": ("AI and chips", "SMH", r"\b(a\.?i\.?|artificial intelligence|llm|gpus?|data ?cent(er|re)s?|chatgpt|nvidia|semis?|semiconductors?)\b"),
    "nuclear": ("Nuclear and uranium", "URA", r"\b(nuclear|uranium|smr|small modular reactors?|fission|fusion)\b"),
    "quantum": ("Quantum computing", "QTUM", r"\b(quantum|qubits?)\b"),
    "space": ("Space and defense", "ITA", r"\b(space ?x|satellites?|rockets?|defen[cs]e stocks?|drones?)\b"),
    "crypto": ("Crypto-linked stocks", "BITQ", r"\b(bitcoin|btc|crypto|ethereum|eth|miners?|stablecoins?)\b"),
    "rates": ("Rates and the Fed", "TLT", r"\b(rate cuts?|rate hikes?|the fed|fomc|powell|interest rates?|yields?|treasur(y|ies))\b"),
    "recession": ("Recession and crash talk", "SPY", r"\b(recession|crash|bubble|bear market|correction|sell-?off|layoffs)\b"),
    "squeeze": ("Short squeezes", "IWM", r"\b(short squeeze|squeeze|short interest|si %|gamma squeeze|moass)\b"),
    "biotech": ("Biotech catalysts", "XBI", r"\b(fda|pdufa|phase (1|2|3|i{1,3})|clinical trials?|biotech)\b"),
    "energy": ("Oil and energy", "XLE", r"\b(oil|crude|opec|natural gas|nat ?gas|energy stocks?)\b"),
    "ev": ("EVs and batteries", "LIT", r"\b(ev|evs|electric vehicles?|lithium|batter(y|ies)|charging)\b"),
    "china": ("China", "FXI", r"\b(china|chinese|tariffs?|ccp|hong kong)\b"),
}
_RX = {k: re.compile(v[2], re.I) for k, v in THEMES.items()}


def themes(text: str) -> List[str]:
    t = (text or "")[:3000]
    return [k for k, rx in _RX.items() if rx.search(t)]
