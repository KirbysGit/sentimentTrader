"""Read r/wallstreetbets-style language: slang, emoji, broken English and sarcasm, without a model.

Why a separate reader: the hype_rules judge asks "is this hype or substance?" and treats meme words as noise.
But a popular meme is itself information about the crowd (Colin's thesis: trade the crowd's reaction), so this
module keeps two things apart:

    meme_intensity   0..1   how much the text is written in crowd/meme language at all (rockets, apes,
                            tendies, guh, YOLO, 0DTE ...). Not a judgement of quality: DD posts score here too.
    meme_direction  -1..+1  which way the meme language leans: bull memes (calls, moon, diamond hands) vs
                            bear/loss memes (puts, guh, bagholder, rope, drill). NaN when it doesn't lean.
    sarcasm          0/1    "/s", clown emoji, "what could go wrong", "can't go tits up" ... A sarcastic post's
                            direction is halved: the crowd often says the opposite of what it means.
    dd               0/1    the post presents itself as research (DD, thesis, catalyst, float, short interest)

Step 1 normalizes the text so the lexicon can match "ROCKETTTTT", "tendiez", "🚀🚀🚀", "ur", "regarded" and
"$gme" the same way. Step 2 counts lexicon hits per category. Everything is plain regex: ~50k posts/minute.

The lexicon is meant to grow: when the evening report or a manual read shows a new phrase (they turn over every
few months), add it to LEXICON with its category. LEXICON_VERSION is the score cache key, so a change re-scores.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List

import numpy as np

LEXICON_VERSION = "slang-v2"

# ---- 1. normalization --------------------------------------------------------------------------

# emoji -> word tokens the lexicon understands (several emoji share one meaning).
EMOJI = {
    "🚀": " rocket ", "🌙": " moon ", "🌕": " moon ", "💎": " diamond ", "🙌": " hands ", "👐": " hands ",
    "🦍": " ape ", "🐒": " ape ", "🦧": " ape ", "📈": " chartup ", "📉": " chartdown ", "🔥": " fireemoji ",
    "💰": " moneybag ", "🤑": " moneybag ", "💵": " moneybag ", "🍗": " tendies ", "🐻": " bear ", "🐂": " bull ",
    "🤡": " clown ", "💀": " skull ", "😭": " crying ", "😂": " lol ", "🤣": " lol ", "🩸": " blood ",
    "🌈": " rainbow ", "🧻": " paper ", "🏳️": " surrender ", "🪦": " grave ", "🎰": " casino ", "🍆": " pump ",
}
_EMOJI_RX = re.compile("|".join(re.escape(e) for e in sorted(EMOJI, key=len, reverse=True)))

# spelling variants / broken English -> one canonical form. Applied on whole words after lowercasing.
SPELLING = {
    "tendie": "tendies", "tendiez": "tendies", "tendys": "tendies",
    "stonk": "stock", "stonks": "stocks", "stawks": "stocks",
    "hodl": "hold", "hodling": "holding", "hodlr": "holder", "hodler": "holder",
    "regard": "regard", "regards": "regard", "regarded": "regard", "retard": "regard", "retards": "regard",
    "retarded": "regard", "autist": "regard", "autists": "regard", "autistic": "regard",
    "apes": "ape", "apez": "ape", "monke": "ape", "monkey": "ape",
    "u": "you", "ur": "your", "r": "are", "da": "the", "teh": "the", "gonna": "going to", "wanna": "want to",
    "cuz": "because", "bc": "because", "tho": "though", "rn": "right now", "imo": "in my opinion",
    "lmao": "lol", "lmfao": "lol", "rofl": "lol", "kek": "lol",
    "bagholders": "bagholder", "bagholding": "bagholder", "bag-holder": "bagholder",
    "yolod": "yolo", "yoloed": "yolo", "yolo'd": "yolo",
    "mooning": "moon", "moonin": "moon", "moonshot": "moon",
    "squoze": "squeeze", "squeezing": "squeeze", "squeezed": "squeeze",
    "printin": "printing", "brrr": "brr", "brrrr": "brr",
    "0dte": "zerodte", "odte": "zerodte",
    "puts": "puts", "putz": "puts", "callz": "calls", "calllls": "calls",
    "fomoing": "fomo", "fudders": "fud", "fudding": "fud",
    "wsb": "wallstreetbets", "lfgggg": "lfg",
}
_WORD_RX = re.compile(r"[a-z0-9']+(?:-[a-z]+)?")
_ELONG_RX = re.compile(r"([a-z])\1{2,}")          # "moooooon" -> "moon", "guhhhh" -> "guh"
_TICKER_RX = re.compile(r"\$[A-Za-z]{1,5}\b")       # "$APE", "$MOON": real tickers that must not read as memes


def normalize(text: str) -> str:
    """Lowercase, emoji to words, squash stretched letters, fix common spellings. "$XYZ" becomes "tickertoken"
    so a ticker that is also a meme word ($APE, $MOON) isn't counted as one. Returns one space-separated string."""
    t = text or ""
    t = _TICKER_RX.sub(" tickertoken ", t)
    t = _EMOJI_RX.sub(lambda m: EMOJI[m.group(0)], t)
    t = t.replace("’", "'").lower()
    t = t.replace("/s ", " sarcasmtag ").replace("/s\n", " sarcasmtag ")
    if t.rstrip().endswith("/s"):
        t = t.rstrip()[:-2] + " sarcasmtag"
    t = _ELONG_RX.sub(lambda m: m.group(1) * 2, t)
    words = _WORD_RX.findall(t)
    out = []
    for w in words:
        w2 = SPELLING.get(w)
        if w2 is None and len(w) > 3:
            w2 = SPELLING.get(_ELONG_RX.sub(r"\1", w))   # "guhh" -> "guh", "tendiess" -> ...
        out.append(w2 or w)
    return " ".join(out)


# ---- 2. lexicon --------------------------------------------------------------------------------

# category -> list of phrases (regex on the normalized text, word-bounded).
#   bull     bullish crowd language            bear     bearish / doom language
#   loss     self-deprecating loss memes (bearish for the stock the poster holds)
#   meme     crowd identity / culture, no direction (apes, regard, casino, wife's boyfriend)
#   sarcasm  says the opposite of what it means
#   dd       presents itself as research (substance, written in crowd language or not)
#   lean_*   plain investor words (bullish, overvalued, crash): direction only, not meme language
LEXICON: Dict[str, List[str]] = {
    "bull": [
        "rocket", "moon", "to the moon", "tendies", "diamond hands?", "diamond", "hold the line", "not selling",
        "buy the dip", "btfd", "calls", "call options?", "long calls", "leaps", "lfg+", "printing", "brr",
        "squeeze", "short squeeze", "gamma squeeze", "mother of all short squeezes", "moass", "chartup",
        "free money", "easy money", "moneybag", "fireemoji", "lambo", "ten ?bagger", "\\d{2,3}x (gains?|returns?|potential|bagger)", "send it", "ripping", "mooning", "fomo",
        "can'?t stop won'?t stop", "next (tesla|nvda|nvidia|amazon|gme)", "explode", "parabolic",
    ],
    "bear": [
        "puts", "put options?", "chartdown", "drill", "drilling", "tanking", "dumping", "rug ?pull", "rugged",
        "going to zero", "dead cat bounce", "it'?s over", "blood", "red day", "sell everything", "doom", "skull",
        "grave", "surrender",
    ],
    "loss": [
        "guh+", "bagholder", "bag holder", "holding bags", "loss porn", "rope", "wendy'?s", "dumpster",
        "behind (the )?wendy'?s", "lost everything", "down \\d+%", "margin call", "account (is )?(wiped|gone)",
        "crying", "paper hands?", "sold the bottom", "bought the top", "theta (gang|burn)",
    ],
    "meme": [
        "ape", "regard", "smooth brain", "wife'?s boyfriend", "casino", "yolo", "all in", "zerodte",
        "fd", "fds", "lol", "tard", "gains? porn", "wallstreetbets", "stocks only go up", "sir this is",
        "this is the way", "bananas?", "crayons", "rainbow", "degenerate",
        "degen", "lets? go", "fud", "shill", "shills", "hedgies", "kenny", "pump", "pumping",
    ],
    # plain investor English: counts for direction only, never for meme intensity (v2: these were the most
    # frequent hits on r/valueinvesting and made serious subs look meme-y).
    "lean_bull": ["bull", "bullish", "going up", "breakout", "undervalued", "rally", "rallying", "buy the dip"],
    "lean_bear": ["bear", "bearish", "crash", "crashing", "tank", "dump", "bubble", "overvalued", "recession",
                  "short it", "shorting", "sell off", "selloff"],
    "sarcasm": [
        "sarcasmtag", "clown", "what could (possibly )?go wrong", "can'?t go tits up", "totally not",
        "trust me bro", "financial advice", "this is fine", "copium", "hopium", "copes?", "coping",
        "surely", "nothing could go wrong", "sir,? this is a", "literally can'?t lose", "risk free",
        "guaranteed",
    ],
    "dd": [
        "dd", "due diligence", "thesis", "catalyst", "float", "short interest", "days to cover", "borrow fee",
        "10-?k", "10-?q", "8-?k", "earnings", "revenue", "guidance", "eps", "balance sheet", "cash flow",
        "valuation", "p/?e", "tl;?dr", "positions?:",
    ],
}
# "money"/"fire"/"paper"/"hold" are weak on their own: half weight.
WEAK = {"lol", "diamond", "moneybag", "fireemoji"}

def _rx(pats):
    return re.compile(r"(?<![a-z0-9$])(?:" + "|".join(f"(?:{p})" for p in sorted(pats, key=len, reverse=True))
                      + r")(?![a-z0-9])") if pats else None


_CAT_RX = {cat: [(p, re.compile(r"(?<![a-z0-9$])" + p + r"(?![a-z0-9])")) for p in pats] for cat, pats in LEXICON.items()}
# one alternation per category (strong / weak words): ~10x faster than one regex per phrase.
_CAT_FAST = {cat: (_rx([p for p in pats if p not in WEAK]), _rx([p for p in pats if p in WEAK]))
             for cat, pats in LEXICON.items()}

# meme-ness counts bull/bear/loss/meme/sarcasm language. DD words are counted separately (substance).
MEME_CATS = ("bull", "bear", "loss", "meme", "sarcasm")


def hits(text: str, normalized: bool = False) -> Dict[str, float]:
    """Weighted lexicon hit counts per category (+ 'words', the normalized word count)."""
    t = text if normalized else normalize(text)
    out = {c: 0.0 for c in LEXICON}
    for cat, (strong, weak) in _CAT_FAST.items():
        if strong is not None:
            out[cat] += len(strong.findall(t))
        if weak is not None:
            out[cat] += 0.5 * len(weak.findall(t))
    out["words"] = float(len(t.split()))
    return out


def phrase_counts(texts: Iterable[str]) -> Counter:
    """Which lexicon phrases fire most (for the report: is the lexicon reading what people actually write?)."""
    c = Counter()
    for text in texts:
        t = normalize(text)
        for cat, rxs in _CAT_RX.items():
            for p, rx in rxs:
                n = len(rx.findall(t))
                if n:
                    c[f"{cat}:{p}"] += n
    return c


def score(text: str) -> Dict[str, float]:
    """meme_intensity, meme_direction, sarcasm, dd for one text."""
    raw = text or ""
    h = hits(raw)
    meme = sum(h[c] for c in MEME_CATS)
    # shouting and emoji walls are meme language too (ALL CAPS words of 4+ letters, repeated !!!).
    words = re.findall(r"[A-Za-z]{4,}", raw)
    caps = sum(1 for w in words if w.isupper()) / max(len(words), 1) if len(words) >= 3 else 0.0
    meme += 4.0 * max(caps - 0.3, 0.0) + min(raw.count("!"), 6) * 0.25
    # density per ~40 words, saturating: 1 meme word in a long DD post is ~0.1, a short emoji wall ~0.9.
    per = meme / max(h["words"] / 40.0, 1.0)
    intensity = 1.0 - math.exp(-per / 2.0)
    bull = h["bull"] + 0.5 * h["lean_bull"]
    bear = h["bear"] + h["loss"] + 0.5 * h["lean_bear"]
    sarcasm = 1.0 if h["sarcasm"] >= 1.0 else 0.0
    direction = (bull - bear) / (bull + bear) if bull + bear >= 1.0 else float("nan")
    if sarcasm and direction == direction:
        direction *= 0.5
    return {"meme_intensity": float(intensity), "meme_direction": float(direction), "sarcasm": sarcasm,
            "dd": 1.0 if h["dd"] >= 2.0 else 0.0}


def score_many(texts: List[str]) -> np.ndarray:
    """(n, 4) array: meme_intensity, meme_direction, sarcasm, dd."""
    rows = [score(t) for t in texts]
    return np.array([[r["meme_intensity"], r["meme_direction"], r["sarcasm"], r["dd"]] for r in rows],
                    dtype=float).reshape(len(rows), 4)
