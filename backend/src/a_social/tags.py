"""Theme tags written next to every archived post, so a later test can slice by theme ("meme posts about GME")
without re-reading every text. Cheap rules only (no models), versioned: bump TAG_VERSION when a rule changes,
and research re-tags from the stored text instead of trusting old tags.

Tags (a post can have several, '|' joined, '' = none):
    meme      meme language is dense (WSB slang reader, src/l_nlp/slang.py, intensity >= 0.5)
    dd        written as research (thesis, catalyst, numbers)
    hype      hype rules (src/l_nlp/judges.hype_rule_score) say mostly hype, little substance
    sarcasm   sarcasm markers (/s, clown, "what could go wrong")
    news      shares a headline or a news link
    question  asks something (ends with '?', "should I", "thoughts on")
    loss/gain loss porn / gain porn (position screenshots)

These are descriptions of the text, not signals. They are deliberately coarse: the point is to be able to
group posts later, not to decide what they mean now.
"""
from __future__ import annotations

import re

TAG_VERSION = "tags-v1"

_NEWS_RX = re.compile(r"(reuters|bloomberg|cnbc|wsj\.com|marketwatch|benzinga|seekingalpha|yahoo\.com/news|ft\.com|"
                      r"apnews|businesswire|prnewswire|globenewswire|\bbreaking\b|\bjust in\b|\bheadline\b)", re.I)
_Q_RX = re.compile(r"(\?\s*$|\bshould i\b|\bthoughts on\b|\bwhat do you (think|guys)\b|\bany(one|body) (know|else)\b)",
                   re.I | re.M)
_LOSS_RX = re.compile(r"\b(loss porn|down \d+%|lost \$?\d|guh)\b", re.I)
_GAIN_RX = re.compile(r"\b(gain porn|up \d+%|made \$?\d|tendies)\b", re.I)


def tag_text(text: str) -> str:
    t = text or ""
    if not t.strip():
        return ""
    tags = []
    try:
        from src.l_nlp.slang import score
        s = score(t)
        if s["meme_intensity"] >= 0.5:
            tags.append("meme")
        if s["dd"] >= 1.0:
            tags.append("dd")
        if s["sarcasm"] >= 1.0:
            tags.append("sarcasm")
    except Exception:
        pass
    try:
        from src.l_nlp.judges import hype_rule_score
        h = hype_rule_score(t)
        if h == h and h >= 0.6:
            tags.append("hype")
    except Exception:
        pass
    if _NEWS_RX.search(t):
        tags.append("news")
    if _Q_RX.search(t):
        tags.append("question")
    if _LOSS_RX.search(t):
        tags.append("loss")
    if _GAIN_RX.search(t):
        tags.append("gain")
    return "|".join(tags)
