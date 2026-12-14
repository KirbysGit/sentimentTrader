"""What kind of post this is, without needing a ticker: a gain screenshot, a loss, a YOLO, research, a question, a
meme, a news share, a chart... plus whether it is an image. Used by the Sources page's "crowd mood" (the mix of post
kinds in a subreddit against its own normal), so Reddit can be read as a crowd, not only as a list of tickers.

Cheap rules only (title, body, flair, link domain), versioned like tags.py: bump KIND_VERSION when a rule changes.
One kind per post (the first rule that fires, in KIND_ORDER), and `image` separately. Display and research only:
nothing here feeds the model (feature freeze; the locked holdout ends 2027-06-07).

Why these kinds: gain and YOLO posts pile up when the crowd is euphoric, loss posts and questions when it is
scared or new (Cookson et al. 2025 find market-wide social sentiment follows returns and then reverses; Gu,
Hirshleifer, Teoh and Wu 2025 find the images people post predict next-month returns, mostly in small caps).
"""
from __future__ import annotations

import re
from typing import Optional

KIND_VERSION = "kinds-v1"
KIND_ORDER = ["gain", "loss", "yolo", "dd", "news", "chart", "question", "meme", "other"]
KIND_LABELS = {"gain": "Gains", "loss": "Losses", "yolo": "YOLOs", "dd": "Research", "news": "News",
               "chart": "Charts", "question": "Questions", "meme": "Memes", "other": "Other"}

IMAGE_DOMAINS = {"i.redd.it", "preview.redd.it", "i.imgur.com", "imgur.com", "i.postimg.cc", "ibb.co"}
VIDEO_DOMAINS = {"v.redd.it", "youtube.com", "www.youtube.com", "youtu.be"}

_NUM = r"\$?\s?(\d[\d,]*(?:\.\d+)?)\s?([kKmM])?"
_FROM_TO = re.compile(_NUM + r"\s*(?:->|→|=>|to|➡️|turned into|into)\s*" + _NUM, re.I)
_PLUS_PCT = re.compile(r"(?<![\w-])\+\s?\d[\d,]*(?:\.\d+)?\s?%")
_MINUS_PCT = re.compile(r"(?<![\w+])-\s?\d[\d,]*(?:\.\d+)?\s?%")
# word alternatives end on a word boundary; percent and money alternatives carry their own ends ("down 92%", "lost $50000")
_GAIN_RX = re.compile(r"\b(?:gain porn|gains?|tendies|printed|printing|\d+\s?x|\d+[- ]?bagger|made \$?\d[\d,.]*\s?k?|"
                      r"profit of|paid off|cashed out|green day|first \$?\d+k)\b|\bup \d[\d,.]*\s?%", re.I)
_LOSS_RX = re.compile(r"\b(?:loss porn|losses?|guh|lost \$?\d[\d,.]*\s?k?|wiped out|blew up|bag ?holding|rekt|red day|"
                      r"margin call|account is dead)\b|\bdown \d[\d,.]*\s?%|(?<![\w+])-\d+\s?k\b", re.I)
_YOLO_RX = re.compile(r"\b(yolo|all in|all-in|full port|life savings|entire (account|portfolio|savings)|"
                      r"\d+\s?k (in|on) (calls|puts)|bet it all)\b", re.I)
_DD_RX = re.compile(r"\b(dd|due diligence|thesis|deep dive|catalyst|valuation|10-?k|10-?q|earnings preview|"
                    r"bull case|bear case|analysis)\b", re.I)
_NEWS_RX = re.compile(r"(reuters|bloomberg|cnbc|wsj|marketwatch|benzinga|seekingalpha|yahoo|ft\.com|apnews|"
                      r"businesswire|prnewswire|globenewswire|\bbreaking\b|\bjust in\b|\bannounces?\b)", re.I)
_CHART_RX = re.compile(r"\b(chart|ta\b|technical analysis|support|resistance|breakout|cup and handle|"
                       r"head and shoulders|fib|rsi|macd|wedge|flag)\b", re.I)
_Q_RX = re.compile(r"(\?\s*$|\bshould i\b|\bthoughts on\b|\bwhat do you (think|guys)\b|\bany(one|body) (know|else)\b|"
                   r"\bhelp\b|\bnew to\b|\bbeginner\b|\bhow do i\b|\beli5\b)", re.I | re.M)
_MEME_FLAIR = re.compile(r"\b(meme|shitpost|satire|humor|funny)\b", re.I)
_FLAIR = [("gain", re.compile(r"\bgain", re.I)), ("loss", re.compile(r"\bloss", re.I)),
          ("yolo", re.compile(r"\byolo", re.I)), ("dd", re.compile(r"\b(dd|research|due diligence)\b", re.I)),
          ("news", re.compile(r"\bnews\b", re.I)), ("chart", re.compile(r"\b(chart|technical|ta)\b", re.I)),
          ("question", re.compile(r"\b(question|help|discussion)\b", re.I)), ("meme", _MEME_FLAIR)]


def _amount(n: str, unit: Optional[str]) -> float:
    v = float(n.replace(",", ""))
    return v * {"k": 1e3, "m": 1e6}.get((unit or "").lower(), 1.0)


def from_to(text: str) -> Optional[float]:
    """'$300 to 13k' -> 43.3 (the multiple), else None. Only when it reads like money, not dates or strikes."""
    m = _FROM_TO.search(text or "")
    if not m:
        return None
    a, b = _amount(m.group(1), m.group(2)), _amount(m.group(3), m.group(4))
    if a <= 0 or b <= 0 or (a < 50 and b < 50):      # "1 to 2 weeks", "3 to 5" are not money
        return None
    return round(b / a, 2)


def is_image(domain: str = "", post_hint: str = "", is_gallery=False) -> bool:
    d = (domain or "").lower().strip()
    return (d in IMAGE_DOMAINS or str(post_hint).lower() == "image" or str(is_gallery).lower() == "true")


def kind(title: str, body: str = "", flair: str = "", image: bool = False) -> str:
    """One kind for the post. The flair wins when it names one (subreddits label their own gain/loss/YOLO/DD posts);
    then the title and body, gain/loss first because a screenshot of a result is the clearest crowd signal."""
    f = (flair or "").strip()
    for k, rx in _FLAIR:
        if f and rx.search(f):
            return k
    t = f"{title or ''}\n{(body or '')[:2000]}"
    title = title or ""
    ft = from_to(title)
    if ft is not None:
        return "gain" if ft > 1 else "loss"
    if _PLUS_PCT.search(title) and not _MINUS_PCT.search(title):
        return "gain"
    if _MINUS_PCT.search(title) and not _PLUS_PCT.search(title):
        return "loss"
    gain, loss = bool(_GAIN_RX.search(title)), bool(_LOSS_RX.search(title))
    if gain != loss:
        return "gain" if gain else "loss"
    if _YOLO_RX.search(t):
        return "yolo"
    if _DD_RX.search(title) or (len(body or "") > 1500 and _DD_RX.search(t)):
        return "dd"
    if _NEWS_RX.search(t):
        return "news"
    if _CHART_RX.search(title):
        return "chart"
    if _Q_RX.search(title) or (not image and _Q_RX.search(t)):
        return "question"
    if image:
        return "meme"     # an image that isn't a result, a chart or news is, on these subreddits, nearly always a meme
    return "other"
