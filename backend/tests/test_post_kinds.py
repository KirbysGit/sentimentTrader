"""Post kinds and themes (src/a_social/post_kinds.py, themes.py) and the Sources page's crowd mood. No network."""
from src.a_social import post_kinds as PK
from src.a_social import themes as TH


def test_kinds_from_titles():
    cases = {
        "$300 to 13k with investment ($16.35k) in 3 days": "gain",
        "10k -> 800 in two weeks, I'm done": "loss",
        "+412% on NVDA calls": "gain",
        "-87% this year, ask me anything": "loss",
        "Loss porn: wiped out my account": "loss",
        "Went all in on 0DTE SPY puts": "yolo",
        "DD: why LUNR is undervalued (catalyst inside)": "dd",
        "Reuters: Fed holds rates": "news",
        "Cup and handle forming on the daily chart": "chart",
        "Should I sell my AAPL?": "question",
        "When the market opens on Monday": "other",
    }
    for title, want in cases.items():
        assert PK.kind(title) == want, (title, PK.kind(title))
    # an image that isn't a result / chart / news is a meme; the flair wins when it names a kind
    assert PK.kind("When the market opens on Monday", image=True) == "meme"
    assert PK.kind("Look at this", flair="Gain") == "gain"
    assert PK.kind("Look at this", flair="YOLO") == "yolo"
    # date and count ranges are not money
    assert PK.from_to("1 to 2 weeks") is None and PK.from_to("$300 to 13k") == 43.33


def test_image_detection_and_themes():
    assert PK.is_image("i.redd.it") and PK.is_image("", "image") and PK.is_image("", "", "True")
    assert not PK.is_image("reuters.com") and not PK.is_image("v.redd.it")
    assert set(TH.themes("Uranium and SMR names are the next AI trade")) == {"nuclear", "ai"}
    assert TH.themes("Rate cuts coming, the Fed blinked") == ["rates"]
    assert TH.themes("just bought more shares") == []
    assert TH.THEMES_VERSION.startswith("themes-2026-12-14")


class _P:
    """A stand-in PRAW submission."""
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_archive_keeps_image_links_only():
    from src.a_social.reddit_archive import image_urls
    single = _P(url="https://i.redd.it/abc.png", post_hint="image")
    assert image_urls(single) == ["https://i.redd.it/abc.png"]
    gallery = _P(is_gallery=True, url="https://www.reddit.com/gallery/x",
                 gallery_data={"items": [{"media_id": "b"}, {"media_id": "a"}, {"media_id": "gone"}]},
                 media_metadata={"a": {"status": "valid", "s": {"u": "https://preview.redd.it/a.jpg?w=1&amp;s=2"}},
                                 "b": {"status": "valid", "s": {"u": "https://preview.redd.it/b.jpg"}},
                                 "gone": {"status": "failed"}})
    assert image_urls(gallery) == ["https://preview.redd.it/b.jpg", "https://preview.redd.it/a.jpg?w=1&s=2"]
    assert image_urls(_P(url="https://www.reuters.com/x", post_hint="link")) == []
