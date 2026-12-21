"""Image reader (src/a_social/image_reader.py): fields from OCR text, and the nightly loop with a fake fetch and a
fake OCR (no network, no model)."""
import pandas as pd

from src.a_social import archive as A
from src.a_social import image_reader as IR


def test_parse_gain_loss_position_chart_picture():
    g = IR.parse(["Robinhood", "Total return", "+$12,704.33 (+4,234.78%)", "LUNR $12.5 Call 1/16", "10 contracts"])
    assert g["image_kind"] == "gain_screenshot" and g["pnl_pct"] == 4234.78 and g["pnl_usd"] == 12704.33
    assert g["options"] == "LUNR 12.5C 1/16" and g["tickers"] == "LUNR"
    lo = IR.parse(["Total return", "−$8,120.50 (−92.10%)", "SPY 590 Put 12/20"])
    assert lo["image_kind"] == "loss_screenshot" and lo["pnl_pct"] == -92.1 and lo["pnl_usd"] == -8120.5
    pos = IR.parse(["Market value $3,210.00", "Avg cost $14.20", "$OKLO 120 shares"])
    assert pos["image_kind"] == "position" and "OKLO" in pos["tickers"]
    ch = IR.parse(["NVDA 1D", "RSI 71", "MACD", "Volume 210M"])
    assert ch["image_kind"] == "chart"
    assert IR.parse(["lol"])["image_kind"] == "picture"
    assert IR.parse(["When you buy the top and the Fed says one more hike"])["image_kind"] == "text_image"


def _archive(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "archive_dir", tmp_path / "social_archive")
    monkeypatch.setattr(A, "state_dir", tmp_path / "social_state")
    monkeypatch.setattr(A, "log_path", tmp_path / "social_state" / "runs.csv")
    now = pd.Timestamp.now(tz="UTC")
    rows = [{"platform": "reddit", "id": "t3_win", "author_id": "t2_a", "author_name": "a", "created_utc": now.isoformat(),
             "community": "smallstreetbets", "text": "$300 to 13k", "tickers": "", "score": 900, "num_comments": 300,
             "image_urls": "https://i.redd.it/a.png|https://i.redd.it/b.png"},
            {"platform": "reddit", "id": "t3_txt", "author_id": "t2_b", "author_name": "b", "created_utc": now.isoformat(),
             "community": "stocks", "text": "a text post", "tickers": "", "score": 5, "num_comments": 1, "image_urls": ""},
            {"platform": "reddit", "id": "t3_bad", "author_id": "t2_c", "author_name": "c", "created_utc": now.isoformat(),
             "community": "pennystocks", "text": "meme", "tickers": "", "score": 1, "num_comments": 0,
             "image_urls": "https://evil.example.com/x.png"}]
    A.write_rows("reddit_posts", rows, tag=False)


def test_collect_reads_new_images_once(tmp_path, monkeypatch):
    _archive(tmp_path, monkeypatch)
    seen = []

    def fetch(url):
        seen.append(url)
        return IR._fetch(url) if "evil" in url else b"png-bytes-" + url.encode()

    ocr = lambda blob: (["Total return", "+$12,704.33 (+4,234.78%)", "LUNR $12.5 Call 1/16"], 0.98)
    out = IR.collect(budget_s=60, ocr=ocr, fetch=fetch)
    assert out["rows"] == 2 and out["status"] == "ok"          # 2 images of the win post; the foreign host refused
    got = A.read_kind("reddit_images")
    assert set(got["id"]) == {"t3_win#img0", "t3_win#img1"}
    r = got.iloc[0]
    assert r["image_kind"] == "gain_screenshot" and r["post_id"] == "t3_win" and r["reader_version"] == IR.READER_VERSION
    assert "png-bytes" not in " ".join(map(str, got.values.ravel()))   # the picture itself is never stored
    # a second night reads nothing new
    assert IR.collect(budget_s=60, ocr=ocr, fetch=fetch)["rows"] == 0


def test_collect_off_switch(monkeypatch):
    monkeypatch.setenv("RTSA_IMAGES", "0")
    assert IR.collect()["status"] == "skipped"


def test_ocr_failure_is_failed_not_blocked(tmp_path, monkeypatch):
    _archive(tmp_path, monkeypatch)

    def broken(blob):
        raise RuntimeError("onnxruntime could not load the model")

    out = IR.collect(budget_s=60, ocr=broken, fetch=lambda u: b"x" if "redd.it" in u else IR._fetch(u))
    assert out["rows"] == 0 and out["status"] == "failed" and "RuntimeError" in out["detail"]
    # a host that refuses every fetch is "blocked", not a failure
    def refuse(u):
        raise ConnectionError("403")
    assert IR.collect(budget_s=60, ocr=lambda b: (["x"], 1.0), fetch=refuse)["status"] == "blocked"
