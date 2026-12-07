import importlib.util
from datetime import date
from pathlib import Path

import requests

spec = importlib.util.spec_from_file_location(
    "bra", Path(__file__).resolve().parents[1] / "scripts/quality/backfill_reddit_archive.py")
bra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bra)


def test_failed_sub_skips_day_without_partial_file(tmp_path, monkeypatch):
    monkeypatch.setattr(bra, "raw_reddit_dir", tmp_path)

    def fake_posts(sub, dt):
        if sub == "etfs":
            raise requests.HTTPError("422")
        return [{"id": "a1", "created_utc": int(dt.timestamp()) + 60, "title": "t"}]

    monkeypatch.setattr(bra, "posts_for_day", fake_posts)
    out = bra.backfill_day(date(2026, 7, 17), ["stocks", "etfs"], with_comments=False)
    assert out is None
    assert not bra.archive_path(date(2026, 7, 17)).exists()


def test_get_retries_transient_error(monkeypatch):
    calls = []

    class R:
        def __init__(self, code):
            self.status_code = code

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(str(self.status_code))

        def json(self):
            return {"data": [{"id": "x"}]}

    def fake_get(*a, **k):
        calls.append(1)
        return R(422 if len(calls) == 1 else 200)

    monkeypatch.setattr(bra.requests, "get", fake_get)
    monkeypatch.setattr(bra.time, "sleep", lambda s: None)
    assert bra._get("posts/search", {}) == [{"id": "x"}]
    assert len(calls) == 2
