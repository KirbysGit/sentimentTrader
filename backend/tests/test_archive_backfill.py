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


def _write_day(root, day, n):
    import pandas as pd
    p = root / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}" / f"reddit_posts_archive_{day:%Y%m%d}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": [f"{day:%d}{i}" for i in range(n)], "created_at": [f"{day}T12:00:00+00:00"] * n}).to_csv(p, index=False)


def test_process_pending_is_resumable_and_never_repeats(tmp_path, monkeypatch):
    raw = tmp_path / "raw" / "reddit"
    monkeypatch.setattr(bra, "raw_reddit_dir", raw)
    monkeypatch.setattr(bra, "data_dir", tmp_path)
    for d in (date(2026, 3, 10), date(2026, 3, 11), date(2026, 3, 12)):
        _write_day(raw, d, 3)

    seen = []
    now = {"t": 0.0, "per_day": 50 * 60}   # each day takes 50 minutes of fake time

    class P:
        def process(self, df, run_id, full_days, strict=False):
            assert full_days and strict
            seen.append(str(df["id"].iloc[0])[:2])
            now["t"] += now["per_day"]

    monkeypatch.setattr(bra.time, "time", lambda: now["t"])
    # a 45-minute budget is used up by the first day: one day folded, two left
    assert bra.process_pending(budget_min=45, processor=P()) == "folded 1 day(s), 2 left"
    assert seen == ["10"]

    now["per_day"] = 60   # fast days: both remaining fit in the budget
    assert bra.process_pending(budget_min=45, processor=P()) == "folded 2 day(s), 0 left"
    assert seen == ["10", "11", "12"]
    assert bra.process_pending(budget_min=45, processor=P()) == "nothing pending"
    assert set(bra.load_ledger()) == {f"reddit_posts_archive_202603{d}.csv" for d in (10, 11, 12)}


def test_push_expect_base_refuses_when_newer_snapshot(tmp_path, monkeypatch):
    spec2 = importlib.util.spec_from_file_location(
        "ds", Path(__file__).resolve().parents[1] / "scripts/ci/data_store.py")
    ds = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ds)
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_text("a\n1\n")
    (data / ds.BASE_FILE).write_text("data-20261208-125420.tar.gz.enc")
    monkeypatch.setattr(ds, "data_dir", data)
    monkeypatch.setattr(ds, "_passphrase", lambda: b"x" * 16)
    monkeypatch.setattr(ds, "get_release", lambda create=False: {"id": 1, "upload_url": "u{x}"})
    monkeypatch.setattr(ds, "snapshots", lambda rel: [{"name": "data-20261209-085638.tar.gz.enc", "size": 1}])
    uploads = []
    monkeypatch.setattr(ds, "_req", lambda *a, **k: uploads.append(a))
    assert ds.cmd_push(expect_base=True) == 6
    assert uploads == []


def test_failed_write_is_not_recorded(tmp_path, monkeypatch):
    raw = tmp_path / "raw" / "reddit"
    monkeypatch.setattr(bra, "raw_reddit_dir", raw)
    monkeypatch.setattr(bra, "data_dir", tmp_path)
    _write_day(raw, date(2026, 3, 10), 2)

    class Boom:
        def process(self, df, run_id, full_days, strict=False):
            raise OSError("master file locked")

    import pytest
    with pytest.raises(OSError):
        bra.process_pending(processor=Boom())
    assert bra.load_ledger() == {}
