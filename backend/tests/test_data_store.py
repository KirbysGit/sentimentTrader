import importlib.util
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("data_store", Path(__file__).resolve().parents[1] / "scripts" / "ci" / "data_store.py")
ds = importlib.util.module_from_spec(spec)
sys.modules["data_store"] = ds
spec.loader.exec_module(ds)


def test_roundtrip_and_excludes_reasoning(tmp_path):
    src = tmp_path / "data"
    (src / "ledger").mkdir(parents=True)
    (src / "reasoning").mkdir()
    (src / "ledger" / "predictions.csv").write_text("a,b\n1,2\n")
    (src / "reasoning" / "reasoning.json").write_text("{}")
    (src / "last_seen_created_utc.json").write_text('{"x": 1}')
    blob = ds.encrypt(ds.pack(src), b"correct horse battery staple")
    assert b"predictions" not in blob
    out = tmp_path / "out"
    n = ds.unpack(ds.decrypt(blob, b"correct horse battery staple"), out)
    assert n == 2
    assert (out / "ledger" / "predictions.csv").read_text() == "a,b\n1,2\n"
    assert not (out / "reasoning").exists()


def test_wrong_passphrase_fails(tmp_path):
    (tmp_path / "f.csv").write_text("x")
    blob = ds.encrypt(ds.pack(tmp_path), b"one passphrase that is long")
    with pytest.raises(ValueError):
        ds.decrypt(blob, b"another passphrase, also long")
