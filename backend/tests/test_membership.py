"""Point-in-time universe: a stock only counts on dates it was in the index."""
import pandas as pd

from src.i_pipeline import membership as M


def write(tmp_path):
    p = tmp_path / "m.csv"
    pd.DataFrame({"date": ["2020-01-02", "2021-06-01", "2022-06-09"],
                  "tickers": ["AAPL,FB,XOM,SIVB", "AAPL,FB,XOM,TSLA", "AAPL,META,TSLA,BRK.B"]}).to_csv(p, index=False)
    return p


def test_mask_uses_snapshot_in_force(tmp_path):
    p = write(tmp_path)
    dates = pd.bdate_range("2020-01-01", "2023-01-01")
    have = {"AAPL", "META", "XOM", "TSLA", "BRK-B"}            # no prices for SIVB (failed bank)
    m = M.membership_mask(dates, have, path=p)
    assert not m.loc["2020-01-01"].any()                        # before the first snapshot: nobody
    assert m.loc["2020-06-01", "XOM"] and not m.loc["2020-06-01", "TSLA"]   # TSLA joins later
    assert m.loc["2021-06-01", "TSLA"] and not m.loc["2021-05-28", "TSLA"]  # not one day early
    assert not m.loc["2022-07-01", "XOM"]                       # dropped out
    assert m.loc["2020-06-01", "META"]                          # FB's member-days use META's prices
    assert m.loc["2022-07-01", "BRK-B"]                         # BRK.B -> Yahoo's BRK-B
    assert "SIVB" not in m.columns


def test_coverage_report_names_the_hole(tmp_path):
    p = write(tmp_path)
    dates = pd.bdate_range("2020-01-01", "2023-01-01")
    rep = M.coverage_report(dates, {"AAPL", "META", "XOM", "TSLA", "BRK-B"}, start="2020-01-01", path=p)
    assert rep["n_missing_symbols"] == 1 and rep["top_missing"][0][0] == "SIVB"
    assert 0 < rep["coverage_pct"] < 100


def test_symbols_since_includes_renames(tmp_path):
    p = write(tmp_path)
    syms = M.symbols_since("2020-06-01", path=p)
    assert {"FB", "META", "SIVB", "BRK-B"} <= set(syms)


def test_download_tries_each_file_name(tmp_path, monkeypatch):
    import requests
    asked = []

    class R:
        def __init__(self, ok): self.ok, self.text = ok, "date,tickers\n" + '2020-01-02,"AAPL,XOM"\n' * 101
        def raise_for_status(self):
            if not self.ok:
                raise requests.HTTPError("404")

    monkeypatch.setattr(M.paths, "ensure_dirs", lambda: None)
    monkeypatch.setattr(requests, "get", lambda url, **k: asked.append(url) or R(len(asked) == 2))
    M.download_membership(tmp_path / "m.csv")
    assert asked == M.SOURCE_URLS[:2] and asked[0].endswith("Historical%20Components.csv")
    assert (tmp_path / "m.csv").exists()
