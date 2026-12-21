"""Survivorship fix for the small-cap universe: delisted names (Tiingo list + Alpaca bars), their Reddit mentions,
and the last-close exit. Synthetic data, no network."""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.i_pipeline import delisted as DL
from src.i_pipeline import paths
from src.i_pipeline import smallcap as S


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    for sub in ("market", "pipeline", "nlp", "processed/reddit/by_day"):
        (data / sub).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(paths, "data_dir", data)
    monkeypatch.setattr(paths, "market_dir", data / "market")
    monkeypatch.setattr(paths, "prices_path", data / "market" / "prices_daily.csv")
    monkeypatch.setattr(paths, "pipeline_dir", data / "pipeline")
    monkeypatch.setattr(paths, "ensure_dirs", lambda: None)
    S._refresh_paths()
    DL._refresh_paths()
    return data


def tiingo_zip(rows):
    csv = "ticker,exchange,assetType,priceCurrency,startDate,endDate\n" + "".join(",".join(r) + "\n" for r in rows)
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("supported_tickers.csv", csv)
    return b.getvalue()


ROWS = [
    ("dead", "NASDAQ", "Stock", "USD", "2019-01-02", "2025-11-14"),     # delisted inside the window
    ("old", "NYSE", "Stock", "USD", "2010-01-04", "2019-05-01"),        # stopped before the window
    ("live", "NYSE", "Stock", "USD", "2015-01-02", str(pd.Timestamp.now().date())),   # still trades (dated today so the fixture never ages)
    ("pnk", "OTC", "Stock", "USD", "2015-01-02", "2025-01-02"),         # OTC: not an exchange listing
    ("fnd", "NYSE ARCA", "ETF", "USD", "2015-01-02", "2025-01-02"),     # not a stock
    ("brk-c", "NYSE", "Stock", "USD", "2015-01-02", "2024-06-03"),
    ("renm", "NASDAQ", "Stock", "USD", "2015-01-02", "2024-03-01"),     # renamed: bars continue under a new symbol
]


def test_parse_tiingo_keeps_us_stocks_that_stopped_trading():
    d = DL.parse_tiingo(tiingo_zip(ROWS), since="2021-01-01", today=pd.Timestamp("2026-12-08"))
    assert set(d["ticker"]) == {"DEAD", "BRK-C", "RENM"}
    c = DL.candidates("2021-01-01", {"RENM2"}, d, None)
    assert set(c["ticker"]) == {"DEAD", "BRK-C", "RENM"}
    assert set(DL.candidates("2021-01-01", {"DEAD"}, d, None)["ticker"]) == {"BRK-C", "RENM"}   # symbol reused today


def fake_bars(calls):
    """DEAD and BRK-C stop at their end date; RENM's bars run to today (a rename)."""
    def bars(syms, adj, asof):
        calls.append((tuple(syms), adj, asof))
        out = []
        for s in syms:
            end = {"DEAD": "2025-11-14", "BRK-C": "2024-06-03", "RENM": str(pd.Timestamp.now().date())}[s]
            d = pd.bdate_range("2023-01-02", end)
            px = np.linspace(20, 3 if s == "DEAD" else 25, len(d))
            out.append(pd.DataFrame({"ticker": s, "date": d.strftime("%Y-%m-%d"), "open": px, "high": px, "low": px,
                                     "close": px * (0.99 if adj == "all" else 1), "volume": 1e6}))
        return pd.concat(out)
    return bars


def test_fetch_prices_uses_asof_and_drops_renames():
    c = DL.parse_tiingo(tiingo_zip(ROWS), since="2021-01-01", today=pd.Timestamp("2026-12-08"))
    calls = []
    px, meta = DL.fetch_prices(c, "2023-01-01", bars=fake_bars(calls), verbose=False, today=pd.Timestamp("2026-12-08"))
    assert set(px["ticker"]) == {"DEAD", "BRK-C"} and set(meta["ticker"]) == {"DEAD", "BRK-C"}
    asofs = {a for _, _, a in calls}
    assert "2025-11-14" in asofs and "2024-06-03" in asofs          # each batch asks as of a day the symbol was in use
    assert (px["adj_close"] < px["close"]).all()
    assert str(meta.set_index("ticker").loc["DEAD", "last_bar"].date()) == "2025-11-14"


def test_extract_mentions_only_while_trading():
    meta = pd.DataFrame({"ticker": ["DEAD", "BRK-C"], "start_date": pd.to_datetime(["2019-01-02", "2015-01-02"]),
                         "end_date": pd.to_datetime(["2025-11-14", "2024-06-03"]),
                         "last_bar": pd.to_datetime(["2025-11-14", "2024-06-03"]), "source": "tiingo"})
    posts = pd.DataFrame({
        "post_id": ["a", "b", "c", "d"],
        "created_at": pd.to_datetime(["2025-11-10", "2026-03-01", "2025-11-12", "2024-05-01"], utc=True),
        "text": ["$DEAD is going to the moon", "$DEAD again, a year later", "nothing here, dead quiet", "BRK.C shares cheap $BRK"],
    })
    m = DL.extract_mentions(posts, meta)
    assert ("a", "DEAD") in set(map(tuple, m.values))
    assert "b" not in set(m["post_id"]) and "c" not in set(m["post_id"])     # after the last bar / lowercase word


def test_hold_last_close_extends_exit():
    p = pd.DataFrame({"date": pd.to_datetime(["2025-11-13", "2025-11-14"]), "ticker": "DEAD", "open": [4.0, 3.0],
                      "high": np.nan, "low": np.nan, "close": [3.5, 3.0], "adj_close": [3.5, 3.0], "volume": 1e6})
    cal = pd.bdate_range("2025-11-10", "2025-12-31")
    meta = pd.DataFrame({"ticker": ["DEAD"]})
    syn = DL.hold_last_close(p, meta, cal, days=5)
    assert len(syn) == 5 and (syn["open"] == 3.0).all() and syn["date"].min() > pd.Timestamp("2025-11-14")
    assert (syn["volume"] == 0).all() and syn["synthetic"].all()


def test_add_delisted_end_to_end(env):
    calls = []
    r = S.add_delisted({"LIVE"}, start="2023-01-01", verbose=False,
                       tiingo_get=lambda u: type("R", (), {"status_code": 200, "content": tiingo_zip(ROWS)})(),
                       bars=fake_bars(calls))
    assert "2 delisted names added" in r
    assert set(S.load_prices()["ticker"]) == {"DEAD", "BRK-C"}
    assert set(DL.load()["ticker"]) == {"DEAD", "BRK-C"}
    # second call inside the refresh window does nothing
    n = len(calls)
    assert "fresh" in S.add_delisted({"LIVE"}, start="2023-01-01", verbose=False, bars=fake_bars(calls))
    assert len(calls) == n


def test_universe_ranks_delisted_with_survivors_and_note_says_so(env):
    dates = pd.bdate_range("2023-01-02", "2023-06-30")
    syms = [f"S{c}{d}" for c in "ABC" for d in "ABCD"]
    rows = [pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "ticker": t, "open": 10.0, "close": 10.0, "adj_close": 10.0,
                          "volume": 1e5 * (i + 1)}) for i, t in enumerate(syms)]

    def dl(symbols, start):
        p = pd.concat(rows)
        return p[p["ticker"].isin(symbols)]

    def bars(symbols, adj, asof):           # DEAD trades heavily until mid-May, then stops
        d = pd.bdate_range("2023-01-02", "2023-05-15")
        return pd.DataFrame({"ticker": "DEAD", "date": d.strftime("%Y-%m-%d"), "open": 10.0, "high": 10.0, "low": 10.0,
                             "close": 10.0, "volume": 1e8})
    tz = [("dead", "NASDAQ", "Stock", "USD", "2019-01-02", "2023-05-15")]
    r = S.build_dollar_volume_universe(download=dl, symbols=syms, verbose=False, start="2023-01-01", top_n=5,
                                       delisted_kw={"tiingo_get": lambda u: type("R", (), {"status_code": 200, "content": tiingo_zip(tz)})(),
                                                    "bars": bars})
    m = S.load_membership_raw().set_index("date")
    assert "DEAD" in m.loc["2023-04-28", "tickers"].split(",")
    assert r["delisted_members"] == 1 and "Delisted companies included" in S.survivorship_note()


def test_names_already_in_core_file_still_count_as_delisted(env):
    """A former S&P name with core-file history: no second download, but it gets delisted metadata."""
    d = pd.bdate_range("2023-01-02", "2025-11-14")
    pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "ticker": "DEAD", "open": 5.0, "close": 5.0, "adj_close": 5.0,
                  "volume": 1e6}).to_csv(paths.prices_path, index=False)
    calls = []
    r = S.add_delisted({"LIVE"}, start="2023-01-01", verbose=False,
                       tiingo_get=lambda u: type("R", (), {"status_code": 200, "content": tiingo_zip(ROWS)})(),
                       bars=fake_bars(calls))
    meta = DL.load().set_index("ticker")
    assert "DEAD" in meta.index and "core_prices" in meta.loc["DEAD", "source"]
    assert all("DEAD" not in syms for syms, _, _ in calls)                  # not downloaded again
    assert "DEAD" not in set(S.load_prices()["ticker"])


def test_last_real_day_is_exit_only():
    from src.i_pipeline import smallcap_eval as E
    last = pd.Series({"DEAD": pd.Timestamp("2025-11-14")})
    ev = pd.DataFrame({"day": pd.to_datetime(["2025-11-13", "2025-11-14", "2025-11-14"]), "ticker": ["DEAD", "DEAD", "LIVE"],
                       "group": "viral_top"})
    kept = E.drop_unenterable(ev, last)
    assert list(zip(kept["ticker"], kept["day"].dt.day)) == [("DEAD", 13), ("LIVE", 14)]
    f = pd.DataFrame({"date": pd.to_datetime(["2025-11-13", "2025-11-14"]), "ticker": "DEAD", "y_excess_5d": [0.1, 0.2]})
    assert E.blank_unenterable(f, last)["y_excess_5d"].isna().tolist() == [False, True]
