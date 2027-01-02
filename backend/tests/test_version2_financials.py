"""Version 2 financials: first-filed values, next-day use, trailing year, splits, staleness. Synthetic, no network."""
import numpy as np
import pandas as pd
import pytest

from src.o_version2 import financials as F

Q = [("01-01", "03-31", "05-01"), ("04-01", "06-30", "08-01"), ("07-01", "09-30", "11-01")]


def item(start, end, val, filed, form="10-Q"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form} if start else \
        {"end": end, "val": val, "filed": filed, "form": form}


def company(years=(2021, 2022, 2023), quarter=100.0, shares=(1000.0,) * 3):
    """Sales `quarter` a quarter growing 10% a year, cost 60%, profit 10%, year-to-date filings like real 10-Qs."""
    f = {t: [] for t in ("Revenues", "CostOfRevenue", "NetIncomeLoss", "Assets", "StockholdersEquity",
                         "WeightedAverageNumberOfSharesOutstandingBasic")}
    for i, y in enumerate(years):
        q = quarter * 1.1 ** i
        ends = [(f"{y}-{e}", f"{y}-{d}", n + 1, "10-Q") for n, (_, e, d) in enumerate(Q)] + \
               [(f"{y}-12-31", f"{y + 1}-02-15", 4, "10-K")]
        for end, filed, n, form in ends:
            for tag, x in (("Revenues", 1.0), ("CostOfRevenue", 0.6), ("NetIncomeLoss", 0.1)):
                f[tag].append(item(f"{y}-01-01", end, 1e6 * q * n * x, filed, form))
            f["Assets"].append(item(None, end, 1e6 * 1000 * 1.2 ** i, filed, form))
            f["StockholdersEquity"].append(item(None, end, 1e6 * 500, filed, form))
            f["WeightedAverageNumberOfSharesOutstandingBasic"].append(item(f"{y}-01-01", end, 1e6 * shares[i], filed, form))
    return {"facts": {"us-gaap": {t: {"units": {("shares" if "Shares" in t else "USD"): v}} for t, v in f.items()}}}


def facts(**kw):
    return F.parse_company_facts(company(**kw), 1)


def on(pf, filed):
    return pf.set_index("filed").loc[pd.Timestamp(filed)]


def table(pf, dates, close=10.0, splits=(), last="2262-01-01"):
    px = pd.DataFrame({"AAA": close}, index=pd.DatetimeIndex(dates))
    tc = pd.DataFrame([("AAA", 1, pd.Timestamp("1990-01-01"), pd.Timestamp(last))], columns=["ticker", "cik", "first", "last"])
    sp = pd.DataFrame([("AAA", pd.Timestamp("2015-01-01"), 1.0)] + [("AAA", pd.Timestamp(d), r) for d, r in splits],
                      columns=["ticker", "date", "ratio"])
    return F.daily(pf, tc, px, sp).set_index("date")


def test_first_filed_value_wins_and_amendments_are_ignored():
    doc = company()
    a = doc["facts"]["us-gaap"]["Assets"]["units"]["USD"]
    a.insert(0, item(None, "2021-03-31", 9e9, "2022-05-01"))              # restated a year later
    a.insert(0, item(None, "2021-03-31", 8e9, "2021-04-20", "10-Q/A"))    # amendment
    d = F.parse_company_facts(doc, 1)
    r = d[(d["tag"] == "Assets") & (d["end"] == "2021-03-31")]
    assert len(r) == 1 and r["val"].iloc[0] == 1e9 and r["filed"].iloc[0] == pd.Timestamp("2021-05-01")


def test_trailing_year_mid_year_and_full_year():
    pf = F.per_filing(facts())
    # after the 2022 Q2 report: 2021 (400) + first half 2022 (220) - first half 2021 (200) = 420, profit 10%
    assert on(pf, "2022-08-01")["earnings"] == pytest.approx(42e6)
    assert on(pf, "2023-02-15")["earnings"] == pytest.approx(44e6)
    assert np.isnan(on(pf, "2021-08-01")["earnings"])                     # no full year known yet
    # no GrossProfit tag: sales minus cost
    assert on(pf, "2023-02-15")["gross_profit_assets"] == pytest.approx(440 * 0.4 / 1200)
    assert on(pf, "2023-02-15")["asset_growth"] == pytest.approx(0.2)


def test_trailing_year_when_the_annual_report_uses_another_tag():
    doc = company()
    g = doc["facts"]["us-gaap"]
    rows = g["NetIncomeLoss"]["units"]["USD"]
    g["ProfitLoss"] = {"units": {"USD": [dict(i, val=i["val"] * 1.05) for i in rows]}}       # in every filing
    g["NetIncomeLoss"]["units"]["USD"] = [i for i in rows if i["form"] == "10-Q"]            # never in a 10-K
    assert on(F.per_filing(F.parse_company_facts(doc, 1)), "2022-08-01")["earnings"] == pytest.approx(42e6 * 1.05)


def test_later_filings_never_change_earlier_rows():
    full = facts()
    early = F.per_filing(full[full["filed"] <= "2022-08-01"])
    late = F.per_filing(full)
    pd.testing.assert_frame_equal(early, late[late["filed"] <= "2022-08-01"].reset_index(drop=True), check_dtype=False)


def test_used_only_from_the_day_after_filing_and_until_stale():
    pf = F.per_filing(facts())
    d = table(pf, pd.bdate_range("2023-02-13", "2025-01-10"))
    assert d.loc["2023-02-15", "asset_growth"] != pytest.approx(d.loc["2023-02-16", "asset_growth"]) or \
        d.loc["2023-02-15", "earnings_to_market"] != pytest.approx(d.loc["2023-02-16", "earnings_to_market"])
    assert d.loc["2023-02-16", "earnings_to_market"] == pytest.approx(44e6 / (1000e6 * 10))
    assert d.index.max() <= pd.Timestamp("2023-12-31") + pd.Timedelta(days=F.MAX_AGE_DAYS)   # last period end 2023-12-31


def test_split_moves_the_share_count_not_the_measures():
    # 2-for-1 on 2023-03-01: counts filed after it double, and Yahoo's old prices are already halved
    pf = F.per_filing(facts(shares=(1000.0, 1000.0, 2000.0)))
    d = table(pf, pd.DatetimeIndex(["2022-08-10", "2023-05-10"]), close=5.0, splits=[("2023-03-01", 2.0)])
    assert d.loc["2022-08-10", "book_to_market"] == pytest.approx(500e6 / (2000e6 * 5))
    assert d.loc["2023-05-10", "book_to_market"] == pytest.approx(500e6 / (2000e6 * 5))
    assert d.loc["2023-05-10", "share_growth"] == pytest.approx(0.0)


def test_unknown_split_history_gives_no_share_measures():
    pf = F.per_filing(facts())
    px = pd.DataFrame({"AAA": 10.0}, index=pd.DatetimeIndex(["2023-05-10"]))
    tc = F.ticker_ciks(pd.DataFrame(columns=["ticker", "issuer_cik", "filing_date"]), {1: "AAA"})
    d = F.daily(pf, tc, px, pd.DataFrame(columns=["ticker", "date", "ratio"])).iloc[0]
    assert np.isnan(d["book_to_market"]) and np.isnan(d["share_growth"]) and np.isfinite(d["asset_growth"])


def test_company_with_one_year_of_filings_still_gets_the_other_measures():
    d = table(F.per_filing(facts(years=(2023,))), pd.DatetimeIndex(["2024-03-01"])).iloc[0]
    assert np.isnan(d["share_growth"]) and np.isnan(d["asset_growth"]) and np.isfinite(d["book_to_market"])


def test_mistyped_share_count_gives_no_share_based_measure():
    d = table(F.per_filing(facts(shares=(1000.0, 1000.0, 1.0))), pd.DatetimeIndex(["2023-03-01", "2024-03-01"]))
    assert d["share_growth"].tolist()[0] == pytest.approx(0) and np.isfinite(d["book_to_market"].iloc[0])
    assert d.iloc[1][["share_growth", "book_to_market", "earnings_to_market"]].isna().all()
    assert np.isfinite(d["gross_profit_assets"].iloc[1])
    real = table(F.per_filing(facts(shares=(1000.0, 1000.0, 20000.0))), pd.DatetimeIndex(["2024-03-01"]), splits=[("2023-03-15", 20.0)])
    assert real["share_growth"].iloc[0] == pytest.approx(0)               # a real 20-for-1 split is not a slip


def test_wrong_share_class_basis_is_dropped():
    pf = F.per_filing(facts(shares=(1.0, 1.0, 1.0)))                       # value 1000x too small
    d = table(pf, pd.DatetimeIndex(["2023-05-10"])).iloc[0]
    assert np.isnan(d["book_to_market"]) and np.isnan(d["earnings_to_market"])


def test_reused_ticker_maps_to_the_company_of_that_time():
    old = pd.DataFrame({"ticker": ["AAA", "AAA"], "issuer_cik": [7, 7], "filing_date": pd.to_datetime(["2018-01-05", "2019-06-01"])})
    new = pd.DataFrame({"ticker": ["AAA"], "issuer_cik": [9], "filing_date": pd.to_datetime(["2021-03-01"])})
    tc = F.ticker_ciks(pd.concat([old, new]), {9: "AAA"})
    c = F.cik_on(tc, "AAA", pd.DatetimeIndex(["2017-06-01", "2019-01-02", "2022-01-03"]))
    assert list(c) == [7, 7, 9]


def test_parse_splits_and_no_answer():
    doc = {"chart": {"result": [{"events": {"splits": {"1": {"date": 1598880600, "numerator": 4, "denominator": 1}}}}]}}
    assert F.parse_splits(doc) == [(pd.Timestamp("2020-08-31"), 4.0)]
    with pytest.raises(ValueError):
        F.parse_splits({"chart": {"result": None}})


def test_version1_inputs_are_untouched():
    from src.i_pipeline import sources  # noqa: F401
    from src.i_pipeline.registry import catalog
    assert not catalog()["feature"].str.contains("book_to_market|gross_profit|asset_growth|share_growth").any()


class Feed:
    """data.sec.gov with company 1's last report listed under company 2."""

    def __init__(self, scale=1.0, listed=True):
        docs = company()["facts"]["us-gaap"]
        mine, other = {}, {}
        for tag, body in docs.items():
            (unit, rows), = body["units"].items()
            rows = [dict(r, accn=r["filed"]) for r in rows]
            last = [dict(r, val=r["val"] * scale) for r in rows if r["filed"] == "2024-02-15"]
            comparatives = [dict(r, filed="2024-02-15", accn="2024-02-15", val=r["val"] * scale)
                            for r in rows if r["filed"] == "2023-02-15"]
            own = [dict(r, val=7.0, filed="2023-11-01", accn="other") for r in last]   # company 2's own report
            mine[tag] = {"units": {unit: [r for r in rows if r["filed"] != "2024-02-15"]}}
            other[tag] = {"units": {unit: own + comparatives + last}}
        self.facts = {1: {"facts": {"us-gaap": mine}}, 2: {"facts": {"us-gaap": other}}}
        self.frame = {"data": [{"accn": "2024-02-15", "cik": 2}] if listed else []}

    def get(self, url, **kw):
        import json
        from types import SimpleNamespace
        if "submissions" in url:
            doc = {"filings": {"recent": {"accessionNumber": ["2024-02-15", "x", "2023-11-01"], "form": ["10-K", "8-K", "10-Q"],
                                          "reportDate": ["2023-12-31", "2024-01-05", "2023-09-30"],
                                          "filingDate": ["2024-02-15", "2024-01-06", "2023-11-01"]}}}
        elif "frames" in url:
            doc = self.frame if "CY2023Q4I" in url else {"data": []}
        else:
            doc = self.facts[int(url.split("CIK")[1][:10])]
        return SimpleNamespace(status_code=200, content=json.dumps(doc))


def misfiled(tmp_path, monkeypatch, **kw):
    monkeypatch.setattr(F, "data_dir", tmp_path)
    feed = Feed(**kw)
    F.fetch_facts([1], http=feed, verbose=False)
    return feed, F.fetch_misfiled([1], http=feed, today=pd.Timestamp("2024-03-01"))


def test_report_listed_under_another_company_is_recovered(tmp_path, monkeypatch):
    feed, out = misfiled(tmp_path, monkeypatch)
    assert out["found"] == [(1, "2024-02-15")]
    got = F.load_facts([1]).sort_values(["tag", "end"]).reset_index(drop=True)
    want = facts().sort_values(["tag", "end"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(got, want, check_dtype=False)           # exactly as if it had never been misplaced
    F.fetch_facts([1], max_age_days=0, http=feed, verbose=False)          # a fresh download doesn't lose it
    assert len(F.load_facts([1])) == len(want)
    assert F.fetch_misfiled([1], http=feed, today=pd.Timestamp("2024-03-01"))["found"] == []


def test_another_companys_figures_are_refused(tmp_path, monkeypatch):
    _, out = misfiled(tmp_path, monkeypatch, scale=1.3)                   # last year's figures don't match ours
    assert out["rejected"] == [(1, "2024-02-15")] and F.load_facts([1])["filed"].max() == pd.Timestamp("2023-11-01")


def test_report_nowhere_in_the_feed_is_reported(tmp_path, monkeypatch):
    _, out = misfiled(tmp_path, monkeypatch, listed=False)
    assert out["not_found"] == [(1, "2024-02-15")]


def test_load_table_from_files_on_disk(tmp_path, monkeypatch):
    from src.i_pipeline import membership as M
    from src.i_pipeline.alt import insider
    monkeypatch.setattr(F, "data_dir", tmp_path)
    monkeypatch.setattr(F.paths, "prices_path", tmp_path / "prices.csv")
    monkeypatch.setattr(M.paths, "membership_path", tmp_path / "members.csv")
    (tmp_path / "facts").mkdir()
    facts().to_csv(tmp_path / "facts" / "1.csv.gz", index=False)
    pd.DataFrame({"ticker": ["META"], "date": ["2015-01-01"], "ratio": [1.0]}).to_csv(tmp_path / "splits.csv", index=False)
    pd.DataFrame({"date": ["2022-08-02", "2022-08-02"], "ticker": ["META", "SPY"], "close": [10.0, 400.0],
                  "adj_close": [9.0, 390.0]}).to_csv(tmp_path / "prices.csv", index=False)
    pd.DataFrame({"date": ["2020-01-02"], "tickers": ["FB"]}).to_csv(tmp_path / "members.csv", index=False)
    monkeypatch.setattr(insider.paths, "insider_dir", tmp_path / "insider")   # no company list on disk either
    monkeypatch.setattr(insider, "_http", lambda: pytest.fail("went to the network"))
    monkeypatch.setattr(insider, "load_insider", lambda: pd.DataFrame(
        {"ticker": ["FB"], "issuer_cik": [1], "filing_date": [pd.Timestamp("2018-01-01")]}))
    d = F.load_table(start="2022-01-01")
    assert d["ticker"].tolist() == ["META"]                                # an index symbol since renamed
    assert d["earnings_to_market"].iloc[0] == pytest.approx(42e6 / (1e9 * 10.0))   # raw close, not adjusted


def test_company_without_numbers_does_not_break_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "data_dir", tmp_path)
    (tmp_path / "facts").mkdir()
    pd.DataFrame(columns=F.FACT_COLS).to_csv(tmp_path / "facts" / "1.csv.gz", index=False)
    pd.DataFrame([(2, "Assets", None, "2020-12-31", 5e9, "2021-02-01")], columns=F.FACT_COLS).to_csv(
        tmp_path / "facts" / "2.csv.gz", index=False)
    d = F.load_facts([1, 2])
    assert all(d[c].dtype.kind == "M" for c in ("start", "end", "filed"))
    assert len(F.per_filing(d)) == 1


def test_splits_read_off_raw_and_adjusted_prices(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "data_dir", tmp_path)
    days = pd.bdate_range("2021-01-04", periods=6)
    raw = pd.DataFrame({"ticker": "OLD", "date": days.strftime("%Y-%m-%d"), "close": [400.0, 404, 408, 102, 103, 104]})
    adj = raw.assign(close=[100.0, 101, 102, 102, 103, 104])
    pd.DataFrame([("LIVE", "2015-01-01", 1.0)], columns=["ticker", "date", "ratio"]).to_csv(tmp_path / "splits.csv", index=False)
    asked = []

    def bars(syms, a, asof):
        asked.append((syms, a, asof))
        return raw if a == "raw" else adj

    F.fetch_missing_splits(pd.DataFrame({"OLD": adj["close"].to_numpy(), "LIVE": 1.0}, index=days), bars=bars)
    got = pd.read_csv(tmp_path / "splits.csv", parse_dates=["date"])
    assert asked == [(["OLD"], "raw", "2021-01-11"), (["OLD"], "split", "2021-01-11")]
    assert list(got[got["ticker"] == "OLD"][["date", "ratio"]].itertuples(index=False, name=None)) == [
        (pd.Timestamp("2015-01-01"), 1.0), (days[3], 4.0)]
    assert F.split_factor(got, "OLD", pd.Series([days[0], days[4]])).tolist() == [4.0, 1.0]


def test_sister_company_under_the_same_ticker_does_not_take_it_over():
    def rows(t, cik, dates):
        return [(t, cik, pd.Timestamp(d)) for d in dates]
    f = pd.DataFrame(
        rows("DLR", 1, ["2016-01-04", "2024-01-04"]) + rows("DLR", 2, ["2020-06-01"] * 5)                   # 1 is in today's list
        + rows("OLD", 3, ["2016-01-04", "2018-01-04", "2022-01-04"]) + rows("OLD", 4, ["2019-01-04"])       # nobody is: most filings
        + rows("NEW", 5, ["2016-01-04"] * 9 + ["2020-02-01"]) + rows("NEW", 6, ["2020-01-10", "2021-01-10"]),   # a real handover
        columns=["ticker", "issuer_cik", "filing_date"])
    tc = F.ticker_ciks(f, {1: "DLR"})
    assert {(r.ticker, r.cik) for r in tc.itertuples()} == {("DLR", 1), ("OLD", 3), ("NEW", 5), ("NEW", 6)}
    assert F.cik_on(tc, "NEW", pd.DatetimeIndex(["2019-01-02", "2020-06-01"])).tolist() == [5, 6]
    tc = F.ticker_ciks(f, {1: "DLR", 7: "DLR", 8: "OLD"})       # 7 and 8 have no insider filing of their own
    assert set(tc.loc[tc["ticker"] == "DLR", "cik"]) == {1}
    assert F.cik_on(tc, "OLD", pd.DatetimeIndex(["2021-06-01", "2023-01-03"])).tolist() == [3, 8]
