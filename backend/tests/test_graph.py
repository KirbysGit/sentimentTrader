"""Stock relationship graph (src/m_graph + sources/graph.py): schema queries, point-in-time rules, the
neighbor math, correlation refits that never peek into the month, and the 10-K / Form 3/4/5 parsers.
Synthetic data only, no network."""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.i_pipeline import sources  # noqa: F401
from src.i_pipeline.registry import BuildContext, catalog
from src.i_pipeline.sources.graph import GraphSource, leader_value, nbr_mean
from src.m_graph import correlation, industry, people, store, tenk


def E(src, dst, layer, relation="member_of", w=1.0, kf=None, ku=None):
    return {"src": src, "dst": dst, "layer": layer, "relation": relation, "weight": w,
            "known_from": kf, "known_until": ku, "source": "test", "evidence": ""}


def test_via_layer_links_stocks_sharing_a_node():
    e = store.normalize(pd.DataFrame([E("T:A", "IND:chips", "industry"), E("T:B", "IND:chips", "industry"),
                                      E("T:C", "IND:banks", "industry")]))
    p = store.links_as_of(e, "2024-01-02", "industry")
    assert set(zip(p["a"], p["b"])) == {("A", "B"), ("B", "A")}


def test_people_layer_is_point_in_time_and_drops_entities_and_owners():
    rows = [E("T:A", "P:1", "people", "director", kf="2024-03-01", ku="2025-06-01"),
            E("T:B", "P:1", "people", "director", kf="2024-01-01", ku="2025-06-01"),
            E("T:C", "P:2", "people", "10pct_owner", kf="2023-01-01"), E("T:D", "P:2", "people", "10pct_owner", kf="2023-01-01")]
    rows += [E(f"T:X{i}", "P:9", "people", "director", kf="2023-01-01") for i in range(store.MAX_PERSON_COMPANIES + 1)]
    e = store.normalize(pd.DataFrame(rows))
    assert store.links_as_of(e, "2024-02-01", "people").empty            # A's link not public yet
    p = store.links_as_of(e, "2024-04-01", "people")
    assert set(zip(p["a"], p["b"])) == {("A", "B"), ("B", "A")}           # 10% owners and the 'fund' P:9 left out
    assert store.links_as_of(e, "2025-07-01", "people").empty            # expired


def test_direct_layer_is_symmetric_and_adjacency_has_no_self_links():
    e = store.normalize(pd.DataFrame([E("T:A", "T:B", "supply", "customer", 2.0, kf="2020-01-01"),
                                      E("T:A", "T:A", "supply", "customer", 1.0, kf="2020-01-01")]))
    p = store.links_as_of(e, "2021-01-01", "supply")
    W = store.adjacency(p, ["A", "B"])
    assert W[0, 1] == 2.0 and W[1, 0] == 2.0 and W[0, 0] == 0


def test_nbr_mean_and_leader():
    dates = pd.bdate_range("2024-01-01", periods=3)
    x = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [10.0, np.nan, 30.0], "C": [5.0, 5.0, 5.0]}, index=dates)
    W = np.array([[0, 1, 1], [1, 0, 0], [0, 0, 0]], dtype=float)
    m = nbr_mean({dates[0]: W}, x)
    assert m.loc[dates[0], "A"] == 7.5 and m.loc[dates[1], "A"] == 5.0    # B missing that day: left out
    assert m.loc[dates[0], "B"] == 1.0 and np.isnan(m.loc[dates[0], "C"])  # C has no neighbors: NaN, not 0
    size = pd.DataFrame({"A": [1.0] * 3, "B": [9.0] * 3, "C": [5.0] * 3}, index=dates)
    lv = leader_value({dates[1]: W}, size, x)
    assert lv.loc[dates[2], "A"] == 30.0 and np.isnan(lv.loc[dates[2], "B"])  # B is the bigger one: no leader


def test_correlation_clusters_and_no_peeking_into_the_month():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2023-01-02", periods=300)
    f1, f2 = rng.normal(0, 1, 300), rng.normal(0, 1, 300)
    cols = {f"a{i}": f1 + rng.normal(0, 0.5, 300) for i in range(4)}
    cols.update({f"b{i}": f2 + rng.normal(0, 0.5, 300) for i in range(4)})
    r = pd.DataFrame(cols, index=dates)
    ms = pd.Timestamp("2023-11-01")
    W = correlation.monthly(r, [ms])[ms]
    names = list(r.columns)
    for i, n in enumerate(names):
        nb = {names[j] for j in np.where(W[i] > 0)[0]}
        assert nb and all(x[0] == n[0] for x in nb)
    r2 = r.copy()
    r2.loc[r2.index >= ms] = rng.normal(0, 1, r2.loc[r2.index >= ms].shape)
    assert np.allclose(correlation.monthly(r2, [ms])[ms], W)


def make_ctx(n_days=320, seed=1):
    rng = np.random.default_rng(seed)
    tickers = ["A", "B", "C", "D"]
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    r = pd.DataFrame(rng.normal(0, 0.01, (n_days, 4)), index=dates, columns=tickers)
    close = (1 + r).cumprod() * 100
    vol = pd.DataFrame(1e6, index=dates, columns=tickers)
    vol["B"] = 5e6
    ctx = BuildContext(dates=dates, tickers=tickers, open=close, high=close, low=close, close=close, volume=vol)
    ctx.extras["benchmark_close"] = pd.Series(100.0, index=dates)
    ctx.extras["start"] = dates[0]
    return ctx


@pytest.fixture
def graph_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "graph_dir", tmp_path)
    store.save_edges("industry", pd.DataFrame([E("T:A", "IND:x", "industry"), E("T:B", "IND:x", "industry"),
                                               E("T:C", "IND:y", "industry")]))
    return tmp_path


def test_graph_source_industry_values_and_no_lookahead(graph_tmp):
    ctx = make_ctx()
    f = GraphSource().build(ctx).set_index(["date", "ticker"])
    d = ctx.dates[200]
    rB = ctx.close["B"].pct_change().loc[d]
    assert f.loc[(d, "A"), "graph.industry_nbr_ret_1d"] == pytest.approx(rB)
    assert np.isnan(f.loc[(d, "C"), "graph.industry_nbr_ret_1d"])          # alone in its industry
    assert f.loc[(d, "A"), "graph.industry_leader_ret_1d"] == pytest.approx(rB)   # B trades more: A's leader
    assert np.isnan(f.loc[(d, "B"), "graph.industry_leader_ret_1d"])
    assert f["graph.supply_nbr_ret_1d"].isna().all()                      # layer not on disk: missing
    # changing prices after day d must not change any feature on d
    ctx2 = make_ctx()
    ctx2.close.loc[ctx2.dates > d] *= 1.5
    f2 = GraphSource().build(ctx2).set_index(["date", "ticker"])
    cols = [c for c in f.columns if c.startswith("graph.")]
    a, b = f.loc[d, cols].to_numpy(dtype=float), f2.loc[d, cols].to_numpy(dtype=float)
    assert np.allclose(np.nan_to_num(a, nan=-9), np.nan_to_num(b, nan=-9))


def test_catalog_lists_graph_inputs_with_metadata():
    c = catalog()
    g = c[c["source"] == "graph"]
    assert len(g) == 22 and len(c[c["source"] == "domain"]) == 14 and (g["timing"] != "").all() and (g["data_source"] != "").all()


def test_name_aliases_and_common_words_blocked():
    assert tenk.name_aliases("NVIDIA CORP") == ["nvidia"]
    assert tenk.name_aliases("The Home Depot, Inc.") == ["home depot"]
    assert "amazon" in tenk.name_aliases("Amazon.com")
    a = tenk.build_aliases({"TGT": ["Target"], "NVDA": ["NVIDIA CORP"], "IBM": ["IBM"], "HD": ["Home Depot"]})
    assert "target" not in a and a["nvidia"] == {"NVDA"} and "UPPER:IBM" in a and "home depot" in a


def test_extract_links_labels_relations_and_skips_self():
    a = tenk.build_aliases({"NVDA": ["NVIDIA CORP"], "MSFT": ["Microsoft Corp"], "AMD": ["Advanced Micro Devices Inc"],
                            "TSM": ["Taiwan Semiconductor Manufacturing"], "SMCI": ["Super Micro Computer"]})
    text = ("Sales to Microsoft accounted for 12% of our revenue in fiscal 2024. "
            "We rely on TSMC to manufacture our wafers. Our competitors include Advanced Micro Devices and others. "
            "NVIDIA's products are great. We target the data center market with Super Micro Computer servers on display.")
    lk = tenk.extract_links(text, a, {"NVDA"}).set_index("ticker")
    assert lk.loc["MSFT", "relation"] == "customer"
    assert lk.loc["TSM", "relation"] == "supplier"
    assert lk.loc["AMD", "relation"] == "competitor"
    assert "NVDA" not in lk.index and lk.loc["SMCI", "relation"] == "mention"
    e = tenk.edges(lk.reset_index().assign(filer="NVDA", filing_date="2024-02-21"))
    assert len(e["supply"]) == 2 and len(e["competitor"]) == 1
    assert (e["supply"]["known_from"] == pd.Timestamp("2024-02-22")).all()


def test_html_to_text_cuts_the_exhibit_index():
    body = "<p>Item 15. Exhibits</p><p>Table of contents</p>" + "<p>Business text about Microsoft customers.</p>" * 50
    html = f"<html><head><title>x</title></head><body>{body}<div>Item 15. Exhibits and Financial Statement Schedules</div><p>Credit Agreement with JPMorgan Chase Bank</p></body></html>"
    t = tenk.html_to_text(html)
    assert "Microsoft" in t and "JPMorgan" not in t


def _zip(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for name, df in files.items():
            z.writestr(name, df.to_csv(sep="\t", index=False))
    return b.getvalue()


def test_people_roster_parse_and_edges():
    sub = pd.DataFrame({"ACCESSION_NUMBER": ["a1", "a2", "a3"], "FILING_DATE": ["05-JAN-2024", "10-FEB-2024", "11-FEB-2024"],
                        "DOCUMENT_TYPE": ["3", "4", "S-8"], "ISSUERCIK": ["1", "1", "2"], "ISSUERTRADINGSYMBOL": ["aaa", "aaa", "bbb"]})
    own = pd.DataFrame({"ACCESSION_NUMBER": ["a1", "a2", "a3"], "RPTOWNERCIK": ["77", "77", "77"],
                        "RPTOWNERNAME": ["Doe Jane"] * 3, "RPTOWNER_RELATIONSHIP": ["Director"] * 3, "RPTOWNER_TITLE": ["", "", ""]})
    r = people.parse_roster(_zip({"SUBMISSION.tsv": sub, "REPORTINGOWNER.tsv": own}))
    assert len(r) == 1 and r.iloc[0]["ticker"] == "AAA" and r.iloc[0]["n_filings"] == 2   # S-8 ignored
    e = people.edges(r)
    assert e.iloc[0]["dst"] == "P:77" and e.iloc[0]["relation"] == "director"
    assert e.iloc[0]["known_from"] == pd.Timestamp("2024-01-06")


def test_industry_merge_keeps_companies_that_left_the_list():
    text = "Symbol,Security,GICS Sector,GICS Sub-Industry,CIK\nBRK.B,Berkshire,Financials,Multi-Sector Holdings,1067983\n"
    new = industry.parse_constituents(text, as_of="2026-12-01")
    old = pd.DataFrame([{"ticker": "OLD", "name": "Old Co", "sector": "Energy", "sub_industry": "Oil", "cik": 5, "last_seen": "2025-01-01"}])
    m = industry.merge(old, new)
    assert set(m["ticker"]) == {"BRK-B", "OLD"}
    ed = industry.edges(m)
    assert set(ed["industry"]["dst"]) == {"IND:Multi-Sector Holdings", "IND:Oil"}


def test_people_edges_keep_each_quarters_role_and_dont_bridge_long_gaps():
    def row(q_first, q_last, rel):
        return {"ticker": "AAA", "issuer_cik": 1, "owner_cik": 77, "owner_name": "X", "relationship": rel, "title": "",
                "first_filed": pd.Timestamp(q_first), "last_filed": pd.Timestamp(q_last), "n_filings": 1}
    r = pd.DataFrame([row("2020-02-01", "2020-03-01", "TenPercentOwner"), row("2020-05-01", "2020-05-02", "TenPercentOwner"),
                      row("2024-02-01", "2024-02-02", "Director"), row("2027-01-01", "2027-01-02", "Director")])
    e = people.edges(r).sort_values("known_from")
    assert list(e["relation"]) == ["10pct_owner", "director", "director"]     # 2027 doesn't bridge 2024's stint
    assert e.iloc[1]["known_from"] == pd.Timestamp("2024-02-02")
    assert e.iloc[0]["known_until"] == pd.Timestamp("2020-05-02") + pd.Timedelta(days=people.VALID_DAYS)


def test_stored_layer_rebuilds_neighbors_when_links_swap(tmp_path):
    from src.i_pipeline.sources.graph import stored_layer_W
    e = store.normalize(pd.DataFrame([E("T:A", "T:B", "supply", "customer", kf="2023-12-01", ku="2024-01-15"),
                                      E("T:C", "T:D", "supply", "customer", kf="2023-12-01", ku="2024-01-15"),
                                      E("T:A", "T:C", "supply", "customer", kf="2024-01-20"),
                                      E("T:B", "T:D", "supply", "customer", kf="2024-01-20")]))
    W = stored_layer_W("supply", ["A", "B", "C", "D"], [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-02-01")], e)
    assert W[pd.Timestamp("2024-01-02")][0, 1] == 1 and W[pd.Timestamp("2024-02-01")][0, 1] == 0
    assert W[pd.Timestamp("2024-02-01")][0, 2] == 1


def test_domain_source_series_and_stock_vs_domain(tmp_path, monkeypatch):
    from src.i_pipeline.sources.domain import DomainSource, domain_returns
    monkeypatch.setattr(industry, "industries_path", tmp_path / "industries.csv")
    pd.DataFrame({"ticker": ["A", "B", "C", "D"], "name": "x", "sector": ["Tech", "Tech", "Tech", "Banks"],
                  "sub_industry": ["Chips", "Chips", "Chips", "Banks"], "cik": 1, "last_seen": "2026-01-01"}).to_csv(industry.industries_path, index=False)
    ctx = make_ctx()
    f = DomainSource().build(ctx).set_index(["date", "ticker"])
    d = ctx.dates[200]
    r = ctx.close.pct_change()
    assert domain_returns(r, pd.Series({"A": "t", "B": "t", "C": "t", "D": "b"}), r.notna())["t"].loc[d] == pytest.approx(r.loc[d, ["A", "B", "C"]].mean())
    assert np.isnan(f.loc[(d, "D"), "domain.sector_ret_5d"])          # one-stock domain: under the minimum
    assert f.loc[(d, "A"), "domain.sector_ret_20d"] == f.loc[(d, "B"), "domain.sector_ret_20d"]
    s20 = ctx.close["A"].loc[d] / ctx.close["A"].shift(20).loc[d] - 1
    dom20 = s20 - f.loc[(d, "A"), "domain.sector_rel_20d"]
    assert f.loc[(d, "A"), "domain.sector_ret_20d"] == pytest.approx(dom20)   # SPY flat in the fixture
    assert 0 <= f.loc[(d, "A"), "domain.sector_breadth_20d"] <= 1
    ctx2 = make_ctx()
    ctx2.close.loc[ctx2.dates > d] *= 1.5
    f2 = DomainSource().build(ctx2).set_index(["date", "ticker"])
    a, b = f.loc[d].to_numpy(dtype=float), f2.loc[d].to_numpy(dtype=float)
    assert np.allclose(np.nan_to_num(a, nan=-9), np.nan_to_num(b, nan=-9))
