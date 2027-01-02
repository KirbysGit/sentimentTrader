"""Version 2 blend: ranks, groups, neutral gaps, minimum groups, the keep-until-100 rule. Synthetic, no network."""
import numpy as np
import pandas as pd
import pytest

from src.o_version2 import blend as B
from src.o_version2 import financials as F

DAYS = pd.bdate_range("2024-01-02", periods=12)
V1 = [m for g, ms in B.GROUPS.items() if g not in B.FINANCIAL_GROUPS for m in ms]
FIN = [m for g in B.FINANCIAL_GROUPS for m in B.GROUPS[g]]


def frames(n=5, days=DAYS):
    """Every stock's every measure points the way the rules like: S4 best, S0 worst."""
    sign = {m: s for ms in B.GROUPS.values() for m, s in ms.items()}
    idx = pd.MultiIndex.from_product([days, [f"S{i}" for i in range(n)]], names=["date", "ticker"])
    d = pd.DataFrame({m: [s * int(t[1:]) for _, t in idx] for m, s in sign.items()}, index=idx, dtype=float).reset_index()
    return d[["date", "ticker"] + V1], d[["date", "ticker"] + FIN]


def run(members, fin, **kw):
    g = B.group_scores(B.measures(members, fin, **kw), **kw)
    return g, B.score(g)


def test_groups_are_the_written_rules():
    rules = (F.paths.backend_dir.parent / "docs" / "VERSION2_PREREG.md").read_text(encoding="utf-8")
    for m in V1:
        assert f"`{m}` ({'+' if {k: v for g in B.GROUPS.values() for k, v in g.items()}[m] > 0 else '-'})" in rules
    assert B.GROUPS["business_quality"] == {"gross_profit_assets": 1, "asset_growth": -1, "share_growth": -1}
    assert B.GROUPS["value"] == {"book_to_market": 1, "earnings_to_market": 1}
    assert (B.TOP_N, B.KEEP_FACTOR * B.TOP_N, B.CHECK_EVERY, B.MIN_GROUPS) == (50, 100, 5, 3)


def test_signs_and_scale():
    _, s = run(*frames())
    assert s.iloc[0].tolist() == pytest.approx([-0.4, -0.2, 0.0, 0.2, 0.4])


def test_missing_measure_is_left_out_and_missing_group_is_neutral():
    members, fin = frames()
    top = fin["ticker"] == "S4"
    fin.loc[top, "gross_profit_assets"] = np.nan
    g, s = run(members, fin)
    assert g["business_quality"]["S4"].iloc[0] == pytest.approx(0.4)               # from the other two measures
    fin.loc[top, list(FIN)] = np.nan
    g, s = run(members, fin)
    assert g["value"]["S4"].isna().all() and s["S4"].iloc[0] == pytest.approx(4 * 0.4 / 6)   # divided by all six


def test_fewer_than_three_groups_gives_no_score():
    members, fin = frames()
    fin.loc[fin["ticker"] == "S4", FIN] = np.nan
    gone = [m for g in ("earnings_news", "insider_buying") for m in B.GROUPS[g]]
    members.loc[members["ticker"] == "S4", gone] = np.nan
    assert run(members, fin)[1]["S4"].isna().all()


def test_only_members_are_ranked_and_one_day_never_affects_another():
    members, fin = frames()
    out = (members["ticker"] == "S4") & (members["date"] >= DAYS[6])               # S4 leaves the index
    _, s = run(members[~out], fin)
    assert s["S4"].iloc[6:].isna().all() and s["S3"].iloc[6] == pytest.approx(0.375)   # best of four now
    _, early = run(members[members["date"] < DAYS[6]], fin)
    pd.testing.assert_frame_equal(s.iloc[:6], early, check_freq=False)


def test_a_signal_without_data_is_an_error_not_neutral():
    members, fin = frames()
    with pytest.raises(KeyError, match="shorts.short_chg"):
        B.measures(members.drop(columns="shorts.short_chg"), fin)


def test_dropping_the_financial_groups():
    members, fin = frames()
    four = [g for g in B.GROUPS if g not in B.FINANCIAL_GROUPS]
    g, s = run(members, fin, groups=four)
    assert list(g) == four and s["S4"].iloc[0] == pytest.approx(0.4)


def test_names_are_kept_until_they_leave_the_top_group():
    t = list("ABCDEF")
    s = pd.DataFrame(np.nan, index=DAYS, columns=t)
    s.iloc[0] = [6, 5, 4, 3, 2, 1]
    s.iloc[1] = [1, 2, 3, 4, 5, 6]                                                  # not a check day
    s.iloc[5] = [3, 1, 6, 5, 4, 2]                                                  # A is 4th: kept. B is last: sold
    s.iloc[10] = [np.nan, 1, 3, 3, 2, 4]                                            # A has no score: sold
    h = B.holdings(s, top_n=2)
    assert list(h) == [DAYS[0], DAYS[5], DAYS[10]]
    assert [set(v) for v in h.values()] == [{"A", "B"}, {"C", "A"}, {"C", "F"}]
    s.iloc[10, 2:] = np.nan
    assert B.holdings(s, top_n=2)[DAYS[10]] == []                                   # too few scored names


def test_coverage_counts_members_only():
    members, fin = frames()
    fin.loc[fin["ticker"] == "S0", ["book_to_market", "earnings_to_market"]] = np.nan
    c = B.coverage(run(members, fin)[0], members)
    assert c.loc[2024, "value"] == pytest.approx(0.8) and c.loc[2024, "score"] == 1


def test_renamed_ticker_finds_the_company_that_filed_then():
    tc = pd.DataFrame([("VIAC", 813828, pd.Timestamp("2019-12-05"), pd.Timestamp("2022-02-16")),
                       ("PSKY", 2041610, pd.Timestamp("2025-08-07"), pd.Timestamp("2262-01-01"))],
                      columns=["ticker", "cik", "first", "last"])
    t = F.with_old_tickers(tc, {"VIAC": "PSKY", "PSKY": "PSKY"})
    got = F.cik_on(t, "PSKY", pd.DatetimeIndex(["2021-01-04", "2025-09-02"]))
    assert got.tolist() == [813828, 2041610]


def test_coverage_script_reads_no_labels_and_stops_before_the_locked_window(tmp_path):
    from scripts.eval import version2_coverage as C
    days = pd.bdate_range("2026-11-30", periods=8)
    members, fin = frames(days=days)
    members.assign(y_excess_5d=1.0).to_csv(tmp_path / "f.csv", index=False)
    got = C.load_members(tmp_path / "f.csv", "2019-01-01")
    assert got["date"].max() == pd.Timestamp("2026-12-04") and not [c for c in got if c.startswith("y_")]
    fin.loc[fin["ticker"] == "S0", FIN] = np.nan
    got.loc[got["ticker"] == "S0", V1[:4]] = np.nan          # two groups left: no score
    r = C.report(got, fin, listed=6)
    assert "6 index members, 5 with a price, 4 scored" in r and "no score: S0" in r
    w = C.why_no_value(got, fin, pd.DataFrame({"ticker": ["S1"]}))
    assert "no split history: 1 stocks, most days first: S0" in w
