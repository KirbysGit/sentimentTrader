"""Alternative inputs (reaction, Wikipedia, short interest, insider, congress): timing rules, missing vs
zero, parsers, the event study and the ledger's handling of sparse event inputs. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from src.i_pipeline import sources  # noqa: F401
from src.i_pipeline.alt.congress import parse_house_text, parse_senate_ptr
from src.i_pipeline.alt.insider import norm_ticker, parse_form4_xml, _role
from src.i_pipeline.event_study import forward_excess, study, summary_table
from src.i_pipeline.registry import BuildContext, catalog, distinct_in_window, known_day
from src.i_pipeline.sources.congress import CongressSource
from src.i_pipeline.sources.insider import InsiderSource
from src.i_pipeline.sources.reaction import ReactionSource
from src.i_pipeline.sources.shorts import PUBLISH_LAG, ShortsSource
from src.i_pipeline.sources.wiki import WikiSource


def make_ctx(n_days=300, n=30, seed=0):
    rng = np.random.default_rng(seed)
    tickers = [f"T{i:02d}" for i in range(n)]
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    r = pd.DataFrame(rng.normal(0, 0.01, (n_days, n)), index=dates, columns=tickers)
    close = (1 + r).cumprod() * 100
    opn = close.shift(1).fillna(100) * (1 + rng.normal(0, 0.003, (n_days, n)))
    vol = pd.DataFrame(rng.lognormal(13, 0.3, (n_days, n)), index=dates, columns=tickers)
    ctx = BuildContext(dates=dates, tickers=tickers, open=opn, high=close, low=close, close=close, volume=vol)
    b = pd.Series((1 + rng.normal(0, 0.005, n_days)).cumprod() * 100, index=dates)
    ctx.extras["benchmark_close"] = b
    ctx.extras["benchmark_open"] = b
    ctx.extras["vol_20d"] = close.pct_change().rolling(20, min_periods=15).std()
    ctx.extras["beta_60d"] = close * 0 + 1.0
    return ctx


def wide(df, col):
    return df.set_index(["date", "ticker"])[col].unstack("ticker")


def test_every_new_feature_has_dictionary_metadata():
    c = catalog()
    new = c[c["source"].isin(["reaction", "wiki", "shorts", "insider", "congress"])]
    assert len(new) == 21
    assert (new["data_source"] != "").all() and (new["timing"] != "").all() and (new["history"] != "").all()
    assert set(c.loc[c["sparse"], "source"]) == {"insider", "congress"}


def test_known_day_rolls_weekend_forward_and_lags():
    dates = pd.bdate_range("2024-01-01", periods=10)          # Mon 1 Jan ...
    when = pd.Series(pd.to_datetime(["2024-01-06", "2024-01-03"]))  # Saturday, Wednesday
    k = known_day(dates, when)
    assert k.iloc[0] == pd.Timestamp("2024-01-08") and k.iloc[1] == pd.Timestamp("2024-01-03")
    assert known_day(dates, when, lag_days=2).iloc[1] == pd.Timestamp("2024-01-05")


def test_distinct_in_window_counts_people_not_filings():
    dates = pd.bdate_range("2024-01-01", periods=30)
    day = pd.Series([dates[5], dates[6], dates[7]])
    w = distinct_in_window(dates, ["A"], day, pd.Series(["A"] * 3), pd.Series(["x", "x", "y"]), 10, None)
    assert w.loc[dates[5], "A"] == 1 and w.loc[dates[7], "A"] == 2
    assert w.loc[dates[16], "A"] == 1 and w.loc[dates[17], "A"] == 0   # 10-day window rolls off


def test_reaction_features_shapes_and_gap_follow_sign():
    ctx = make_ctx()
    t, d = ctx.tickers[0], ctx.dates[100]
    ctx.open.loc[d, t] = ctx.close.shift(1).loc[d, t] * 1.05     # +5% gap up ...
    ctx.close.loc[d, t] = ctx.open.loc[d, t] * 1.02              # ... and the day kept going
    out = ReactionSource().build(ctx)
    gz, gf = wide(out, "reaction.gap_z"), wide(out, "reaction.gap_follow")
    assert gz.loc[d, t] > 3 and gf.loc[d, t] > 0
    assert wide(out, "reaction.news_shrug_5d").isna().all().all()   # no news in ctx -> missing, not 0


def test_insider_uses_filing_date_and_missing_before_coverage():
    ctx = make_ctx()
    t = ctx.tickers[3]
    trade, filed = ctx.dates[150], ctx.dates[160]
    d = pd.DataFrame([{"accession": "a1", "filing_date": filed, "trans_date": trade, "ticker": t, "owner_cik": 1,
                       "owner_name": "CEO X", "relationship": "Officer", "title": "Chief Executive Officer", "code": "P",
                       "value": 5e6, "plan_10b5_1": 0, "role": "CEO"},
                      {"accession": "a0", "filing_date": ctx.dates[20], "trans_date": ctx.dates[19], "ticker": ctx.tickers[9],
                       "owner_cik": 2, "owner_name": "Y", "relationship": "Director", "title": "", "code": "S",
                       "value": 1e5, "plan_10b5_1": 1, "role": "director"}])
    out = InsiderSource().build_from(ctx, d)
    b = wide(out, "insider.buy_pct_adv_30d")
    assert b.loc[:ctx.dates[40]].isna().all().all()          # before coverage (+ warm-up): missing
    assert b.loc[ctx.dates[159], t] == 0                      # day before filing: not known yet
    assert b.loc[filed, t] > 0                                # known on the filing day's evening
    assert wide(out, "insider.ceo_cfo_buy_60d").loc[filed, t] == 1
    assert (wide(out, "insider.sell_pct_adv_30d").fillna(0) == 0).all().all()   # 10b5-1 plan sale ignored


def test_congress_uses_filing_date_plus_one_day():
    ctx = make_ctx()
    t = ctx.tickers[5]
    d = pd.DataFrame([{"chamber": "house", "member": "Rep A", "doc_id": "1", "ticker": t, "type": "buy",
                       "trade_date": ctx.dates[100], "filed_date": ctx.dates[130], "amount_min": 15001.0,
                       "amount_max": 50000.0, "amount_mid": 32500.5, "asset_type": "ST"},
                      {"chamber": "house", "member": "Rep B", "doc_id": "0", "ticker": ctx.tickers[1], "type": "sell",
                       "trade_date": ctx.dates[10], "filed_date": ctx.dates[12], "amount_min": 1001.0,
                       "amount_max": 15000.0, "amount_mid": 8000.5, "asset_type": "ST"}])
    out = CongressSource().build_from(ctx, d)
    m = wide(out, "congress.buy_members_60d")
    assert m.loc[ctx.dates[130], t] == 0 and m.loc[ctx.dates[131], t] == 1
    assert m.loc[ctx.dates[110], t] == 0                       # trade date: nothing visible yet
    assert wide(out, "congress.fresh_buy_10d").loc[ctx.dates[131], t] == 0   # filed 30 days later: not fresh
    assert wide(out, "congress.net_value_60d").loc[ctx.dates[131], t] > 0


def test_house_ptr_parser_handles_wrapped_rows_and_old_format():
    new = ("SP Ameriprise Financial, Inc. Common\nStock (AMP) [ST]\nP 04/09/2024 05/09/2024 $50,001 -\n$100,000\n"
           "US Treasury Bill DUE 09/15/25\n(91282CFK2) [GS]\nP 04/23/2024 05/09/2024 $15,001 -\n$50,000\n"
           "JT Nvidia Corp (NVDA) [OP]\nS (partial) 01/02/2024 01/20/2024 $1,001 - $15,000\n")
    rows = parse_house_text(new)
    assert [(r["ticker"], r["type"], r["asset_type"]) for r in rows] == [("AMP", "buy", "ST"), ("NVDA", "sell", "OP")]
    assert rows[0]["amount_min"] == 50001 and rows[0]["amount_max"] == 100000
    old = "Amazon.com, Inc. (AMZN)\nP 06/26/2017 06/26/2017 $15,001 - $50,000 F\n"
    assert parse_house_text(old)[0]["ticker"] == "AMZN"


def test_senate_ptr_parser():
    html = ("<table><tbody><tr><td>1</td><td>03/01/2024</td><td>Spouse</td><td><a>MSFT</a></td><td>Microsoft</td>"
            "<td>Stock</td><td>Purchase</td><td>$1,001 - $15,000</td><td>--</td></tr>"
            "<tr><td>2</td><td>03/01/2024</td><td>Self</td><td>--</td><td>Muni bond</td><td>Municipal Security</td>"
            "<td>Purchase</td><td>$1,001 - $15,000</td><td>--</td></tr></tbody></table>")
    rows = parse_senate_ptr(html)
    assert len(rows) == 1 and rows[0]["ticker"] == "MSFT" and rows[0]["type"] == "buy"


def test_form4_xml_parser():
    xml = """<ownershipDocument><documentType>4</documentType><aff10b5One>0</aff10b5One>
      <issuer><issuerCik>0000320193</issuerCik><issuerTradingSymbol>brk.b</issuerTradingSymbol></issuer>
      <reportingOwner><reportingOwnerId><rptOwnerCik>1</rptOwnerCik><rptOwnerName>Doe Jane</rptOwnerName></reportingOwnerId>
      <reportingOwnerRelationship><isOfficer>1</isOfficer><officerTitle>CFO</officerTitle></reportingOwnerRelationship></reportingOwner>
      <nonDerivativeTable><nonDerivativeTransaction><transactionDate><value>2024-03-01</value></transactionDate>
      <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
      <transactionAmounts><transactionShares><value>100</value></transactionShares><transactionPricePerShare><value>50</value></transactionPricePerShare>
      <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode></transactionAmounts>
      </nonDerivativeTransaction><nonDerivativeTransaction><transactionCoding><transactionCode>M</transactionCode></transactionCoding>
      </nonDerivativeTransaction></nonDerivativeTable></ownershipDocument>"""
    rows = parse_form4_xml(xml, "acc", "2024-03-04")
    assert len(rows) == 1 and rows[0]["ticker"] == "BRK-B" and rows[0]["value"] == 5000
    assert _role(rows[0]["relationship"], rows[0]["title"]) == "CFO"
    assert norm_ticker("brk.b") == "BRK-B"


def test_shorts_respect_publication_lag():
    ctx = make_ctx()
    t = ctx.tickers[2]
    rows = []
    for i, s in enumerate(ctx.dates[::11][:20]):
        rows.append({"ticker": t, "settlement_date": s, "short_shares": 1e6 * (1 + i), "adv": 1e6, "days_to_cover": 1 + i})
    d = pd.DataFrame(rows)
    out = ShortsSource().build_from(ctx, d)
    dtc = wide(out, "shorts.days_to_cover")
    assert np.isnan(dtc.loc[ctx.dates[PUBLISH_LAG - 1], t])
    assert dtc.loc[ctx.dates[PUBLISH_LAG], t] == pytest.approx(np.log1p(1.0))


def test_wiki_uses_previous_calendar_day():
    ctx = make_ctx(n_days=400)
    t = ctx.tickers[0]
    cal = pd.date_range(ctx.dates[0] - pd.Timedelta(days=200), ctx.dates[-1], freq="D")
    v = pd.DataFrame({"title": "Co", "date": cal, "views": np.random.default_rng(0).lognormal(7, 0.2, len(cal))})
    spike_day = next(d for d in ctx.dates[290:] if d.weekday() == 1)   # a Tuesday
    v.loc[v["date"] == spike_day, "views"] = 50000.0
    out = WikiSource().build_from(ctx, pd.DataFrame({"ticker": [t], "title": ["Co"]}), v)
    s = wide(out, "wiki.views_spike_1d")
    assert not (s.loc[spike_day, t] > 3)                 # same-day views aren't public yet
    assert s.loc[spike_day + pd.Timedelta(days=1), t] > 3   # Wednesday's run sees Tuesday's views


def test_event_study_finds_planted_drift_and_no_drift_for_noise():
    ctx = make_ctx(n_days=400, n=40, seed=3)
    rng = np.random.default_rng(5)
    ev_days = list(ctx.dates[50:330:3])
    rows = []
    for d in ev_days:
        t = rng.choice(ctx.tickers)
        i = ctx.dates.get_loc(d)
        ctx.open.iloc[i + 2:, ctx.tickers.index(t)] *= 1.02     # +2% drift after the next open
        rows.append({"day": d, "ticker": t, "group": "planted"})
        rows.append({"day": d, "ticker": rng.choice(ctx.tickers), "group": "noise"})
    r = study(pd.DataFrame(rows), ctx.open, ctx.extras["benchmark_open"], horizons=(5,))
    s = summary_table(r).set_index("group")
    assert s.loc["planted", "5d_mean_%"] > 1.0 and s.loc["planted", "5d_t"] > 3
    assert abs(s.loc["noise", "5d_t"]) < 3


def test_forward_excess_starts_at_next_open():
    dates = pd.bdate_range("2024-01-01", periods=10)
    o = pd.DataFrame({"A": np.arange(1, 11, dtype=float)}, index=dates)
    b = pd.Series(1.0, index=dates)
    fx = forward_excess(o, b, 2)
    assert fx.loc[dates[0], "A"] == pytest.approx(4 / 2 - 1)   # open D+3 / open D+1


def test_ledger_sparse_inputs_only_pick_stocks_with_events():
    from src.j_ledger.ledger import input_predictions
    d = pd.Timestamp("2024-02-01")
    feats = pd.DataFrame({"date": d, "ticker": [f"T{i}" for i in range(40)],
                          "insider.buyers_60d": [0.0] * 37 + [1.0, 2.0, 3.0],
                          "price.ret_5d": np.linspace(-1, 1, 40)})
    p = input_predictions(feats, [d], {d: {"insider.buyers_60d": 1.0, "price.ret_5d": 1.0}})
    ins = p[p["signal_id"] == "input.insider.buyers_60d"]
    assert set(ins["ticker"]) == {"T37", "T38", "T39"}
    assert (p["signal_id"] == "input.price.ret_5d").sum() == 10


def test_dollar_volume_never_infinite_on_zero_volume():
    """A name with no trades for 20 days (halted, or a fill with volume 0) must give a missing dollar volume, not -inf
    (the nightly 'infinite values' data check failed on price.dollar_volume_20d on Dec 9 2026)."""
    import numpy as np
    import pandas as pd
    from src.i_pipeline.registry import BuildContext
    from src.i_pipeline.sources.price import PriceSource
    dates = pd.bdate_range("2026-01-01", periods=300)
    tickers = ["SPY", "AAA", "ZZZ"]
    close = pd.DataFrame(100.0, index=dates, columns=tickers) * np.linspace(1, 1.2, len(dates))[:, None]
    vol = pd.DataFrame(1e6, index=dates, columns=tickers)
    vol.loc[dates[-30:], "ZZZ"] = 0.0
    ctx = BuildContext(dates=dates, tickers=tickers, open=close, high=close, low=close, close=close, volume=vol,
                       extras={"benchmark_close": close["SPY"]})
    out = PriceSource().build(ctx)
    dv = out["price.dollar_volume_20d"]
    assert not np.isinf(dv).any()
    assert out.loc[(out["ticker"] == "ZZZ") & (out["date"] == dates[-1]), "price.dollar_volume_20d"].isna().all()
    assert out.loc[(out["ticker"] == "AAA") & (out["date"] == dates[-1]), "price.dollar_volume_20d"].notna().all()
