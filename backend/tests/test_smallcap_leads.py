"""Small-cap universe (iShares holdings parsing, point-in-time months, fallback) and the leads watchlist
(flags, insider clusters, self-weighting, confidence, paper hand-off). Synthetic data, no network."""
import numpy as np
import pandas as pd
import pytest

from src.i_pipeline import paths
from src.i_pipeline import smallcap as S
from src.k_discovery import leads as L


def holdings_csv(as_of: str, tickers, extra_rows=""):
    head = ('iShares Russell 2000 ETF\nFund Holdings as of,"' + as_of + '"\nInception Date,"May 22, 2000"\n'
            'Shares Outstanding,"1"\nStock,"-"\n \n'
            'Ticker,Name,Sector,Asset Class,Market Value,Weight (%),Notional Value,Shares,Price,Location,Exchange,Currency,FX Rate,Market Currency,Accrual Date\n')
    body = "".join(f'"{t}","{t} INC","Tech","Equity","1","0.05","1","1","10","United States","NASDAQ","USD","1","USD","-"\n' for t in tickers)
    body += '"XTSLA","BLK CSH FND","Cash","Money Market","1","0.1","1","1","1","United States","-","USD","1","USD","-"\n'
    body += '"USD","USD CASH","Cash and/or Derivatives","Cash","1","0","1","1","1","United States","-","USD","1","USD","-"\n'
    return head + body + extra_rows + '\n \n"The content contained herein is owned or licensed by BlackRock"\n'


class Resp:
    def __init__(self, text, code=200):
        self.text, self.status_code = text, code


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    for sub in ("market", "discovery", "pipeline/signals", "pipeline"):
        (data / sub).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(paths, "market_dir", data / "market")
    monkeypatch.setattr(paths, "prices_path", data / "market" / "prices_daily.csv")
    monkeypatch.setattr(paths, "discovery_dir", data / "discovery")
    monkeypatch.setattr(paths, "pipeline_dir", data / "pipeline")
    monkeypatch.setattr(paths, "signals_dir", data / "pipeline" / "signals")
    monkeypatch.setattr(paths, "ensure_dirs", lambda: None)
    return data


def names(n, prefix="SC"):
    return [f"{prefix}{chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(n)]


def test_parse_holdings_keeps_us_equities_only():
    h = S.parse_holdings(holdings_csv("Jan 31, 2020", ["AAA", "BRK.B", "MOG A"]))
    assert h["as_of"] == pd.Timestamp("2020-01-31")
    assert h["tickers"] == ["AAA", "BRK-B", "MOG-A"]       # cash / money-market rows dropped, Yahoo style


def test_download_is_point_in_time_and_rejects_wrong_dates(env):
    early, late = names(600), names(600)[100:] + names(100, "NW")

    def get(url):
        if "asOfDate=" not in url:
            return Resp(holdings_csv("Dec 5, 2026", late))
        d = pd.Timestamp(url.split("asOfDate=")[1][:8])
        if d.month == 2 and d.year == 2020:      # iShares answering a bad date with TODAY's list: must be rejected
            return Resp(holdings_csv("Dec 5, 2026", late))
        return Resp(holdings_csv(d.strftime("%b %d, %Y"), early if d < pd.Timestamp("2020-04-01") else late))

    r = S.download_membership(start="2020-01-01", get=get, pause=0, verbose=False, today=pd.Timestamp("2020-06-30").date())
    assert r["mode"] == "ishares_monthly" and r["missing_months"] == 1
    m = S.load_membership_raw()
    assert not any(d.month == 2 for d in m["date"])            # Feb 2020 had only a wrong-date file
    dates = pd.bdate_range("2020-01-01", "2020-06-30")
    mask = S.membership_mask(dates, set(early) | set(late))
    assert not mask.loc["2020-01-30"].any()                    # before the first month-end
    assert mask.loc["2020-03-02", early[0]] and not mask.loc["2020-03-02", "NWAA"]
    assert mask.loc["2020-05-01", "NWAA"] and not mask.loc["2020-05-01", early[0]]
    # incremental: a second run fetches nothing new
    assert S.download_membership(start="2020-01-01", get=get, pause=0, verbose=False,
                                 today=pd.Timestamp("2020-06-30").date())["new"] == 0


def test_falls_back_to_current_list_with_warning(env):
    def get(url):
        return Resp("error", 404) if "asOfDate=" in url else Resp(holdings_csv("Dec 5, 2026", names(700)))
    r = S.download_membership(start="2020-01-01", get=get, pause=0, verbose=False, today=pd.Timestamp("2020-12-31").date())
    assert r["mode"] == "current_only"
    assert "survivorship" in S.survivorship_note().lower()


def test_tradable_mask_floors():
    d = pd.bdate_range("2026-01-01", periods=30)
    p = pd.concat([pd.DataFrame({"date": d, "ticker": "BIG", "close": 20.0, "volume": 1e6}),
                   pd.DataFrame({"date": d, "ticker": "PENNY", "close": 2.0, "volume": 1e8}),
                   pd.DataFrame({"date": d, "ticker": "THIN", "close": 20.0, "volume": 1e3})])
    m = S.tradable_mask(p)
    assert m["BIG"].iloc[-1] and not m["PENNY"].iloc[-1] and not m["THIN"].iloc[-1]


def test_fetch_prices_skips_core_names(env):
    pd.DataFrame({"date": ["2026-01-02"], "ticker": ["AAA"], "open": 1, "high": 1, "low": 1, "close": 1,
                  "adj_close": 1, "volume": 1}).to_csv(paths.prices_path, index=False)
    asked = []

    def dl(syms, start):
        asked.extend(syms)
        return pd.DataFrame({"date": "2026-01-02", "ticker": syms, "open": 5.0, "close": 5.0, "adj_close": 5.0, "volume": 1e6})
    S.fetch_prices(download=dl, symbols=["AAA", "BBB", "CCC"], verbose=False)
    assert sorted(asked) == ["BBB", "CCC"]
    assert set(S.load_prices()["ticker"]) == {"BBB", "CCC"}


# ---- leads -------------------------------------------------------------------------------------------

def test_insider_cluster_needs_two_different_insiders():
    dates = pd.bdate_range("2026-01-01", periods=100)
    ins = pd.DataFrame({"ticker": ["AAA", "AAA", "BBB", "BBB"], "code": "P", "value": 1e5,
                        "filing_date": [dates[5], dates[20], dates[5], dates[20]],
                        "owner_cik": [1, 2, 7, 7], "owner_name": ["a", "b", "c", "c"]})
    cl = L.insider_clusters(dates, ins)
    assert list(cl["ticker"]) == ["AAA"] and cl["day"].iloc[0] == dates[20]    # BBB: same insider twice


def feats_for(day, n=30):
    t = names(n)
    f = pd.DataFrame({"date": day, "ticker": t, "tradable": True,
                      "crowd.new_subs_3d": [2.0] + [0.0] * (n - 1),
                      "crowd.top_post_5d": np.linspace(1, 10, n),
                      "reaction.news_shrug_5d": np.linspace(-1, 3, n)})
    return f, t


def test_flags_and_viral_avoid(env):
    day = pd.Timestamp("2026-11-02")
    f, t = feats_for(day)
    fl = L.lead_flags(f)
    got = {(r.ticker, r.lead) for r in fl.itertuples()}
    assert (t[0], "crowd_spread") in got
    assert (t[-1], "viral_top") in got and (t[-1], "news_shrug") in got
    w = L.compute_weights(pd.DataFrame(columns=L.OUT_COLS), day)
    sl = L.shortlist(fl, w, held=set(), exclude=set())
    row = sl.set_index("ticker").loc[t[-1]]
    assert row["avoid"] and row["status"].startswith("avoid")       # shrug + viral peak: never bought
    assert sl.set_index("ticker").loc[t[0], "confidence"] > 0.5


def test_losing_lead_is_benched_and_logged(env):
    day = pd.Timestamp("2026-11-30")
    rng = np.random.default_rng(0)
    old = L.compute_weights(pd.DataFrame(columns=L.OUT_COLS), day)
    L.log_adjustments(pd.DataFrame(), old, day)
    n = 80
    outs = pd.DataFrame({"date": pd.bdate_range("2026-08-01", periods=n), "ticker": "X", "lead": "crowd_spread",
                         "horizon": 5, "excess_spy": -0.02 + rng.normal(0, 0.01, n)})
    new = L.compute_weights(outs, day)
    r = new.set_index("lead").loc["crowd_spread"]
    assert r["status"] == "benched" and r["weight"] == 0 and r["n_live"] == n
    k = L.log_adjustments(old, new, day)
    log = pd.read_csv(L.files()["adjustments"])
    assert k >= 1 and "benched" in log["new_status"].tolist()
    # a winning record raises the estimate above the prior
    win = outs.assign(excess_spy=0.03 + rng.normal(0, 0.01, n))
    r2 = L.compute_weights(win, day).set_index("lead").loc["crowd_spread"]
    assert r2["status"] == "active" and r2["est_mean_%"] > L.LEADS["crowd_spread"]["prior"] * 100


def test_resolve_scores_vs_spy_and_iwm(env):
    dates = pd.bdate_range("2026-10-01", periods=20)
    L.record_flags(pd.DataFrame({"date": [dates[2]], "ticker": ["AAA"], "lead": ["crowd_spread"], "value": [1.0]}), "live")
    op = pd.DataFrame({"AAA": np.linspace(10, 11.9, 20)}, index=dates)
    spy = pd.Series(100.0, index=dates)
    iwm = pd.Series(np.linspace(100, 110, 20), index=dates)
    new = L.resolve(op, spy, iwm, dates[-1])
    assert len(new) == 1
    r = new.iloc[0]
    assert r["entry_date"] == dates[3] and r["exit_date"] == dates[8]
    assert r["excess_spy"] == pytest.approx(op["AAA"][dates[8]] / op["AAA"][dates[3]] - 1)
    assert r["excess_iwm"] < r["excess_spy"]
    assert len(L.resolve(op, spy, iwm, dates[-1])) == 0             # never scored twice


def test_publish_ranks_leads_first_and_keeps_accel_rows(env):
    day = pd.Timestamp("2026-12-01")
    f = paths.signals_dir / f"signals_{day:%Y%m%d}.csv"
    pd.DataFrame({"ticker": ["SPY", "ZZZ", "YYY"], "date": "2026-12-01", "score": [1, 2, 1], "rank": [1, 2, 3],
                  "pick": True, "inputs_used": ["model", "discovery.accel", "discovery.accel"],
                  "sleeve": ["core", "discovery", "discovery"]}).to_csv(f, index=False)
    picks = pd.DataFrame({"ticker": ["AAA", "YYY"], "leads": ["crowd_spread", "insider_cluster"], "confidence": [0.7, 0.6]})
    assert L.publish_to_signals(picks, day) == 2
    s = pd.read_csv(f).sort_values("rank")
    assert list(s["ticker"]) == ["SPY", "AAA", "YYY", "ZZZ"]
    assert s.set_index("ticker").loc["AAA", "inputs_used"] == "leads:crowd_spread"
    # running again replaces, never duplicates; discovery's own publish keeps the leads rows
    L.publish_to_signals(picks, day)
    from src.k_discovery import discovery as D
    D.publish_to_signals(pd.DataFrame({"ticker": ["QQQQ"], "score": [1.0]}), day)
    s = pd.read_csv(f)
    assert s["ticker"].tolist().count("AAA") == 1 and "QQQQ" in set(s["ticker"]) and "ZZZ" not in set(s["ticker"])


def test_update_end_to_end(env, monkeypatch):
    from src.k_discovery import discovery as D
    monkeypatch.setattr(D, "core_symbols", lambda: {"SPY"})
    monkeypatch.setattr(D, "blocked_words", lambda: set())
    cal = pd.bdate_range("2026-09-01", periods=40)
    frames = []
    for d in cal:
        f, t = feats_for(d)
        frames.append(f)
    feats = pd.concat(frames, ignore_index=True)
    op = pd.DataFrame(10.0, index=cal, columns=names(30))
    spy = pd.Series(100.0, index=cal)
    # replay a few nights so old flags resolve
    for d in cal[-12:]:
        r = L.update(feats=feats[feats["date"] <= d], today=d, insider=pd.DataFrame(), price_frames=(op, spy, None))
    picks = pd.read_csv(L.files()["picks"])
    assert set(picks["ticker"]) == {names(30)[0]}                   # only the spread name; viral/shrug names avoided
    assert r["picks"] == [] and r["resolved"] > 0                    # held from an earlier night: not bought again
    w = pd.read_csv(L.files()["weights"])
    assert set(w["lead"]) == set(L.LEADS)
    first = pd.Timestamp(picks["date"].iloc[0])
    sig = pd.read_csv(paths.signals_dir / f"signals_{first:%Y%m%d}.csv")
    assert sig.set_index("ticker").loc[names(30)[0], "sleeve"] == "discovery"


def test_smallcap_feature_build_and_eval_smoke(env, monkeypatch):
    """build_features(universe="smallcap") keeps member-days only, adds `tradable`, and the re-test runs end to end
    on synthetic prices (no Reddit/news on disk, so only price/reaction features)."""
    from src.i_pipeline import build, smallcap_eval
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2025-01-01", "2026-11-30")
    core = []
    for t in ("SPY", "IWM"):
        px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        core.append(pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "ticker": t, "open": px, "high": px, "low": px,
                                  "close": px, "adj_close": px, "volume": 1e7}))
    pd.concat(core).to_csv(paths.prices_path, index=False)
    syms = names(40)
    sc = []
    for i, t in enumerate(syms):
        px = (2 if i == 0 else 20) * np.exp(np.cumsum(rng.normal(0, 0.02, len(dates))))
        sc.append(pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "ticker": t, "open": px, "close": px, "adj_close": px,
                                "volume": rng.uniform(2e5, 1e6, len(dates))}))
    S._refresh_paths()
    pd.concat(sc).to_csv(S.prices_path, index=False, compression="gzip")
    pd.DataFrame({"date": ["2025-01-31", "2026-06-30"], "tickers": [",".join(syms[:30]), ",".join(syms[10:])],
                  "source": "ishares_monthly"}).to_csv(S.membership_path, index=False)
    feats = build.build_features(universe="smallcap", only=["price", "reaction"], start="2025-06-01", verbose=False)
    assert "tradable" in feats.columns
    early = feats[feats["date"] < "2026-06-30"]
    assert set(early["ticker"]) <= set(syms[:30]) and syms[35] not in set(early["ticker"])
    assert not feats.loc[feats["ticker"] == syms[0], "tradable"].any()          # $2 stock never tradable
    monkeypatch.setattr(smallcap_eval, "out_dir", paths.pipeline_dir / "smallcap")
    res = smallcap_eval.run(fetch=False, verbose=False, feature_start="2025-06-01")
    assert "Small-cap re-test" in res["report"] and "point-in-time" in res["report"]
    assert len(res["tests"]) and (res["tests"]["feature"].str.startswith("reaction.")).any()


def test_dollar_volume_fallback_universe(env):
    """When iShares refuses, the list is rebuilt monthly from prices: most-traded names, S&P 500 members left out,
    penny stocks left out, and only prices up to each month-end used."""
    dates = pd.bdate_range("2021-01-01", "2021-06-30")
    syms = names(30)
    rows = []
    for i, t in enumerate(syms):
        vol = 1e6 * (i + 1) if t != syms[-1] else 1.0          # last name: rank jumps only in June
        v = np.full(len(dates), vol)
        if t == syms[-1]:
            v[dates >= "2021-06-01"] = 1e9
        px = 0.5 if t == syms[0] else 10.0
        rows.append(pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "ticker": t, "open": px, "close": px,
                                  "adj_close": px, "volume": v}))
    S._refresh_paths()

    def dl(symbols, start):
        p = pd.concat(rows)
        return p[p["ticker"].isin(symbols) & (p["date"] >= start)]
    r = S.build_dollar_volume_universe(download=dl, symbols=syms, verbose=False, start="2021-01-01", top_n=10,
                                      with_delisted=False)
    assert r["mode"] == "dollar_volume" and S.mode() == "dollar_volume" and "survivorship" in S.survivorship_note().lower()
    m = S.load_membership_raw().set_index("date")
    may = set(m.loc["2021-05-31", "tickers"].split(","))
    assert may == set(syms[19:29])                       # top 10 by dollar volume; the last name is not big yet
    assert syms[-1] in set(m.loc["2021-06-30", "tickers"].split(","))   # ... and joins once it trades heavily
    jun = set(m.loc["2021-06-30", "tickers"].split(","))
    assert syms[0] not in may | jun                     # $0.50 stock never in
    assert set(S.load_prices()["ticker"]) <= set(syms[18:])   # prices pruned to names ever listed


def test_paper_risk_prices_include_small_caps(env):
    """Lead picks only have prices in the small-cap file: the paper book's screen must still see them."""
    from src.h_trade import risk
    pd.DataFrame({"date": ["2026-12-01"], "ticker": ["SPY"], "open": 1, "high": 1, "low": 1, "close": 600, "adj_close": 600,
                  "volume": 1}).to_csv(paths.prices_path, index=False)
    S._refresh_paths()
    pd.DataFrame({"date": ["2026-12-01"], "ticker": ["SMLL"], "open": 9, "close": 10, "adj_close": 10,
                  "volume": 1e6}).to_csv(S.prices_path, index=False, compression="gzip")
    p = risk.load_prices({"SPY", "SMLL"})
    assert set(p["ticker"]) == {"SPY", "SMLL"}


def test_smallcap_build_keeps_members_priced_in_core_file(env):
    """A member whose history is only in the core file (e.g. a former S&P 500 name) stays in the universe."""
    from src.i_pipeline import build
    dates = pd.bdate_range("2026-01-01", periods=120)
    rows = [pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "ticker": t, "open": 10.0, "high": 10.0, "low": 10.0,
                          "close": 10.0, "adj_close": 10.0, "volume": 1e6}) for t in ("SPY", "IWM", "OLDSP")]
    pd.concat(rows).to_csv(paths.prices_path, index=False)
    S._refresh_paths()
    pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "ticker": "NEWSC", "open": 10.0, "close": 10.0, "adj_close": 10.0,
                  "volume": 1e6}).to_csv(S.prices_path, index=False, compression="gzip")
    pd.DataFrame({"date": ["2025-12-31"], "tickers": ["OLDSP,NEWSC"], "source": "ishares_monthly"}).to_csv(S.membership_path, index=False)
    f = build.build_features(universe="smallcap", only=["price"], start="2026-03-01", verbose=False)
    assert set(f["ticker"]) == {"OLDSP", "NEWSC"}
