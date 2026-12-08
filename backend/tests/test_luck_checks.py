"""Luck tests (statsmodels BH, arch SPA/StepM), pandera data checks, Alpaca price fallback. Synthetic, offline."""
import numpy as np
import pandas as pd
import pytest

from src.i_pipeline import checks, fetch, luck, paths


# ---- luck --------------------------------------------------------------------------------------------------

def test_bh_qvalues_match_hand_computation():
    p = [0.01, 0.04, 0.03, 0.20, np.nan]
    q = luck.bh_qvalues(p)
    # sorted p 0.01, 0.03, 0.04, 0.20 (m=4): q = min over j>=i of p_j*m/j -> 0.04, 0.0533, 0.0533, 0.20
    assert np.allclose(q[:4], [0.04, 0.16 / 3, 0.16 / 3, 0.20])
    assert np.isnan(q[4])


def test_p_from_t_one_and_two_sided():
    assert luck.p_from_t([1.645])[0] == pytest.approx(0.05, abs=1e-3)
    assert luck.p_from_t([-1.96], two_sided=True)[0] == pytest.approx(0.05, abs=1e-3)
    assert luck.p_from_t([-3.0])[0] > 0.99     # one-sided: the wrong direction is not evidence


def test_snooping_test_finds_the_real_one_and_not_noise():
    rng = np.random.default_rng(0)
    noise = pd.DataFrame(rng.normal(0, 1, (200, 20)), columns=[f"n{i}" for i in range(20)])
    real = noise.assign(real=rng.normal(0.4, 1, 200))
    r = luck.snooping_test(real, reps=300)
    assert "real" in r["survivors"] and r["spa_p"] < 0.05
    r0 = luck.snooping_test(noise, reps=300)
    assert r0["spa_p"] > 0.10 and len(r0["survivors"]) <= 1


def test_snooping_test_handles_empty_and_flat_columns():
    r = luck.snooping_test(pd.DataFrame({"flat": np.zeros(30)}))
    assert r["survivors"] == [] and np.isnan(r["spa_p"])


def test_inputs_luck_table(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2025-01-01", periods=300)
    oos = pd.DataFrame(rng.normal(0, 0.05, (300, 6)), index=days, columns=[f"x.f{i}" for i in range(6)])
    oos["x.f0"] += 0.04
    status = pd.DataFrame({"feature": oos.columns, "status": "PARKED", "oos_ic_12m": oos.mean().values,
                           "oos_t_12m": [6.0, 0.5, -0.3, 1.0, 0.2, -1.1], "oos_blocks_12m": 50})

    class R:
        status_now, oos_daily = status, oos
    monkeypatch.setattr(luck, "luck_path", tmp_path / "luck.csv")
    t = luck.save_inputs_luck(R())
    assert t is not None and (tmp_path / "luck.csv").exists()
    top = t.iloc[0]
    assert top["feature"] == "x.f0" and bool(top["bh_pass"]) and bool(top["stepm_keep"])
    assert not t.loc[t["feature"] != "x.f0", "bh_pass"].any()


def test_save_inputs_luck_never_raises():
    class Bad:
        status_now = pd.DataFrame()
        oos_daily = pd.DataFrame()
    assert luck.save_inputs_luck(Bad()) is None


# ---- data checks -------------------------------------------------------------------------------------------

def _feats(n_days=25, n_names=30):
    rng = np.random.default_rng(2)
    days = pd.bdate_range("2026-10-01", periods=n_days)
    rows = []
    for d in days:
        for i in range(n_names):
            rows.append({"date": d, "ticker": f"T{i}", "reddit.mentions": float(rng.integers(0, 3)),
                         "price.mom": rng.normal(), "y_excess_5d": rng.normal(0, 0.03)})
    return pd.DataFrame(rows)


def test_schema_ok_on_clean_data():
    out = checks.schema_checks(_feats())
    assert [r["level"] for r in out] == ["OK"]


def test_schema_catches_duplicates_bad_labels_and_inf():
    f = _feats()
    f = pd.concat([f, f.head(1)], ignore_index=True)
    f.loc[3, "y_excess_5d"] = 9.0
    f.loc[4, "price.mom"] = np.inf
    out = pd.DataFrame(checks.schema_checks(f))
    assert (out["level"] == "FAIL").sum() >= 3
    assert out["check"].str.contains("y_excess_5d").any() and out["check"].str.contains("infinite").any()


def test_quiet_source_flagged_when_reddit_returns_nothing():
    f = _feats()
    last = f["date"].max()
    f.loc[f["date"] == last, "reddit.mentions"] = 0.0
    out = pd.DataFrame(checks.quiet_sources(f))
    assert (out["check"] == "input quiet: reddit").any()
    assert not (out["check"] == "input quiet: price").any()


def test_raw_feed_checks_stale_reddit_and_fallback_warning(tmp_path, monkeypatch):
    rd = tmp_path / "reddit.csv"
    pd.DataFrame({"date": ["2026-12-01"] * 5, "ticker": list("ABCDE")}).to_csv(rd, index=False)
    monkeypatch.setattr(paths, "reddit_daily_path", rd)
    monkeypatch.setattr(paths, "prices_path", tmp_path / "none.csv")
    monkeypatch.setattr(paths, "news_dir", tmp_path)
    monkeypatch.setattr(paths, "news_path", tmp_path / "none.csv.gz")
    log = tmp_path / "fallback.csv"
    pd.DataFrame([{"run_utc": "2026-12-08T23:30:00Z", "asked": 600, "yahoo_missing": 40, "alpaca_filled": 35,
                   "feed": "alpaca_sip"}]).to_csv(log, index=False)
    monkeypatch.setattr(fetch, "price_fallback_log", log)
    out = pd.DataFrame(checks.raw_feed_checks(pd.Timestamp("2026-12-08")))
    lv = dict(zip(out["check"], out["level"]))
    assert lv["reddit fresh"] == "FAIL" and lv["prices from Alpaca"] == "WARN"


def test_run_writes_latest_and_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(checks, "checks_dir", tmp_path)
    monkeypatch.setattr(checks, "latest_path", tmp_path / "latest.csv")
    monkeypatch.setattr(paths, "reddit_daily_path", tmp_path / "missing.csv")
    t = checks.run(_feats(), today=pd.Timestamp("2026-11-05"))
    assert (tmp_path / "latest.csv").exists()
    assert "fail" in checks.summary(t)


# ---- Alpaca price fallback ---------------------------------------------------------------------------------

class _Resp:
    def __init__(self, js):
        self._js = js

    def raise_for_status(self):
        pass

    def json(self):
        return self._js


class _Session:
    calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        _Session.calls.append(dict(params))
        bump = 0.5 if params["adjustment"] == "all" else 0.0
        if "page_token" not in params:
            return _Resp({"bars": {"BRK.B": [{"t": "2026-12-07T05:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5 - bump, "v": 10}]},
                          "next_page_token": "p2"})
        return _Resp({"bars": {"AAA": [{"t": "2026-12-07T05:00:00Z", "o": 3, "h": 4, "l": 2, "c": 3.5 - bump, "v": 20}]},
                      "next_page_token": None})


def test_alpaca_fills_what_yahoo_missed(tmp_path, monkeypatch):
    class _YF:
        @staticmethod
        def download(*a, **k):
            raise RuntimeError("Too Many Requests")
    monkeypatch.setattr(fetch, "_yf", lambda: _YF)
    monkeypatch.setattr("src.i_pipeline.news.alpaca_keys", lambda: {"APCA-API-KEY-ID": "k", "APCA-API-SECRET-KEY": "s"})
    monkeypatch.setattr(fetch.requests, "Session", _Session)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    monkeypatch.setattr(fetch, "price_fallback_log", tmp_path / "log.csv")
    monkeypatch.setattr(paths, "ensure_dirs", lambda: None)
    _Session.calls = []
    d = fetch._download_prices(["BRK-B", "AAA", "^VIX"], "2026-12-01")
    assert set(d["ticker"]) == {"BRK-B", "AAA"}             # Yahoo spelling back; index symbols skipped
    assert d["date"].iloc[0] == "2026-12-07"
    r = d.set_index("ticker").loc["AAA"]
    assert r["close"] == 3.5 and r["adj_close"] == 3.0 and r["price_source"] == "alpaca_sip"
    assert all(c["feed"] == "sip" for c in _Session.calls) and "BRK.B" in _Session.calls[0]["symbols"]
    assert pd.read_csv(tmp_path / "log.csv")["alpaca_filled"].iloc[0] == 2


def test_alpaca_fallback_off_or_no_keys(monkeypatch):
    monkeypatch.setattr("src.i_pipeline.news.alpaca_keys", lambda: None)
    assert fetch.download_prices_alpaca(["AAA"], "2026-12-01").empty
    monkeypatch.setenv("RTSA_ALPACA_PRICES", "0")
    assert not fetch._alpaca_prices_on()


# ---- research re-rank --------------------------------------------------------------------------------------

def test_rerank_families_from_synthetic_smallcap_run():
    from src.i_pipeline import luck_eval
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2024-01-01", periods=400)
    names = [f"S{i}" for i in range(40)]
    op = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.02, (400, 40)), axis=0)) * 20, index=days, columns=names)
    spy = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, 400))) * 400, index=days)
    ev = pd.DataFrame({"day": rng.choice(days[:300], 120), "ticker": rng.choice(names, 120),
                       "group": rng.choice(["insider_cluster", "viral_top"], 120)})
    rows = []
    for d in days[:300]:
        for t in names:
            rows.append({"date": d, "ticker": t, "tradable": True, "crowd.x": rng.normal(), "y_excess_5d": rng.normal(0, 0.05),
                         "y_excess_2d": rng.normal(0, 0.03)})
    feats = pd.DataFrame(rows)
    tests = pd.DataFrame({"feature": ["crowd.x", "crowd.x"], "horizon": [2, 5], "ic": [0.01, -0.01], "t": [1.2, -0.4],
                          "blocks": [100, 60]})
    sc = {"tests": tests, "feats": feats, "lead_events": ev, "open": op, "spy": spy, "events": pd.DataFrame()}
    fams = {"smallcap": luck_eval.smallcap_family(sc), "leads": luck_eval.leads_family(sc)}
    assert len(fams["leads"]["tests"]) >= 4 and fams["leads"]["perf"].shape[1] >= 4
    r = luck_eval.rerank(fams)
    t = r["tests"]
    assert {"q_bh_all", "bh_pass", "stepm_keep"} <= set(t.columns) and len(t) == 2 + len(fams["leads"]["tests"])
    assert set(r["snoop"]["family"]) == {"smallcap", "leads"}
    assert t["p"].is_monotonic_increasing


def test_reddit_missing_tonight_fails_even_after_a_good_yesterday(tmp_path, monkeypatch):
    days = pd.date_range("2026-11-20", "2026-12-07")
    rd = tmp_path / "reddit.csv"
    pd.DataFrame({"date": np.repeat(days.strftime("%Y-%m-%d"), 50), "ticker": "X"}).to_csv(rd, index=False)
    monkeypatch.setattr(paths, "reddit_daily_path", rd)
    monkeypatch.setattr(paths, "prices_path", tmp_path / "none.csv")
    monkeypatch.setattr(paths, "news_dir", tmp_path)
    monkeypatch.setattr(paths, "news_path", tmp_path / "none.csv.gz")
    monkeypatch.setattr(fetch, "price_fallback_log", tmp_path / "none_log.csv")
    out = pd.DataFrame(checks.raw_feed_checks(pd.Timestamp("2026-12-08")))
    assert dict(zip(out["check"], out["level"]))["reddit fresh"] == "FAIL"
    out = pd.DataFrame(checks.raw_feed_checks(pd.Timestamp("2026-12-07")))
    assert dict(zip(out["check"], out["level"]))["reddit fresh"] == "OK"


def test_quiet_check_ignores_multiday_windows_that_keep_old_values():
    f = _feats()
    f["reddit.sentiment_w_5d"] = 0.3                       # rolling feature stays non-zero after the feed stops
    f.loc[f["date"] == f["date"].max(), "reddit.mentions"] = 0.0
    out = pd.DataFrame(checks.quiet_sources(f))
    assert (out["check"] == "input quiet: reddit").any()
