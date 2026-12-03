"""Confidence: few results stay near zero with a wide range, a steady winner earns HIGH, the bar rises
with the number of signals tested, and the log records why confidence moved. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from src.i_pipeline import paths
from src.i_pipeline.evaluate import pass_bar
from src.j_ledger import confidence as C
from src.j_ledger import ledger as L


def test_estimate_shrinks_small_samples():
    few = C.estimate(pd.Series([0.02, 0.03, 0.01]))
    assert few["edge_mid_%"] == 0 and few["band"] == "LOW"
    rng = np.random.default_rng(0)
    steady = C.estimate(pd.Series(0.006 + rng.normal(0, 0.01, 300)))
    assert steady["edge_low_%"] > 0 and steady["band"] == "HIGH"
    assert steady["edge_low_%"] < steady["edge_mid_%"] < steady["edge_high_%"]


def test_bar_rises_with_tests_and_lowers_confidence(monkeypatch):
    monkeypatch.delenv("RTSA_PASS_BAR", raising=False)
    assert pass_bar(1) == 2.0 and pass_bar(40) > 2.7 and pass_bar(100) > pass_bar(40)
    rng = np.random.default_rng(1)
    x = pd.Series(0.003 + rng.normal(0, 0.01, 200))
    assert C.estimate(x, bar_t=pass_bar(100))["confidence"] < C.estimate(x, bar_t=2.0)["confidence"]
    monkeypatch.setenv("RTSA_PASS_BAR", "fixed")
    assert pass_bar(100) == 2.0


def test_evidence_tier():
    card = pd.DataFrame({"n_resolved": [100] * 40 + [5], "t_all": [3.5, 2.3] + [0.1] * 38 + [5.0]})
    out = L.add_evidence(card)
    assert list(out["evidence"][:2]) == ["CONFIRMED", "PROMISING"]
    assert out["evidence"].iloc[-1] == "UNPROVEN"   # too few results, however good
    assert out["hurdle_t"].iloc[0] > 2.7


@pytest.fixture
def tmp_ledger(tmp_path, monkeypatch):
    d = tmp_path / "ledger"
    d.mkdir()
    for name in ("predictions", "outcomes", "scorecard", "status", "events"):
        monkeypatch.setattr(L, f"{name}_path", d / f"{name}.csv")
    monkeypatch.setattr(C, "hist_path", d / "confidence_history.csv")
    monkeypatch.setattr(C, "log_path", d / "confidence_log.csv")
    monkeypatch.setattr(C, "picks_path", d / "pick_confidence.csv")
    monkeypatch.setattr(paths, "ledger_dir", d)
    monkeypatch.setattr(paths, "discovery_dir", tmp_path / "discovery")
    monkeypatch.setattr(paths, "signals_dir", tmp_path / "signals")
    monkeypatch.setattr(paths, "ensure_dirs", lambda: None)
    return d


def _write(dates, excess):
    preds = pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in dates], "signal_id": "input.x", "version": "v1",
                          "origin": "live", "sign": 1, "ticker": "AAA", "rank": 1, "score": 1.0})
    preds.to_csv(L.predictions_path, index=False)
    outs = pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in dates[:len(excess)]], "signal_id": "input.x", "version": "v1",
                         "origin": "live", "n_picks": 10, "excess_5d": excess, "universe_excess_5d": 0.0,
                         "vs_universe_5d": excess, "hit_rate": 0.5, "resolved_on": dates[-1].strftime("%Y-%m-%d")})
    outs.to_csv(L.outcomes_path, index=False)
    pd.DataFrame({"signal_id": ["input.x"], "version": ["v1"], "status": ["ACTIVE"], "weight_mult": [1.0],
                  "n_resolved": [len(excess)], "t_all": [1.0]}).to_csv(L.scorecard_path, index=False)


def test_log_records_change_and_outcome(tmp_ledger):
    dates = pd.bdate_range("2026-01-01", periods=200)
    rng = np.random.default_rng(3)
    _write(dates[:30], list(rng.normal(0, 0.01, 10)))
    r1 = C.update(today=dates[29])
    log = pd.read_csv(C.log_path)
    assert len(log) == 1 and "first score" in log["why"].iloc[0]
    # a long winning streak arrives -> confidence jumps -> a second log row says why
    _write(dates[:200], list(rng.normal(0, 0.01, 10)) + list(0.01 + rng.normal(0, 0.005, 180)))
    C.update(today=dates[199])
    log = pd.read_csv(C.log_path)
    assert len(log) == 2
    assert "new result(s)" in log["why"].iloc[1] and log["to_conf"].iloc[1] > log["to_conf"].iloc[0]
    # the first change is old enough to have an outcome
    assert log["verdict"].iloc[0] != "" and pd.notna(log["outcome_5d_%"].iloc[0])
    picks = pd.read_csv(C.picks_path)
    assert {"confidence", "edge_low_%", "edge_high_%"} <= set(picks.columns)


def test_verdict_ignores_other_versions(tmp_ledger):
    log = pd.DataFrame([{"date": "2026-01-05", "subject": "input.x", "version": "v1", "from_conf": 0.4, "to_conf": 0.6,
                         "from_band": "LOW", "to_band": "MEDIUM", "why": "", "outcome_5d_%": np.nan, "outcome_n": np.nan, "verdict": ""}])
    dates = pd.bdate_range("2026-01-06", periods=10)
    outs = pd.DataFrame({"date": dates, "signal_id": "input.x", "version": "v2", "excess_5d": 0.05})
    out = C.fill_outcomes(log, dates[-1], outs)
    assert out["verdict"].iloc[0] == ""             # only v2 results exist: v1's change can't be judged yet
