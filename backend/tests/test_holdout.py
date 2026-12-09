import json

import numpy as np
import pandas as pd
import pytest

from src.i_pipeline import backtest, evaluate, holdout


def test_window_is_pinned():
    # Moving the holdout is not a tuning knob. Changing these dates must be a deliberate, reviewed change.
    assert (holdout.HOLDOUT_START, holdout.HOLDOUT_END, holdout.FINAL_TEST_READY) == ("2026-12-07", "2027-06-07", "2027-06-17")


def _feats(start="2026-10-01", end="2027-01-29", tickers=("A", "B", "C")):
    dates = pd.bdate_range(start, end)
    rows = [{"date": d, "ticker": t, "y_excess_5d": 0.01, "price.ret_5d": 0.0} for d in dates for t in tickers]
    return pd.DataFrame(rows)


def test_clip_drops_window_and_blanks_labels_that_reach_into_it():
    f = holdout.clip_for_research(_feats())
    assert pd.to_datetime(f["date"]).max() < holdout.start()
    last_days = sorted(f["date"].unique())[-8:]
    assert f[f["date"].isin(last_days)]["y_excess_5d"].isna().all()
    assert f[~f["date"].isin(last_days)]["y_excess_5d"].notna().all()
    holdout.assert_research_safe(f)  # clipped store is fine


def test_research_paths_refuse_holdout_labels():
    f = _feats()
    with pytest.raises(holdout.HoldoutViolation):
        holdout.assert_research_safe(f)
    with pytest.raises(holdout.HoldoutViolation):
        evaluate.walk_forward_eval(f, features=["price.ret_5d"], verbose=False)
    y = evaluate.to_wide(f, "y_excess_5d")
    with pytest.raises(holdout.HoldoutViolation):
        backtest.run_portfolio(y, y, top_n=1)
    # labels dated just before the window still use prices inside it
    with pytest.raises(holdout.HoldoutViolation):
        backtest.run_portfolio(y[y.index < "2026-12-05"], y, top_n=1)
    # the backtest is fine when its labels end before the window
    backtest.run_portfolio(y[y.index < "2026-11-20"], y, top_n=1)


def test_live_evening_may_use_every_day():
    evaluate.walk_forward_eval(_feats(), features=["price.ret_5d"], verbose=False, live=True)


@pytest.fixture
def tmp_holdout(tmp_path, monkeypatch):
    monkeypatch.setattr(holdout, "holdout_dir", tmp_path)
    monkeypatch.setattr(holdout, "lock_path", tmp_path / "lock.json")
    monkeypatch.setattr(holdout, "changes_path", tmp_path / "changes.csv")
    monkeypatch.setattr(holdout, "final_result_path", tmp_path / "final_result.json")
    monkeypatch.setattr(holdout, "final_report_path", tmp_path / "final_report.md")
    return tmp_path


def test_lock_refuses_moved_window_and_logs_procedure_changes(tmp_holdout, monkeypatch):
    lock = holdout.check_lock()
    assert lock["start"] == holdout.HOLDOUT_START
    holdout.check_lock()
    assert not (tmp_holdout / "changes.csv").exists()          # nothing changed, nothing logged
    monkeypatch.setattr(evaluate, "T_PASS", 1.5)
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp("2027-01-15")))
    holdout.check_lock("loosened the bar")
    ch = pd.read_csv(tmp_holdout / "changes.csv")
    assert ch["changed"].iloc[0] == "T_PASS"
    monkeypatch.setattr(holdout, "HOLDOUT_START", "2027-01-04")
    with pytest.raises(holdout.HoldoutViolation):
        holdout.check_lock()


def test_final_test_waits_for_the_window_and_runs_once(tmp_holdout):
    with pytest.raises(holdout.HoldoutViolation):
        holdout.final_test(today=pd.Timestamp("2027-03-01"))
    (tmp_holdout / "final_result.json").write_text(json.dumps({"ran": True}))
    with pytest.raises(holdout.HoldoutViolation):
        holdout.final_test(today=pd.Timestamp("2027-07-01"))


def test_final_test_refuses_stale_data_without_using_up_the_run(tmp_holdout):
    stale = _feats(end="2026-12-04")
    with pytest.raises(holdout.HoldoutViolation, match="NOT used up"):
        holdout.final_test(feats=stale, today=pd.Timestamp("2027-07-01"))
    assert not (tmp_holdout / "final_result.json").exists()


def test_benching_a_judge_drops_its_inputs_and_logs_the_known_change(tmp_holdout, monkeypatch):
    """Benched NLP judges are not in the tested set; the deliberate change is written to changes.csv once."""
    from src.i_pipeline.registry import catalog
    from src.l_nlp import judges as J
    inputs = holdout.procedure()["inputs"]
    assert not any(f.startswith("nlp_conviction.") for f in inputs)
    assert any(f.startswith("nlp_conviction.") for f in catalog()["feature"])      # still registered (code kept)
    monkeypatch.setattr(J, "BENCHED", ("zeroshot", "llm"))                           # the lock as it was before
    holdout.check_lock()
    monkeypatch.setattr(J, "BENCHED", ("zeroshot", "llm", "conviction"))
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp("2026-12-10")))
    holdout.check_lock("evening")
    ch = pd.read_csv(tmp_holdout / "changes.csv")
    assert ch["changed"].iloc[0] == "inputs (-8 +0)" and "conviction" in ch["note"].iloc[0]
    monkeypatch.setattr(evaluate, "T_PASS", 1.5)
    holdout.check_lock("evening")
    ch = pd.read_csv(tmp_holdout / "changes.csv")
    assert len(ch) == 2 and "conviction" not in ch["note"].iloc[1]                   # logged once
