import numpy as np
import pandas as pd

from src.i_pipeline import backtest, holdout


def _weeks():
    dates = pd.to_datetime(["2026-01-05", "2026-01-12", "2026-02-02", "2026-02-09", "2026-03-02"])
    excess = [0.01, 0.02, -0.03, -0.02, 0.005]
    return pd.DataFrame({"date": dates, "excess": excess, "cost": 0.001, "universe_excess": 0.0,
                         "picks": ["A B"] * 5})


def test_worst_month_compounds_weeks_by_rebalance_month():
    month, pct = backtest.worst_month(_weeks())
    assert month == "2026-02"
    assert np.isclose(pct, 100 * ((1 - 0.03) * (1 - 0.02) - 1))


def test_summary_reports_worst_month():
    s = backtest.summarize(_weeks(), "x")
    assert s["worst_month"] == "2026-02"
    assert s["worst_month_excess_%"] < -4.9


def test_worst_month_empty_and_baseline_rows():
    assert backtest.worst_month(pd.DataFrame())[0] == ""
    ew = _weeks()[["date", "universe_excess"]].assign(excess=-0.01, cost=0.0)
    assert backtest.summarize(ew, "baseline")["worst_month"] == "2026-01"


def test_report_line_leaves_the_frozen_procedure_alone():
    proc = holdout.procedure()
    assert proc["COST_BPS_PER_SIDE"] == 5.0
    assert not any("worst" in k.lower() for k in proc)
