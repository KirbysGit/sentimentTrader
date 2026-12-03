"""Signal ledger: records picks, resolves them against the real label, and parks a signal that keeps losing.
Synthetic data only (no network)."""
import numpy as np
import pandas as pd
import pytest

from src.i_pipeline import paths
from src.j_ledger import ledger as L


@pytest.fixture
def tmp_ledger(tmp_path, monkeypatch):
    d = tmp_path / "ledger"
    d.mkdir()
    for name in ("predictions", "outcomes", "scorecard", "status", "events"):
        monkeypatch.setattr(L, f"{name}_path", d / f"{name}.csv")
    monkeypatch.setattr(paths, "ledger_dir", d)
    monkeypatch.setattr(paths, "signals_dir", tmp_path / "signals")
    monkeypatch.setattr(paths, "input_status_path", tmp_path / "input_status.csv")
    monkeypatch.setattr(paths, "input_status_history_path", tmp_path / "input_status_history.csv")
    monkeypatch.setattr(paths, "ensure_dirs", lambda: None)
    return tmp_path


def make_feats(n_days=160, n_names=60, seed=0):
    """good: higher value -> higher 5-day excess. bad: higher value -> lower. noise: nothing.
    The last 6 days have no label yet (like the real store)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-03-02", periods=n_days)
    rows = []
    for d in dates:
        good = rng.normal(size=n_names)
        bad = rng.normal(size=n_names)
        noise = rng.normal(size=n_names)
        y = 0.01 * good - 0.01 * bad + rng.normal(0, 0.01, n_names)
        for i in range(n_names):
            rows.append({"date": d, "ticker": f"T{i:02d}", "x.good": good[i], "x.bad": bad[i], "x.noise": noise[i],
                         "y_excess_5d": y[i]})
    f = pd.DataFrame(rows)
    f.loc[f["date"].isin(dates[-6:]), "y_excess_5d"] = np.nan
    return f


def write_status(tmp, signs):
    pd.DataFrame([{"feature": k, "sign": v, "status": "PARKED", "oos_t_12m": 0.0} for k, v in signs.items()]).to_csv(
        tmp / "input_status.csv", index=False)


def test_record_resolve_and_park(tmp_ledger):
    feats = make_feats()
    # the bad input is (wrongly) believed to work in the + direction, so it should lose live and get parked.
    write_status(tmp_ledger, {"x.good": 1, "x.bad": 1, "x.noise": 1})
    r = L.update(feats=feats, replay_days=120)
    assert r["recorded"] > 0 and r["resolved"] > 0

    preds = pd.read_csv(L.predictions_path)
    assert set(preds["signal_id"]) == {"input.x.good", "input.x.bad", "input.x.noise"}
    assert preds.groupby(["date", "signal_id"]).size().max() == L.TOP_N
    # newest day is a live prediction, earlier ones are replays.
    assert set(preds.loc[preds["date"] == preds["date"].max(), "origin"]) == {"live"}

    outs = pd.read_csv(L.outcomes_path)
    labeled = feats.dropna(subset=["y_excess_5d"])["date"].max()
    assert pd.to_datetime(outs["date"]).max() == labeled  # nothing resolved before its label exists

    card = pd.read_csv(L.scorecard_path).set_index("signal_id")
    assert card.loc["input.x.good", "status"] == "ACTIVE"
    assert card.loc["input.x.good", "mean_excess_5d_%"] > 0
    assert card.loc["input.x.bad", "status"] == "PARKED"
    assert card.loc["input.x.bad", "weight_mult"] == 0

    m = L.multipliers()
    assert m["x.good"] == 1.0 and m["x.bad"] == 0.0


def test_resolved_value_matches_label(tmp_ledger):
    feats = make_feats(n_days=30)
    write_status(tmp_ledger, {"x.good": 1})
    L.update(feats=feats, replay_days=20)
    preds = pd.read_csv(L.predictions_path, parse_dates=["date"])
    outs = pd.read_csv(L.outcomes_path, parse_dates=["date"])
    d = outs["date"].min()
    picks = preds[(preds["date"] == d) & (preds["signal_id"] == "input.x.good")]["ticker"]
    lab = feats[(feats["date"] == d) & feats["ticker"].isin(picks)]["y_excess_5d"].mean()
    got = outs[(outs["date"] == d) & (outs["signal_id"] == "input.x.good")]["excess_5d"].iloc[0]
    assert got == pytest.approx(lab, rel=1e-4)
    # the picks really are the top-10 by the feature that day
    day = feats[feats["date"] == d].nlargest(L.TOP_N, "x.good")["ticker"]
    assert set(picks) == set(day)


def test_rerun_is_idempotent_and_sign_flip_is_new_version(tmp_ledger):
    feats = make_feats(n_days=40)
    write_status(tmp_ledger, {"x.good": 1})
    L.update(feats=feats, replay_days=30)
    n1 = len(pd.read_csv(L.predictions_path)); o1 = len(pd.read_csv(L.outcomes_path))
    L.update(feats=feats)  # same evening again
    assert len(pd.read_csv(L.predictions_path)) == n1
    assert len(pd.read_csv(L.outcomes_path)) == o1
    write_status(tmp_ledger, {"x.good": -1})
    L.update(feats=feats)
    p = pd.read_csv(L.predictions_path)
    assert p[p["date"] == p["date"].max()]["version"].nunique() == 1
    assert p["version"].nunique() == 2


def test_model_predictions_only_when_picks():
    sig = pd.DataFrame({"ticker": ["A", "B"], "date": "2026-12-01", "score": [1.0, 0.5], "rank": [1, 2],
                        "pick": [False, False], "inputs_used": ""})
    assert L.model_predictions(sig).empty
    sig["pick"] = [True, False]
    sig["inputs_used"] = "price.mom_12_1(+)"
    p = L.model_predictions(sig)
    assert list(p["ticker"]) == ["A"] and p["signal_id"].iloc[0] == "model.combined"


def test_multiplier_rules():
    assert L.multiplier(-3.0, 5, False) == ("WARMING_UP", 1.0)
    assert L.multiplier(-2.0, 50, False) == ("PARKED", 0.0)
    s, m = L.multiplier(-0.75, 50, False)
    assert s == "DOWNWEIGHTED" and m == pytest.approx(0.5)
    assert L.multiplier(0.5, 50, False) == ("ACTIVE", 1.0)
    # parked stays parked until the recent record is positive again
    assert L.multiplier(-0.2, 50, True)[0] == "PARKED"
    assert L.multiplier(0.3, 50, True)[0] == "ACTIVE"


def test_multiplier_follows_current_sign_version(tmp_ledger):
    feats = make_feats()
    write_status(tmp_ledger, {"x.bad": 1})
    L.update(feats=feats, replay_days=120)
    assert L.multipliers()["x.bad"] == 0.0
    # the evaluator flips its sign: the new version has no record yet, so it starts fresh at x1.
    write_status(tmp_ledger, {"x.bad": -1})
    assert L.multipliers()["x.bad"] == 1.0
