"""Evening steps: a failing step is reported and never stops the ones after it; the report renders."""
import pandas as pd

from src import evening
from src.i_pipeline import fetch, paths
from src.j_ledger import ledger as L
from src.j_ledger import report as R
from tests.test_ledger import make_feats, write_status


def _redirect(tmp, monkeypatch):
    for name in ("ledger_dir", "trading_dir", "reports_dir", "signals_dir", "options_dir", "earnings_calendar_dir"):
        (tmp / name).mkdir(exist_ok=True)
        monkeypatch.setattr(paths, name, tmp / name)
    monkeypatch.setattr(paths, "input_status_path", tmp / "input_status.csv")
    monkeypatch.setattr(paths, "input_status_history_path", tmp / "input_status_history.csv")
    monkeypatch.setattr(paths, "prices_path", tmp / "prices.csv")
    monkeypatch.setattr(paths, "market_dir", tmp / "market")          # small-cap files (leads step)
    monkeypatch.setattr(paths, "discovery_dir", tmp / "discovery")
    monkeypatch.setattr("src.i_pipeline.smallcap._get", lambda url, timeout=30: (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.setattr(paths, "ensure_dirs", lambda: None)
    for name in ("predictions", "outcomes", "scorecard", "status", "events"):
        monkeypatch.setattr(L, f"{name}_path", tmp / "ledger_dir" / f"{name}.csv")
    monkeypatch.setattr(R, "STATUS_SNAPSHOT", tmp / "ledger_dir" / "prev.csv")


def test_failing_step_does_not_stop_the_rest(tmp_path, monkeypatch):
    _redirect(tmp_path, monkeypatch)
    write_status(tmp_path, {"x.good": 1, "x.bad": 1})
    feats = make_feats(n_days=60, n_names=40)
    monkeypatch.setattr(fetch, "snapshot_all", lambda: (_ for _ in ()).throw(RuntimeError("yahoo down")))
    monkeypatch.setattr("src.i_pipeline.build.load_features", lambda: feats)
    res = evening.run_evening(model=False, paper=False, replay_days=40)
    assert res["snapshots"].startswith("FAILED") and "yahoo down" in res["snapshots"]
    assert res["ledger"].startswith("ok") and res["report"].startswith("ok")
    assert "leads" in res and "smallcap" in res                     # ran (or failed) on their own, report still built
    text = (tmp_path / "reports_dir" / "latest.md").read_text()
    for section in ("## Summary", "## What changed", "## What happened", "## What each signal predicted tonight",
                    "## Signal scorecard", "## Data snapshots"):
        assert section in text
    assert "input.x.good" in text
    runs = pd.read_csv(tmp_path / "reports_dir" / "evening_runs.csv")
    assert len(runs) == 1


def test_disabled_by_env(monkeypatch):
    monkeypatch.setenv("RTSA_EVENING", "0")
    assert not evening.enabled()


def test_paper_step_gets_tonights_failed_checks_and_fails_closed(tmp_path, monkeypatch):
    _redirect(tmp_path, monkeypatch)
    from src.h_trade import paper_trader as PT
    from src.i_pipeline import checks, dictionary, run
    seen = []
    monkeypatch.setattr(run, "daily", lambda **k: (pd.DataFrame({"pick": [False]}), pd.DataFrame()))
    monkeypatch.setattr(dictionary, "build", lambda f: 1 / 0)
    monkeypatch.setattr(PT, "run_paper_trading", lambda **k: seen.append(k["data_problems"]) or {})

    def go():
        evening.run_evening(snapshots=False, nlp=False, altdata=False, segments=False, ledger=False, discovery=False,
                            confidence=False, leads=False, shadow=False, report=False)
    rows = pd.DataFrame([{"check": "infinite values", "level": "FAIL", "detail": ""}, {"check": "x", "level": "WARN", "detail": ""}])
    monkeypatch.setattr(checks, "run", lambda f: rows)
    go()
    monkeypatch.setattr(checks, "run", lambda f: 1 / 0)
    go()
    monkeypatch.setattr(checks, "run", lambda f: rows[rows["level"] == "WARN"])
    go()
    assert seen == [["infinite values"], ["the data checks did not finish"], []]
