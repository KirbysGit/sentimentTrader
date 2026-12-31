"""Daily self-review: the blind facts script, the experiment rules, the yardsticks, and the data-check gate."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.i_pipeline import experiments as E
from src.i_pipeline import paths
from src.n_dashboard import scoreboard as S

root = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("nightly_facts", root / "backend" / "scripts" / "review" / "nightly_facts.py")
facts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(facts)


# ---- facts ----

def test_parse_log_reads_health_refused_sources_and_digest():
    log = "\n".join(["2026-12-31T04:59:50.1Z ### Nightly health: OK",
                     "2026-12-31T04:59:50.1Z | reddit posts | WARN | 9 posts (normal ~57) |",
                     "2026-12-31T04:59:50.1Z | reddit posts | WARN | 9 posts (normal ~57) |",
                     "2026-12-31T03:44:28.1Z | FRED | BLOCKED/FAILED | ReadTimeout | 20.2s |",
                     '2026-12-31T04:59:50.1Z AGENT-DIGEST {"date": "2026-12-31", "streaks": []}'])
    r = facts.parse_log(log)
    assert r["health"] == [{"check": "reddit posts", "level": "WARN", "detail": "9 posts (normal ~57)"}]
    assert r["sources_refused"][0]["source"] == "FRED"
    assert r["agent_digest"]["date"] == "2026-12-31"


def test_a_missing_part_is_reported_not_hidden(monkeypatch):
    def gh(path):
        raise RuntimeError("no network")
    monkeypatch.setattr(facts, "gh", gh)
    from datetime import datetime, timezone
    out = facts.gather("o/r", datetime(2026, 12, 31, tzinfo=timezone.utc))
    assert out["nightly"] is None and len(out["missing"]) == 6


def test_run_summary_prints_only_the_public_digest(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("run_summary", root / "backend" / "scripts" / "ci" / "run_summary.py")
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    monkeypatch.setattr(paths, "reports_dir", tmp_path)
    (tmp_path / "agent_digest.json").write_text(json.dumps({"items": ["PRIVATE"]}), encoding="utf-8")
    (tmp_path / "agent_digest_public.json").write_text(json.dumps({"items": []}, indent=1), encoding="utf-8")
    rs.print_agent_digest()
    out = capsys.readouterr().out
    assert "PRIVATE" not in out and facts.parse_log(out)["agent_digest"] == {"items": []}


# ---- experiments ----

def test_budget_and_bar_are_fixed_and_every_experiment_is_registered():
    assert E.BUDGET == 24 and E.BAR == pytest.approx(2.64, abs=0.005)
    text = (root / "docs" / "review" / "EXPERIMENTS.md").read_text(encoding="utf-8")
    assert all(f"## {k}:" in text for k in E.EXPERIMENTS) and len(E.EXPERIMENTS) <= E.BUDGET


def _market(flag_effect, base):
    rng = np.random.default_rng(3)
    d = pd.bdate_range("2025-10-01", periods=260)
    cols = [f"S{i}" for i in range(60)]
    flagged = pd.DataFrame(rng.random((len(d), 60)) < 0.1, index=d, columns=cols)
    y = pd.DataFrame(rng.normal(base, 0.02, (len(d), 60)), index=d, columns=cols) + flag_effect * flagged
    return y, pd.DataFrame(True, index=d, columns=cols), flagged


def test_exp01_needs_both_a_real_gain_and_a_basket_that_beats_iwm():
    good = E.judge_viral_basket(E.viral_basket_daily(*_market(-0.05, 0.02)))
    assert good["verdict"] == "PASS" and good["gain_t"] > E.BAR
    loses = E.judge_viral_basket(E.viral_basket_daily(*_market(-0.05, -0.02)))
    assert loses["verdict"] == "FAIL" and "avoid rule" in loses["why"]
    nothing = E.judge_viral_basket(E.viral_basket_daily(*_market(0.0, 0.02)))
    assert nothing["verdict"] == "FAIL" and "luck" in nothing["why"]


def test_exp01_basket_drops_only_flagged_names_with_a_result():
    d = pd.to_datetime(["2026-01-05", "2026-01-06"])
    y = pd.DataFrame([[0.1, -0.1, np.nan], [0.2, 0.0, 0.4]], index=d, columns=list("ABC"))
    talked = pd.DataFrame(True, index=d, columns=list("ABC"))
    flagged = pd.DataFrame([[False, True, True], [False, False, False]], index=d, columns=list("ABC"))
    r = E.viral_basket_daily(y, talked, flagged, min_names=2)
    assert r["n"].tolist() == [2, 3] and r["n_flagged"].tolist() == [1, 0]
    assert r["all"].iloc[0] == pytest.approx(0.0) and r["clean"].iloc[0] == pytest.approx(0.1)
    assert r["gain"].iloc[1] == 0          # nothing flagged: no gain, but the day still counts


# ---- yardsticks ----

def _prices(tmp_path, monkeypatch):
    d = ["2026-12-04", "2026-12-07", "2026-12-08"]
    rows = [{"date": x, "ticker": "SPY", "close": c, "adj_close": c} for x, c in zip(d, (100, 101, 102))]
    rows += [{"date": x, "ticker": "IWM", "close": c, "adj_close": c} for x, c in zip(d, (100, 100, 99))]
    for i in range(60):
        rows += [{"date": x, "ticker": f"M{i}", "close": c, "adj_close": c} for x, c in zip(d, (50, 50, 50 * (1 + i / 1000)))]
    pd.DataFrame(rows).to_csv(tmp_path / "p.csv", index=False)
    pd.DataFrame({"date": ["2026-11-01"], "tickers": [",".join(f"M{i}" for i in range(60))]}).to_csv(tmp_path / "m.csv", index=False)
    monkeypatch.setattr(paths, "prices_path", tmp_path / "p.csv")
    monkeypatch.setattr(paths, "membership_path", tmp_path / "m.csv")


def test_yardsticks_cover_the_same_days_as_the_book(tmp_path, monkeypatch):
    _prices(tmp_path, monkeypatch)
    eq = pd.DataFrame({"date": ["2026-12-04", "2026-12-08"], "spy_date": ["2026-12-04", "2026-12-08"], "book_value": [1000.0, 1010.0]})
    r = S.build(eq, "baseline")
    by = {x["key"]: x for x in r["rows"]}
    assert list(by) == ["spy", "iwm", "pool", "random"]
    assert r["book_%"] == 1.0 and by["spy"]["return_%"] == 2.0 and by["spy"]["book_minus_%"] == -1.0
    assert by["iwm"]["return_%"] == -1.0 and by["pool"]["return_%"] == pytest.approx(2.95)
    assert r["random"]["low_%"] < by["random"]["return_%"] < r["random"]["high_%"] and r["random"]["book_beats_%"] < 5


def test_yardsticks_wait_for_a_second_night(tmp_path, monkeypatch):
    _prices(tmp_path, monkeypatch)
    assert S.build(pd.DataFrame()) is None
    assert S.build(pd.DataFrame({"date": ["2026-12-04"], "book_value": [1000.0]})) is None


def test_weekly_review_goes_red_when_nobody_answers(monkeypatch):
    spec = importlib.util.spec_from_file_location("panel2", root / "backend" / "scripts" / "review" / "panel.py")
    panel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(panel)
    monkeypatch.setattr(panel, "run_panel", lambda *a: {"reviewer_a": None, "reviewer_b": None, "judge": "none"})
    assert panel.review_weekly() == 1


def test_only_a_run_of_the_experiment_step_counts_as_the_last_experiment(monkeypatch):
    from datetime import datetime, timezone
    runs = [{"id": 3, "html_url": "u3", "created_at": "2027-01-09T00:00:00Z"}, {"id": 2, "html_url": "u2", "created_at": "2027-01-03T00:00:00Z"},
            {"id": 1, "html_url": "u1", "created_at": "2026-12-16T00:00:00Z"}]
    ran = {3: "skipped", 2: "success", 1: "success"}

    def fake(path):
        if "nlp-bakeoff.yml" in path:
            return json.dumps({"workflow_runs": runs})
        m = [i for i in ran if f"/runs/{i}/jobs" in path]
        if m:
            return json.dumps({"jobs": [{"steps": [{"name": "Weekly experiment", "conclusion": ran[m[0]]}]}]})
        raise RuntimeError("not needed here")
    monkeypatch.setattr(facts, "gh", fake)
    now = datetime(2027, 1, 10, tzinfo=timezone.utc)
    assert facts.gather("o/r", now)["last_experiment"] == {"last_run": "u2", "days_ago": 7}
    ran[2] = "skipped"
    assert facts.gather("o/r", now)["last_experiment"] is None      # the old bake-off is never counted
