"""20-day crowd target (research only): first-seen engagement, label masking, family scores. Synthetic data only."""
import numpy as np
import pandas as pd

from src.i_pipeline import target20 as T


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_first_seen_keeps_earliest_observation(tmp_path):
    day = tmp_path / "2026" / "11" / "02"
    _write(day / "reddit_posts_20261102_230000.csv",
           [{"id": "a", "created_at": "2026-11-02T15:00:00+00:00", "score": 10, "num_comments": 2}])
    _write(tmp_path / "2026" / "11" / "03" / "reddit_posts_20261103_230000.csv",
           [{"id": "a", "created_at": "2026-11-02T15:00:00+00:00", "score": 5000, "num_comments": 900},
            {"id": "b", "created_at": "2026-11-03T12:00:00+00:00", "score": 1, "num_comments": 0}])
    _write(tmp_path / "2026" / "10" / "01" / "reddit_posts_archive_20261001.csv",
           [{"id": "c", "created_at": "2026-10-01T10:00:00+00:00", "score": 7, "num_comments": 1}])
    f = T.first_seen_engagement(tmp_path).set_index("post_id")
    assert f.loc["a", "engagement"] == 10 + 3 * 2          # the first run, not the later viral number
    assert f.loc["a", "obs_utc"] == pd.Timestamp("2026-11-02 23:00", tz="UTC")
    assert f.loc["c", "via"] == "archive" and f.loc["c", "obs_utc"] == pd.Timestamp("2026-10-01 10:00", tz="UTC")
    assert len(f) == 3


def test_pit_posts_drops_unknown_and_late_observations():
    cal = pd.bdate_range("2026-11-02", periods=6)
    reddit = pd.DataFrame({"post_id": ["a", "b", "c"], "ticker": ["X", "X", "Y"],
                           "created_at": pd.to_datetime(["2026-11-02T15:00Z"] * 3, utc=True),
                           "decision_day": [cal[0]] * 3, "engagement": [9999.0, 50.0, 70.0]})
    first = pd.DataFrame({"post_id": ["a", "b"], "engagement": [16.0, 3.0], "via": ["live", "live"],
                          "obs_utc": pd.to_datetime(["2026-11-02T23:00Z", "2026-11-05T23:00Z"], utc=True)})
    r, info = T.pit_posts(reddit, first, cal)
    e = r.set_index("post_id")["engagement"]
    assert len(r) == 3                                   # every post still counts for mentions / spread
    assert e["a"] == 16.0 and np.isnan(e["b"]) and np.isnan(e["c"])
    assert info["no_observation"] == 1 and info["observed_after_entry"] == 1


def test_archive_copies_only_in_sensitivity_and_live_wins(tmp_path):
    _write(tmp_path / "2026" / "11" / "02" / "reddit_posts_archive_20261102.csv",
           [{"id": "a", "created_at": "2026-11-02T15:00:00+00:00", "score": 3, "num_comments": 0},
            {"id": "z", "created_at": "2026-11-02T15:00:00+00:00", "score": 8, "num_comments": 0}])
    _write(tmp_path / "2026" / "11" / "02" / "reddit_posts_20261102_230000.csv",
           [{"id": "a", "created_at": "2026-11-02T15:00:00+00:00", "score": 40, "num_comments": 0}])
    f = T.first_seen_engagement(tmp_path).set_index("post_id")
    assert f.loc["a", "via"] == "live" and f.loc["a", "engagement"] == 40
    cal = pd.bdate_range("2026-11-02", periods=6)
    reddit = pd.DataFrame({"post_id": ["a", "z"], "ticker": ["X", "Y"], "engagement": [1e4, 1e4],
                           "created_at": pd.to_datetime(["2026-11-02T15:00Z"] * 2, utc=True),
                           "decision_day": [cal[0]] * 2})
    strict, _ = T.pit_posts(reddit, f.reset_index(), cal)
    loose, _ = T.pit_posts(reddit, f.reset_index(), cal, archive=True)
    assert np.isnan(strict.set_index("post_id").loc["z", "engagement"])
    assert loose.set_index("post_id").loc["z", "engagement"] == 8


def test_no_pit_data_blanks_engagement_features_instead_of_falling_back():
    feats = pd.DataFrame({"date": pd.to_datetime(["2026-03-02"] * 2), "ticker": ["A", "B"],
                          "crowd.top_post_5d": [9.0, 1.0], "crowd.new_subs_3d": [1.0, 0.0],
                          "nlp_meme.reddit_hype_5d": [0.4, 0.1]})
    out = T._swap_crowd(feats, {})
    assert out["crowd.top_post_5d"].isna().all() and out["nlp_meme.reddit_hype_5d"].isna().all()
    assert list(out["crowd.new_subs_3d"]) == [1.0, 0.0]


def test_size_excess_blanks_exits_inside_holdout():
    from src.i_pipeline import holdout
    idx = pd.bdate_range(end=holdout.start() + pd.offsets.BDay(10), periods=80)
    op = pd.DataFrame({"A": np.linspace(10, 20, len(idx))}, index=idx)
    bench = pd.Series(np.linspace(100, 110, len(idx)), index=idx)
    y = T.size_excess(op, bench)
    known = y["A"].dropna()
    assert len(known) > 0
    exits = [idx[idx.get_loc(d) + 21] for d in known.index]
    assert max(exits) < holdout.start()
    holdout.assert_research_safe(y, "test")   # nothing reaches the window


def _long(wide: dict) -> pd.DataFrame:
    parts = [w.stack().rename(k) for k, w in wide.items()]
    return pd.concat(parts, axis=1).rename_axis(["date", "ticker"]).reset_index()


def test_family_scores_and_grade_follow_preregistered_direction():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2025-01-01", periods=400)
    tickers = [f"T{i}" for i in range(60)]
    heat = pd.DataFrame(rng.normal(size=(len(dates), len(tickers))), index=dates, columns=tickers)
    noise = pd.DataFrame(rng.normal(size=heat.shape), index=dates, columns=tickers)
    y = -0.02 * heat + 0.05 * noise                       # hot names lag
    fams = {"heat": {"direction": -1, "members": {"crowd.top_post_5d": 1}},
            "other": {"direction": 0, "members": {"reddit.mentions_z20": 1}}}
    feats = _long({"crowd.top_post_5d": heat, "reddit.mentions_z20": noise})
    sc = T.family_scores(feats, fams)
    assert set(sc) == {"heat", "other", T.COMBINED}
    g = T.grade(sc, y, fams).set_index("score")
    assert g.loc["heat", "t"] < 0 and g.loc["heat", "verdict"] == "PASS"
    assert g.loc[T.COMBINED, "t"] > 0 and g.loc[T.COMBINED, "verdict"] == "PASS"
    assert g.loc["other", "verdict"] != "PASS" or abs(g.loc["other", "t"]) >= g.loc["other", "pass_bar"]


def test_preregistered_families_are_frozen():
    # a change here is a change to the pre-registration: date it in docs/TARGET_20D_PREREG.md first.
    assert T.HORIZON == 20 and T.LABEL == "y_excess_20d"
    assert {k: v["direction"] for k, v in T.FAMILIES.items()} == {
        "heat": -1, "attention": 0, "news_reaction": 1, "price_context": 1}
    assert T.FAMILIES["heat"]["style"] == "flag"
    assert {"crowd.new_subs_3d", "crowd.sub_breadth_3d"} <= set(T.FAMILIES["heat"]["members"])


def test_flag_marks_top_tenth_of_positive_values():
    w = pd.DataFrame([list(range(1, 31)) + [0.0, np.nan]], index=[pd.Timestamp("2026-01-05")])
    f = T._flag(w).iloc[0]
    assert f.iloc[29] == 1.0 and f.iloc[26] == 1.0 and f.iloc[25] == 0.0
    assert f.iloc[30] == 0.0 and np.isnan(f.iloc[31])


def test_run_end_to_end_on_synthetic_small_caps(monkeypatch, tmp_path):
    """The whole report runs (so the GitHub task doesn't die on a typo): fake small-cap data and posts."""
    from src.i_pipeline import smallcap_eval as SE
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2025-10-01", "2026-12-04")
    tickers = [f"S{i}" for i in range(40)]
    op = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.02, (len(dates), len(tickers))), axis=0)) * 20,
                      index=dates, columns=tickers)
    op["SPY"] = np.linspace(500, 600, len(dates)); op["IWM"] = np.linspace(200, 230, len(dates))
    rows = []
    for d in dates:
        for t in tickers:
            rows.append({"date": d, "ticker": t, "tradable": True, "crowd.top_post_5d": rng.normal(),
                         "crowd.new_subs_3d": float(rng.integers(0, 3)), "reddit.mentions_z20": rng.normal(),
                         "price.mom_12_1": rng.normal(), "price.ret_20d": rng.normal()})
    feats = pd.DataFrame(rows)
    monkeypatch.setattr(SE, "run", lambda **k: {"feats": feats, "open": op, "spy": op["SPY"], "iwm": op["IWM"],
                                                 "last_real": pd.Series({"S3": pd.Timestamp("2026-06-01")})})
    posts = pd.DataFrame({"post_id": ["p1", "p2"], "ticker": ["S1", "S2"], "subreddit": ["wsb", "stocks"],
                          "created_at": pd.to_datetime(["2026-03-02T15:00Z", "2026-03-03T15:00Z"], utc=True),
                          "decision_day": pd.to_datetime(["2026-03-02", "2026-03-03"]), "engagement": [900.0, 5.0],
                          "text_id": ["reddit:p1", "reddit:p2"], "meme_intensity": [0.5, 0.1], "meme_direction": [0.2, 0.0],
                          "sarcasm": [0, 0], "dd": [0, 1]})
    monkeypatch.setattr(T, "_reddit_frame", lambda f, d: posts)
    monkeypatch.setattr(T, "first_seen_engagement", lambda raw_dir=None: pd.DataFrame(
        {"post_id": ["p1", "p2"], "engagement": [12.0, 5.0], "via": ["live", "archive"],
         "obs_utc": pd.to_datetime(["2026-03-02T23:00Z", "2026-03-03T15:00Z"], utc=True)}))
    monkeypatch.setattr(T, "out_dir", tmp_path)
    res = T.run(save=True, verbose=False, fetch=False)
    assert "20-day crowd target" in res["report"]
    assert set(res["families"]["score"]) >= {"heat", "attention", "price_context", T.COMBINED}
    assert (tmp_path / "latest.md").exists()
    assert res["y"].loc[res["y"].index >= "2026-06-01", "S3"].isna().all()   # can't enter on/after its last real day
    assert res["y"].loc[res["y"].index < "2026-05-01", "S3"].notna().any()
    assert res["pit_info"]["engagement_known"] == 1      # p2's only copy is from the archive (no capture time)
