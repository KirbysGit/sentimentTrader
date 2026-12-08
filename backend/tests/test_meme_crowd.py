"""WSB slang reader, the meme judge, crowd spread features and the 1/2-day labels. Synthetic data only."""
import numpy as np
import pandas as pd

from src.i_pipeline import evaluate as E
from src.i_pipeline.labels import excess_labels
from src.i_pipeline.registry import SOURCES
from src.i_pipeline.sources import crowd as C
from src.l_nlp import judges as J
from src.l_nlp import slang


# ---- normalizer + lexicon --------------------------------------------------------------------------

def test_normalizer_reads_broken_english_and_emoji():
    t = slang.normalize("GME 🚀🚀 to the MOOOOON, ur tendiez r printin, guhhh")
    assert "rocket rocket" in t and "moon" in t and "tendies" in t and "your" in t and "printing" in t
    assert "guh" in t.split() or "guhh" in t.split()
    assert slang.normalize("$APE and $MOON calls").split()[:3] == ["tickertoken", "and", "tickertoken"]


def test_meme_intensity_is_not_the_same_as_bs():
    wall = slang.score("🚀🚀🚀 APES STRONG 💎🙌 TO THE MOON")
    dd = slang.score("DD: short interest 35% of float, days to cover 6, catalyst is earnings. Positions: 10 calls 🚀")
    plain = slang.score("Q3 revenue grew 12% yoy, guidance raised. Valuation at 22x P/E looks fair.")
    assert wall["meme_intensity"] > 0.9 and wall["meme_direction"] == 1.0
    assert dd["dd"] == 1.0 and dd["meme_intensity"] > 0.3        # DD written in crowd language is both
    assert plain["meme_intensity"] == 0.0 and np.isnan(plain["meme_direction"])   # "22x P/E" isn't a meme


def test_plain_investor_words_lean_but_are_not_memes():
    s = slang.score("I think the stock is undervalued and bullish, holding for the long run, good money")
    assert s["meme_intensity"] == 0.0 and s["meme_direction"] == 1.0


def test_direction_and_sarcasm():
    bear = slang.score("bought puts, guhhh, bagholder life, my wife's boyfriend laughed")
    assert bear["meme_direction"] == -1.0
    sarc = slang.score("NVDA calls can't go tits up, literally free money /s")
    assert sarc["sarcasm"] == 1.0 and 0 < sarc["meme_direction"] <= 0.5     # sarcasm halves the lean


def test_meme_judge_is_a_registered_cheap_input():
    j = J.get("meme")
    assert not j.heavy and j.model == slang.LEXICON_VERSION
    s = j.score(["🚀🚀 moon", "revenue grew"])
    assert s.shape == (2, 2) and s[0, 1] > 0.5 and s[1, 1] == 0.0
    assert "nlp_meme" in SOURCES and "meme" in J.default_judges()
    assert "crowd" in SOURCES


# ---- crowd spread features -------------------------------------------------------------------------

def _posts(dates):
    rows = []
    # AAA: quiet on r/stocks, then a WSB meme burst that spreads to r/investing on the last 3 days.
    for d in dates[:20]:
        rows.append(("AAA", d, "stocks", 5.0, 0.0, np.nan, 0.0, 1.0))
    for d in dates[20:23]:
        for k in range(4):
            rows.append(("AAA", d, "wallstreetbets", 500.0, 0.95, 1.0, 0.0, 0.0))
        rows.append(("AAA", d, "investing", 50.0, 0.3, 1.0, 1.0, 0.0))
    # BBB: steady, plain talk.
    for d in dates[:23]:
        rows.append(("BBB", d, "stocks", 5.0, 0.0, np.nan, 0.0, 1.0))
    df = pd.DataFrame(rows, columns=["ticker", "decision_day", "subreddit", "engagement", "meme_intensity",
                                     "meme_direction", "sarcasm", "dd"])
    df["text_id"] = [f"reddit:{i}" for i in range(len(df))]
    return df


def test_crowd_features_see_acceleration_spread_and_memes():
    dates = pd.bdate_range("2026-03-02", periods=25)
    w = C.crowd_features(_posts(dates), dates, ["AAA", "BBB", "CCC"])
    d = dates[22]
    assert w["posts_accel"].loc[d, "AAA"] > 0.8 and abs(w["posts_accel"].loc[d, "BBB"]) < 0.1
    assert w["new_subs_3d"].loc[d, "AAA"] == 2 and w["new_subs_3d"].loc[d, "BBB"] == 0
    assert w["sub_breadth_3d"].loc[d, "AAA"] == 2 and w["sub_breadth_3d"].loc[dates[20], "AAA"] == 3
    assert w["meme_x_accel"].loc[d, "AAA"] > 0.4 and w["meme_x_accel"].loc[d, "BBB"] == 0.0
    assert w["viral_meme_5d"].loc[d, "AAA"] > w["viral_meme_5d"].loc[d, "BBB"]
    assert w["sarcasm_share_5d"].loc[d, "AAA"] > 0 and w["dd_share_5d"].loc[d, "BBB"] == 1.0
    # CCC is never mentioned: counts are 0 on covered days, averages stay missing (no opinion != neutral).
    assert w["sub_breadth_3d"].loc[d, "CCC"] == 0 and np.isnan(w["meme_x_accel"].loc[d, "CCC"])


def test_crowd_features_never_use_later_posts():
    dates = pd.bdate_range("2026-03-02", periods=25)
    p = _posts(dates)
    full = C.crowd_features(p, dates, ["AAA", "BBB"])
    cut = C.crowd_features(p[p["decision_day"] <= dates[21]], dates, ["AAA", "BBB"])
    for f, w in full.items():
        a, b = w.loc[:dates[21]], cut[f].loc[:dates[21]]
        pd.testing.assert_frame_equal(a, b, check_names=False, obj=f)


def test_slang_cache_rescoring_follows_lexicon_version(tmp_path, monkeypatch):
    from src.l_nlp import texts
    monkeypatch.setattr(texts, "nlp_dir", tmp_path)
    posts = pd.DataFrame({"text_id": ["reddit:1", "reddit:2"], "text": ["🚀🚀 moon", "revenue grew"]})
    s = C.post_slang(posts)
    assert (tmp_path / "slang_posts.csv.gz").exists() and s.loc["reddit:1", "meme_intensity"] > 0.5
    monkeypatch.setattr(slang, "LEXICON_VERSION", "slang-test")
    called = []
    real = slang.score_many
    monkeypatch.setattr(slang, "score_many", lambda t: called.append(len(t)) or real(t))
    C.post_slang(posts)
    assert called == [2]


# ---- short horizons ----------------------------------------------------------------------------------

def test_one_day_label_and_horizon_aware_eval():
    dates = pd.bdate_range("2025-01-01", periods=320)
    rng = np.random.default_rng(0)
    tick = [f"T{i}" for i in range(20)]
    op = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.01, (len(dates), 20)), axis=0)), index=dates, columns=tick)
    spy = pd.Series(1.0, index=dates)
    y1 = excess_labels(op, spy, 1)
    assert np.isclose(y1.iloc[0, 0], op.iloc[2, 0] / op.iloc[1, 0] - 1)
    # a feature that knows the next-day move: strong at horizon 1.
    x = y1 + rng.normal(0, 0.002, y1.shape)
    feats = pd.DataFrame({"date": np.repeat(dates, 20), "ticker": tick * len(dates),
                          "price.ret_1d": x.to_numpy().ravel(), "y_excess_1d": y1.to_numpy().ravel(),
                          "y_excess_5d": excess_labels(op, spy, 5).to_numpy().ravel()})
    res = E.walk_forward_eval(feats, features=["price.ret_1d"], first_test="2025-04-01", verbose=False,
                              label="y_excess_1d", horizon=1, n_tested=30)
    s = res.status_now.iloc[0]
    assert s["label"] == "y_excess_1d" and s["n_tested"] == 30 and s["oos_ic_all"] > 0.5
    assert s["pass_bar"] == round(E.pass_bar(30), 2)


def test_short_label_inside_holdout_is_refused():
    import pytest
    from src.i_pipeline import holdout
    dates = pd.bdate_range("2026-10-01", "2026-12-31")
    tick = [f"T{i}" for i in range(12)]
    n = len(dates) * len(tick)
    rng = np.random.default_rng(0)
    feats = pd.DataFrame({"date": np.repeat(dates, len(tick)), "ticker": tick * len(dates),
                          "price.ret_1d": rng.normal(size=n), "y_excess_1d": rng.normal(size=n),
                          "y_excess_5d": np.nan})
    with pytest.raises(holdout.HoldoutViolation):
        E.walk_forward_eval(feats, features=["price.ret_1d"], verbose=False, label="y_excess_1d", horizon=1)
