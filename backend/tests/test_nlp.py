"""NLP bake-off: judge maths, the score cache (never re-scores, respects its time budget), and the per-judge
input source (timing, missing vs zero, the tone-vs-reaction feature). Synthetic data only, no model downloads."""
import numpy as np
import pandas as pd
import pytest

from src import evening
from src.i_pipeline.registry import SOURCES, BuildContext
from src.i_pipeline.sources import nlp as S
from src.l_nlp import judges as J
from src.l_nlp import store, texts


# ---- judges ----------------------------------------------------------------------------------------

def test_probs_to_scores():
    P = np.array([[1, 0, 0, 0, 0],     # hype bullish
                  [0, 0, 0, 1, 0],     # substantive bearish
                  [0, 0, 0, 0, 1],     # neutral: no hype opinion
                  [.25, .25, .25, .25, 0]])
    s = J.probs_to_scores(P)
    assert s[0].tolist() == [1.0, 1.0]
    assert s[1].tolist() == [-1.0, 0.0]
    assert s[2, 0] == 0.0 and np.isnan(s[2, 1])
    assert s[3].tolist() == [0.0, 0.5]


def test_hype_rules_tell_meme_from_analysis():
    meme = "GME TO THE MOON 🚀🚀🚀 diamond hands apes, YOLO'd my savings, short squeeze friday!!!"
    dd = "Q3 revenue grew 14% yoy to $2.1B, guidance raised, free cash flow margin 22%, valuation at 18x P/E."
    assert J.hype_rule_score(meme) > 0.8
    assert J.hype_rule_score(dd) < 0.2
    assert np.isnan(J.hype_rule_score("hello there"))


def test_every_judge_is_a_registered_input():
    for name in J.JUDGES:
        assert f"nlp_{name}" in SOURCES
    assert "news_reaction_vs_tone_5d" in SOURCES["nlp_vader"].features
    assert "reddit_hype_5d" not in SOURCES["nlp_vader"].features
    assert set(SOURCES["nlp_hype_rules"].features) == set(S.HYPE_FEATURES)


# ---- score cache -----------------------------------------------------------------------------------

class CountingJudge(J.Judge):
    name = "counting"
    model = "count-v1"
    batch_size = 2

    def __init__(self):
        self.seen = []

    def score(self, ts):
        self.seen += list(ts)
        return np.column_stack([np.ones(len(ts)), np.zeros(len(ts))])


def _texts(n):
    return pd.DataFrame({"text_id": [f"reddit:{i}" for i in range(n)], "kind": "reddit",
                         "created_at": pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")[::-1],
                         "text": [f"post {i}" for i in range(n)]})


def test_cache_never_rescores_and_model_swap_is_kept_aside(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "nlp_dir", tmp_path)
    j = CountingJudge()
    r = store.score_judge(j, _texts(5), budget_s=60, verbose=False)
    assert r["scored"] == 5 and len(j.seen) == 5
    r = store.score_judge(j, _texts(7), budget_s=60, verbose=False)
    assert r["scored"] == 2 and j.seen[-2:] == ["post 5", "post 6"]
    j2 = CountingJudge()
    j2.model = "count-v2"
    r = store.score_judge(j2, _texts(7), budget_s=60, verbose=False)
    assert r["scored"] == 7                      # new model reads everything again ...
    assert (tmp_path / "scores_counting__count-v1.csv.gz").exists()   # ... and the old scores are kept


def test_budget_stops_and_newest_go_first(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "nlp_dir", tmp_path)
    j = CountingJudge()
    r = store.score_judge(j, _texts(10), budget_s=0, verbose=False)
    assert r["scored"] == 0 and r["left"] == 10
    r = store.score_judge(j, _texts(10), budget_s=60, max_texts=4, verbose=False)
    assert j.seen == ["post 0", "post 1", "post 2", "post 3"]


def test_a_broken_judge_does_not_stop_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "nlp_dir", tmp_path)

    class Broken(J.Judge):
        name, model, heavy = "broken", "x", True

        def score(self, ts):
            raise OSError("model download blocked")

    monkeypatch.setitem(J.JUDGES, "broken", Broken)
    monkeypatch.setitem(J.JUDGES, "counting", CountingJudge)
    monkeypatch.setattr(store, "all_texts", lambda universe=None: _texts(3))
    monkeypatch.setattr(store, "_universe", lambda: [])
    monkeypatch.setattr("src.l_nlp.texts.load_posts", lambda: pd.DataFrame(columns=["post_id"]))
    res = store.run(judges=["broken", "counting"], budget_min=1, verbose=False)
    assert "error" in res["broken"] and res["counting"]["scored"] == 3
    assert "broken FAILED" in store.summary(res)


# ---- the input source ------------------------------------------------------------------------------

def _ctx(n_days=60, tickers=("AAA", "BBB", "CCC")):
    dates = pd.bdate_range("2026-03-02", periods=n_days)
    tickers = list(tickers)
    close = pd.DataFrame(100.0, index=dates, columns=tickers)
    close.loc[dates[20]:, "AAA"] = 103.0           # AAA +3% on day 20 (news day), SPY flat
    ctx = BuildContext(dates=dates, tickers=tickers, open=close, high=close, low=close, close=close,
                       volume=close * 0 + 1e6)
    ctx.extras["benchmark_close"] = pd.Series(100.0, index=dates)
    return ctx


def _shared(ctx):
    d = ctx.dates
    ny = "America/New_York"
    reddit = pd.DataFrame({
        "text_id": ["reddit:p1", "reddit:p2", "reddit:p3"], "post_id": ["p1", "p2", "p3"],
        # p1 at 10 AM on day 10 counts that evening; p2 at 7 PM on day 10 counts for day 11.
        "created_at": [pd.Timestamp(d[10]).tz_localize(ny) + pd.Timedelta(hours=10),
                       pd.Timestamp(d[10]).tz_localize(ny) + pd.Timedelta(hours=19),
                       pd.Timestamp(d[30]).tz_localize(ny) + pd.Timedelta(hours=10)],
        "subreddit": "wallstreetbets", "engagement": [10.0, 10.0, 10.0], "text": ["a", "b", "c"],
        "ticker": ["AAA", "BBB", "AAA"]})
    from src.i_pipeline import news as N
    reddit["decision_day"] = N.assign_days(reddit["created_at"].dt.tz_convert("UTC"), d)["decision_day"].values
    heads = pd.DataFrame({"id": ["n1"], "text_id": ["news:n1"], "symbols": ["AAA"], "text": ["AAA beats"],
                          "headline": ["AAA beats"], "summary": [""], "source": ["x"],
                          "created_at": [(pd.Timestamp(d[20]).tz_localize(ny) + pd.Timedelta(hours=9)).tz_convert("UTC")]})
    ex = N.explode_symbols(heads, ctx.tickers)
    ex = N.attach_reactions(ex, ctx.close, ctx.extras["benchmark_close"])
    return {"reddit": reddit, "news": ex}


def test_judge_features_timing_and_missing(monkeypatch):
    ctx = _ctx()
    sh = _shared(ctx)
    scores = pd.DataFrame({"text_id": ["reddit:p1", "reddit:p2", "news:n1"], "tone": [0.8, -0.6, 1.0],
                           "hype": [0.9, 0.1, 0.0]})
    w = S.build_judge_features(ctx, "t", ("tone", "hype"), scores, sh)
    d = ctx.dates
    tone = w["reddit_tone_5d"]
    assert tone.loc[d[10], "AAA"] == pytest.approx(0.8)
    assert np.isnan(tone.loc[d[10], "BBB"])               # posted after 6 PM: not known on day 10
    assert tone.loc[d[11], "BBB"] == pytest.approx(-0.6)
    assert np.isnan(tone.loc[d[9], "AAA"])                 # before the judge read anything: missing
    assert tone.loc[d[14], "AAA"] == pytest.approx(0.8)    # still inside the 5-day window
    assert np.isnan(tone.loc[d[15], "AAA"])                # window passed, nothing new: missing, not 0
    assert w["reddit_hype_5d"].loc[d[10], "AAA"] == pytest.approx(0.9)
    # p3 was never scored by this judge, so day 30 has no tone for AAA
    assert np.isnan(tone.loc[d[30], "AAA"])
    # headline on day 20: +3% vs SPY, words implied +1% -> crowd reacted 2% better than the text.
    gap = w["news_reaction_vs_tone_5d"]
    assert gap.loc[d[20], "AAA"] == pytest.approx(0.02, abs=1e-9)
    assert gap.loc[d[24], "AAA"] == pytest.approx(0.02, abs=1e-9)
    assert gap.loc[d[25], "AAA"] == pytest.approx(0.0, abs=1e-9)
    assert w["news_tone_5d"].loc[d[20], "AAA"] == pytest.approx(1.0)
    assert "crowd_minus_news_tone" in w


def test_source_emits_every_declared_feature(tmp_path, monkeypatch):
    ctx = _ctx()
    monkeypatch.setattr(store, "nlp_dir", tmp_path)
    store.save_scores("vader", pd.DataFrame({"text_id": ["reddit:p1"], "kind": "reddit",
                                             "created_at": pd.Timestamp("2026-03-16", tz="UTC"), "tone": [0.5],
                                             "hype": [np.nan], "model": "vaderSentiment", "scored_at": "x"}))
    ctx.extras["nlp_shared"] = _shared(ctx)
    src = SOURCES["nlp_vader"]()
    assert src.available(ctx)
    out = src.build(ctx)
    assert set(c for c in out.columns if c not in ("date", "ticker")) == {f"nlp_vader.{k}" for k in S.TONE_FEATURES}


def test_evening_runs_nlp_step_before_model(monkeypatch):
    calls = []
    monkeypatch.setattr("src.l_nlp.store.run", lambda **k: calls.append("nlp") or {})
    res = evening.run_evening(snapshots=False, model=False, ledger=False, paper=False, shadow=False, report=False,
                              nlp=True)
    assert calls == ["nlp"] and res["nlp"].startswith("ok")
    monkeypatch.setattr("src.l_nlp.store.run", lambda **k: (_ for _ in ()).throw(RuntimeError("hf down")))
    res = evening.run_evening(snapshots=False, model=False, ledger=False, paper=False, shadow=False, report=False,
                              nlp=True)
    assert res["nlp"].startswith("FAILED")


def test_failed_requests_stay_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "nlp_dir", tmp_path)

    class Flaky(CountingJudge):
        name = "flaky"

        def score(self, ts):
            out = super().score(ts)
            self.last_failed = np.array(["1" in t for t in ts])   # "post 1" fails (quota / timeout)
            return out

    j = Flaky()
    r = store.score_judge(j, _texts(3), budget_s=60, verbose=False)
    assert r["scored"] == 2 and r["failed"] == 1
    assert "reddit:1" not in set(store.load_scores("flaky")["text_id"])
    j.score = CountingJudge.score.__get__(j)                         # API back: the failed text is retried
    j.last_failed = None
    r = store.score_judge(j, _texts(3), budget_s=60, verbose=False)
    assert r["scored"] == 1 and j.seen[-1] == "post 1"


def test_model_override_is_the_cache_identity(monkeypatch):
    monkeypatch.setenv("RTSA_NLP_LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
    monkeypatch.setenv("RTSA_NLP_ZS_MODEL", "some/bigger-nli")
    assert J.get("llm").model == "Qwen/Qwen2.5-1.5B-Instruct"
    assert J.get("zeroshot").model == "some/bigger-nli"
    monkeypatch.delenv("RTSA_NLP_LLM_MODEL")
    assert J.get("llm").model == "Qwen/Qwen2.5-0.5B-Instruct"


def test_unscored_stock_has_no_attention_interaction():
    ctx = _ctx()
    sh = _shared(ctx)
    # pad attention history so the z-score exists on day 30, where AAA's post (p3) was never scored.
    extra = pd.DataFrame({"text_id": [f"reddit:x{i}" for i in range(30)], "post_id": [f"x{i}" for i in range(30)],
                          "decision_day": list(ctx.dates[:30]), "ticker": ["AAA", "BBB"] * 15, "engagement": 1.0})
    sh["reddit"] = pd.concat([sh["reddit"], extra], ignore_index=True)
    scores = pd.DataFrame({"text_id": ["reddit:p1"], "tone": [0.8], "hype": [0.9]})
    w = S.build_judge_features(ctx, "t", ("tone", "hype"), scores, sh)
    assert np.isnan(w["reddit_tone_5d"].loc[ctx.dates[30], "AAA"])
    assert np.isnan(w["reddit_tone_x_attention"].loc[ctx.dates[30], "AAA"])


def test_evening_fetches_news_before_judging(monkeypatch):
    calls = []
    monkeypatch.setattr("src.i_pipeline.fetch.fetch_alpaca_news", lambda: calls.append("fetch"))
    monkeypatch.setattr("src.l_nlp.store.run", lambda **k: calls.append("nlp") or {})
    evening.run_evening(snapshots=False, model=False, ledger=False, paper=False, shadow=False, report=False, nlp=True)
    assert calls == ["fetch", "nlp"]
    calls.clear()
    monkeypatch.setattr("src.i_pipeline.fetch.fetch_alpaca_news", lambda: (_ for _ in ()).throw(RuntimeError("alpaca down")))
    res = evening.run_evening(snapshots=False, model=False, ledger=False, paper=False, shadow=False, report=False, nlp=True)
    assert calls == ["nlp"] and res["nlp"].startswith("ok")


def test_benched_judges_leave_the_store(tmp_path, monkeypatch):
    monkeypatch.delenv("RTSA_NLP_JUDGES", raising=False)
    monkeypatch.setattr(store, "nlp_dir", tmp_path)
    for j in ("llm", "vader"):
        store.save_scores(j, pd.DataFrame({"text_id": ["reddit:p1"], "kind": "reddit", "created_at": pd.Timestamp("2026-03-16", tz="UTC"),
                                           "tone": [0.5], "hype": [0.5], "model": "m", "scored_at": "x"}))
    ctx = _ctx()
    assert "llm" not in J.default_judges() and "zeroshot" not in J.default_judges()
    assert not SOURCES["nlp_llm"]().available(ctx) and SOURCES["nlp_vader"]().available(ctx)
    monkeypatch.setenv("RTSA_NLP_JUDGES", "vader,llm")
    assert SOURCES["nlp_llm"]().available(ctx)


def test_bakeoff_builds_explicitly_chosen_benched_judges(monkeypatch):
    from src.l_nlp import bakeoff
    seen = {}

    def fake_build(only, **k):
        seen["avail"] = {n: n.replace("nlp_", "") in J.default_judges() for n in only if n.startswith("nlp_")}
        raise RuntimeError("stop")

    monkeypatch.delenv("RTSA_NLP_JUDGES", raising=False)
    monkeypatch.setattr(bakeoff, "load_scores", lambda j: pd.DataFrame({"text_id": ["x"]}))
    monkeypatch.setattr("src.i_pipeline.build.build_features", fake_build)
    with pytest.raises(RuntimeError):
        bakeoff.run(judges=["llm"], save=False, verbose=False)
    assert seen["avail"] == {"nlp_llm": True}
    import os
    assert "RTSA_NLP_JUDGES" not in os.environ


# ---- WSB-trained judges (wsb, conviction) -----------------------------------------------------------------

def test_wsb_tone_reads_bullish_bearish_labels():
    from src.l_nlp.judges import _tone_from_labels
    rows = [[{"label": "BULLISH", "score": 0.7}, {"label": "BEARISH", "score": 0.1}, {"label": "NEUTRAL", "score": 0.2}],
            [{"label": "negative", "score": 0.9}, {"label": "positive", "score": 0.05}, {"label": "neutral", "score": 0.05}]]
    assert _tone_from_labels(rows) == pytest.approx([0.6, -0.85])
    assert "wsb" in J.default_judges() and "conviction" not in J.default_judges()   # conviction benched 2026-12-09
    assert "conviction" in J.JUDGES                                                    # ... but its code stays


def _fake_labels(n=300, seed=0):
    rng = np.random.default_rng(seed)
    intent = rng.choice(["Yes", "Maybe", "No", "Unknown", "Informative"], n)
    support = rng.choice(["Yes", "No", "Unknown", "Informative"], n)
    return pd.DataFrame({"id": range(n), "body": [f"comment {i}" for i in range(n)], "Intent": intent, "Support": support})


def test_conviction_prepare_and_heads_learn_planted_directions():
    from src.l_nlp import conviction as C
    df = C.prepare(_fake_labels())
    assert set(df["support"]) <= {"yes", "no", "other"} and set(df["intent"]) <= {0, 1}
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (len(df), 8))
    X[:, 0] += 2.5 * df["intent"].to_numpy()                    # dimension 0 carries intent
    X[:, 1] += 2.5 * (df["support"] == "yes") - 2.5 * (df["support"] == "no")   # dimension 1 carries support
    h = C.fit_heads(X, df)
    sc, p_int = C.apply_heads(X, h)
    assert np.corrcoef(p_int, df["intent"])[0, 1] > 0.5
    sup = df["support"].map({"yes": 1, "no": -1, "other": 0}).to_numpy()
    assert np.corrcoef(sc[:, 0], sup)[0, 1] > 0.5
    hype_yes_no_intent = sc[(df["support"] == "yes") & (df["intent"] == 0), 1].mean()
    hype_no = sc[df["support"] == "no", 1].mean()
    assert hype_yes_no_intent > hype_no


def test_conviction_prepare_reads_single_letter_labels():
    from src.l_nlp import conviction as C
    df = C.prepare(pd.DataFrame({"body": list("abcdef"), "intent": ["y", "m", "i", "u", "n", "Y"],
                                 "support": ["y", "n", "i", "u", "n", "y"]}))
    assert df["intent"].tolist() == [1, 1, 0, 0, 0, 1]
    assert df["support"].tolist() == ["yes", "no", "other", "other", "no", "yes"]


def test_conviction_prepare_rejects_unknown_columns():
    from src.l_nlp import conviction as C
    with pytest.raises(ValueError):
        C.prepare(pd.DataFrame({"a": [1], "b": [2]}))


def test_conviction_judge_trains_once_and_scores(tmp_path, monkeypatch):
    from src.l_nlp import conviction as C

    class FakeEmb:
        def encode(self, texts, batch_size=64):
            return np.array([[float(len(t) % 7), float("buy" in t), 1.0] for t in texts])
    monkeypatch.setattr(C, "Embedder", FakeEmb)
    monkeypatch.setattr(C, "heads_path", tmp_path / "heads.npz")
    monkeypatch.setattr(C, "models_dir", tmp_path)
    monkeypatch.setattr(C, "download_dataset", lambda session=None: _fake_labels(200))
    j = J.get("conviction")
    out = j.score(["I bought more and I'm holding", "to the moon", "puts on this"])
    assert out.shape == (3, 2) and np.isfinite(out).all()
    assert (tmp_path / "heads.npz").exists() and C.load_heads() is not None
    monkeypatch.setattr(C, "download_dataset", lambda session=None: (_ for _ in ()).throw(AssertionError("retrained")))
    J.get("conviction").score(["again"])      # loads the saved heads, no second download
