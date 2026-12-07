"""NLP bake-off: several free text models ("judges") read the same Reddit posts and news headlines.

Each judge gives every text a `tone` (-1 bearish .. +1 bullish) and/or a `hype` (0 substance .. 1 pure
hype/meme). Scores are cached per judge (data/nlp/scores_<judge>.csv.gz), turned into per-stock daily
inputs by src/i_pipeline/sources/nlp.py (one input source per judge), and from there the evaluator and the
signal ledger score each judge against the 5-day return vs SPY like every other input. A judge is not
judged on whether it "sounds right", only on whether its numbers predict what the crowd does next.

    texts.py   which texts exist (Reddit posts + the tickers they mention, Alpaca headlines)
    judges.py  the models: vader, hype_rules, finbert, zeroshot, llm (small local LLM), llm_api (optional)
    store.py   score cache + the nightly scoring step with a time budget (newest texts first)
"""
