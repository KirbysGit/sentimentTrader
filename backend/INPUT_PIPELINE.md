# Input pipeline (stage i)

Goal: take in as many free inputs as we like **without fooling ourselves**. Every input goes through
the same four steps, and only inputs that keep proving themselves out of sample get a vote.

```
collect (sources/*)  ->  feature store (date x ticker, one column per input, tagged by source)
                     ->  label: 5-day return after the next open, minus SPY
                     ->  score each input alone, month by month, out of sample  (PASS / PARKED / NEW)
                     ->  combine only PASS inputs, weighted by how well they've been doing lately
                     ->  weekly walk-forward backtest vs dumb baselines
```

## Run it (from `rtsa/backend`)

| command | what it does |
|---|---|
| `python scripts/pipeline/run_input_pipeline.py fetch` | downloads free data into `data/market/` (yfinance prices for the universe, FRED macro, earnings dates, today's options snapshot, a point-in-time copy of today's reddit rows) |
| `python scripts/pipeline/run_input_pipeline.py research` | rebuilds the feature store, scores every input, backtests, writes `data/pipeline/backtest/report_YYYYMMDD.md` |
| `python scripts/pipeline/run_input_pipeline.py daily` | evening job: fetch + build + (monthly) re-check of every input + today's ranked list in `data/pipeline/signals/` |
| `python scripts/pipeline/run_input_pipeline.py news-backfill --start 2020-01-01` | one-off download of Alpaca news history (needs the free paper keys in `.env`; a few hours, resumable) |
| `python scripts/quality/audit_reddit_data.py` | data-quality audit of the PRAW collection |
| `python scripts/quality/backfill_reddit_archive.py --find-gaps` / `--gaps-only --process` | fill old Reddit holes from the free Arctic Shift archive |

The 6 PM orchestrator now runs this every evening after collection, together with the option/earnings
snapshots, the signal ledger, paper trading and the evening report: see [EVENING.md](EVENING.md).

## Design rules

* **Point-in-time universe** (`src/i_pipeline/membership.py`): on each date, only the stocks that were in the
  S&P 500 *on that date* (free history from github.com/fja05680/sp500). A hand-picked 2026 list is full of
  names we already know won (NVDA, PLTR, MSTR), which made anything leaning toward past winners look good.
  The report prints how many member-days have no Yahoo prices (acquired/delisted companies), the bias that
  is left. `RTSA_UNIVERSE=legacy` switches back to the old fixed list (`universe.py`) for comparison.
* **Timing contract**: a value on row (D, ticker) must be public by D's evening run. The trade enters at
  the next open. Reddit UTC dates map to the next trading day; FRED is lagged a day; an earnings report
  counts only once its timestamp is before 6 PM New York time on D.
* **Missing is not zero.** Days the Reddit collector didn't run are NaN, not "nobody talked about it".
  Tickers whose symbol is a common word (TGT, MA, C, NOW ...) get NaN reddit features.
* **Per-input scoring** (`evaluate.py`): daily cross-sectional rank IC (does a higher value line up with
  a better 5-day excess return across the universe?). The sign is learned on the past only; the input
  is judged on months it never saw. t-stats use non-overlapping 5-day blocks so overlapping labels don't
  inflate them. PASS needs t >= the multiple-testing bar over the last 12 OOS months and a positive OOS
  record overall. The bar rises with the number of inputs tested (`pass_bar`: 2.0 for one input, ~2.8 for
  the ~37 tested today, ~3.1 for 100), because the more ideas we try, the more pass by luck.
  `RTSA_PASS_BAR=fixed` restores the old flat t >= 2.
* **Parked, not deleted.** Every input is re-scored every month; a parked input comes back when it
  starts working, and a passing one fades out when it stops.
* **Combine** (`combine.py`): IC-weighted sum of cross-sectional z-scores of PASS inputs, dropping
  near-duplicates (rank corr > 0.7, e.g. `ret_5d` vs `rel_ret_5d`). When nothing passes, the strategy
  sits in SPY instead of trading noise.

## News (Alpaca, free)

`src/i_pipeline/news.py` + `sources/news.py`. Every headline is labeled with what the market actually did:
the stock's excess return vs SPY on the first close after the headline. A ridge regression on headline words,
the stock (entity) and the outlet learns which kinds of news move prices, re-fit monthly on the past 24 months
only. Its weights are written to `data/pipeline/news_term_weights.csv` (positive = tends to beat SPY that day).
Features: news count and abnormal count, expected reaction, realized reaction, and the 5-day *surprise*
(realized minus expected: over/under-reaction). The evaluator decides out of sample whether any of it
predicts the next 5 days. Keys: `ALPACA_PAPER_API_KEY` and `ALPACA_PAPER_SECRET_KEY` in the repo `.env`;
without them the news step is skipped and nothing else changes.

## Stock graph (src/m_graph, input `graph`)

Neighbors' returns, catch-up, attention and the biggest neighbor's move, on four layers: GICS sub-industry,
recent co-movers (refit monthly on the 126 days before the month), 10-K supply-chain links and shared directors /
officers (SEC Forms 3/4/5). Edges carry the date they became public; the inputs use the graph known before each
month. Re-test: `python scripts/eval/graph_eval.py [--fetch --budget-min 150]` -> `data/pipeline/graph/latest.md`.

## Reddit collection

* Each run reads back to the last post it saw (up to 30 days), so a missed evening is picked up by the next one.
  Reddit listings stop at ~1000 posts; if a busy subreddit had more than that during a gap, the hole goes to
  `data/reddit_gaps.csv` and the window's top posts are pulled as a partial fill. Older holes:
  `scripts/quality/backfill_reddit_archive.py` (free Arctic Shift archive).
* Every (post, ticker) is kept in `post_tickers_all.csv`, and days in `reddit_daily_all.csv` are recomputed from
  it. Before, a run that saw only the last hour of a day replaced that day's rows.
* `src/utils/ticker_resolver.py` is the last gate on tickers: cashtags always count; acronyms (IMO, DCF, EPS, DD,
  AI ...) need a cashtag; symbols that are everyday words (COST, CAT, NOW, GOLD ...) need a cashtag, a distinctive
  company name or stock words next to them; company names that are ordinary words ("target", "aware", "nasdaq")
  never count alone.

## Adding a new source

1. Create `src/i_pipeline/sources/<name>.py` with a `Source` subclass: `name`, `kind` tag, a `features`
   dict (name -> one-line description) and `build(ctx)` returning `date, ticker, <name>.<feature>...`.
2. Decorate it with `@register` and import it in `sources/__init__.py`.
3. If it needs downloading, add a function to `fetch.py` and list it in `fetch_all()`.

That's it: the store, per-input scoring, the monthly re-check, the combiner and the backtest all pick
it up. Set `min_history_months` so it isn't judged before it has enough data (options = 4).

## Files written (all git-ignored)

* `data/market/` raw free data. `data/pipeline/features.csv.gz` the feature store.
* `data/pipeline/feature_catalog.csv` every input with its source, kind and description.
* `data/pipeline/input_status.csv` current PASS/PARKED/NEW per input; `input_status_history.csv` every month.
* `data/pipeline/backtest/` summaries, weekly picks, recipes, markdown report.

## Locked holdout (src/i_pipeline/holdout.py)

With 30+ inputs and only months of Reddit/options history, some inputs will look good by luck, and every
backtest so far has been seen by whoever tuned the rules. So the 26 weeks from **2026-12-07 to 2027-06-07** are
locked: research, backtests and IC checks refuse any label in that window (`HoldoutViolation`), and
`research` works on a clipped store (window dropped, plus the last 6 days before it whose 5-day label reaches
into it). The evening job still uses every day, since it has to make tonight's picks; that is the procedure
running, not research, so don't change rules because of what the live ledger shows during the window.

* `data/holdout/lock.json` records the window and a fingerprint of the procedure (pass bar, windows, max
  correlation, top N, list of inputs). Moving the window raises; changing the procedure is allowed but is
  logged in `data/holdout/changes.csv` and printed in the final test.
* From 2027-06-17: `python scripts/pipeline/run_input_pipeline.py holdout-final` scores the procedure on the
  window once (`data/holdout/final_report.md`). A second run needs `--force` and is marked as a re-run.
* `python scripts/pipeline/run_input_pipeline.py holdout` shows the lock and any changes.
