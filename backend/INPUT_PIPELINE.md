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
| `python scripts/quality/audit_reddit_data.py` | data-quality audit of the PRAW collection |

The daily Reddit collector (`src/orchestrator.py`) and paper trading are untouched. To run this every
evening, schedule `run_input_pipeline.py daily` right after the orchestrator (same Task Scheduler job,
second action), or call `src.i_pipeline.run.daily()` at the end of `orchestrator.main()`.

## Design rules

* **Fixed universe** (`src/i_pipeline/universe.py`, ~110 liquid stocks + sector ETFs). Tickers don't enter
  the data because Reddit happened to mention them, which was a selection bias in the old setup.
* **Timing contract**: a value on row (D, ticker) must be public by D's evening run. The trade enters at
  the next open. Reddit UTC dates map to the next trading day; FRED is lagged a day; an earnings report
  counts only once its timestamp is before 6 PM New York time on D.
* **Missing is not zero.** Days the Reddit collector didn't run are NaN, not "nobody talked about it".
  Tickers whose symbol is a common word (TGT, MA, C, NOW ...) get NaN reddit features.
* **Per-input scoring** (`evaluate.py`): daily cross-sectional rank IC (does a higher value line up with
  a better 5-day excess return across the universe?). The sign is learned on the past only; the input
  is judged on months it never saw. t-stats use non-overlapping 5-day blocks so overlapping labels don't
  inflate them. PASS needs t >= 2 over the last 12 OOS months and a positive OOS record overall,
  because ~30 inputs are tested every month and a loose bar would pass some by luck.
* **Parked, not deleted.** Every input is re-scored every month; a parked input comes back when it
  starts working, and a passing one fades out when it stops.
* **Combine** (`combine.py`): IC-weighted sum of cross-sectional z-scores of PASS inputs, dropping
  near-duplicates (rank corr > 0.7, e.g. `ret_5d` vs `rel_ret_5d`). When nothing passes, the strategy
  sits in SPY instead of trading noise.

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
