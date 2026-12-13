# Evening steps (after the 6 PM collection)

These now run nightly in the cloud (GitHub Actions), not on the PC: see CLOUD.md.

The whole system in plain language, with a flow diagram and known weak spots: `docs/ARCHITECTURE.md`.

`src/orchestrator.py` collects Reddit and prices (stages 1 to 4), then always runs `src/evening.py`, even if
collection stopped early. Every evening step is wrapped on its own, so one failing never stops the next and
none of them can break collection. Turn them all off with `RTSA_EVENING=0` in `.env`.

| # | step | what it does | output |
|---|---|---|---|
| 1 | snapshots | option chains per stock (nearest expiry + ~30-day IV, put/call volume and OI, 90/110 skew) and the earnings calendar for the next 2 weeks as known tonight. No free history exists for either, so these run first. | `data/market/options/options_YYYYMMDD.csv`, `data/market/earnings_calendar/earnings_cal_YYYYMMDD.csv` |
| 1b | nlp | NLP bake-off: every judge (VADER, hype rules, FinBERT, zero-shot, small LLM) scores new Reddit posts and headlines, newest first, within 20 minutes (`RTSA_NLP_BUDGET_MIN`; `RTSA_NLP=0` off). Each judge is its own input in step 2. See docs/ARCHITECTURE.md stage 2b. | `data/nlp/scores_<judge>.csv.gz` |
| 1d | graph | stock relationship graph: GICS industries (weekly), directors/officers from new SEC Form 3/4/5 quarters, 10-K supply-chain links for 6 minutes (`RTSA_GRAPH_10K_MIN`; `RTSA_GRAPH=0` off). The model step turns it into `graph.*` inputs. See docs/ARCHITECTURE.md stage 2a. | `data/market/graph/` |
| 2 | model | free data refresh, feature store, monthly input re-check, tonight's ranked list (see INPUT_PIPELINE.md) | `data/pipeline/signals/signals_YYYYMMDD.csv` |
| 3 | segments | monthly: each input's strength by size / sector / market regime, shrunk when data is thin, used only past the multiple-testing bar | `data/pipeline/segment_weights.csv` |
| 4 | ledger | every signal's picks recorded with an ID and version, picks from 6+ trading days ago scored vs SPY, weights updated, evidence tier vs the rising bar | `data/ledger/` |
| 5 | discovery | names outside the S&P 500 whose Reddit/news attention accelerates from a quiet base, liquidity-filtered, in a simulated sleeve | `data/discovery/` |
| 5b | smallcap | small-cap list (iShares IWM month-end files, else the dollar-volume Russell-2000-like list incl. delisted names from Tiingo + Alpaca, rebuilt monthly) + small-cap Yahoo prices | `data/market/smallcap_membership.csv`, `prices_smallcap.csv.gz` |
| 5c | leads | small-cap leads watchlist: insider clusters, spread to new subreddits, news shrugs, viral-peak avoid flag; confidence per pick, max 3 a night into the discovery sleeve; each lead re-weighted by its own record (`RTSA_LEADS=0` off, `RTSA_LEADS_PAPER=0` no trades) | `data/discovery/leads_*.csv` |
| 6 | confidence | confidence + 80% range for every signal and pick, confidence log (why + outcome), calibration | `data/ledger/confidence_*.csv`, `pick_confidence.csv` |
| 7 | paper | Alpaca PAPER account: model picks, or the SPY-hold baseline when nothing passes | `data/trading/` |
| 8 | report | what each signal predicted, what happened, what changed, confidence, discovery, segment tilts | `data/reports/latest.md` |

By hand, from `backend/`:

```
python scripts/pipeline/run_evening.py                  # all eight steps
python scripts/pipeline/run_evening.py --discovery-only # discovery watchlist + its sleeve (+ confidence)
python scripts/pipeline/run_evening.py --segments-now   # recompute segment weights now (normally monthly)
python scripts/pipeline/run_evening.py --snapshots-only # re-run the snapshots (resumable: fills only missing names)
python scripts/pipeline/run_evening.py --no-fetch --dry-run
python scripts/pipeline/run_evening.py --report-only
python scripts/eval/nlp_bakeoff.py                      # NLP judges: score + side-by-side report (pre-holdout only)
python scripts/pipeline/run_paper_trade.py --status     # account, positions, kill switch
python scripts/pipeline/run_paper_trade.py --kill       # close everything + kill switch on
python scripts/pipeline/run_paper_trade.py --resume     # kill switch off
```

## Snapshots

* Options: `RTSA_OPTIONS_UNIVERSE=legacy` limits it to the fixed ~110-name list (~3 minutes). The default also
  covers today's S&P 500 members (~550 names, ~15 to 20 minutes). Names already in tonight's file are skipped, so
  a re-run after a crash only fills gaps. New input features `options.skew_30d` and `options.iv_term` join the
  existing ones; the evaluator starts judging them after 4 months of snapshots.
* Earnings calendar: Nasdaq's free public calendar (one request per day, all US stocks, with pre-market /
  after-hours and EPS forecast). If Nasdaq doesn't answer it falls back to the upcoming dates already in
  `earnings_dates.csv` (yfinance). Yahoo overwrites old schedules, so this nightly copy is the only record of
  when dates were set or moved.

## Signal ledger (`src/j_ledger/ledger.py`)

* A signal is one way of picking stocks: every input in the feature store (`input.price.mom_12_1`, ...) ranks
  the universe by its learned sign and takes the top 10; `model.combined` is the model's own picks (only on days
  something passes).
* ID + version: the version is a hash of the definition (feature, learned sign, rule). When a sign flips or the
  model's recipe changes, the new version starts a fresh record and the old one stays.
* Each pick is scored with the same label as the backtest: return from the next open to the open 5 days later,
  minus SPY. Paper P&L = running sum of (5-day excess / 5), i.e. 1/5 of the money in each day's basket.
* Self-correction: from the last 60 predictions' t-stat (non-overlapping weeks), each signal is
  `WARMING_UP` (< 20 resolved, weight left alone), `ACTIVE` (t >= 0, x1), `DOWNWEIGHTED` (x1 at t = 0 sliding to
  x0 at t = -1.5) or `PARKED` (t <= -1.5, x0; it comes back once t is positive again). The model multiplies each
  passing input's weight by this, so a backtest gets an input in the door and its live record decides whether it
  stays. Status changes are logged in `data/ledger/events.csv` and shown in the report.
* First run: the ledger rebuilds ~120 trading days of record from the walk-forward signs in
  `input_status_history.csv` (marked `origin=replay`, nothing peeks ahead), so weights aren't blank for months.

## Paper trading (`src/h_trade/`, rules in `src/h_trade/config.py`)

* Fake money only: the client knows only `paper-api.alpaca.markets` and refuses keys that don't start with `PK`.
  Keys: `ALPACA_PAPER_API_KEY` / `ALPACA_PAPER_SECRET_KEY` in `.env` (repo root or `backend/`). Without them it
  logs what it would do.
* It manages a $1,000 book inside the paper account (the planned real allocation), with fractional shares:
  98% in the model's picks (max 10) or, when nothing passes, in SPY. Today that means SPY.
* Rebalances weekly (Friday evening, fills Monday open, matching the 5-day label), or right away when the book is
  empty or switches between SPY and model picks. Small drifts (< 15% of a target or < $5) aren't traded.
* Safety: kill switch file `data/trading/KILL_SWITCH`; a 5% one-day loss on the book closes everything and trips
  it; signals older than 4 days are not traded. Assumes the paper account is used only by this bot.
* Order window (`src/h_trade/timing.py`): orders go in only while the market is closed and at least 15 minutes before
  the open of the session right after the signals' session, once per session (order ids are `rtsa-YYYYMMDD-SYMBOL`).
  A run that is too late, or missed that session, sends nothing, logs why and retries the rebalance next run.
  `run_paper_trade.py --status` shows the window right now.
* `data/trading/paper_equity.csv` tracks the book next to SPY since the first run.

## Exit and risk rules (`src/h_trade/risk.py`, numbers in `risk_variants` in `src/h_trade/config.py`)

Picked 2026-12-03: the paper book runs **option B** (time exits + guard rails). Tight stop-losses usually lose
money after costs, so the main exit is time: the weekly rebalance sells anything the model no longer picks.

* Sizing: equal risk per name (inverse of its 20-day average daily move). Core names 3% to 10% of the book
  ($30 to $100). Signals with `sleeve = discovery` (small, lesser-known tickers) share at most 20% of the book,
  $40 max per name. What the caps leave unused goes to SPY, not cash.
* Discovery filters: price at least $5, $2M a day traded, market cap at least $300M when known (Nasdaq calendar),
  no one-day jump over 15% in the last 20 days (don't buy after the crowd already moved).
* Exits checked every evening: a discovery name down 25% from entry (or 3x its average daily move, whichever is
  wider) is sold at the next open; discovery names reporting earnings before the next close are sold. Core names
  have no price stop. A name held 4 weeks is sold at the rebalance. Any name sold by a rule sits out a week.
* Drawdown brake: if the book trails SPY by 10% from its best point, it holds only SPY for 4 weeks.
* Shadow books (`src/h_trade/shadow.py`, evening step "shadow"): the same picks run through A (time exits only),
  B and C (8% stop, 12% trailing stop, sell half at +20%), simulated at closing prices from the same $1,000.
  `data/trading/shadow_equity.csv` and the report's "Exit-rule shadow books" section compare them with SPY.
  Revisit after 8 to 12 weeks of model picks; while nothing passes, all three hold SPY and match.

## Segment weights, discovery, confidence

Details and weak spots for each are in `docs/ARCHITECTURE.md` (stages 5 and 8, and "Discovery watchlist").
Thresholds live at the top of `src/j_ledger/segments.py`, `src/k_discovery/discovery.py` and
`src/j_ledger/confidence.py`. The multiple-testing bar is `pass_bar` in `src/i_pipeline/evaluate.py`
(`RTSA_PASS_BAR=fixed` for the old flat t >= 2).
