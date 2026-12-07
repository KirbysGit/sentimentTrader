# How rtsa / sentimentTrader works

A plain-language map of the whole system, from raw data to the nightly report. It is written so you can
explain the flow to someone else in a few minutes, and so the weak spots are easy to point at.

**Keep this file current.** Any change to a stage (new input, new rule, new threshold, new step) updates
the matching section here in the same pull request.

Last updated: 2026-12-07 (reaction features, Wikipedia attention, FINRA short interest, insider Form 4, congressional
trades, event studies, feature dictionary).

---

## The idea in one paragraph

We don't trade the news itself. We trade **how the crowd reacts** to it. Every evening the system
collects what people are saying (Reddit, news headlines), how much attention they pay (Wikipedia views),
how they are positioned (short interest, insider and congressional trades) and how prices reacted, turns
that into ~70 numbers per stock ("inputs"), and asks one question of each input: *does a higher value line up with a stock
beating SPY over the next 5 trading days, on data it has never seen?* Only inputs that clear that bar are
combined into picks. Every input also keeps a live paper record, and inputs that keep losing get turned
down. When nothing clears the bar, which is the case today, we simply hold SPY.

## The flow

```mermaid
flowchart TD
    subgraph IN["1. Inputs (free, collected at 6 PM ET)"]
        R[Reddit posts<br/>7 subreddits]
        N[Alpaca news<br/>headlines]
        P[Yahoo prices<br/>S&P 500 + SPY]
        E[Earnings dates<br/>+ calendar]
        M[Macro<br/>VIX, rates, oil]
        O[Options<br/>snapshots]
        A[Alt data<br/>insider Form 4, congress,<br/>Wikipedia views, short interest]
    end
    IN --> F["2. Feature store<br/>~70 inputs per stock per day<br/>point-in-time S&P 500<br/>+ feature dictionary"]
    F --> L["3. Label<br/>5-day return vs SPY<br/>from the next open"]
    L --> V["4. Input scoring<br/>monthly walk-forward<br/>PASS needs t above a rising bar"]
    V --> C["5. Combine passing inputs<br/>IC weights x ledger weights<br/>x segment weights"]
    C --> PK["6. Tonight's picks<br/>top 10, or hold SPY"]
    PK --> LG["7. Signal ledger<br/>every input's own live record<br/>scored 6 days later"]
    LG -- "keeps losing: weight down / parked" --> C
    LG --> CF["8. Confidence<br/>edge estimate + range<br/>confidence log"]
    PK --> PT["9. Paper trading<br/>$1,000 book in Alpaca paper<br/>weekly rebalance"]
    R & N --> D["Discovery watchlist<br/>names outside the S&P 500<br/>with accelerating attention"]
    D --> DS["Discovery sleeve<br/>simulated, scored vs SPY<br/>never mixed into core"]
    DS --> CF
    CF --> RP["10. Evening report<br/>data/reports/latest.md"]
    PT --> RP
    LG --> RP
```

If the diagram doesn't render where you're reading this, the same flow in words:

1. **Inputs** are collected every evening (Reddit, news, prices, earnings, macro, options, and the
   alternative feeds: insider Form 4, congressional trades, Wikipedia views, FINRA short interest).
2. They become a **feature store**: one row per stock per day, ~70 numbers each. The **feature dictionary**
   (`docs/FEATURES.md`) lists every one: what it measures, source, history, timing, and status.
3. Each row gets a **label**: how much the stock beat or lagged SPY over the next 5 trading days.
4. **Input scoring** tests each input on months it never saw. Only inputs above the bar PASS. Sparse
   event inputs (insider buys, congress trades) also get an **event study**: after the filing went public,
   did the stock beat SPY over 5, 20 and 60 days?
5. Passing inputs are **combined** into one score per stock, adjusted by each input's live record and by
   stock segment (size, sector, market regime).
6. The top 10 are **tonight's picks**. If nothing passes, the pick is "hold SPY".
7. The **signal ledger** records every input's own top-10 picks every night and scores them 6 trading
   days later. That record turns weights up or down (the self-correcting loop).
8. **Confidence** turns each record into "how sure are we, and what range of edge", and logs every change.
9. **Paper trading** follows the picks with a $1,000 book in a fake-money Alpaca account.
10. The **evening report** says what was predicted, what happened, and what changed.

Off to the side, the **discovery watchlist** looks for lesser-known names outside the S&P 500 whose
mentions are accelerating from a quiet base, and tracks them in a separate simulated sleeve.

## When it runs

One scheduled job on Colin's PC at **6 PM New York time**: `backend/src/orchestrator.py`.

| step | what | can it break collection? |
|---|---|---|
| collection (stages 1-4) | Reddit posts, processing, prices | it *is* collection |
| evening steps (`src/evening.py`) | snapshots, altdata, model, dictionary, segments, ledger, discovery, confidence, paper, report | **no**: each step is wrapped on its own, runs after collection, and a failure only marks that step FAILED in the report |

Turn every evening step off with `RTSA_EVENING=0`. Run them by hand: `python scripts/pipeline/run_evening.py`
(flags: `--no-fetch`, `--dry-run`, `--discovery-only`, `--segments-now`, `--report-only`).

---

## Stage by stage

Each stage lists **what it does**, **where it lives**, and **known weaknesses and bottlenecks**, the things
worth poking at when you look for flaws.

### 1. Inputs (data collection)

| source | what we get | cost | where |
|---|---|---|---|
| Reddit | posts + comments from 7 finance subreddits, ticker mentions, sentiment, engagement | free (PRAW, Arctic Shift archive for gaps) | `src/a_social`, `src/b_analysis` |
| News | Alpaca/Benzinga headlines with tagged symbols, since 2026-04-29 | free (Alpaca paper keys) | `src/i_pipeline/news.py` |
| Prices | daily OHLCV for every S&P 500 member since 2017 + SPY | free (yfinance) | `src/i_pipeline/fetch.py` |
| Membership | which stocks were in the S&P 500 on each date | free (GitHub CSV) | `src/i_pipeline/membership.py` |
| Earnings | past dates + EPS surprise, and a nightly 2-week calendar | free (yfinance, Nasdaq) | `fetch.py` |
| Macro | VIX, yield curve, credit spreads, dollar, oil, 10-year | free (FRED, Yahoo fallback) | `sources/macro.py` |
| Options | nightly IV, put/call, skew per stock | free (yfinance), **no history**: we build our own | `fetch.py` |
| Sectors | GICS sector per S&P 500 stock | free (GitHub CSV) | `src/j_ledger/segments.py` |
| Insider trades | SEC Form 4 open-market purchases and sales, by **filing** date, since 2017 | free (SEC quarterly data sets + EDGAR daily index) | `src/i_pipeline/alt/insider.py` |
| Congress trades | House members' stock trades (STOCK Act reports), by **filing** date, since 2017 | free (House Clerk PDFs; Senate eFD optional) | `src/i_pipeline/alt/congress.py` |
| Wikipedia views | daily human page views per company since 2015 | free (Wikimedia API) | `src/i_pipeline/alt/wiki.py` |
| Short interest | shares sold short per stock, twice a month since Dec 2017 | free (FINRA API) | `src/i_pipeline/alt/short_interest.py` |

Weaknesses and bottlenecks:
- **One machine.** Yahoo, FRED and Nasdaq only answer from Colin's PC (not from the cloud), so a PC that is
  off at 6 PM loses that evening. Options and earnings-calendar snapshots can't be re-fetched later.
- **Short histories.** Reddit is reliable from early 2026, news from late April 2026. Social and news inputs
  have 7-10 months of data; price inputs have 6+ years. Short histories can't pass a strict test yet.
- **Reddit noise.** Ticker symbols that are also words (GOLD, IMO, DCF) were ~15% of top mentions before
  the resolver fix (now ~0.6%). Some days have no posts (collector gaps), and engagement counts are
  refreshed for a week after posting (slight lookahead, being phased out with point-in-time snapshots).
- **Survivorship leftover.** ~4% of S&P 500 member-days have no Yahoo prices (acquired/delisted companies).
- **Rate limits.** The full options snapshot takes 15-20 minutes for ~550 names; Yahoo throttles bursts.
  SEC allows 10 requests/second and needs a contact address in the User-Agent (`RTSA_SEC_USER_AGENT` in
  `.env`); shared cloud addresses get blocked by SEC, Colin's PC does not.
- **Disclosure lag.** Congressional trades are public only when filed, up to 45 days after the trade
  (median ~2-4 weeks). Every congress feature uses the filing date, so backtests only see what a real
  follower could have seen. The paid tracker apps chart trades by trade date, which looks better than
  anyone can actually trade.
- **Senate is off by default.** The Senate disclosure site makes visitors accept its terms (no
  commercial use) before searching. The code is there; set `RTSA_SENATE_EFD=1` only after reading and
  accepting those terms yourself. Until then congress data is House only. Scanned paper filings are skipped.
- **Wikipedia mapping.** Articles are mapped for today's S&P 500 names (from Wikipedia's own list);
  former members are mostly unmapped, so the Wikipedia history is survivor-only. A renamed article
  splits its history (old views sit under the old title). Fix a bad match by editing `wiki_articles.csv`.
- **No share float.** Free short-interest data has no float, so "how crowded" uses days-to-cover
  (short shares / average daily volume) instead of % of float.

### 2. Feature store (organizing the inputs)

`src/i_pipeline/build.py`, `registry.py`, `sources/*.py` -> `data/pipeline/features.csv.gz`

Every source is a small plug-in with the same shape, so adding an input never touches the rest. Each one
produces numbers per (decision day, stock) under a **timing contract**: a value on day D must have been
public by D's 6 PM run, and trades enter at the next morning's open. Missing data stays missing (not zero).
Only stocks that were S&P 500 members on D are included on D (point-in-time universe).

Inputs today (~37): price (momentum, reversal, volume spikes, volatility, 52-week high, beta...), Reddit
(mentions, abnormal attention, sentiment, breadth), news (count, expected reaction learned from past
reactions, realized reaction, surprise), earnings (days to/since, surprise, drift), macro x beta, options.

Weaknesses: inputs are heavily correlated (several reversal variants are nearly the same signal); the
combiner drops near-duplicates but the scoring still tests them all, which raises the multiple-testing bar.

### 3. Label (what "good" means)

`src/i_pipeline/labels.py`. For each stock and day: return from the **next open** to the open 5 trading
days later, **minus SPY** over the same window. Beating SPY is the whole goal; if we can't, we hold SPY.

Weaknesses: 5 days is one choice of horizon; some crowd effects play out in 1 day, others over months.
Labels overlap day to day, so every t-stat uses non-overlapping weekly blocks to avoid overcounting.

### 4. Input scoring (is an input real?)

`src/i_pipeline/evaluate.py` -> `data/pipeline/input_status.csv`

Monthly **walk-forward**: for each month, learn each input's direction (does high mean good or bad?) from
the past 36 months only, then measure it on the month it never saw. An input **PASSES** when its last 12
unseen months have a positive rank correlation with the label at **t >= the multiple-testing bar**, and its
whole unseen record is positive too. Inputs that don't pass are PARKED (kept and re-checked monthly).

**Multiple-testing bar** (`pass_bar`): if you flip 37 coins, one will look lucky. So the bar rises with the
number of things tested: t >= 2.0 for one input, ~2.8 for the ~37 tested today, ~3.1 for 100.
`RTSA_PASS_BAR=fixed` restores the old flat 2.0.

Weaknesses: the bar is strict on purpose, so a genuinely weak-but-real input can stay parked for a long
time. 12 months is a short window for slow effects. Currently **no input passes**.

### 5. Combine (the model) + segment weights

`src/i_pipeline/run.py` (`daily`), `combine.py`, `src/j_ledger/segments.py`

Passing inputs are combined into one score per stock: each input's cross-sectional z-score times its
weight. Weight = its recent out-of-sample strength x its **ledger multiplier** (live record, stage 7) x its
**segment multiplier**.

**Segment weights** (new): an input may work better in small stocks than large, in some sectors, or in
some markets. Each passing input's strength is measured inside segments:
- size: small / mid / large by 20-day dollar volume (stand-in for market cap, which has no free history),
- sector: 11 GICS sectors (stocks missing from today's list are left out),
- regime: SPY above/below its 200-day average x calm/volatile.

A segment's own number is **shrunk back toward the input's overall number** the noisier it is (few weeks,
few stocks). A tilt is then only used when the difference clears the same kind of multiple-testing bar
(~2.5 for the 17 segments). Refreshed monthly -> `data/pipeline/segment_weights.csv`.

Weaknesses: on today's data about 7 of 493 segment tests clear the bar, about what luck alone would give (~6),
so treat segment tilts as unproven. Sectors come from today's list (fine for most stocks, wrong for a few
that changed). Segments only tilt inputs that already pass, so they can't let a failing input in.

### 6. Picks

`data/pipeline/signals/signals_YYYYMMDD.csv`. The top 10 scores are tonight's picks, with the input that
drove each one. **If no input passes, there are no picks and the strategy holds SPY** (today's state).

### 7. Signal ledger (the self-correcting loop)

`src/j_ledger/ledger.py` -> `data/ledger/`

Every input is also a **signal**: every night it picks its own top 10, recorded with an ID and a version
(a sign flip or recipe change starts a new version with a fresh record). Six trading days later each pick
is scored with the same label. From the last 60 results each signal is:
- WARMING_UP (< 20 results, weight untouched), ACTIVE (x1), DOWNWEIGHTED (sliding to x0), PARKED (x0, comes
  back once its recent record is positive again).

The model multiplies passing inputs' weights by this. **Evidence tier** (new, multiple-testing guard):
a signal's whole record must reach the same rising bar to be called CONFIRMED; t >= 2 but below the bar is
PROMISING; anything else is UNPROVEN. With ~30 signals judged the bar is ~2.7.

Weaknesses: the first run replays ~120 days so weights aren't blank, but replayed records are only as good
as the walk-forward signs. A 60-prediction window reacts in ~3 months, which can be slow in a fast regime.

### 8. Confidence (how sure, and what range)

`src/j_ledger/confidence.py` -> `data/ledger/confidence_history.csv`, `confidence_log.csv`, `pick_confidence.csv`

For every signal (each input, the model, the discovery sleeve):
1. **Edge estimate**: its average 5-day result vs SPY, from weekly blocks.
2. **Sample size**: we start sceptical (true edges are small, around 0 +/- 0.5% per 5 days). Few results
   leave the estimate near 0 with a wide range; a long steady record moves it.
3. **Range**: an 80% range for the true 5-day edge.
4. **Confidence**: the chance the true edge is above 0, measured against the multiple-testing bar, so
   "no evidence" reads as "probably noise" (below 50%), not a coin flip.
5. **Band**: HIGH >= 80%, MEDIUM >= 55%, else LOW.

Every pick tonight carries its signal's confidence and range. The **confidence log** gets a row whenever a
signal's confidence moves by 10 points, changes band, or gets a new version, with **why** (new results and
their average, a higher bar, a sign flip). Five trading days later the row gets the **outcome** (how the
signal's next picks did) and a verdict, right or wrong. The report also shows **calibration**: do HIGH days
actually beat SPY more often than LOW days?

Weaknesses: confidence is about a signal's record, not a single stock's story; every pick from one signal
shares its confidence. The prior (0.5%) and spread floor (2% per week) are judgment calls, listed at the top
of the file.

### 9. Paper trading

`src/h_trade/` (rules in `src/h_trade/config.py`) -> `data/trading/`

A $1,000 book (the planned real allocation) inside an Alpaca **paper** (fake money) account, fractional
shares: 98% in the picks (equal weight, max 10), or SPY when there are none. Weekly rebalance (Friday
evening, fills Monday open), kill switch on a 5% one-day loss, refuses stale signals.

Weaknesses: assumes the paper account is used only by this bot. Position sizes don't yet use confidence.

### Discovery watchlist (side lane)

`src/k_discovery/discovery.py` -> `data/discovery/`

Goal: catch lesser-known names **before** they go mainstream. Every night:
1. Count Reddit mentions and news headlines for **every** ticker, not just S&P 500 names.
2. Flag tickers **outside** the core universe whose attention jumped from a quiet base: <= 1 mention/day over
   the prior 20 trading days, >= 4 in the last 3 days at >= 3x the old rate, on >= 2 of those days, from
   >= 2 places (subreddits or news).
3. Keep only real, tradable stocks: price >= $3, >= $2M average daily dollar volume, 20+ days of prices,
   not an ETF/fund. This also removes most fake tickers (a word with no prices).
4. The top 5 go into a **simulated sleeve**: bought at the next open, sold 5 trading days later, scored vs
   SPY. It never touches the Alpaca account or the core ledger, so it can't pollute core results.
5. For each resolved pick we also check whether attention **kept growing** afterwards, which tests the real
   thesis ("we saw it early") separately from whether the stock went up.

On real data from the last ~6 months it flags about 8 names a night before the liquidity filter (e.g. CROX,
LYFT, HUBS, CLSK, AMKR).

Weaknesses: thresholds are first guesses, not tuned; the sleeve ignores the wider bid/ask spreads of small
stocks; Reddit's ticker matcher still misreads some words; the first run downloads prices for a few hundred
candidate symbols (one-time, a few minutes).

### 10. Evening report

`src/j_ledger/report.py` -> `data/reports/latest.md` (and `evening_YYYYMMDD.md`)

Summary, each step's result, what changed (status changes, verdict changes), what finished its 5 days,
what each signal picked tonight, the scorecard, **confidence** (bar, top signals, tonight's picks with
ranges, log changes, calibration), **discovery** (picks, sleeve record), **segment tilts**, paper trading,
and data snapshot health.

---

## Where the system stands today (2026-12-03)

- No input passes the out-of-sample bar, so the strategy holds SPY. The earlier "edge" on a hand-picked
  list was hindsight; on the point-in-time S&P 500 nothing beats SPY reliably yet.
- Reddit inputs add nothing so far; news inputs have only ~7 months of history.
- On the live ledger replay, one signal (earnings hold window) rates HIGH confidence (+0.7% per 5 days,
  80% range +0.3% to +1.1%) while its 12-month backtest does not pass: worth watching, not trading.

## Biggest bottlenecks and open questions (start here when looking for flaws)

1. **Data depth.** Social and news inputs need years, not months, to clear a strict bar. Nothing fixes this
   except time and keeping the nightly collection running without gaps.
2. **Single point of failure.** Everything depends on one PC being on at 6 PM; missed snapshots are lost.
3. **Strict bar vs weak signals.** The multiple-testing bar protects against luck but can hide small real
   effects. Fewer, better-motivated inputs lower the bar.
4. **Horizon.** Only 5-day returns are tested. Crowd effects may live at 1 day or 1-3 months.
5. **Costs.** Backtests assume 5 bps per side; real small-cap and discovery trades cost more.
6. **Confidence isn't used for sizing yet.** Picks are equal weight regardless of confidence.

## Where the files are

| what | path (under `backend/`) |
|---|---|
| 6 PM job | `src/orchestrator.py`, `src/evening.py` |
| inputs and features | `src/i_pipeline/` (`sources/` = one file per data source) |
| ledger, confidence, segments, report | `src/j_ledger/` |
| discovery | `src/k_discovery/` |
| paper trading | `src/h_trade/` |
| detailed notes | `INPUT_PIPELINE.md`, `EVENING.md` |
| outputs | `data/pipeline/`, `data/ledger/`, `data/discovery/`, `data/trading/`, `data/reports/` |
