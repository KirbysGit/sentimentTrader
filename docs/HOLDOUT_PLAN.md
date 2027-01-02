# Holdout plan: the rules for June's one-time final test

Written 2026-12-13, before anyone has looked at a single result from inside the holdout window.
This file is the **pre-registration**: the git commit that adds it is the timestamp. If the rules below change
later, the change goes in the log at the bottom, with the date and the reason, and the final report must show it.

## Why this exists, in one paragraph

Every backtest we have run so far was looked at by the people (and Claudes) who then tuned the rules, so all
of them are a bit flattering. The only data nobody can have tuned on is data that hadn't happened yet when the
rules were frozen. So the 26 weeks from 2026-12-07 are locked away: nothing may be researched or tuned on them,
and when they are over the frozen procedure is scored on them exactly once. Writing down now what that one test
measures, and what counts as a pass, stops us from deciding afterwards that whatever came out was "good enough".

## The dates

| what | date | where it is set |
|---|---|---|
| Holdout window starts | 2026-12-07 (Monday) | `holdout.HOLDOUT_START` |
| Holdout window ends | 2027-06-07, not included (so the last decision day is Friday 2027-06-04) | `holdout.HOLDOUT_END` |
| Final test may run from | 2027-06-17 (the last 5-day label needs ~5 trading days plus the next open to settle) | `holdout.FINAL_TEST_READY` |

The window is about 125 trading days, which is about **25 non-overlapping weekly holding periods**.
The code refuses to move the window (`data/holdout/lock.json` remembers it, and `backend/tests/test_holdout.py`
pins the dates, so moving them also shows up as a changed test in review).

## What is being tested

### The procedure (the frozen recipe)

The thing under test is not one stock list. It is the **whole recipe for making picks**, replayed month by
month inside the window. The replay uses the recipe **as it stands on the day of the final test** (its settings and
its input list) for every month, including the months before any logged change; see "Which version is tested"
below. Month by month, it works like this:

1. Every input is scored out of sample, month by month (`evaluate.walk_forward_eval`): for each month, its
   direction is learned from the 36 months before (with a 6-trading-day gap so no answer leaks in), and it is
   then judged only on months it never trained on.
2. An input is **PASS** for a month only if its last 12 months of out-of-sample results are positive, clear the
   multiple-testing bar (below), and its whole out-of-sample record is positive too. Otherwise it is PARKED (or
   NEW if it has fewer than 8 non-overlapping weeks of record).
3. The passing inputs are combined (`combine.recipes`): weighted by how well each did out of sample, with the
   weaker of any two that move together too closely (correlation above 0.7) dropped.
4. Every 5 trading days the top 10 names by that combined score are bought at the next open and held 5 days,
   with 5 basis points of cost per side. If no input passes, the book sits in SPY (zero excess return).

The settings that define this recipe are fingerprinted in `holdout.procedure()`:

| setting | value | what it means |
|---|---|---|
| `T_PASS` | 2.0 | the lowest the pass bar can ever be |
| `FAMILY_ALPHA` | 0.10 | the accepted chance that *any* tested input passes by luck |
| `PASS_BAR_MODE` | adaptive | the bar rises with the number of inputs tested (Bonferroni, one-sided) |
| `MIN_BLOCKS` | 8 | weeks of record before an input can be judged |
| `EMBARGO` | 6 trading days | gap between training and testing |
| `TRAIN_LOOKBACK_MONTHS` / `STATUS_WINDOW_MONTHS` | 36 / 12 | how far back the direction and the status look |
| `MAX_CORR` | 0.7 | two inputs more alike than this count as one |
| `TOP_N` | 10 | names held each week |
| `COST_BPS_PER_SIDE` | 5 | trading cost assumed |
| `inputs` | the list below | which inputs the procedure may use |

`python scripts/pipeline/run_input_pipeline.py holdout` prints the fingerprint the window was locked with and
the one the code has now.

### The inputs

**Every registered input, minus the NLP judges on the bench** (`holdout.tested_inputs`). As of this writing that
is 150 inputs from 20 sources (price, macro, earnings, options, news, Reddit, crowd, reaction, Congress, insider,
Wikipedia, short interest, the stock graph and sector "domains", and the vader, finbert, hype-rules, meme, wsb and
llm_api NLP judges). About 143 of them are cross-sectional and get scored, which puts the pass bar at about
**t 3.2** for any single input. The exact count depends on which inputs have data in the store on the night of the
test; the bar is computed from that count automatically.

**Not tested:** the benched judges `zeroshot`, `llm` and `conviction` (`judges.BENCHED`). Their inputs never reach
the feature store, so they can't pass. **Also not tested:** anything stored only by the social archive
(Stocktwits, Bluesky, the wide Reddit archive). That started inside the window, so it is storage only.

### Changes already made during the window

`holdout.KNOWN_CHANGES` lists deliberate changes, and the code writes each one to `data/holdout/changes.csv` the
first time the fingerprint moves. So far there is one:

* **2026-12-09:** the `conviction` judge was benched (its 8 inputs left the tested set) because it rated
  r/SecurityAnalysis as more hype than r/wallstreetbets, which means it misreads posts. The reason was a broken
  reading of text, found without looking at any returns from the window.

### What is allowed to change during the window, and what isn't

* **Allowed, and logged:** fixing something that is plainly broken (a crash, a data feed that stopped, a timing
  bug, a judge that misreads text) where the reason does not come from how picks did in the window. Each one is
  added to `KNOWN_CHANGES` with its reason, and to the log at the bottom of this file.
* **Not allowed:** changing a rule, a threshold, an input or a weight *because* of what the live ledger, the
  paper book or the dashboard showed during the window. Those are for watching the system run, not for tuning it.
* **The feature freeze holds** for this procedure (no new inputs) until the window ends. New inputs may only go into
  **version 2**, a separate recipe with its own data and code (see "The second contestant").

### The second contestant (added 2026-12-31)

Colin chose on 2026-12-31 to build a separate **version 2** (`VERSION2_PREREG.md`): many weak signals added together,
including company financials, over 50 names. It is built on data from before 2026-12-07 only and locked on 2027-02-26.
Everything above describes version 1, which doesn't change. If version 2 is locked in time and passes its entry
check, the one final test scores both, side by side, on this same window, each with its own verdict.

Two contestants give luck two chances, so **both** then need t 2.24 instead of 2.0 (Bonferroni, two-sided 5%). This makes
version 1's bar stricter, never easier. If version 2 is not entered, version 1's bar stays 2.0. That is decided on
2027-02-26, before any result from the window is read.

### Which version is tested

`final_test()` does not rebuild older versions from the change log. It runs today's `walk_forward_eval()` and
`_strategies()` once over the whole store, so **the official test is the final version of the recipe, replayed
over the whole window as if it had been in place from 2026-12-07**. For example, the benched `conviction` inputs
are left out of every month of the replay, also the two days before they were benched, and the pass bar is
computed from the final input count for every month.

That is a deliberate choice: the alternative (stitching together each version for the weeks it was live) needs
code that doesn't exist and would be easy to get wrong. The cost is that a logged change can, in principle, have
been nudged by what the window looked like. That is why changes are only allowed for reasons unrelated to
returns, and why the final report prints every logged change and both fingerprints (locked and final) at the
top. If any change was made, the report must say that the version tested is not the one locked on 2026-12-07.

The **paper book** (below) is the only record of the versions as they actually ran, week by week.

## The target

`y_excess_5d` (`labels.py`): a stock's return from the **next day's open to the open 5 trading days later, minus
SPY's return over the same days**. In plain words: "did it beat the market over the next week, if we bought at
the first price a 6 PM run could actually get?" 1- and 2-day labels exist for research but are not part of this test.

The universe is the **point-in-time S&P 500** (a stock counts only on days it was a member), which is what the
code uses whenever the membership file is on disk. `RTSA_UNIVERSE=legacy` must not be set for the final test.

## The test itself

### One primary question

> Over the holdout window, did the frozen procedure's main strategy, **"combined: all passing inputs"**, beat
> SPY after trading costs?

It is measured on the ~25 weekly periods in the window: each period's return is the average of the 10 picks'
excess returns over SPY, minus costs. The summary numbers are the ones `backtest.summarize` already writes:
annual excess % vs SPY, the t-stat of the weekly excess returns, hit rate, and the share of 500 random
10-stock portfolios (same weeks, same costs) the model beat.

**Only this one strategy decides version 1's verdict.** On its own it is a single pre-chosen test, so the usual bar of
t 2.0 applies. If version 2 is entered, there are two pre-chosen tests and the bar for each is t 2.24.

### The verdict

Decided in this order (the first line that fits is the verdict):

| verdict | rule | what it means in plain words |
|---|---|---|
| **NO TRADES** | the main strategy held real picks (not SPY) in fewer than 8 of the ~25 weeks | nothing passed for most of the window, so the system mostly held SPY. That is the procedure working as designed, but it tells us nothing about whether picks beat the market. |
| **PASS** | annual excess vs SPY above 0 **and** t-stat at least 2.0 (2.24 if version 2 is entered) **and** beats at least 95% of random portfolios | the edge is unlikely to be luck. |
| **PROMISING** | annual excess above 0 **and** t-stat at least 1.0 | it made money against SPY but 25 weeks can't tell that apart from luck. |
| **FAIL** | anything else (excess at or below 0, or t below 1.0) | no evidence of an edge. |

All numbers are after the assumed 5 bps per side.

**Be honest about how little 25 weeks can show.** A top-10 portfolio's weekly excess return over SPY swings by
roughly 2% a week. To reach t 2.0 in 25 weeks, the average would need to be about 0.8% a week, around 40% a
year. A real but ordinary edge (a few % a year) will almost certainly land in PROMISING or FAIL. So the holdout is
mostly a test that **catches a broken or imaginary edge**, not one that can prove a small real one. That is why
PROMISING exists and why it does not unlock real money on its own.

## Everything else in the report is context, not a second chance

The final test also prints these. None of them can turn a FAIL into a PASS. They are there to explain the result.

1. **The other strategies.** The four source-specific combinations (price only, price + Reddit, price + macro +
   earnings, price + news) and three no-fitting baselines (12-1 momentum, 5-day reversal, most talked-about on
   Reddit), plus "buy the whole universe". With 8 strategies, the best of them will look good by luck alone, so
   one of these beating SPY is a lead for research, not a result.
2. **Each input that was PASS when the window opened**: its own out-of-sample rank IC and t inside the window.
   Judge them together with Benjamini-Hochberg (`luck.add_fdr`, q at most 10%) over just those inputs, so
   "one of five inputs looked good" isn't read as a discovery.
3. **The paper book vs SPY** (below), which is the only measure of the *whole* system as it actually traded.
4. **The shadow books** (exit rules A and C, `data/trading/shadow_equity.csv`) vs the live rules B, over the same
   window. Descriptive only.

### The paper book vs SPY

The walk-forward replay above tests the core model. The real $1,000 Alpaca paper book runs more than that: ledger
multipliers that shrink inputs that lose live, segment weights, the exit and risk rules, the discovery sleeve and
the leads watchlist. So it gets its own line:

* **Measure:** from `data/trading/paper_equity.csv`, the book's return from the last row before 2026-12-07 to the
  last row on or before 2027-06-04, minus SPY's return over the same rows (`book_return_%` and `spy_return_%`
  are both "since the book started", so compound them: `(1 + end/100) / (1 + start/100) - 1` for each, then subtract).
* **Rule:** the paper book must be **above SPY over the window** for a PASS to unlock real money. With one book and
  one window there is no meaningful t-stat; this is a sanity check that the system that actually trades did not
  lose to SPY while the replay said it should win.
* **Caveats to report next to it:** any night the run failed or the kill switch was on, any restart of the book
  (a restart renames the equity file to `paper_equity_<mode>_until_<date>.csv`; stitch the pieces together), and
  any week the order went in after the open.

## What happens after each verdict

The window is used up once the test runs, whatever the verdict. It becomes ordinary research data.

* **PASS, and the paper book beat SPY:** the procedure has earned a small real-money trial. Move the planned
  starting allocation (about $1,000) to the exact same procedure, unchanged, and **lock the next 26 weeks as a
  new holdout** so the real-money period is also a clean test. Grow the allocation only after that second window.
* **PASS, but the paper book lost to SPY:** don't use real money yet. Find out where the live system and the
  replay part ways (ledger multipliers? exits? the discovery sleeve? late orders?), fix that, and run a second
  locked window on paper.
* **PROMISING:** no real money. Keep the procedure as it is and lock the next 26 weeks as a second holdout on
  paper. Two promising windows in a row are worth more than one.
* **FAIL or NO TRADES:** the default stays **hold SPY**. Research reopens: the window's data (including the social
  archive collected inside it) can now be used for research, new inputs can be added, rules can be changed. Any
  new version must then be locked and tested on a **new** future window. It may never be re-scored on this one
  and called a pass.

**With two contestants,** each gets its own verdict. If both PASS, the one with the higher t goes forward and the other
keeps running on paper. For version 2, "the paper book beat SPY" means its shadow book from 2027-03-01 to 2027-06-04.
One contestant's PASS never lifts the other's verdict.

The real-money SPY autopilot (`MONEY_RULES.md`) is separate: it holds only SPY, so no verdict here turns it on or off.

In every case: write the verdict, the numbers and any logged changes into `docs/ARCHITECTURE.md` ("Where the
system stands today") and save the final report next to this file's change log.

## Running it (on or after 2027-06-17)

1. Make sure the nightly runs have kept the feature store current through mid-June (the test checks this: it
   needs resolved labels on at least 90% of window days, up to about 2027-06-02, and refuses without using up
   the one run if they are missing).
2. Pull the data snapshot (`backend/scripts/ci/data_store.py pull`), confirm `RTSA_UNIVERSE` is unset (or `sp500`).
3. Run `python scripts/pipeline/run_input_pipeline.py holdout` and note the locked and current fingerprints and the
   change log.
4. Run `python scripts/pipeline/run_input_pipeline.py holdout-final` **once**. It writes
   `data/holdout/final_result.json` and `data/holdout/final_report.md`.
5. Apply the verdict table above to the "combined: all passing inputs" row, compute the BH q-values for the
   per-input table, and compute the paper book line from `paper_equity.csv`.
6. Re-running (`--force`) is recorded as a re-run and is no longer a clean test. Only do it if the first run was
   technically broken (wrong data, a bug in the test code itself); report both results, and the first one stands
   unless the bug is shown.

## Gaps between this plan and the code (to fix before June, without touching the procedure)

These are reporting gaps only. None of them is in the fingerprint, so fixing them doesn't change what is tested.

* `final_test()` doesn't print the verdict itself; step 5 is done by hand from its output. It could compute the
  verdict, the BH q-values and the paper book line automatically.
* `final_test()` reports the random-portfolio percentile for the main strategy only, which is the one that counts.
* `final_test()` scores version 1 only. Version 2's scoring must be added, with tests, when it is locked.
* The universe mode (`RTSA_UNIVERSE`) is not part of the fingerprint, so a run in legacy mode would not be flagged.

## Defaults chosen in this plan (Colin to confirm)

1. **Pass bar t 2.0** on the single main strategy, plus beating 95% of random portfolios. Stricter (t 3) would make
   a pass nearly impossible in 25 weeks; looser (t 1.65, one-sided 5%) would let more luck through.
2. **PROMISING tier at t 1.0**, which never unlocks real money on its own.
3. **NO TRADES below 8 invested weeks**, the same minimum the input scoring uses.
4. **The paper book must beat SPY** over the window before any real money, even after a PASS.
5. **After PASS, about $1,000 real**, with the next 26 weeks as a new locked window before growing it.

## Changes to this plan

| date | change | reason |
|---|---|---|
| 2026-12-13 | written | pre-registration, before any window result was seen |
| 2026-12-13 | said which version the final test replays (the final one, over the whole window) | review: `final_test()` doesn't rebuild older versions; written before any window result was seen |
| 2026-12-31 | paper book: no rebalance on a night when a data check fails (exits and the brake still run); the tested procedure and its fingerprint are unchanged | safety gap named by the weekly design reviews of Dec 14 and 20 (issues 44, 56); not based on any window result |
| 2026-12-31 | added version 2 as a second contestant; pass bar for both becomes t 2.24 if it is entered; real-money SPY autopilot kept separate | Colin's choice, to test new inputs without touching version 1; written without looking at any return from the window |
| 2027-01-02 | paper book: a night whose picks are all filtered out no longer counts as a switch, so it doesn't rebalance again until the weekly day; the tested procedure and its fingerprint are unchanged | bug: the book rebalanced on more nights than the weekly rule says (run status only); not based on any return from the window |
