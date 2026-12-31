# Weekly experiments

One a week, written here and committed **before** it runs. Code: `backend/src/i_pipeline/experiments.py`. Run:
Actions > nlp-bakeoff > task `experiment`, with its id.

## Rules

- **Budget: 24 experiments** from 2026-12-31 to 2027-06-17. One bar for all of them, set now: **t of at least 2.64**
  (the level where the chance of even one lucky pass in 24 tries is about 10%).
- Data from before 2026-12-07 only, existing inputs only.
- **Version 2 exception** (2026-12-31, Colin's choice to build it): four of the 24 slots, planned for the weeks of
  2027-02-01, 02-08, 02-15 and 02-22, belong to version 2 of the stock picks. They may use its new inputs (company
  financials, possibly a gas chain), still on data from before 2026-12-07 only. What each one decides, and by which
  rule, is fixed in `docs/VERSION2_PREREG.md` (pull request 66), not by the bar above. No other experiment gets new
  inputs, and the total stays 24.
- The plan says the question, the measure, the pass mark and what a pass would change. After the run only the result is
  added. A changed plan is a new experiment and uses up another of the 24.
- Failures stay on this page and count. A rerun after a crash or a bug that produced no readable result doesn't count.
- This old data has been searched many times already, so a pass only makes a **candidate**. At most three candidates go
  into the next locked test. Nothing goes live from here.

## Register

| # | Id | Question | Status | Result |
|---|---|---|---|---|
| 1 | exp01 | Is the viral-peak warning worth money? | done 2026-12-31 | **FAIL.** Skipping the viral peaks helps by only 0.13% per 20 days (t 1.82, needs 2.64), and what is left trails IWM by 2.0% after costs |

## exp01: is the viral-peak warning worth money?

Written 2026-12-31, before it ran.

- **Why.** The strongest thing we have found is a warning: small stocks at peak Reddit popularity trail the market by
  about 4% over the next 20 days. A warning only makes money if avoiding those names leaves something worth holding.
- **Basket.** Each day, every tradable small company with at least one Reddit post in the last 5 days, in equal amounts
  (days with fewer than 20 such names are skipped).
- **Compared with.** The same basket without the names at a viral peak: most popular post in the day's top 10%, using
  popularity as first seen, never as it later became.
- **Measure.** Return from the next open to the open 20 trading days later, minus IWM. Costs 0.25% each way (0.05% and
  0.50% shown beside it). t from separate 20-day blocks.
- **Pass needs both:** dropping the names helps with t of at least 2.64, and what is left beats IWM after costs.
- **A pass would mean** "talked-about small companies, minus the viral peaks" becomes a candidate for the next locked
  test. If only the first half holds, viral peak stays what it is today: an avoid rule, not a way to make money.
- **Known weakness.** The viral-peak effect was found on this same stretch of data (about 14 months), so this is a
  check on usefulness, not independent proof.

**Result** ([run](https://github.com/KirbysGit/sentimentTrader/actions/runs/52917524753), 2026-01-14 to 2026-11-04, 204
days, 11 separate 20-day blocks; a typical day has 178 talked-about names, 11 of them at a viral peak): **FAIL.**

| Basket, 20 days vs IWM | 0.05% each way | 0.25% (decides) | 0.50% |
|---|---|---|---|
| Every talked-about name | -1.74% | -2.14% (t -3.11) | -2.64% |
| Without viral peaks | -1.61% | -2.01% (t -3.18) | -2.51% |

The viral-peak names alone trailed IWM by 3.41% before costs, but they are too few for skipping them to rescue the
basket. Viral peak stays an avoid rule. Nothing live changes.

## Ideas waiting

- **Is being talked about the warning?** Seen in exp01's result, so it needs its own test: do talked-about small
  companies trail small companies nobody mentions, or did the average small company simply trail IWM in this period?
- **Realistic costs.** Do any small-company results survive 0.25% and 0.50% each way instead of 0.05%?
- **Attention, one part at a time.** The attention family passed in research (t 2.4, under this page's bar), but its
  four parts disagree. Does it hold with each part left out?
