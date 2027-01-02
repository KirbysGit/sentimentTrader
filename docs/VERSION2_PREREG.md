# Version 2 of the stock picks: the rules, written before any test

Written 2026-12-31, before any version 2 code or result existed. Colin chose this on 2026-12-31 ("Yes, as a separate
version 2"). Changes after this go in the log at the bottom, with the reason, and never because of anything seen in
the locked window (2026-12-07 to 2027-06-07).

## In plain words

Version 1 only listens to a signal that is strong on its own. None is, so it holds SPY and we learn little about its
picks. Version 2 does what professional funds do: it adds up many weak signals, spreads the money over many stocks,
and is judged as a whole. Version 1 stays frozen exactly as it is. Both are scored on the same June test.

| | Version 1 (frozen) | Version 2 |
|---|---|---|
| Which signals vote | only those that pass alone (about t 3.2) | every group below, equally |
| Direction of a signal | learned from the last 36 months | fixed here, from published research or a stated reason |
| Names held | 10 | 50 |
| When a name is sold | every 5 trading days | when it drops out of the top 100 |
| Company financials | none | yes |

## The signals

Stocks: the point-in-time S&P 500, as in version 1. The blend aims at the next 20 trading days, the one target Colin
chose on 2026-12-15. Each measure is ranked across that day's stocks, given the sign below, and averaged inside its
group. The score is the plain average of the groups. Nothing is fitted.

| Group | Measures (sign) | Why it might work | Status |
|---|---|---|---|
| Price trend | `price.mom_12_1` (+), `price.ret_20d` (-) | winners of the past year tend to continue; last month's move tends to reverse | exists |
| Earnings news | `earnings.drift_signal` (+), `earnings.last_surprise` (+) | prices react slowly to good and bad results | exists |
| Insider buying | `insider.buyers_60d` (+), `insider.buy_pct_adv_30d` (+) | managers buying with their own money know the business | exists |
| Short sellers | `shorts.days_to_cover` (-), `shorts.short_chg` (-) | short sellers are often right | exists |
| Business quality | gross profit / assets (+), growth in total assets (-), growth in share count (-) | profitable firms that don't over-expand or issue stock have done better | new |
| Value | book value / market value (+), trailing earnings / market value (+) | cheap stocks have done better over long periods | new |

- A missing measure is left out of its group. A missing group counts as neutral. A stock needs at least 3 groups.
- Financials come from SEC filings and count only from the trading day after the filing was accepted. The number used
  is the one first filed, never a later correction. Market value uses the share count known that day, with splits handled.
- **Left out on purpose:** Reddit, news, options and the social archive. They have months of history, not years, so a
  blend can't be checked on them. They stay in version 1 and in the crowd research. Low-volatility measures are also
  out: the evidence for them is about risk, not about beating SPY.

## The portfolio

The 50 best scores in equal amounts, checked every 5 trading days, bought at the next open. A name is kept until its
score falls out of the top 100, so we trade less. Cost: 0.05% each way decides, as in version 1; 0.10% is shown beside it.

### Details the code had to settle

Written 2027-01-02, before any return was measured with this score. Code: `backend/src/o_version2/blend.py`.

- **Ranks** run evenly from just above -0.5 to just below +0.5 among that day's index members; equal values share a rank.
- **A missing group counts as 0**, the middle, and the sum is always divided by the number of groups in the recipe.
- **Equal amounts are reset at every check**, also for the names that stay. The cost is charged on everything traded.
- **The 10-name variant** keeps a name until it falls out of the top 20, the same twice-the-size rule.
- **A name without a score** (it left the index or stopped trading) is sold at the next check. Equal scores are ordered by ticker.
- **Fewer than 100 scored stocks** on a check day (20 for the 10-name variant): hold SPY until the next check.

## What may still change before the lock on 2027-02-26

Only these three yes/no choices. Each uses one slot of the weekly experiments, uses data from before 2026-12-07 only,
and follows a rule set now:

| Choice | Rule |
|---|---|
| Keep the two new financial groups? | Yes, unless their average rank correlation with the 20-day result is zero or negative |
| 50 names or 10? | 50, unless 10 has the higher t against SPY after costs |
| Add a "gas chain" group (temperature and gas storage, for gas producers and utilities)? | No, unless it reaches t 2.64 alone and has at least 5 years of history |

A fourth experiment is the **entry check** on the finished recipe: over its whole history before 2026-12-07 it must beat
SPY after costs. If it doesn't, version 2 is not entered in June, and version 1 is tested alone. This check is a filter,
not proof: that old data has been searched many times already.

## Keeping the test honest

- Version 2's data and code live apart from version 1. New measures are **not** added to the input registry, because that
  would change version 1's list of inputs and its pass bar (`holdout.procedure()`).
- Nobody building version 2 may use a return from the window, or choose anything because of the live ledger, the paper book
  or the dashboard since 2026-12-07. Data dated inside the window may be collected, not scored.
- On 2027-02-26 the recipe is locked: its settings and a fingerprint are committed. If it isn't ready, it misses June.
- From 2027-03-01 to 2027-06-04 it also runs forward as a shadow book: picks recorded each night, no orders sent.

## How it is judged in June

Once, in the same run as version 1, over the same window and against SPY, by the verdict table in `HOLDOUT_PLAN.md`.
With two contestants, luck has two chances, so the pass mark for both is **t 2.24** instead of 2.0. Its random
comparison is 500 random portfolios of the same size.

## Known weaknesses

- The window opened on 2026-12-07 and these rules were written on 2026-12-31. No return from the window was looked at to
  write them, but only the date and this statement show that.
- Published signals get weaker once everyone knows them. Equal amounts in 50 stocks also means smaller companies than
  SPY holds, so version 2 can lose to SPY just because the giants did well. The "average stock" line shows when that happens.
- 25 weeks can catch a broken idea. It can't prove a small edge.

## Change log

| date | change | reason |
|---|---|---|
| 2026-12-31 | written | before any version 2 code or result |
| 2027-01-02 | added "Details the code had to settle" | the code needed exact answers the rules left open; no return had been measured |
