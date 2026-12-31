# Money rules: what the real-money autopilot may and may not do

Written 2026-12-31. Colin chose "Yes, SPY only, starting small" that day, as a plan to build toward. **Nothing here is
switched on.** The code today can only reach Alpaca's fake-money site. Real money needs the gate below and a second,
separate yes from Colin.

## What it does

Every week it buys a fixed dollar amount of SPY, the fund that holds the 500 largest US companies. It does this whether or
not our stock picks work. The point is to prove the automation with money that would be sensible in the market anyway.

| Rule | Value |
|---|---|
| What it may buy | SPY only |
| First order | $100, on 2027-03-01 at the earliest |
| Then | $50 a week |
| Most in one order | $100 |
| Most in one week | $100 |
| Most ever put in | $1,000. At the cap it stops buying and holds |
| Selling | never on its own. Colin sells in the Alpaca app |
| Borrowing, shorting, options, crypto | never. An order larger than settled cash is refused |
| Moving money from the bank | never. Colin adds cash himself; if there isn't enough, it skips the week and says so |

The limits live in the code, not in a setting or a secret, so raising one takes a pull request that Colin merges.

## When it must not buy

Any one of these skips the order, logs why and emails Colin:

1. The off switch is on.
2. A nightly data check failed or didn't finish.
3. SPY's price is missing, stale, or more than 10% away from the last close.
4. An order for this week already exists at Alpaca, or Alpaca can't confirm that none does.
5. The account holds something, or an amount, that the autopilot's own record doesn't explain.
6. The market is open, or opens in under 15 minutes (the same window the fake-money book uses).

A skipped week is not made up later with a double order. If the autopilot is unsure, it does nothing.

## Who can do what

- **Colin** opens the live account, adds cash, adds the live key, flips the switch, and approves every change to this page.
- **Claude** can build, test and fix, and can turn the autopilot **off**. It never turns it on, raises a limit or handles
  the live key.
- The live key sits in its own GitHub environment that only the `master` branch can use, apart from the fake-money key. The
  repository is public, so logs never show balances, order sizes or the key.

## The gate: all five by 2027-02-26

1. The drill on fake money, 2027-02-01 to 2027-02-26, ran these exact rules with no wrong, missed or doubled order.
2. We broke the data on purpose and it didn't buy.
3. Colin turned it off from a phone, and it stayed off.
4. An order over each limit was refused, by a test and in the drill.
5. Colin says yes to turning it on, after seeing the first four.

If one fails, the start moves. The rule doesn't.

## How our stock picks could get in

Only through the June test in `HOLDOUT_PLAN.md`: a PASS plus a fake-money record that beat SPY. Their share, and any change
to the $1,000 cap, is a new decision for Colin at that point.

## What it can't protect against

SPY can fall, and has fallen by more than a third within weeks (early 2020). The autopilot prevents missed orders and
mistakes, not market losses.

## Change log

| date | change | reason |
|---|---|---|
| 2026-12-31 | written | Colin's choice; nothing switched on |
