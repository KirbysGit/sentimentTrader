# Pre-registration: the 20-day crowd target

Written 2026-12-15, before any result on this target was computed. Colin chose this target on 2026-12-15
("Which single target should every input be graded and combined toward?" -> "20-day crowd excess").
Anything below that changes later gets a dated line in the change log at the bottom, with the reason, and must
not be motivated by data from the locked holdout window (2026-12-07 to 2027-06-07).

## Why one target

Until now the system had one official target (5 days vs SPY on the S&P 500) and several research ones (1, 2, 20, 60
days; vs SPY or IWM; two universes; each lead with its own "home horizon" picked after seeing results). Every extra
horizon is another roll of the dice, inputs judged on different clocks can't be added together, and the paper book
holds up to 28 days while its picks were graded on 5. One target fixes all three.

## The target

For every tradable stock on decision day D:

- **return** from the open on D+1 to the open 20 trading days later (`target20.size_excess`),
- **minus its size benchmark**: IWM for small caps, SPY for S&P 500 names,
- **universe**: S&P 500 point in time plus the small-cap list, price >= $5 and 20-day average dollar volume >= $2M
  on D (the first research run covers small caps only, where crowd effects live; the S&P 500 half follows),
- **graded by** the daily cross-sectional rank correlation (rank IC) between a score and this return, with t from
  non-overlapping 20-day blocks.

1-, 2-, 5- and 60-day results stay in reports as diagnostics. They never pass or fail anything.

## Families (how features combine toward it)

Members are existing features (feature freeze); each is turned into a daily rank z-score, signs applied, and averaged
with equal weight into its family. **Heat is a flag family** (amended 2026-12-16): each member is 1 when the stock is
in the top 10% of that day's names with a positive value (at least 20 such names), else 0, and the family is the
share of its members that flag. Members are never tested on their own. Directions are the expected sign of the
family against the 20-day target.

| Family | Members (sign) | Expected direction | Why |
|---|---|---|---|
| heat (flag) | crowd.top_post_5d, crowd.viral_meme_5d, crowd.meme_x_accel, nlp_meme.reddit_hype_5d, crowd.new_subs_3d, crowd.sub_breadth_3d | **-** | viral peaks, loud meme talk and fast spread mark a top that fades |
| attention | reddit.mentions_z20 (+), reddit.mention_share (+), crowd.posts_accel (+), price.volume_z20 (+) | either (two-sided) | no prior direction |
| news_reaction | reaction.news_shrug_5d (+), reaction.volume_shrug (+) | **+** | news the market shrugged at is under-priced |
| price_context | price.mom_12_1 (+), price.ret_20d (-) | **+** | control: momentum up, last month's move reverses |

**Combined score** = (- heat + news_reaction + price_context) / 3, each family rank-z scored per day; attention is
left out because it has no set direction.

**Pass bar**: 5 tests (4 families + combined), so t >= 2.05 (Bonferroni at 10% family-wise, `evaluate.pass_bar(5)`),
in the expected direction (either direction for attention). Compare: about t 3.0 for the ~85 separate tests today.

Engagement in heat members is **point-in-time**: the first stored observation of each post from a live run
(`target20.first_seen_engagement`), never the highest number seen later. All four heat members are recomputed this
way. A count first seen after the entry open, never stored, or only in an Arctic Shift archive copy (no capture time
is kept) is unknown; the post still counts for mentions and spread. Archive copies appear only in a sensitivity row.

Members planned for after the freeze (not in this registration): first mentions by new authors and
"quiet spread" (new subreddits while the name is not among the loudest), and talk before the first headline (spread);
author track records, newcomer share and euphoria posts (heat); insider cluster buying as its own family.

## How it will be judged

1. **Before the holdout (now)**: `scripts/eval/target20_eval.py` (Actions > nlp-bakeoff > task `target20`) reports
   each family and the combined score on pre-holdout data, plus the viral-peak lead with point-in-time engagement.
   About 14 months of labels, so roughly 14 independent 20-day blocks: descriptive, not a verdict. The heat
   direction was suggested by pre-holdout research (viral peak t -5.6 at 20 days), so its pre-holdout result is not
   independent evidence.
2. **On the holdout (once, from 2027-06-17)**: proposed as the deciding test, alongside the 5-day rule in the open
   holdout plan (PR 36), the combined score above on the 20-day target. It decides only once Colin confirms that
   change to the holdout plan; until then the holdout plan's own rule stands.
3. The live system (status, ledger, picks, paper book) keeps the 5-day label until the holdout is scored.

## Change log

- 2026-12-15: written. Target, universe, benchmark, families, members, signs and pass bar as above.
- 2026-12-15 (before any result was read; the first research run was cancelled unread): code review found that two
  heat members still used max-ever engagement, archive copies were treated as captured at posting time, an empty
  point-in-time set fell back to stored values, and delisted names' last real day kept a 20-day label. All four fixed;
  the rules above now say so. Target, families, members, signs and bar unchanged.
- 2026-12-16 (Colin's choice, made **after** reading the first pre-holdout run, Actions run 49664484129): spread
  (new_subs_3d, sub_breadth_3d) moves into heat, because more spread went with *worse* 20-day returns (family t -2.3,
  the wrong way for "+"), matching the earlier small-cap finding that spread did not hold up; and heat becomes a
  top-10% flag family, because the viral-peak effect is an event (top 10%: t -4.2 at 20 days) while the heat gradient
  was weak (t -1.6). Combined becomes (- heat + news_reaction + price_context) / 3; 5 tests, bar t 2.05. These
  changes were chosen on the pre-holdout sample, so pre-holdout results for heat and combined are now **in-sample**;
  the holdout (never looked at) is the real test. News reaction and price context also went the wrong way and were
  left unchanged on purpose: one look at 14 months is not enough to flip every sign.
