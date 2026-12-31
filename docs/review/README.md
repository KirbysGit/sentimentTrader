# The daily self-review

Every morning Claude reads last night's run, finds the weakest link between us and the goal, and leaves with one
action. Colin approved this design on 2026-12-31. Background: `docs/ARCHITECTURE.md`, "Daily self-review".

## Work backwards from the goal

**Goal: invest autonomously, and make money doing it.** Each line needs the one below it.

1. Real money is invested automatically, by rules, with limits.
2. To allow that: proof that the picks beat simply holding the market, after costs (the locked test, scored once from
   2027-06-17).
3. To have picks worth proving: signals that hold up on data they never saw.
4. To find those: experiments, one a week, on inputs that measure how the crowd reacts.
5. To run those: clean, on-time, deep enough data.

The review names the **weakest line today** and says why. Think big, act small: one action a day.

## The questions

Every day:

1. What is the single biggest bottleneck today, and is it the same as yesterday?
2. What got worse or went quiet, even if the run was green?
3. Which open action is overdue, and why?
4. What did we learn, and what does it change?

Plus one "why do we do it this way?", by New York weekday:

| Day | Decision challenged | For example |
|---|---|---|
| Mon | Goal and benchmark | Why SPY? Why 5 days live but 20 in research? |
| Tue | Inputs | Which input earns its place, and which only adds noise? |
| Wed | Reading the crowd | Are we reading the reaction, or just the tone? |
| Thu | Trading rules | Do stops, sizes and assumed costs match reality? |
| Fri | Data and timing | What arrives late, thin or from one fragile source? |
| Sat | Efficiency | What do we run or maintain that nothing uses? |
| Sun | Roundup | Did last week's actions work? Which experiment is next? |

Each answer needs evidence (a number, a file, a run) and ends in **keep, fix, test or park**.

## How to run it

1. `python3 backend/scripts/review/nightly_facts.py` gathers the facts. A part listed under `missing` is a finding, not
   something to skip over.
2. Read the open `Daily review log` issue: yesterday's entry, and whether today's bottleneck has been named before.
3. Answer the questions. Check claims in the code or the run, not from memory.
4. Act on at most one thing:
   - **fix**: something broken or unsafe. Open a pull request, or an issue if it is bigger than a day.
   - **test**: add it to the ideas list in `EXPERIMENTS.md`.
   - **keep / park**: write the reason in the log.
5. Every action that isn't finished today is a GitHub issue labeled `review-action`, whose body starts with
   `Due: YYYY-MM-DD`. Must-fix items from the weekly AI review become the same kind of issue, unless already covered.
   Close an issue only with a link to what resolved it.
6. Add one comment to the `Daily review log` issue: date, weakest line, bottleneck, what slipped, the "why" answer with
   its evidence, the action.
7. Send Colin a note of five lines or fewer, in plain words: no t-stats, no file names. Say it plainly when nothing
   changed.

On Sundays, also run that week's experiment by the rules in `EXPERIMENTS.md` and include the result in the note.

## Hard limits

- **Blind to live results.** Never open or ask for how signals, picks or the paper book have done since 2026-12-07:
  not the dashboard, the encrypted snapshot, or the evening report. That window is the locked test.
- **No live rule changes before the test is scored.** No change to an input, threshold, weight or trading rule because
  it looks better. Breakages and safety gaps can be fixed any day, and are logged in `docs/HOLDOUT_PLAN.md`.
- **Money, trading, keys and the locked test wait for Colin**, however small the change.
- **Everything stays free.** The feature freeze holds for the live system: no new inputs. Version 2 is separate and has its own
  rules (`docs/VERSION2_PREREG.md`, pull request 66).
- **Public repo.** Never write holdings, live returns or personal details in an issue, a log or a pull request.
- The same bottleneck three days running with no action goes to Colin as a decision.
