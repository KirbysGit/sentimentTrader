# Notes for AI agents and reviewers (Codex, Cursor / Grok Build, Gemini, Claude)

SentimentTrader is a one-person, free-only research system that tests whether crowd reaction (Reddit, news,
options, insiders...) predicts 5-day stock returns vs SPY. A nightly GitHub Actions run collects data, scores
every input, and runs a $1k Alpaca **paper** book. `docs/ARCHITECTURE.md` is the plain-language map; `CLAUDE.md`
has the working rules.

## Auto-merge

`backend/scripts/ci/auto_merge.py` merges a PR without Colin once it is green, 30 minutes old, has no unresolved
review thread and touches nothing sensitive. **An unresolved review thread blocks the merge**, so leave a finding
open until it is fixed. Add the label `hold` to stop any PR from merging on its own.

## Code Review Rules

Hard rules (a change that breaks one is a P0):
1. Everything stays **free**: no paid data, APIs or services. (One exception Colin chose: the design review
   panel's judge may use his capped OpenAI key. It is outside the trading system.)
2. **Feature freeze** since 2026-12-09: no new inputs (signals). Reliability, plumbing, docs, tests and bug fixes are fine.
3. **Locked holdout** 2026-12-07 to 2027-06-07: no research, tuning or threshold may look at that window
   (`backend/src/i_pipeline/holdout.py` guards it). The final test runs once, from 2027-06-17.
4. Evening steps (`backend/src/evening.py`) must never be able to break the 6 PM data collection: each is wrapped with `_step`.
5. Any change to a stage updates the matching section of `docs/ARCHITECTURE.md` in the same pull request.
6. Tests use synthetic data only, no network: `cd backend && python -m pytest -q`.

Look hardest for (P1):
- Point-in-time leaks: any value used for day D that wasn't public before that evening's decision (timestamps,
  late GitHub starts, refreshed engagement counts, survivorship).
- Silent failures: a step that can return empty or stale data without the health check noticing.
- Secrets: anything that could print or commit keys, or the decrypted data snapshot (the repo is public).
- Multiple testing: a new comparison that isn't counted toward the pass bar.
- Dashboard (`dashboard/`) changes: hold them to `docs/DESIGN_STANDARDS.md`. Flag any listed anti-pattern (glows,
  gradients everywhere, giant icons, emoji, generic card grids, decorative or fake-live animation, color-only
  status) with file and line. Nothing may animate as if running unless it is a user-started, labeled replay.
