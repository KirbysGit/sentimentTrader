# Plan: a local, trained investment agent for your own holdings

Status: plan only (2026-12-14). Nothing here is built. The rules-based Holdings coach
(`backend/src/n_dashboard/coach.py`, the Coach panel on Scrip) is step 0 and the yardstick the agent must beat.

## What it is

A small assistant that runs on your own PC, knows your holdings and everything this project collects, and each
evening writes a few short suggestions ("NVDA is near your trim line and Reddit talk on it doubled this week; your
plan says trim $1,200 above $X"). It answers follow-up questions in a chat box on Scrip. It never places a trade in
your real account, and it says "do nothing" whenever that is the best answer.

## Two parts, kept separate on purpose

1. **The judgment model (small, numeric, trained here).** Learns *when a suggestion helped*: given a holding, its
   plan levels, crowd and news features, earnings timing and the move so far, how likely is the next 1-3 months to
   reward trimming, adding or holding? Gradient-boosted trees (LightGBM, free) or per-group models: one per sector
   or theme (energy, chips, banks), as already planned for the trading model, so a rule learned on chips doesn't
   steer an energy name. Small, fast, explainable (feature importances, per-case reasons).
2. **The voice (a local language model, not trained from scratch).** Turns the judgment model's numbers into plain
   sentences and answers questions, using only numbers it is handed (retrieval, no guessing). Free options that run
   on a normal PC with Ollama or llama.cpp: Qwen3 8B, Llama 3.1 8B, Gemma 3 (4B/12B), Mistral Small. Fine-tuning,
   if ever, is a light LoRA on our own past suggestions and your thumbs up/down, with free tools (Unsloth, PEFT).
   "Trained from the start" means the judgment model; the voice is borrowed and kept on a short leash.

## What it learns from

- The project's own nightly data: prices, Reddit/Stocktwits/Bluesky talk (mentions, new authors, mood, slang),
  news bursts, earnings dates and implied moves, the stock graph, insider buys, short interest.
- Every coach suggestion, logged with the date, the numbers behind it and what the stock did afterward
  (a "suggestion ledger", like the signal ledger). This starts the day the coach ships, so the agent has months of
  labeled examples before it is trained.
- Your reactions: a thumbs up/down or "did it" on each suggestion (private, stays in the encrypted data).
- Point-in-time history (the S&P and small-cap backfills) to pre-train on many stocks, not just yours.

## How it is judged (before it is ever trusted)

- **Against simply holding.** For each suggestion: the account's result over 1, 3 and 6 months if you had followed
  it vs if you had done nothing, after a rough tax and trading cost. The headline number is "did following the
  agent beat doing nothing", not hit rate.
- **Against the rules coach.** The agent replaces a rule only where it beats that rule on data it never saw.
- **Same discipline as the trading model.** Walk-forward only, no peeking, a luck check for the many things tried,
  and no use of the locked holdout (Dec 7 2026 to Jun 7 2027) until its one final test. Small-sample caveats shown
  next to every number.
- **Shadow first.** It writes suggestions next to the coach's for a few months, scored, before it is shown as the
  main voice.

## Privacy

- Runs on your PC; holdings never leave it except inside the encrypted nightly summary that already exists.
- No hosted AI API sees your positions. If a hosted model is ever used for wording, it gets numbers with tickers
  removed, or not at all.
- The repo is public: no holdings, suggestions or reactions are ever committed; they live in `data/private/`
  inside the encrypted snapshot.

## Steps, in order

1. (Done, Dec 14) Rules coach with plan levels, options and defaults.
2. Suggestion ledger: log every coach card nightly and score it against doing nothing at 1/3/6 months.
3. Thumbs up/down on each card in the Coach panel, stored privately.
4. Local voice: Ollama on the PC turns the coach's numbers into a daily note and answers free-form questions,
   grounded in the summary (no new judgment yet).
5. Judgment model per group (sector or theme), trained walk-forward on the suggestion ledger plus history; shadow
   mode next to the rules.
6. Promote it where it beats both doing nothing and the rules, one rule at a time.

## Costs

All free: open-weight models, Ollama/llama.cpp, LightGBM, the data already collected. The one real cost is your PC
staying on in the evening (or a free GitHub runner for the numeric part; the voice needs the PC).
