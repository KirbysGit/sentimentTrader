# How rtsa / sentimentTrader works

A plain-language map of the whole system, from raw data to the nightly report. It is written so you can
explain the flow to someone else in a few minutes, and so the weak spots are easy to point at.

**Keep this file current.** Any change to a stage (new input, new rule, new threshold, new step) updates
the matching section here in the same pull request.

Last updated: 2027-01-02 (**version 2 on all six signal groups**: the first run on GitHub's full data scores every S&P 500 stock that has a price, counts only, no returns; on the way the financials loader learned the splits of delisted companies and stopped mixing up companies that share a ticker; earlier the same day: **version 2 blend**: the code that adds version 2's signals into one score per stock and picks the 50 names, not run on returns yet; earlier the same day: **version 2 financials** now recover reports that SEC's feed lists under a subsidiary; earlier, 2027-01-01: **S&P 500 member list**: the free source renamed its file in December, so the weekly refresh had quietly stopped; the new name is now tried first (members since 2018 are identical); **version 2 financials** checked on every S&P 500 member, with two loader fixes (annual profit under another tag, mistyped share counts); earlier, 2026-12-31: **Company financials for version 2**: a loader for SEC filing numbers as they were known on each day (`src/o_version2/financials.py`, section 2e), kept out of version 1 and not run nightly yet; earlier the same day: **Version 2 and money rules, written down first (documents only)**: `docs/VERSION2_PREREG.md` fixes the recipe of a second, separate stock picker (many weak signals added together, company financials, 50 names) before any of it is built; `docs/HOLDOUT_PLAN.md` adds it as a second contestant in June's one-time test (bar t 2.24 for both if it is entered) while version 1 stays frozen; `docs/MONEY_RULES.md` sets the limits and the gate for a small real-money SPY autopilot from March 2027 at the earliest, not switched on; auto-merge now treats these rule documents as sensitive; the same day: **Daily self-review**: every morning Claude names the weakest link between the system and the goal and leaves with one action (fix, test, keep or park), plus one pre-registered experiment a week on pre-holdout data against a fixed bar of t 2.64; it is blind to live results on purpose; `docs/review/`; the nightly now prints the agent log's public half in its run log, and the weekly AI review goes red when no reviewer answers; **failed data checks now stop the paper book from rebalancing** (exits and the drawdown brake still run); **four yardsticks** on the Paper book page: SPY, IWM, the average S&P 500 stock and random picks; the same day: **Quiet fades caught**: a social collector that still says ok or partial but brings back under a third of its usual rows (median of its last 14 earlier runs, ok runs first; never for collectors that usually bring back under 50) now makes the nightly health WARN, and 3 such nights in a row email once a week; Bluesky fell from ~1,700 rows a night to under 100 from Dec 22 while every run stayed green; tonight's **earnings calendar** now comes from Nasdaq, then **Alpha Vantage's free calendar** (optional `ALPHA_VANTAGE_API_KEY` secret; Nasdaq has timed out from GitHub's runners every night since Dec 17), then the Yahoo dates on disk, and the health check warns (3 nights: email) when only the Yahoo dates were left; **Bluesky** asks less per night (60 cashtags instead of 120, 1 s between queries, at most 20 unread windows paid back a page each) and the public log says why a collector stopped (rate limit and its announced limit, HTTP status); earlier, 2026-12-21: **Auto-merge for safe PRs**: `.github/workflows/auto-merge.yml` merges an open PR on its own once every check is green, Codex has had 30 minutes, no review thread is open and the design review (if labeled) approved, but only when it touches nothing sensitive (workflows, secrets or keys, the model / signals / paper book / evening loop, the holdout guard, dependencies, agent rules); sensitive PRs get `needs-colin` and wait for Colin; earlier the same day: **Image reader**: the nightly social step now reads the text off gain, loss and position screenshots (free RapidOCR, pictures never stored) and the Sources page shows what screenshots say and what people are riding; earlier the same day: **worst month in the backtest report**: every backtest row now shows its worst calendar month vs SPY, net of costs, in the monthly re-check report and the holdout final test; reporting only, the frozen procedure and the flat 5 bps cost are unchanged; earlier the same day: **holdout test rules written down in advance**: `docs/HOLDOUT_PLAN.md` pre-registers June's one-time final test: what is tested (the frozen procedure, every input minus the benched judges), the target (5-day return vs SPY), the single deciding strategy and its pass bar (t 2.0 and beating 95% of random portfolios, with PROMISING / FAIL / NO TRADES verdicts), the paper book vs SPY check before any real money, and what happens after each verdict; no code changed; earlier the same day: **Cense rebrand, first pass**: the dashboard and emails are now **Cense** (Carbon theme: charcoal surfaces, antique brass for brand, selection and the primary series; brand kit in `dashboard/brand/`), and the Overview is an open metric strip plus a briefing column and a side column; no data, route, storage key or encryption changed; earlier, 2026-12-19: **Coach says what to do**: one "Do:" line per card with the price level, a "Today" line at the top of the Coach, and the same instruction under each line of the holdings email; earlier, 2026-12-15: **one goal signal (research only)**: a pre-registered 20-day crowd target (next open to 20 trading days later, minus IWM for small caps or SPY for S&P 500 names) that every input is graded and combined toward through four family scores (heat as a top-10% flag that includes spread) and one combined score (5 tests, bar t 2.05), plus a re-test of the viral-peak lead with point-in-time engagement (it survives); `docs/TARGET_20D_PREREG.md`, `src/i_pipeline/target20.py`, nlp-bakeoff task `target20`; live system unchanged; earlier the same day: **watchdog false alarm fixed**: GitHub started the Dec 14 nightly 17.5 h late, past the watchdog's 14 h wait, so it cried "missed" on a night that ran fine; the wait is now 22 h, each of the last two slots is checked on its own (a skipped night can't hide behind a later good run), and its heads-up email works again (its checkout lacked the email module since the Scrip emails); earlier, 2026-12-14: **Holdings coach**: the Portfolio heads-ups become suggestions in a Coach side panel (open it from any page): for each flag what it means in dollars, the options with their trade-offs, one suggested default and when doing nothing is right; a plan per stock set ahead of time (add below, trim above, review below) to enter as Fidelity price alerts; Reddit talk building on a name you hold; question chips answered from your own numbers; built by `src/n_dashboard/coach.py` from fixed rules, display only, inside the encrypted summary, feeds nothing; the trained local agent is planned in `docs/LOCAL_AGENT_PLAN.md`; earlier the same day: **Reddit beyond tickers**: the Sources page reads Reddit as a crowd, not only as tickers: each post gets a kind (gain, loss, YOLO, research, question, meme, chart, news) from fixed rules, and the Reddit view shows the crowd's mood (the mix of kinds against normal, image share, new faces), the most-engaged win / loss / YOLO posts, and talk about a fixed list of themes against the fund each lines up with; the social archive now also keeps each post's image links (links only) for reading screenshots later; display only, four research candidates listed for after the holdout; earlier the same day: **Look inside a source**: on System > Pipeline the Collect boxes carry their service's mark (bundled, never fetched), and Reddit, Alpaca news and the Social archive open a sub-map of what is inside: which subreddits, their newest posts and comments, every reading step and what each feeds, a then-and-now table against the first SentimentTrader, and a 12-step **walk through a real post** that runs the live ticker finder, collision check, slang reader and hype rules on it and shows the stored model scores; built by `src/n_dashboard/inside.py`, display only, feeds nothing; post text now ships inside the encrypted summary, still no authors; earlier the same day: **Source views and the preventative standard**: a new Research > Sources page goes deep on each input: all 22 subreddits we pull (7 feed the Reddit input, 15 stored for research) with each one's activity against its own normal, its voice (meme language, hype, research, questions, news links, gain and loss screenshots, bullish or bearish lean), top flairs, what it is talking about and its most-engaged posts; an **early spread** list of names that are not loud yet but turn up in 3+ subreddits in 3 days, with how many different people, which subreddits are new to the name and whether the talk came before the first headline; the same idea for Stocktwits, Bluesky (names found only by the phrase search) and news ("the crowd got there first"); built by `src/n_dashboard/sources.py`, display only, feeds nothing; the standard **preventative, not responsive** is written down below and on the pipeline map, and the per-subreddit and early-spread ideas are listed as research candidates for after the holdout; earlier the same day: **Market page on Scrip**: one page for the market's voice instead of one table per platform: SPY and its sub-markets (small caps, Nasdaq 100, chips, the 11 sector funds, the crowd's 10 favorite names) against SPY with each one's share of the talk, a "worth attention" list that folds Reddit, Stocktwits and Bluesky together (loudest, or talked about at least 2x normal; most platforms first), the top 10 news stories since the previous close (same-story headlines grouped) each paired with how its stocks traded against SPY, and the session's biggest moves with what came with them (news, crowd, both or neither); built by `src/n_dashboard/voice.py` from fixed hand-set rules, display only, feeds nothing (freeze and holdout untouched); one line on the Overview; the social archive and Market voice are now on the pipeline map; earlier the same day: **email only when something needs you, everything else to an agent log**, and every email is now a designed Scrip email (HTML + plain text, light and dark): email now goes out only for a red night, something broken 3 nights running (at most once a week per issue), concentration or a holding 15%+ vs SPY in 5 days (short, at most 6 lines) and a 4-line Sunday summary; news bursts, sector swings, earnings dates, 10-15% moves, Reddit spikes, warnings, social counts and research jobs go to `data/reports/agent_inbox.jsonl` + `agent_digest.json` (public, counts-only copy uploaded as the nightly's `agent-digest` artifact); **Bluesky backfill fix**: it was never blocked, it ran twice (Dec 11, by hand) and stopped on Bluesky's rate limit after ~30 s of retries; it now waits for the rate-limit window to reset, slows down before running out, retries Bluesky's 502s longer and skips that one week instead of stopping, and a limit that outlasts the run is "paused" (resume next run), not "blocked"; earlier, 2026-12-13: **plain-language notes on the pipeline map**: every component on System > Pipeline has a small (i): hover for why it is in the system, click for the full note in the inspector (what it is, why it's here, what it can and can't tell us, and an honest status such as "no edge yet", "watching" or "stand-in"); written once in `dashboard/pipeline.js` (`about`), and a test refuses a component without one or with quant jargon in it; the Russell 2000 node now says the stand-in list is in use; data pipelines untouched; earlier the same day: **company logos and motion on Scrip**: logos beside tickers, fetched at build time from a free GitHub icon set and shipped inside the encrypted summary so the browser never asks a third party about your holdings (monogram for funds and misses); numbers fade up, chart lines draw in and bars grow the first time a page opens, the active tab slides, a static loading skeleton, all off under reduced motion; data pipelines untouched; earlier the same day: **paper order window**: GitHub starts the 6:17 PM ET nightly 12 h late, so the paper orders went in under an hour before the 9:30 AM open; every paper order now passes a check against Alpaca's own clock and calendar first (`src/h_trade/timing.py`): orders go in only while the market is closed, at least 15 minutes before the open of the session right after the signals' session, and only once per session (order ids carry that session, so a re-run or a run whose data push failed can't send them twice); a run that is too late or missed its session places nothing, logs why, shows a "paper orders" warning on the health check and retries the rebalance next run; the paper step's "today" is now the market session the run belongs to, not the runner's date, so the Friday rebalance no longer depends on how late GitHub starts the run; no model, input or signal logic changed; earlier, 2026-12-11: **social archive, storage only**: a new nightly workflow step (after the evening steps, before the health check) stores whole Reddit posts and comments with author ids from 22 subreddits (every flair), Stocktwits public streams and Bluesky cashtag search, each in monthly encrypted files of their own, feeding nothing live until the holdout ends; a research **social variant bake-off** scores plain mentions vs attention (who and how many new people) vs tone vs tone relative to each author through one funnel; Reddit author ids backfilled from Arctic Shift; a **weekly digest** email on Sundays; earlier the same day: **Pipeline Explorer** replaces the static Flow map on System > Pipeline: a pannable, zoomable canvas drawn from one definition file (`dashboard/pipeline.js`), four tinted stages, node shapes by type, a right-hand inspector (overview, data, history, code), search, minimap, collapsible stages and a labeled Replay of the last run (the only place anything moves); `docs/DESIGN_STANDARDS.md` lists the visual anti-patterns to avoid and the design review panel now checks dashboard changes against it; data pipelines untouched; earlier the same day: **dashboard rebranded as Scrip and simplified**: Glacier brand kit (logos, tokens) in `dashboard/brand/`; five top-level sections (Overview, Portfolio, Paper book, Research, System); the Overview answers only how the money is doing against SPY, what needs attention, what changed tonight and what you hold, with everything else one click away; green and red reserved for returns; data pipelines untouched; earlier, 2026-12-10: **design review panel**: `.github/workflows/design-review.yml` has Gemini and a skeptic model review any PR labeled `design-review`, and a GPT judge (free gpt-oss-120b on Groq, or OpenAI if a key is set) approves or lists must-fix items, up to 3 rounds, plus a weekly whole-design issue; `AGENTS.md` gives Codex and Cursor the review rules; earlier the same day: **late-start timing fix**: GitHub starts the 6:17 PM ET nightly 4-13 h late, usually the next morning, so options and earnings-calendar snapshots were filed under the next day (Friday's under Saturday, which the input builder skipped); they are now filed under the market day they follow (`fetch.session_day`, or the live day if fetched after the open), old options rows are moved by their real fetch time, and price bars for a session that hasn't closed yet are dropped so a run that starts after the 9:30 AM open can't file a half-day "close"; earlier: watchdog no longer cries wolf when GitHub starts it, and the nightly, many hours late: a schedule only counts as missed once it is 14 h old; earlier: dashboard Flow tab is now an **always-there map of the whole project** ("How it flows", second tab; Overview is the landing page again), numbered like this doc with tonight's lights laid on top when there is data, plus cache-busting so an old app.js can't blank it; earlier: one-input data checks shown as warnings, not failures; earlier the same day: dollar-volume inputs no longer -inf for names with no trades, the first FAIL the nightly data checks caught; earlier, 2026-12-09: Reddit archive **fold-in in chunks**: `reddit-archive` workflow folds downloaded archive days into the cloud data a few at a time (13:40 and 17:40 UTC), resumable via `data/reddit_archive_folded.json`, never running alongside the nightly; earlier the same day: dashboard **Flow** tab, now the landing page: the night as seven stages, Collect, Read, Inputs, Test, Picks, Trade, Results, each with one count, ok / warning / broke and 14 nights of dots, plus a **bottleneck** callout; earlier the same day: reliability before the feature freeze: the `conviction` NLP judge **benched** (its 8 inputs out of the tested set, logged in the holdout change log); a nightly **health check** (0 Reddit posts, a crashed stage or step, a stale feed) that emails a heads-up and shows a dashboard banner, plus an afternoon **watchdog** for runs that never started or died early; **delisted companies** added back into the small-cap universe (Tiingo list + Alpaca prices; 913 joined it) and the viral-peak lead re-tested on it: unchanged, -1.6% vs SPY over 5 days, t -3.6; earlier, 2026-12-08: My holdings: **funds looked through** (VOO/QQQ sectors and top holdings count toward your names), a **too concentrated** heads-up (one sector or theme above 40%), and **Coinbase balances** from a View-only key, display only; earlier: dashboard **My holdings** tab: your own long-term positions (watch only) with sector exposure on the graph and nightly heads-ups, optional email; earlier: **SentimentTrader dashboard** (stage 11): a static site on GitHub Pages fed by an encrypted nightly summary; earlier the same day: two WSB-trained NLP judges, `wsb` and `conviction` (stage 2b); reused free tools: **luck tests** next to the pass bar (false discovery rate with
statsmodels, data-snooping test with arch) plus a research re-rank of every near-miss; nightly **data checks** with
pandera; **Alpaca daily bars** fill prices Yahoo fails to return; earlier the same day: stock relationship **graph**: industry, co-movement, 10-K supply-chain and shared-director
layers, turned into 22 neighbor inputs, plus 14 **domain** inputs (sector and sub-industry as their own series); earlier: small-cap test universe: point-in-time Russell 2000 from free iShares files; nightly
small-cap **leads watchlist** with per-pick confidence and self-weighting leads, feeding the discovery sleeve;
earlier: WSB slang reader + `meme` judge, `crowd` spread input, 1- and 2-day research labels;
earlier: alternative inputs: reaction, Wikipedia page views, FINRA short interest, SEC insider
buying and congressional trades by filing date, plus event studies and a feature dictionary; earlier: NLP bake-off
(zero-shot and the small LLM benched after the first cloud run), discovery watchlist, segment weights, confidence and the multiple-testing bar,
exit and risk rules option B, discovery sleeve in the paper book).

---

## The idea in one paragraph

We don't trade the news itself. We trade **how the crowd reacts** to it. Every evening the system
collects what people are saying (Reddit, news headlines), what they look at (Wikipedia), who is positioned
how (short sellers, insiders, members of Congress) and what prices did, turns that into a few dozen
numbers per stock ("inputs"), and asks one question of each input: *does a higher value line up with a stock
beating SPY over the next 5 trading days, on data it has never seen?* Only inputs that clear that bar are
combined into picks. Every input also keeps a live paper record, and inputs that keep losing get turned
down. When nothing clears the bar, which is the case today, we simply hold SPY.

## Standards

**Preventative, not responsive (2026-12-14).** A news story is the market reacting; by the time a headline exists,
the crowd that matters has usually moved. The system should look for what builds *before* the story: where
attention starts, how it spreads from one community to the next, and who is doing the talking. In practice:

- every source view on Cense (Research > Sources) says, per name, whether the talk came **before** the first
  headline ("talk first") or **after** it ("after the news"), and flags names whose price has already moved;
- a new input or lane is described by *when* it fires relative to the news (leading, reacting or context), and an
  input that only fires after the headline is treated as a reaction measure, not a lead;
- news stays in the system, but as the yardstick for timing and reaction (how the market took a story), not as
  the thing we try to be early on.

This is a lens for choosing and reading inputs, not a result: nothing has shown yet that early talk beats SPY, and
the ideas below are tested only on pre-holdout history (see "Research candidates from the source views").

## The flow

```mermaid
flowchart TD
    subgraph IN["1. Inputs (free, collected at 6 PM ET)"]
        R[Reddit posts<br/>7 subreddits]
        SA[Social archive, storage only<br/>wide Reddit + comments, Stocktwits,<br/>Bluesky, author ids]
        N[Alpaca news<br/>headlines]
        P[Yahoo prices<br/>S&P 500 + SPY]
        E[Earnings dates<br/>+ calendar]
        M[Macro<br/>VIX, rates, oil]
        O[Options<br/>snapshots]
        A[Alt data<br/>Wikipedia views, short interest,<br/>insider + Congress filings]
        G[Stock graph<br/>industry, co-movers,<br/>10-K supply chain, shared directors]
    end
    SA -. "research only until the holdout ends" .-> VB["2d. Social variant bake-off<br/>mentions vs attention vs tone<br/>vs tone relative to the author"]
    R & N --> NL["2b. NLP judges<br/>VADER, hype rules, FinBERT,<br/>zero-shot, small LLM<br/>tone + hype per text"]
    NL --> F
    IN --> F["2. Feature store<br/>~50 inputs per stock per day<br/>point-in-time S&P 500"]
    F --> L["3. Label<br/>5-day return vs SPY<br/>from the next open"]
    L --> V["4. Input scoring<br/>monthly walk-forward<br/>PASS needs t above a rising bar"]
    V --> C["5. Combine passing inputs<br/>IC weights x ledger weights<br/>x segment weights"]
    C --> PK["6. Tonight's picks<br/>top 10, or hold SPY"]
    PK --> LG["7. Signal ledger<br/>every input's own live record<br/>scored 6 days later"]
    LG -- "keeps losing: weight down / parked" --> C
    LG --> CF["8. Confidence<br/>edge estimate + range<br/>confidence log"]
    PK --> PT["9. Paper trading<br/>$1,000 book in Alpaca paper<br/>sizing, stops, time exits"]
    R & N --> D["Discovery watchlist<br/>names outside the S&P 500<br/>with accelerating attention"]
    D --> DS["Discovery record<br/>scored vs SPY<br/>kept apart from core ledger"]
    DS --> CF
    D -- "max 20% of book, $40 a name" --> PT
    SC["Small-cap universe<br/>point-in-time Russell 2000<br/>iShares IWM month-ends"] --> LD["Leads watchlist<br/>insider clusters, new-subreddit spread,<br/>news shrug, viral-peak AVOID"]
    LD -- "own record per lead:<br/>losing lead benched" --> LD
    LD -- "max 3 a night, ranked first<br/>in the discovery sleeve" --> PT
    CF --> RP["10. Evening report<br/>data/reports/latest.md"]
    PT --> RP
    LG --> RP
    RP --> DB["11. Dashboard (Cense)<br/>encrypted summary -> GitHub Pages<br/>overview, portfolio, paper book, research, system"]
```

If the diagram doesn't render where you're reading this, the same flow in words:

1. **Inputs** are collected every evening (Reddit, news, prices, earnings, macro, options, plus alternative
   data: Wikipedia page views, FINRA short interest, SEC insider filings, congressional trade filings).
2. They become a **feature store**: one row per stock per day, ~70 numbers each. Reddit posts and headlines
   are also read by several **NLP judges** (word lists, finance BERT, a small LLM); each judge's
   tone and hype scores become inputs of their own, so the judges compete on the same test (the bake-off).
3. Each row gets a **label**: how much the stock beat or lagged SPY over the next 5 trading days.
4. **Input scoring** tests each input on months it never saw. Only inputs above the bar PASS.
5. Passing inputs are **combined** into one score per stock, adjusted by each input's live record and by
   stock segment (size, sector, market regime).
6. The top 10 are **tonight's picks**. If nothing passes, the pick is "hold SPY".
7. The **signal ledger** records every input's own top-10 picks every night and scores them 6 trading
   days later. That record turns weights up or down (the self-correcting loop).
8. **Confidence** turns each record into "how sure are we, and what range of edge", and logs every change.
9. **Paper trading** follows the picks with a $1,000 book in a fake-money Alpaca account, with sizing
   limits, stops for small names and time-based exits.
10. The **evening report** says what was predicted, what happened, and what changed.
11. The **dashboard** (Cense, formerly Scrip) shows the same night at a glance. Its **Pipeline Explorer** (System > Pipeline) is a
    pannable map of every component with these same step numbers (always, data or not), adds last night's count
    and a health light when there is data, can replay the run, and names the bottleneck. The other tabs show run status per step, the paper
    book vs SPY, every input's verdict and live record, the hype lists, and the stock graph.

Off to the side, the **discovery watchlist** looks for lesser-known names outside the S&P 500 whose
mentions are accelerating from a quiet base. It keeps its own research record, and its picks also trade in
a small, separately capped discovery sleeve of the paper book. Next to it, the **leads watchlist** combines the
four "near-miss" inputs on a point-in-time small-cap universe (Russell 2000) into a nightly shortlist with a
confidence per pick; its picks trade first in the same sleeve, and each lead is turned down if it keeps losing.

## When it runs

One scheduled job at **6:17 PM New York time** (23:17 UTC) on GitHub Actions' free runners: `backend/src/orchestrator.py`
(`.github/workflows/nightly.yml`). It no longer needs Colin's PC. `backend/data/` is kept between runs as encrypted
snapshots on the `data-store` release (`backend/scripts/ci/data_store.py`, 10 nights of backups). Details: `backend/CLOUD.md`.

Side job: `.github/workflows/reddit-archive.yml` (13:40 and 17:40 UTC, in the nightly's concurrency group so the two never overlap) folds old Reddit
days downloaded from the free Arctic Shift archive into the same data, oldest first, within a time budget per run.
The archive download itself runs on a PC (`backfill_reddit_archive.py --gaps-only`) and is uploaded once as an
encrypted inbox (`data_store.py inbox-push`). Finished days are recorded in `data/reddit_archive_folded.json`, and the
push also uses `--expect-base` (refused if another snapshot appeared since the pull) as a second guard; refused or
lost days are simply redone next run. Weakness: it can only fill days the archive has, and archived engagement counts are lower than live ones.

| step | what | can it break collection? |
|---|---|---|
| collection (stages 1-4) | Reddit posts, processing, prices | it *is* collection |
| dashboard (workflow steps after the data push) | encrypted summary + static site to GitHub Pages | **no**: runs after the data is saved, `continue-on-error`, deploy is its own job |
| evening steps (`src/evening.py`) | snapshots, nlp, altdata, graph, model, dictionary, checks, segments, ledger, discovery, smallcap, leads, confidence, paper, shadow, report | **no**: each step is wrapped on its own, runs after collection, and a failure only marks that step FAILED in the report |
| health check (workflow step before the data push) | `scripts/ci/health_check.py` -> `src/n_dashboard/health.py`: evening steps all ran, Reddit posts vs the last 14 runs (0 = FAIL, under 25% = WARN), subreddits that refused (a login failure looks like every one answering 401), crashed collection stages, raw feeds fresh, tonight's data checks, social collectors far below their usual rows (under a third = WARN), an earnings calendar from the Yahoo fallback only (WARN). Saves `data/reports/health_latest.json` + `collection_history.csv`, emails a heads-up on any FAIL (optional `ALERT_*` secrets), dashboard shows a banner. `run_summary.py` turns the run red on FAIL | **no**: `continue-on-error`, after collection |
| early-failure heads-up | if the run dies before the data pull (install, secrets), one email right away | **no** |
| watchdog (`.github/workflows/nightly-watchdog.yml`, 17:40 UTC) | `scripts/ci/watchdog.py` reads the nightly runs from GitHub's API: no run for either of the last two schedules more than 22 h old, each slot checked on its own so a skipped night can't hide behind a later good run (GitHub often starts the nightly, and the watchdog itself, 5-18 h late; Dec 15 2026 the nightly started 17.5 h late, so a younger slot waits for the next day's check), still running after 6 h, ended before its own checks, or workflow disabled -> email + red. Also calls "enable workflow" on both schedules daily, so GitHub's 60-days-without-activity rule can't switch them off during the freeze | separate workflow |

**Design review panel** (`.github/workflows/design-review.yml` -> `backend/scripts/review/panel.py`, stdlib only,
separate from the nightly and its data). Claude opens a change as a PR with the label `design-review`; on that and
every later push, reviewer A (Gemini API, free) and reviewer B, a skeptic (Cursor / Grok Build CLI only if a
pinned install is added back, since its installer is an unpinned script and the job holds keys; else a second free model on Groq, else Gemini again with the skeptic's brief), read the PR text, the diff, `AGENTS.md` and the
bottlenecks list below. A judge (OpenAI when `OPENAI_API_KEY` is set: Colin's paid key with a monthly cap, about 1 cent a round, first of `gpt-6.2-sol` / `gpt-6.1-sol` / `gpt-6.1-terra` it can use; else gpt-oss-120b, OpenAI's open-weight model,
on Groq's free tier) reads the PR text and both reviews and returns approve / revise / reject with a must-fix list,
posted as one PR comment. Claude fixes and pushes; after round 3 without approval the PR gets `needs-colin` and the
panel stops (only its own bot comments count as rounds). First real run: PR 31, 2026-12-11, verdict revise; Gemini
invented a missing import three times, so the OpenAI judge now gets the diff to check claims against.
Sundays 15:00 UTC a whole-design pass opens an issue with ranked flaws. All keys are optional secrets; with none it
does nothing. `AGENTS.md` carries the same rules for Codex reviews (ChatGPT plan) and Cursor. Weaknesses: free-tier
limits are small (Groq ~8k tokens a minute, so the judge never sees the diff and reviewer B sees a cut one); Gemini's
free tier may use prompts for training (only public code and docs are sent); model names drift, so they are env
settings at the top of `panel.py`; the models advise only and can't merge.

**Auto-merge** (`.github/workflows/auto-merge.yml` -> `backend/scripts/ci/auto_merge.py`, stdlib only, added
2026-12-14 at Colin's ask: "auto merge if it's not like keys or anything being updated"). Every 30 minutes, and when
tests or the design review finish, it looks at each open PR and squash-merges it only when all of these hold: it
comes from this repository (no forks) and has no `hold`, `needs-colin` or `do-not-merge` label; GitHub says it merges
cleanly; every check on its newest commit is green, `tests` included; Codex is not mid-review and either finished
reviewing that commit (read from its own summary comment) or the commit is at least 30 minutes old; no review thread is unresolved and no review asks for changes; with the `design-review`
label, the newest panel comment posted by the Actions bot came after that commit and its verdict heading says approve. Then the change itself must be safe: nothing
under `.github/`, no `AGENTS.md` / `CLAUDE.md`, no dependency files, nothing in the money path (`evening.py`,
`orchestrator.py`, `c_features`, `e_merge`, `f_train`, `g_predict`, `h_trade`, `i_pipeline` with the holdout guard,
`j_ledger`, `k_discovery`), not `data_store.py` (encryption), the holdout, version 2 and money rule documents, the review panel or the auto-merge script itself, no
file named like a secret or key, and no added line that reads the environment or mentions secrets, keys, passwords,
tokens or authorization. A ready but sensitive PR gets `needs-colin` and one comment saying why. After merging a site
change it starts the dashboard workflow (a merge made by the Actions token doesn't start push workflows), and it holds
site changes while a nightly is running (a nightly that started before the merge would republish the old site).
Review threads are read page by page and a page that can't be read blocks the merge. Weaknesses: the secret-line check is a word list, so it is deliberately over-cautious (dashboard code that mentions
the passphrase waits for Colin); "Codex had 30 minutes" is a wait, not proof Codex reviewed; a merged PR's own
`tests` run on master is not started (the PR's run already passed on the same code).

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
| Prices | daily OHLCV for every S&P 500 member since 2017 + SPY | free (yfinance; names Yahoo doesn't return are filled from Alpaca's free daily bars) | `src/i_pipeline/fetch.py` |
| Membership | which stocks were in the S&P 500 on each date | free (GitHub CSV; if the file moves, the last copy is carried forward and only the run log says so) | `src/i_pipeline/membership.py` |
| Earnings | past dates + EPS surprise, and a nightly 2-week calendar | free (yfinance, Nasdaq, Alpha Vantage free key as backup) | `fetch.py` |
| Macro | VIX, yield curve, credit spreads, dollar, oil, 10-year | free (FRED, Yahoo fallback) | `sources/macro.py` |
| Options | nightly IV, put/call, skew per stock | free (yfinance), **no history**: we build our own | `fetch.py` |
| Sectors | GICS sector per S&P 500 stock | free (GitHub CSV) | `src/j_ledger/segments.py` |
| Insider trades | SEC Form 4: open-market buys/sells by officers and directors, since 2017 | free (SEC quarterly datasets + daily EDGAR; needs a contact in `RTSA_SEC_USER_AGENT`) | `alt/insider.py`, `sources/insider.py` |
| Congress trades | House periodic transaction reports (PDFs) since 2016, by **filing date**; Senate off by default | free (House Clerk; Senate eFD only after you accept its terms yourself, `RTSA_SENATE_EFD=1`) | `alt/congress.py`, `sources/congress.py` |
| Wikipedia | daily page views per company article since 2015-07 | free (Wikimedia API) | `alt/wiki.py`, `sources/wiki.py` |
| Short interest | FINRA short shares + days to cover, twice a month since 2017-12 | free (FINRA API) | `alt/short_interest.py`, `sources/shorts.py` |
| Social archive (storage only) | whole Reddit posts + comments with author ids (22 subreddits, every flair), Stocktwits messages (author id, self-labelled Bullish/Bearish), Bluesky posts (author DID, cashtags); feeds nothing live until the holdout ends | free (PRAW, Stocktwits public v2, Bluesky AT Protocol) | `src/a_social/` (section 1b) |
| Stock graph | GICS sub-industries; directors and officers per company (SEC Forms 3/4/5 data sets, since 2017); customers, suppliers, partners and competitors named in 10-Ks (since 2018) | free (GitHub CSV, SEC; needs `RTSA_SEC_USER_AGENT`) | `src/m_graph/` |

Weaknesses and bottlenecks:
- **Cloud sources.** The nightly run is on GitHub's runners now (a PC that is off no longer loses a day).
  Nasdaq's calendar and Google Trends may refuse cloud machines (both fall back); `check_sources.py` shows it nightly.
  Nasdaq's calendar has timed out from GitHub's runners every night since 2026-12-17: the calendar then comes from
  Alpha Vantage's free one (same coverage, EPS forecast, time of day only on newer answers; needs the free
  `ALPHA_VANTAGE_API_KEY` secret, 25 requests a day, one used a night), and only without it from the Yahoo dates on
  disk (our universe only, refreshed weekly: not a real point-in-time record). Each file's `source` column says which;
  the health check warns on Yahoo. The calendar also feeds the paper book's earnings risk rule (`h_trade/risk.py`).
  Options and earnings-calendar snapshots still can't be re-fetched later, so a failed run loses them.
- **Late starts (fixed 2026-12-10).** GitHub starts the 6:17 PM ET nightly 4-13 h late (Dec 4-10: 03:56 to
  11:32 UTC the next day). Snapshots used to be named after the runner's date, so day X's options landed under
  X+1 and Friday's under Saturday (dropped). Now `fetch.session_day()` (the latest weekday whose 4:15 PM ET
  close has passed) names options and earnings-calendar snapshots fetched before the next 9:30 AM open; one fetched after
  the open carries that session's trading, so `snapshot_day()` files it under that day instead (never backdated into a
  label that entered at that open; caught by the Codex review), every row keeps `snapshot_utc`, and
  `relabel_options_snapshots()` moves older rows by that fetch time. Per day and name, a fetch after that day's close
  beats a mid-day one (earliest of those wins), and a resumed run only skips names already fetched after the close, so a
  late run's mid-day chains can't block the evening's. `drop_unfinished_bars`
  removes Yahoo/Alpaca bars dated after that day, so a run that starts after the 9:30 AM open can't file a
  half-day price as a close. News is already cut by headline time (6 PM decision cutoff) and Reddit by post
  date, so neither depends on when the run starts. The evening report is also named after `session_day()`, and
  `_alpaca_bars` drops unfinished bars itself, so the price fallback and the delisted-names download are covered. A run
  that reaches the paper step after the open (or within 15 minutes of it) no longer trades at that moment's price:
  the order window (stage 9) holds its orders and the next run retries for its own next open.
- **Short histories.** Reddit is reliable from early 2026, news from late April 2026. Social and news inputs
  have 7-10 months of data; price inputs have 6+ years. Short histories can't pass a strict test yet.
- **Reddit noise.** Ticker symbols that are also words (GOLD, IMO, DCF) were ~15% of top mentions before
  the resolver fix (now ~0.6%). Some days have no posts (collector gaps), and engagement counts are
  refreshed for a week after posting (slight lookahead, being phased out with point-in-time snapshots).
  `RedditProcessor` (`src/b_analysis/reddit_processor.py`) takes an optional `sentiment_scorer`; the nightly passes
  none and gets the usual per-subreddit models. Only the dashboard's walk through a post passes a no-op scorer (it
  reads the stored sentiment instead of loading the models), so the live extraction is unchanged (2026-12-14).
- **Survivorship leftover.** ~4% of S&P 500 member-days have no Yahoo prices (acquired/delisted companies).
- **Alt-data first fill is slow.** Each night downloads a capped slice (1,500 House PDFs, 150 Wikipedia
  articles) so a first fill takes several nights; SEC blocks IPs that look automated ("rate threshold") even
  at 8 requests a second, and asks for a real contact, so insider data needs the `RTSA_SEC_USER_AGENT` secret.
- **Disclosure lag.** Congress members file a median ~28 days after trading (90th percentile ~6 months);
  insiders within 2 business days. We only use a trade from the day after it was *filed*.
- **Coverage gaps.** Senate trades are off unless you accept the eFD terms yourself. Wikipedia covers
  today's S&P 500 names only (former members unmapped; renamed companies can map to the wrong article).
  Free short interest has no share float, so "crowded" is days-to-cover, not % of float.
- **Rate limits.** The full options snapshot takes 15-20 minutes for ~550 names; Yahoo throttles bursts.
- **Yahoo blocks.** yfinance has been refused from cloud machines on and off since 2025. Prices Yahoo doesn't
  return are now filled from Alpaca's free daily bars (`download_prices_alpaca`, same paper keys as the news;
  consolidated feed, IEX-only if refused; `RTSA_ALPACA_PRICES=0` turns it off). Every fill is logged
  (`data/market/price_fallback_log.csv`) and shows as a WARN in the report, because Alpaca's numbers can differ
  slightly from Yahoo's (volume, dividend adjustment). Options and earnings dates still come from Yahoo only.

### 1b. Social archive (store everything, decide later; storage only)

`src/a_social/` (`collect.py`, run by `scripts/pipeline/run_social.py` as its own nightly workflow step after the
evening steps, `reddit_archive.py`, `stocktwits.py`, `bluesky.py`,
`archive.py`, `tags.py`, `watchlist.py`), storage in `data/social_archive/<YYYY-MM>/<kind>/<day>.csv.gz`, cursors
in `data/social_state/`.
Display use (2026-12-14): the dashboard's Market page reads the last 3 days of Stocktwits and Bluesky (unique authors
per ticker) to fold them into one attention list with Reddit; that is display only, not an input.

Why: the live inputs only keep ticker mentions per post, and the data is the bottleneck (months, not years). Ideas
like "GameStop memes spill over to weaker names" or "this author is usually sarcastic" need whole texts, threads and
authors with real history. So from 2026-12-11 the nightly stores raw posts from more places, **without feeding
the model, the ledger or the paper book** (feature freeze until the locked holdout ends). What is worth turning
into an input is decided later, on months of data, by the variant bake-off (2d).

1. **Wide Reddit** (`reddit_archive.py`, same PRAW login as the 6 PM collector, which is not touched): the 7 core
   subreddits plus 15 storage-only ones where early small-cap/meme attention tends to show (pennystocks,
   smallstreetbets, Shortsqueeze, options, StockMarket, Daytrading, wallstreetbetsELITE, Superstonk,
   RobinHoodPennyStocks, thetagang, dividends, Wallstreetbetsnew, biotechplays, weedstocks, SPACs), **every flair**.
   Posts: title + whole body, author id (t2_...), flair, score / comments / upvote ratio as of that night, link
   domain. Comments are fetched one night later (thread has formed), up to 60 per post, top-sorted with replies, each
   with its own author id, created time, parent and score; busiest threads first within the time budget.
2. **Stocktwits** (`stocktwits.py`): free public v2 symbol streams, no key, ~170 requests a night (its public limit is
   ~200 an hour). Terms (Dec 2026): the developer portal takes **no new registrations** and full streams/sentiment are
   enterprise-only; the keyless endpoints still answer light use but may be blocked at any time, in which case the
   collector logs `blocked` and the night carries on. Keeps the author's own Bullish/Bearish label, followers and
   lifetime message count. Each symbol returns the newest 30 messages (2 pages max), so busy names are a sample.
3. **Bluesky** (`bluesky.py`): the open AT Protocol search, no key. `$TICKER` queries (kept only if the post really
   carries that cashtag) for the watchlist plus 8 broad market phrases. Keeps the author DID (permanent), the handle,
   the client's created time and the index time (`indexed_utc`, the honest "known at" time: created times can be
   back-dated). If Bluesky refuses logged-out search (it has done so to shed load), the optional `BSKY_HANDLE` +
   `BSKY_APP_PASSWORD` secrets (free account + app password) route the same search through the account.
4. **Which tickers** (`watchlist.py`, per source): the platform's own trending list, then Reddit's most mentioned of
   the last 3 days, then the leads watchlist, then a rotating slice of the S&P 500 + small-cap universe.
5. **Every row** has the same core columns (platform, id, author_id, author_name, created_utc, collected_utc,
   community, text, tickers, tags) plus source extras. A row is written once, first-seen wins, so engagement is what
   was visible that night, never a later, bigger number. `tags` are cheap versioned theme tags (meme, dd, hype,
   sarcasm, news, question, loss, gain; `TAG_VERSION`) so later tests can slice by theme without re-reading texts.
6. **Storage.** Not in the nightly snapshot (already ~660 MB): one encrypted release asset per month,
   `social-YYYY-MM.tar.gz.enc` (`data_store.py social-pull` / `social-push`), replaced in place while the month is
   open: the new copy is uploaded under a temporary name, the current one renamed `old-...`, the new one renamed into
   place, and only then is the old copy deleted, so a failure at any point leaves a full copy (`social-pull` picks
   `social-` first, then a leftover temporary or old copy). The push is refused if the month would shrink, if the pull
   was incomplete, if the asset changed since this run pulled it (another job wrote it), or if any day file would
   hold fewer rows than when it was pulled (row counts per file in each month's `manifest.json`).
7. **Budget.** At most 22 minutes for the collectors with one shared deadline that is also checked inside Reddit
   listings and Bluesky pagination and retries (`RTSA_SOCIAL_BUDGET_MIN`): Reddit 60% (a quarter posts, the rest
   comments), Bluesky 25%, Stocktwits 15% (since 2026-12-21: Reddit 52%, Bluesky 23%, Stocktwits 15%, image reader 10%). The step runs only after the 6 PM collection and the evening steps, so it
   can never delay or break them (`continue-on-error`). One hard deadline measured from job start keeps 35 minutes of
   the job's 210 for the health check, dashboard and data push: social-pull, the collectors and social-push each run
   under `timeout` with only the time left before it, so even a hung request can't eat the reserve; if collection ran
   long the collectors get less, and the step skips itself when under 3 minutes would be left. `RTSA_SOCIAL=0` turns it off; `RTSA_SOCIAL_SOURCES` picks collectors.
8. **Reddit authors for the past** (`reddit_authors.py`, research jobs only): the live collector never kept authors,
   so the ~10 months of stored posts get theirs from the free Arctic Shift archive (500 ids a request, resumable) into
   `data/nlp/reddit_post_authors.csv.gz`. That makes the author variants testable on the pre-holdout period now.
9. **X / Twitter: not collected.** Its API has no free read tier: pay-per-use at **$0.005 per post read** (3M reads a
   month cap; ~$150 a month for 1,000 posts a day, ~$1,500 for 10,000). Revisit once the model is at least
   inconsistently profitable (Colin, 2026-12-11).
10. **Weekly summary** (`src/n_dashboard/digest.py`, from the health check on Sundays): four lines (nights run and
   failed steps, rows stored, "needs a look" only for things broken 3 nights running or a 0-post night, where the
   detail is); emailed with the `ALERT_*` secrets, always written to `data/reports/digest_latest.md`. A bad night
   still emails the same evening. Rows per source, collector statuses and research jobs are in the agent log
   (stage 10, "Emails and the agent log").

Weaknesses and bottlenecks:
- **New data can't be tested until June 2027.** Everything collected from 2026-12-07 sits inside the locked holdout,
  so research can't score it before the final test (2027-06-17). Only Reddit history (with backfilled authors) and a
  Bluesky history backfill (`nlp-bakeoff` task `social_backfill`, engagement not point-in-time) are testable now.
- **Stocktwits may disappear.** Keyless access is unofficial and capped; if it stays blocked, the alternatives are
  more Bluesky/Reddit depth (both open) rather than a paid feed.
- **Bluesky finance talk is thin** next to X and Stocktwits; cashtag volume for most S&P 500 names is a few posts a day.
- **Tickers in archive rows are cashtags only.** Reddit mostly names tickers without `$`; the full extractor with the
  collision gate runs in research when needed (stored Reddit history already has it).
- **Sampling.** Busy Stocktwits names get 60 messages a night; Reddit comments are capped at 60 a thread and by
  the time budget (a backlog older than 4 days is dropped). Counts from the archive are "who is talking", not totals.
- **Health.** A collector that errors makes the nightly health WARN (dashboard and run summary, no email); a source
  that refuses us ("blocked") stays OK and goes to the agent log. A nightly collector failed or blocked 3 runs in a
  row emails once a week. The Bluesky history backfill (`bluesky_backfill`, run by hand) never counts as broken; the nightly wide Reddit archive (`reddit_archive`) does.
  **Quiet fades** (2026-12-31): a collector that still says ok or partial but stores under a third of its usual rows
  (median of its last 14 earlier runs, ok runs preferred, so a run of bad nights can't become the new normal;
  collectors that usually store under 50 rows are skipped) is a WARN that night and an email after 3 nights
  (`archive.volume_drops`). Bluesky went from ~1,700 rows a night to 4-600 from Dec 22 and every run stayed green.
- **Bluesky rate limits.** Since 2026-12-31 a night asks less (60 cashtags, 1 s apart, at most 20 unread windows paid
  back a page each, so a growing debt can't eat the night) and the public log prints why a collector stopped,
  including the limit Bluesky announces. Search answers 429 when a window is used up; the client waits for the reset it announces
  (`ratelimit-reset` or `Retry-After`, up to 15 min, never past the run's deadline), waits before the last 3
  requests of a window, and stops as "paused" (rows and progress kept, resume next run) when the limit outlasts the
  run. A 5xx answer is retried after 5, 15 and 45 s; the backfill then leaves that ticker-week for a later run and
  moves on, and stops as "paused" only after 5 such weeks in a row. The history backfill only runs when started by hand (`nlp-bakeoff` task `social_backfill`): ~110k
  ticker-weeks left, roughly 1,000-5,500 a run, so it needs many runs or a schedule of its own.
- **Cursors and rows are saved in two places.** Cursors live in the main snapshot, rows in the monthly asset. Rows
  are written before a cursor moves, and the pull backs up the cursors; if the social push fails, the next workflow
  step puts the cursors back to tonight's start (`data_store.py social-restore-state`), so the next night re-reads
  the same window instead of skipping it.
- **Holes are remembered, not skipped.** If Reddit's 1,000-post listing or a Bluesky search page cap ends before the
  last night's cursor, the unread window is stored (`gaps`) and read first the next night (Bluesky) or reported in the
  run log (Reddit, whose listing can't go back further; the Arctic Shift fold-in fills those later). A Reddit listing
  cut off by the deadline keeps that subreddit's cursor. Threads that had 0 comments when first seen are still checked
  the next night; the 60 kept comments are the highest-scored of the thread. First-seen dedupe covers every month on
  disk when writing (the nightly has this and last month), and `read_kind` keeps only the earliest copy of an id
  across all months. The Bluesky history backfill remembers a page-capped week and reads the rest next run.
- **The digest is written even when email is off** (`--no-email`), to `data/reports/digest_latest.md`.

### 2. Feature store (organizing the inputs)

`src/i_pipeline/build.py`, `registry.py`, `sources/*.py` -> `data/pipeline/features.csv.gz`

Every source is a small plug-in with the same shape, so adding an input never touches the rest. Each one
produces numbers per (decision day, stock) under a **timing contract**: a value on day D must have been
public by D's 6 PM run, and trades enter at the next morning's open. Missing data stays missing (not zero).
Only stocks that were S&P 500 members on D are included on D (point-in-time universe).

Inputs today (~70): price (momentum, reversal, volume spikes, volatility, 52-week high, beta...), Reddit
(mentions, abnormal attention, sentiment, breadth), news (count, expected reaction learned from past
reactions, realized reaction, surprise), earnings (days to/since, surprise, drift), macro x beta, options,
**reaction** (abnormal volume, gap size, follow-through after a gap, volume shrug, big news that gets a shrug),
**Wikipedia** attention (abnormal views, spikes, trend, attention per dollar traded), **short interest**
(days to cover, change, vs own history, squeeze setup), **insider** buying ($ vs daily volume, number of
buyers, CEO/CFO buys, discretionary sales) and **Congress** (members buying, net $, fresh buys). Sparse inputs
(insider, Congress) are missing on days with no filing.

**Feature dictionary** (`src/i_pipeline/dictionary.py` -> `docs/FEATURES.md`, refreshed nightly by the
`dictionary` evening step): one row per input with what it measures, source, history depth, timing/lag,
coverage, walk-forward status and its ledger record.

Weaknesses: inputs are heavily correlated (several reversal variants are nearly the same signal); the
combiner drops near-duplicates but the scoring still tests them all, which raises the multiple-testing bar.

**Nightly data checks** (`src/i_pipeline/checks.py`, evening step `checks` right after `model`, pandera):
the feature store has one row per stock per day, dates and tickers present, labels in a believable range
(-95% to +300%) and no infinite values; Reddit, prices and news are fresh, and tonight's Reddit day has a
normal number of rows; and no source "went quiet" (share of stocks with a value tonight under 25% of its
20-day normal, e.g. a night when Reddit returned zero posts). Results: `data/pipeline/checks/latest.csv`;
FAIL / WARN rows go to the top of the evening report. A check never stops the run (`RTSA_CHECKS=0` turns
the step off). Weakness: it warns, it doesn't repair; a night flagged FAIL is still scored as usual.
First catch (2026-12-09): `price.dollar_volume_20d` was -inf for a name with 20 days of zero volume (log of 0).
Dollar-volume logs (price, graph size, wiki) now leave such names missing instead.

### 2a. Stock relationship graph (stocks don't move alone)

`src/m_graph/` (graph + downloads), `src/i_pipeline/sources/graph.py` (input `graph`), evening step `graph`,
re-test `src/m_graph/graph_eval.py` / `scripts/eval/graph_eval.py` -> `data/pipeline/graph/latest.md`

Why: when NVDA jumps, other chip stocks often follow, sometimes a day later; a big customer's news spills over to
its suppliers; a stock that lagged its group may catch up. And later: people. If a CEO sits on another
company's board, the two companies are linked through a person.

**The graph.** Nodes are stocks (`T:NVDA`) and the things that link them: industries (`IND:Semiconductors`),
sectors, and people (`P:<SEC CIK>`, the SEC's own id for a person, the same across companies). Every edge has a
layer, a relation, a weight, the date it became public and the date we stop trusting it, a source, and a line of
evidence (a 10-K sentence, a title). Stored per layer in `data/market/graph/edges_<layer>.csv.gz`.
`store.links_as_of(edges, D, layer)` gives "which stocks were linked on day D" and is the only query the
inputs use.

| layer | link | where from | point in time? |
|---|---|---|---|
| `industry` / `sector` | same GICS sub-industry / sector | free S&P 500 constituents CSV, weekly; companies that leave the list keep their last row | no: today's codes (rarely change) |
| `corr` | top 10 co-movers (market-adjusted daily returns, last 126 days, correlation >= 0.3) | computed from prices at each month start | yes: only days before the month |
| `supply` | customer / supplier / partner named in either company's 10-K | SEC 10-K text: company names matched in sentences, relation = nearest relation word ("customers", "supplier", "manufacture", "partner"...) | yes: filing date + 1 day, valid 400 days |
| `competitor`, `mention` | named as a competitor / named with no relation word | same 10-K pass (stored, not yet inputs) | yes |
| `people` | share a director or officer | SEC Forms 3/4/5 quarterly data sets (every filing's reporting owner + role) | yes: first filing + 1 day to last filing + 15 months |

People with more than 8 companies are dropped (those are funds and holding companies, not people), and so are
10% owners. A person -> person layer ("served on the same board") fits the same schema: it adds one hop.

**Inputs (22).** For each layer (industry, corr, supply, people) and each stock on day D:
`<layer>_nbr_ret_1d / 5d / 20d` (neighbors' weighted average market-adjusted return), `<layer>_catchup_5d`
(neighbors' 5-day move minus the stock's own: the laggard of a moving group), `<layer>_nbr_hype` (neighbors'
abnormal Reddit mentions and news counts), and for industry and corr `<layer>_leader_ret_1d` (the day's move of
the biggest neighbor, for stocks that aren't the biggest: does NVDA's move reach the smaller chip names the next
day?). The graph used in month M is the one known before M started; neighbors' returns are D's close. A stock
with no neighbors on a layer is missing, not zero. They go through the same feature store, walk-forward scoring,
ledger and confidence as every other input.

**Domains** (`src/i_pipeline/sources/domain.py`, input `domain`, 14 inputs): the more "surface level" view. Each
GICS sector (11, e.g. Information Technology, Financials) and sub-industry (~130, e.g. Semiconductors, Diversified
Banks) is its own equal-weight index of the S&P 500 members in it that day. Per stock and level: the domain's
return minus SPY over 5 / 20 / 60 days (momentum; ranking domains by it is sector rotation), `accel_20d` (is the
run speeding up or turning), `rel_20d` (the stock vs its domain: leader or laggard), `breadth_20d` (share of members
beating SPY: a broad move or one name) and `hype` (the domain's average abnormal Reddit/news attention). The free
GICS list has only two of the four GICS levels (sector, sub-industry); industry group and industry need the
paid GICS codes, so the middle levels are missing for now. The re-test prints a family table (which works
better, closest neighbors or whole domains) and a "domains now" board.

**Nightly** (`graph` step, after `altdata`): refresh GICS (weekly), new Form 3/4/5 quarters, and mine 10-Ks for 6
minutes (`RTSA_GRAPH_10K_MIN`); `RTSA_GRAPH=0` turns it off. The big 10-K backfill runs from Actions >
nlp-bakeoff > `graph_eval` (budget in minutes, resumable via `tenk_done.csv`).

First results (2026-12-08, pre-holdout, Jan 2019 to Nov 2026, point-in-time S&P 500; 36 inputs x 1/2/5 days = 108
tests, bar t >= 3.11; ~5,000 10-Ks mined, 1,120 supply links and 4,500 shared-director links valid on 2026-12-01):
- **Nothing passes.** Whole domains did a little better than closest neighbors. Best walk-forward t by family:
  sector 3.05, sub-industry 2.75, industry neighbors 2.32, co-movers 2.10, shared directors 1.81, supply chain 1.20.
- **Hot sector attention** (`domain.sector_hype`): stocks in a sector getting unusual Reddit/news attention beat SPY
  the next day (walk-forward t 3.06 vs the 3.11 bar). Only ~10 months of data: a lead to watch, not an edge.
- **Short-term domain reversal**: a sector or sub-industry that ran up over 5 days tends to give some back over the
  next 1-2 days (whole-sample t -2.8). The same pattern shows in neighbors' returns; it is the known short-term
  reversal effect seen at the group level.
- **Laggard catch-up** (neighbors moved, the stock didn't): positive on every layer (t ~2.0-2.4 at 5 days) but weak
  out of sample. **Supply-chain and director links add nothing** once the stock's own move is removed (|t| < 1.4),
  in line with research showing customer-supplier momentum faded after it was published.
- Domains are kept as inputs (they keep their own record nightly) and as a "domains now" board in the report.

Weaknesses and bottlenecks:
- **Industry isn't point in time** and former members that left before our first download have no industry.
- **Name matching is crude.** Company names are matched as capitalized words; everyday-word names (Target, Ball,
  Gap, Southern, Fox, News Corp...) are blocked, so those companies are never found. Relation words are
  "nearest in the sentence", so "we compete with X for customers" can be read as a customer link. Former members
  that SEC no longer maps to a ticker are missed.
- **Form 3/4/5 isn't a full board list**: a director who never files in a 15-month stretch drops out; a person
  who files under two CIKs counts as two people.
- **Known effects may be gone.** Industry momentum, customer-supplier momentum and big-to-small lead-lag are
  well-known academic findings from older data; on S&P 500 names in 2019-2026 they may be arbitraged away.
- **Hype inputs** only have 2026 data (Reddit and news history), so they can't be judged for months.

### 2b. NLP judges (the bake-off)

`src/l_nlp/` (judges, score cache, bake-off report), `src/i_pipeline/sources/nlp.py` (one input source per
judge) -> `data/nlp/scores_<judge>.csv.gz`, `data/pipeline/nlp_bakeoff/latest.md`

Question: which way of *reading* the text (if any) tells us how the crowd will move the stock, and can any
of them tell real information from hype, memes and BS? Every judge reads the same texts (Reddit title + body,
headline + summary) and gives each a **tone** (-1 bearish .. +1 bullish) and/or a **hype** score (0 substance
.. 1 pure hype/meme/panic). All free, all on a CPU:

| judge | what it is | gives |
|---|---|---|
| `vader` | word-list sentiment, no model: the baseline every model must beat | tone |
| `hype_rules` | hand-written counter: rockets, YOLO, squeeze, SHOUTING vs revenue, EPS, %, $ figures, filings | hype |
| `meme` | WSB slang reader (`slang.py`, see 2c): emoji/spelling normalizer + meme lexicon. Not a BS detector: hype = how much meme language, tone = which way the memes lean | tone + hype |
| `finbert` | ProsusAI/finbert, finance-tuned BERT (~440 MB) | tone |
| `wsb` | StephanAkkerman/FinTwitBERT-wsb-sentiment (MIT, FinBERT-sized): tuned on financial tweets, then on WallStreetBets posts, so it reads crowd slang FinBERT (news-trained) misses. P(bullish) - P(bearish). `RTSA_NLP_WSB_MODEL` swaps in the larger FinTwitRoBERTa-wsb (best published WSB score, ~4x slower) | tone |
| `conviction` | **Benched 2026-12-09** (fails the BS check on today's posts, see result). Learned from 5,000 human-labelled WSB comments ("Turning Stocks into Memes", Zenodo, CC BY 4.0): does the writer intend to buy or hold, and do they buy into the crowd's story? Small sentence embeddings (all-MiniLM-L6-v2) + two logistic heads (`conviction.py`), trained once on the first run (~2-4 min), heads saved in `data/nlp/models/`. tone = for vs against the story; hype = cheering without a position | tone + hype |
| `zeroshot` | small NLI model (deberta-v3-xsmall) asked the five-way question below. **Benched** (see result) | tone + hype |
| `llm` | Qwen2.5-0.5B-Instruct (~1 GB) asked the same question; answer read from the five letters' probabilities. **Benched** | tone + hype |
| `llm_api` | optional: any OpenAI-compatible free tier (e.g. Groq). Off unless `RTSA_NLP_API_KEY` secret + `RTSA_NLP_API_URL` / `RTSA_NLP_API_MODEL` variables are set | tone + hype |

The five-way question, built on the thesis: (A) hype/meme bullish, (B) hype/meme bearish (panic, doom),
(C) substantive bullish, (D) substantive bearish, (E) neutral / not about a stock. tone = A+C-B-D,
hype = (A+B) / (A+B+C+D).

Per judge, per stock, per day (only the axes a judge scores): `reddit_tone_5d`, `reddit_hype_5d` (engagement
weighted, last 5 trading days), `reddit_tone_x_attention`, `reddit_hype_x_attention` (times abnormal mention
count: a loud one-sided or loud meme crowd), `news_tone_5d`, `news_hype_5d`, `news_reaction_vs_tone_5d`
(news-day excess return minus 1% per unit of tone: did the crowd react better or worse than the words?), and
`crowd_minus_news_tone` (is Reddit more bullish than the news?). Same timing contract as everything else
(before D's 6 PM run). Missing = the judge read nothing about the stock.

How a judge is graded: like every input (stage 4) and in the ledger (stage 7), on the 5-day return vs SPY,
never on whether it "sounds right". `scripts/eval/nlp_bakeoff.py` adds a side-by-side report on the
pre-holdout sample: IC and t per feature, top-minus-bottom spread, walk-forward status, how much the judges
agree, and a no-prices sanity check (mean hype per subreddit: a judge that can't tell r/wallstreetbets from
r/SecurityAnalysis isn't detecting BS), plus example texts each judge found most hype / most substantive.

Running it: the evening step `nlp` scores new texts newest-first within 20 minutes (`RTSA_NLP_BUDGET_MIN`;
`RTSA_NLP=0` turns it off, `RTSA_NLP_JUDGES` picks judges). History fills in a bit more every night, or in one go
with Actions > nlp-bakeoff (up to ~5 hours). The step fetches tonight's headlines first, so they are judged before tonight's
features are built. A text is scored once per judge; swapping a judge's model (including the
`RTSA_NLP_LLM_MODEL` / `RTSA_NLP_ZS_MODEL` overrides) starts a fresh score file and keeps the old one aside. A failed
API request is left unscored and retried the next night. Old Reddit posts are mapped to tickers once by the live extractor
(title + body only; comments weren't stored) into `data/nlp/post_tickers_backfill.csv.gz`.

First result (2026-12-07, VADER + hype rules on 103k texts, Jan-Nov 2026): no NLP feature gets near |t| = 2.
Hype rules do pass the sanity check (r/wallstreetbets 0.21 vs r/SecurityAnalysis 0.06, headlines 0.00), and the
most-hyped fifth of Reddit-discussed stocks lagged the least-hyped fifth by ~1.5% per 5 days, but with t 0.7:
a lead to watch, not a signal.

Cloud run (2026-12-07, 4 hours on a free runner, pre-holdout sample):
- Speed: FinBERT 9 texts/s (42k of 104k scored, the rest fills in over ~6 nights), zero-shot 0.6/s, the LLM 0.3/s.
  New texts arrive at ~470 a day, so zero-shot and the LLM can't even keep up on a free runner.
- BS check (mean hype by subreddit): hype rules pass (WSB 0.21, SecurityAnalysis 0.06, headlines 0.00). Zero-shot
  fails (headlines 0.42 more "hype" than WSB 0.34). The LLM calls nearly everything hype (WSB 0.96, headlines 0.89).
- Agreement on tone: FinBERT and zero-shot agree (0.63); the LLM agrees with nobody (0.13-0.20), i.e. mostly noise.
- Prediction: no judge reaches |t| = 2 (best: hype rules on headlines 1.7, FinBERT crowd-minus-news 1.4 on 16 weeks).
- Decision: zero-shot and the LLM are **benched** (`BENCHED` in `judges.py`): not scored nightly and left out of
  the feature store, so they don't raise the testing bar. `RTSA_NLP_JUDGES` brings them back (e.g. on a PC with a
  GPU or a bigger model). The realistic way to test a capable LLM for free is the `llm_api` judge (a free-tier key).

Weaknesses and bottlenecks:
- **Small sample.** ~7 months of news, ~11 of Reddit before the holdout. Anything found here is a lead.
- **More inputs, higher bar.** The 13 active NLP features (21 with the API judge) raise the multiple-testing bar
  for every input from ~2.8 to ~2.9. If a judge is clearly useless after a few months, bench it to lower the bar.
- **Small models.** The 0.5B LLM and xsmall zero-shot model are chosen to fit a free runner; they misread
  sarcasm and WSB slang. `RTSA_NLP_LLM_MODEL` can point at a bigger model on a PC.
- **Crude rules.** `hype_rules` counts "$37 into NVDA" as substance (a $ figure) and some caps-heavy rants
  as hype; it is a baseline, not a detector.
- **Runtime.** The model judges need ~1.6 GB of downloads (cached) and share the 20-minute nightly budget;
  until the backfill finishes, their features only cover recent months.
- **WSB judges (added 2026-12-08).** `wsb` and `conviction` add up to 13 features and raise the bar a little.
  `conviction` learned from GME comments of early 2021 only; whether that carries over to today's posts is what
  its score as an input tests. Neither has a result yet: they fill in nightly, or in one go via Actions > nlp-bakeoff.
- **`conviction` benched (2026-12-09).** It failed the no-prices BS check: it rated r/SecurityAnalysis posts as
  *more* hype (0.23) than r/wallstreetbets (0.18), so it misreads today's posts (it learned from GME-era comments).
  Its 8 inputs only raised every other input's pass bar, so it joined `zeroshot` and `llm` in `judges.BENCHED`:
  no nightly scoring, out of the feature store and the tested set. Code, trained heads and old scores stay
  (`RTSA_NLP_JUDGES=...,conviction` brings it back). The change sits in the holdout change log
  (`holdout.KNOWN_CHANGES` -> `data/holdout/changes.csv`), and the procedure fingerprint now counts only the inputs
  actually tested (benched judges out).

### 2c. Crowd language and spread (memes are information about the crowd)

`src/l_nlp/slang.py` (normalizer + lexicon), the `meme` judge (input `nlp_meme`), `src/i_pipeline/sources/crowd.py`
(input `crowd`), report `src/l_nlp/meme_eval.py` / `scripts/eval/meme_eval.py` -> `data/pipeline/meme_eval/latest.md`

Why: `hype_rules` asks "is this BS?" and treats meme words as noise. But a popular meme says something about
the crowd even when it says nothing about the business, so meme language gets its own score instead of being
thrown away.

1. **Normalize the broken English first.** Emoji become words (🚀 rocket, 💎🙌 diamond hands, 🦍 ape, 🤡 clown),
   stretched letters are squashed ("MOOOOON" -> moon, "guhhh"), crowd spellings are mapped (tendiez, stonks, hodl,
   regarded, ur, r), `/s` becomes a sarcasm tag, and `$TICKER` is masked so `$APE` or `$MOON` don't read as memes.
2. **Lexicon by category:** bull memes (calls, moon, tendies, squeeze, LFG), bear memes (puts, drill, rug pull),
   loss memes (guh, bagholder, rope, loss porn), crowd identity (apes, casino, wife's boyfriend, YOLO, 0DTE),
   sarcasm (/s, clown, "can't go tits up", copium), DD/research words, and plain investor words (bullish,
   overvalued, crash) that count for direction but never as meme language.
3. **Per post:** `meme_intensity` 0..1 (meme words per ~40 words, saturating; shouting and !!! add a little),
   `meme_direction` -1..+1 (bull vs bear/loss memes; halved when sarcastic), `sarcasm` and `dd` flags. Plain
   regex, ~4,000 texts/s; posts are cached in `data/nlp/slang_posts.csv.gz` by lexicon version.
4. **Inputs.** The `meme` judge feeds the usual per-judge features (`nlp_meme.reddit_hype_5d` = meme intensity,
   `reddit_tone_5d` = meme direction, x attention, news versions). The `crowd` input adds spread and virality:
   `posts_accel` (last 2 days vs the 10 before), `sub_breadth_3d`, `new_subs_3d` (subreddits that hadn't
   mentioned the stock in the 20 days before: a WSB story reaching r/stocks), `viral_meme_5d` (meme intensity x
   engagement), `meme_x_accel`, `top_post_5d`, `sarcasm_share_5d`, `dd_share_5d`.
5. **Iterate the lexicon.** `meme_eval` prints the most frequent lexicon hits and meme intensity per subreddit.
   v1 counted "money", "hold", "bullish", "overvalued" as memes, which made r/valueinvesting look meme-y; v2
   moved them out. When new slang shows up, add it and bump `LEXICON_VERSION` (everything is re-scored).

First results (2026-12-07, 104k texts, pre-holdout sample Oct 2025 to Nov 2026, Reddit-era months for the
walk-forward; 22 features x 3 horizons = 66 tests, bar t >= 2.96):
- **Sanity check passes.** Meme intensity: r/wallstreetbets 0.19 vs r/stocks 0.04, r/valueinvesting 0.03,
  r/SecurityAnalysis 0.01. It overlaps with `hype_rules` (Spearman 0.60) but isn't the same thing: DD posts
  written in crowd language score on both meme and DD.
- **Nothing passes at 1, 2 or 5 days.** Best in the S&P 500: `crowd.dd_share_5d` t -1.9 (5 days),
  `nlp_meme.news_tone_5d` t 1.5 (2 days). Some walk-forward t-stats near -2.3 (viral memes, sarcasm share) mean
  the direction learned from earlier months flipped later: unstable, not an edge.
- **The lexicon lesson.** v1 showed `nlp_meme.news_tone_5d` at t 2.7 (2 days); it was plain words like
  "bullish" / "crash" in headlines, not memes. After v2 moved them out it fell to 1.5. One more reason the
  multiple-testing bar exists.
- **Outside the S&P 500** (376 discovery names, pooled, biased sample): leads only. A story reaching *new*
  subreddits was followed by +0.75% over 5 days (top vs bottom third, t 1.7); the stock's single most popular
  post marked a short-term top (-0.10% over 2 days, t -2.3; -0.24% over 5 days, t -1.7). Both fit "spread
  is early, peak virality is late", but neither clears a bar that counts ~30 tests.

Weaknesses and bottlenecks:
- **Meme stocks are mostly outside the S&P 500 universe**, so the core test barely sees them. The report also
  checks the discovery names (small caps), but those were picked *because* attention rose: a biased sample.
- **Engagement isn't point-in-time.** `posts_all.csv` keeps the highest score/comments ever seen, so true
  upvote/comment *velocity* can't be measured yet and `viral_meme_5d` / `top_post_5d` lean slightly on the
  future. Fix: store a timestamped engagement snapshot per post at each collection.
- **Comments aren't stored for old posts**, and most meme language lives in comments; only ~half of WSB posts
  (title + body) contain any meme words.
- **Hand-written lexicon:** misses new slang until someone adds it; sarcasm detection is only marker-based.

### 2d. Social variant bake-off (does reading the author beat counting mentions?)

`src/l_nlp/variants.py`, `scripts/eval/social_variants.py`, Actions > nlp-bakeoff > task `social_variants`
(or `social_backfill` to first walk Bluesky history) -> `data/pipeline/social_variants/latest_<universe>.md`.
Research only: runs on `holdout.clip_for_research`, never feeds the live model.

The question (Colin, 2026-12-11): find the underlying **focus** behind posts rather than matching each person's tone,
because the same words mean different things from a joker and from a serious poster. The same posts are read four
ways early on, then go down **one shared funnel**:

| variant | features | idea |
|---|---|---|
| mentions | `mentions_1d`, `mentions_5d`, `mentions_accel` | plain counts: the baseline everything else must beat |
| attention | `authors_5d`, `new_authors_5d`, `breadth_5d`, `author_spread_5d` | tone-free focus: how many *different* people, how many are new to this stock (attention shifting), one voice vs a crowd, how many communities |
| tone | `tone_5d` (VADER), `hype_5d` (hype rules), `meme_5d`, `tone_x_attention` | what the words say |
| author | `tone_dev_5d`, `meme_dev_5d`, `serious_attention_5d`, `sarcasm_adj_tone_5d` | the words relative to the author's own habit: tone or meme-ness above *their* usual, attention from usually-serious people, tone with habitual jokers down-weighted |
| selflabel | `bull_share_5d` | Stocktwits' own Bullish/Bearish tags (once that history exists) |

Funnel, the same for every variant: a post counts for day D only if made before D's 6 PM run; point-in-time S&P 500
universe and the small-cap universe; whole-sample rank IC and walk-forward out-of-sample status at 1, 2 and 5 days vs
SPY; **one** pass bar for every feature x horizon x universe tried (searching both universes counts both, and the
script prints Benjamini-Hochberg q-values over all of them together); Benjamini-Hochberg q-values; and an **"adds over mentions"**
check (`resid_t`: the IC left after removing what `mentions_5d` explains, per day on ranks). Archive rows from
Reddit and Stocktwits count from when **we collected** them, not when they were posted: posts can be edited and
comments are picked (top-sorted) a night later, so the collected text is only known then. Bluesky posts can't be
edited, so they count from Bluesky's index time. Author habits use only
the author's *earlier* posts (expanding mean, shrunk toward everyone's earlier average with weight 5, at least 2
earlier posts), so nothing looks ahead. The report also shows how much of the data each variant can use (share of
mentions with a known author, per platform) and how alike the variants are (rank correlation).

First run (2026-12-11, Actions run 48723708905, before the one-family fix: each universe had its own bar and q-values;
with both universes in one family the bar is ~t 3.06, which `author_spread_5d` at 2 and 5 days still clears, Reddit posts Jan 14 to Dec 6 2026, labels to Nov 24; authors
backfilled for 32,493 of 32,555 posts, 99.8%; 45 tests per universe, bar t 2.84):
- **S&P 500: nothing passes, no variant beats plain mentions.** Best: author-relative tone (`sarcasm_adj_tone_5d`,
  `tone_dev_5d`) at 2 days, t -2.3 / -2.1, about the same as plain tone (-2.0). Reading tone against the author's
  habit did not add information here; only ~68 names a day have enough authored posts.
- **Small caps: one attention feature clears the bar.** `author_spread_5d` (talk spread over many different people
  rather than a few voices) is followed by *lower* returns: t -3.5 at 2 days, -3.3 at 5 days, -2.9 at 1 day, all
  Benjamini-Hochberg passes, and it survives removing mention counts (resid t -3.6). Walk-forward PASS at 1 and 2
  days. It rhymes with the viral-peak lead (crowded talk marks a top), but it is one 10-month sample on ~127 mentioned
  names a day, so a lead to watch, not an input (freeze). Hype (`hype_5d`, t -2.7 at 5 days) points the same way.
- **New authors (attention shifting to a stock) showed nothing** in either universe (|t| <= 1.5).

Second run with Bluesky history mixed in (2026-12-11, Actions run 48734032968; one family, bar t 3.06; Bluesky
backfill 5% done, 120k S&P / 30k small-cap Bluesky mentions from Feb 2026 next to 33k / 14k Reddit ones):
- **Nothing clears the bar in either universe.** The small-cap `author_spread_5d` lead drops to t -2.1 (5 days,
  resid t -1.0): pooling Bluesky's counts with Reddit's washed it out. Either the effect is Reddit-specific or it was
  luck; the next run should score each platform separately before pooling (a one-line split by `platform`).
- **The Bluesky backfill stopped after 2 hours** on HTTP 400: the account token expires after ~2 h. The client now
  logs in again on an expired token; the backfill resumes where it stopped (110k ticker-weeks left, ~5% done).
  The next run (48864363968) stopped after 40 min on Bluesky's rate limit (429s, gave up after ~30 s of retries);
  fixed 2026-12-14: it now waits for the window to reset and reports a run-outlasting limit as "paused". A test run
  that day (49185067914) then stopped after 34 min on HTTP 502s from Bluesky's search (809 ticker-weeks, 2,233
  rows); 5xx now get longer retries and skip one week instead of ending the run.

Weaknesses and bottlenecks:
- **Pre-holdout data only** (see 1b): ~10 months of Reddit (+ Bluesky if backfilled). Most authors have few earlier
  posts, so author habits are shrunk heavily toward the crowd at first.
- 15 features x 3 horizons = 45 tests (16 x 3 once Stocktwits labels have history), bar t 2.84: only a strong
  effect can pass this early.
- Tone is VADER + hand rules (cheap and consistent across platforms); a learned author-specific model would be the
  next step only if the simple author variant shows anything.

### 2e. Company financials (version 2 only; not wired in yet)

`src/o_version2/financials.py` -> `data/version2/financials/` (rules in `docs/VERSION2_PREREG.md`)

What each company earns, owns and owes, from the numbers it tags in its SEC filings (free, no key). Five measures: gross
profit / assets, asset growth, share count growth, book / market value, trailing earnings / market value. Each uses the
number as **first filed**, from the trading day **after** the filing, and stops when the newest period is over 200 days old.
A company's old tickers come from insider filings, so companies bought or delisted since aren't dropped. It is **not** a
registered input, so version 1 and its holdout fingerprint are unchanged. No nightly step runs it yet.

Weaknesses: banks and insurers have no gross profit, so that measure is missing for them; companies whose share count is
on another class's basis (Berkshire) get no market-value measures; split history comes from Yahoo only, and a stock without
it gets no share-based measure (companies Yahoo has forgotten get theirs from Alpaca's prices, as traded against
split-adjusted); corrections filed later are ignored on purpose. A share count that changes more than 5
times in a year (splits removed), or assets more than 10 times, is treated as a typing slip and left out.

Coverage, measured 2027-01-01 over month-ends from 2019-01 to 2026-12 (all index members on each date, 677 companies):

| | all members | members with a price | 2026-12-04 (of 503) |
|---|---|---|---|
| gross profit / assets | 55% | 59% | 290 |
| asset growth | 93% | 99% | 496 |
| share count growth | 90% | 96% | 485 |
| book / market | 91% | 98% | 492 |
| trailing earnings / market | 91% | 97% | 486 |
| any Business quality measure | 93% | 99% | 498 |
| any Value measure | 91% | 98% | 492 |

- **Gross profit is missing for about 4 in 10**, mostly because the company reports no cost of sales: 15% of utilities and
  14% of financial firms have it, against 89% of technology firms. Business quality then rests on the two growth measures.
- **SEC's feed lists some reports under the wrong company.** Since mid-2026, when a parent files one report together with its
  subsidiaries (Duke, NextEra, Prologis and others), the feed often puts the parent's figures under a subsidiary's number.
  `fetch_misfiled()` finds them by filing number and keeps them in `misfiled/`, but only if last year's figures in the
  report match what the company published itself. Checked 2027-01-01: 59 reports were missing at 38 members, 51 recovered.
  The rest stay missing: Citigroup's last three and one each from Clorox, Cardinal Health and Ross aren't in the feed
  under anyone; Vivmark's is refused because after its merger the old figures are AvalonBay's; one FirstEnergy
  report came back empty. The table's last column includes the recovered reports.
- Members without a Yahoo price (12% in 2019, 1% in 2026) are missing everywhere, as in the rest of the system.
- Companies with several share classes that tag no total (Visa, Constellation, Tyson, Hershey) get no Value measures.
- That table used past tickers from old Wikipedia member lists. The real route, insider filings in `ticker_ciks()`, was first
  run on GitHub on 2027-01-02. It had matched a few tickers to the wrong company: a sister company that files under the same
  ticker (American Express, Digital Realty, T-Mobile) or an old one after a new parent took over (Exxon). Fixed; four
  tickers still find no financials: First Republic (never filed with the SEC) and the old CBS, VIAB and VIAC.
- Right after a new parent takes over a ticker, its measures rest on the few reports it has filed itself; Exxon has no Value
  measure for most of 2026 because of this.
- Market value multiplies today's share count by the price file, and the nightly only refetches the last ~10 days of prices
  (`fetch.fetch_prices`). After a large split the older prices could stay on the old scale. No case found so far.

### 2f. Version 2's score (not wired in yet)

`src/o_version2/blend.py` (rules in `docs/VERSION2_PREREG.md`). Takes version 1's feature store, which holds only that day's
index members, plus the financials from 2e. Each of 13 measures becomes a rank among that day's stocks, measures are
averaged into six groups (price trend, earnings news, insider buying, short sellers, business quality, value), and the
score is the average of the groups. A missing group counts as the middle; under 3 groups there is no score. Every 5
trading days the 50 best are held in equal amounts, and a name stays until it leaves the top 100.

The module never touches returns, so running it can't reveal how it would have done. A signal with no data at all raises
an error instead of counting as the middle.

**Check it:** Actions > nlp-bakeoff > task `version2_coverage` (`scripts/eval/version2_coverage.py`). It downloads the SEC
financials, counts who gets a score on days before the locked window, and says why Value is missing where it is. It reads
no labels, computes no returns and doesn't save the data. Result on 2027-01-02, for 2019-01 to 2026-12-04:

| share of member-days with a price | 2019 | 2022 | 2026 | stocks on 2026-12-04 (of 499) |
|---|---|---|---|---|
| price trend | 100% | 100% | 100% | 499 |
| earnings news | 88% | 96% | 100% | 495 |
| insider buying | 100% | 100% | 100% | 499 |
| short sellers | 99% | 99% | 99% | 496 |
| business quality | 99% | 99% | 100% | 495 |
| value | 97% | 98% | 98% | 488 |
| **a score** | 100% | 100% | 100% | 499 |

On that last day 503 stocks were in the index, 499 had a price and all 499 got a score, 479 of them from all six groups.
The holding rule never ran short of names.

Weaknesses: equal group weights are a choice, not a finding; earnings news is missing for about 1 in 9 stocks in 2019; "has
insider data" means we know whether anyone bought, and for most stocks nobody did, so that group only says something about a
few names; the 4 members without a price can't be picked; no sector limit, so the 50 names can bunch up.

### 3. Label (what "good" means)

`src/i_pipeline/labels.py`. For each stock and day: return from the **next open** to the open 5 trading
days later, **minus SPY** over the same window. Beating SPY is the whole goal; if we can't, we hold SPY.

The store also keeps `y_excess_1d` and `y_excess_2d` (same entry, shorter exit) for research on fast crowd moves
(`walk_forward_eval(label=..., horizon=...)`; embargo and t-stat blocks follow the horizon). The live status,
ledger and holdout still use 5 days only.

**One goal signal, pre-registered 2026-12-15 (research only): the 20-day crowd target.** Colin chose one target that
every input is graded and combined toward: the return from the next open to the open **20 trading days** later, minus
the stock's **size benchmark** (IWM for small caps, SPY for S&P 500 names), ranked across tradable stocks each day.
Other horizons become diagnostics. Features combine toward it through **four family scores** (heat, attention, news
reaction, price context: equal-weighted members, directions written down in advance) and one combined score, so 5 tests
face the bar (t >= 2.05) instead of ~85. Heat is a **top-10% flag** family that includes spread to new subreddits
(amended 2026-12-16 after the first pre-holdout run: spread went with worse returns, and viral peak works as an event,
not a gradient). First run (2026-12-15, pre-holdout): viral peak **survives point-in-time engagement** (-4.3% vs SPY
over 20 days, t -4.2; -8.5% over 60, t -7.2); posts rarely gain much after the first collection (median growth 1x). Rules: `docs/TARGET_20D_PREREG.md`; code:
`src/i_pipeline/target20.py`; run: Actions > nlp-bakeoff > task `target20` (report `data/pipeline/target20/latest.md`).
The same run re-tests the viral-peak lead with **point-in-time engagement** (each post's first stored observation,
from the raw run files or the archive copy) because `crowd.top_post_5d` uses the highest engagement ever seen.
The live status, ledger, picks and paper book still use 5 days; the holdout's deciding rule changes only if Colin
confirms it.

Weaknesses: 5 days is one choice of horizon; some crowd effects play out in 1 day, others over months. The 20-day
target has about 12 independent blocks a year (vs ~50 at 5 days), so its t-stats build slowly; first-seen engagement
understates how popular a post became within the 5-day window (conservative), and posts with no stored observation
drop out of the engagement features.
Testing three horizons triples the number of tests, so the meme report raises its pass bar to match. Labels overlap day to day, so every t-stat uses non-overlapping weekly blocks to avoid overcounting.

### 4. Input scoring (is an input real?)

`src/i_pipeline/evaluate.py` -> `data/pipeline/input_status.csv`

Monthly **walk-forward**: for each month, learn each input's direction (does high mean good or bad?) from
the past 36 months only, then measure it on the month it never saw. An input **PASSES** when its last 12
unseen months have a positive rank correlation with the label at **t >= the multiple-testing bar**, and its
whole unseen record is positive too. Inputs that don't pass are PARKED (kept and re-checked monthly).

**Multiple-testing bar** (`pass_bar`): if you flip 37 coins, one will look lucky. So the bar rises with the
number of things tested: t >= 2.0 for one input, ~2.8 for 37, ~2.9 for the ~50 tested after the NLP
judges, ~3.0 for the ~70 with the alternative inputs, ~3.1 for 100.
`RTSA_PASS_BAR=fixed` restores the old flat 2.0.

**Luck tests** (`src/i_pipeline/luck.py`, run with the monthly re-check -> `data/pipeline/input_luck.csv` and an
evening report section). Two second opinions next to the bar, from free standard libraries; neither changes
PASS / PARKED:
- *False discovery rate* (statsmodels, Benjamini-Hochberg): each input's t becomes a p-value and a q-value,
  "the share of flukes if we accept everything down to this one". q <= 10% counts as real. Kinder than the
  bar when several inputs look good together, never kinder than chance when nothing works.
- *Data-snooping test* (arch: Hansen's SPA and Romano-Wolf StepM): resamples whole blocks of weeks of every
  input's out-of-sample results at once and asks whether the best one really beats zero edge (SPY). The
  family SPA p-value is "chance the best is luck"; StepM names the inputs that survive on their own at 10%.
- **Research re-rank** (`src/i_pipeline/luck_eval.py`, `scripts/eval/luck_eval.py`, Actions > nlp-bakeoff >
  `luck_eval`): every test tried so far in three families, S&P 500 inputs (whole OOS record), small-cap
  inputs at 1/2/5 days (two-sided, both signs are candidates) and the four leads as event studies at
  2/5/20/60 days, with BH over *all* tests together and SPA/StepM per family. Report `data/pipeline/luck/latest.md`.
  Pre-holdout only.

Weakness: both views assume the tests we count are all the tests we ran; ideas dropped before they were
coded aren't counted, so the real bar is a bit higher than any of these numbers.

Weaknesses: the bar is strict on purpose, so a genuinely weak-but-real input can stay parked for a long
time. 12 months is a short window for slow effects. Currently **no input passes**.

**Event studies** (`src/i_pipeline/event_study.py`, `scripts/eval/run_alt_inputs.py`): sparse inputs are
also tested as events. Buy at the next open after the filing became public, measure excess return vs SPY
over 5 / 20 / 60 trading days, t from weekly averages, and count the calendar years that were positive.
Nothing is fitted, every group is reported, and congressional trades are also shown by *trade* date as a
hindsight check (not tradable). Prices stop before the locked holdout.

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

Sparse inputs (insider, Congress) only pick stocks that actually had a filing, so a quiet day gives fewer
than 10 picks instead of random ones. A newly added input with no record is replayed over the last 120 days
on its first night.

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
shares, SPY when there are no picks. Exit and risk rules are **option B** (`src/h_trade/risk.py`, numbers in
`risk_variants` in `config.py`):
- Sizing: equal risk per name (inverse of its 20-day average move). Core names 3-10% of the book. Discovery
  names (`sleeve = discovery`) share at most 20% of the book, $40 max each. Unused room goes to SPY.
- Discovery filters: price >= $5, >= $2M a day traded, market cap >= $300M when known, no one-day jump over
  15% in the last 20 days.
- Exits: a discovery name down 25% from entry (or 3x its average daily move) is sold; discovery names are
  sold before earnings; core names have no price stop; anything held 4 weeks is sold at the rebalance.
- Drawdown brake: if the book trails SPY by 10% from its best point, it holds only SPY for 4 weeks.
- Weekly rebalance (Friday evening, fills Monday open), kill switch on a 5% one-day loss, refuses stale signals.
  "Today" is the market session the run belongs to (`fetch.session_day`), not the runner's date.
- **Order window** (`src/h_trade/timing.py`, 2026-12-13). Market day orders sent while the market is closed fill
  at the next 9:30 AM open, which is what the labels and backtests assume; GitHub starts the nightly ~12 h late
  (6-7 AM ET), so the paper step runs under an hour before the open. Before any order the step asks Alpaca's clock
  and calendar (holidays and early closes included): the target session is the first one after the signals'
  session, and orders go in only if the market is closed, its next open is that session and it is at least
  `order_cutoff_min` (15) minutes away. Otherwise nothing is sent and the reason is logged: **late** (market open
  or too close), **missed** (the target session already happened), **already placed** (an order id for that
  session exists at Alpaca: ids are `rtsa-YYYYMMDD-SYMBOL`, so a re-run or a run whose data push failed after
  trading can't double up), **unchecked** (clock unreachable, or a full page of recent orders that can't prove
  none was sent: fail closed). The window is re-checked before every single order, so a batch that starts in time
  but runs into the cutoff stops there (status `rebalance_incomplete`, retried next run; accepted orders aren't
  resent because the next run sizes against the positions they made). Late, missed and unchecked mark the
  rebalance for retry, so the next run rebalances for its own next open; exits that were due are reported
  (`exits_deferred`, a health warning) and re-checked on fresh prices by the next run, without forcing a rebalance.
  "Already placed" is checked before late / missed, so a late re-run of a night that did trade leaves the state alone,
  and any malformed clock, calendar or order-list answer counts as unchecked. The cutoff budget starts before the first
  broker call and is checked right before each order is submitted. Exit orders alone don't count as "already placed" (a later
  run may still owe the rebalance), but their ids are remembered so an exit is never sent twice, and the rebalance
  leaves those shares alone. Unfilled bot orders from earlier sessions are cancelled before any exit, never tonight's.
  A rebalance order the broker rejects, cancels or lets expire unfilled after accepting it makes the next run
  rebalance again. Closes use our own tagged market orders, not Alpaca's close-position call. The 5%
  loss-limit flatten runs before the window is even looked up (an emergency exit never waits on the broker's clock). `paper_runs.csv` records `target_session` and `order_window`;
  the health check shows a **paper orders** warning (dashboard, no email) when orders weren't sent or a batch was
  left incomplete.
- **Data-check gate** (2026-12-31): when any of tonight's data checks is a FAIL, or the checks didn't finish, the
  book does not rebalance, so nothing new is bought on numbers that are probably wrong. Exit rules still run, and the
  drawdown brake may still move the book to SPY. The run is logged as `data_check_failed` (a warning on the health
  check) and the next run with clean data rebalances, whatever weekday it is.
- **Four yardsticks** (`src/n_dashboard/scoreboard.py`, Paper book page): the book since its first evening against SPY
  (would doing nothing have been better?), IWM (were small stocks just up?), the average S&P 500 stock (did picking
  help?) and 500 random baskets of 10 (skill or luck?). Yardsticks are bought once and held, before costs. SPY stays the
  official bar until the holdout is scored. Display only.
- Shadow books (`src/h_trade/shadow.py`) run options A (time exits only), B and C (tight stops) on the same
  picks so the exit rules can be compared after 8-12 weeks of picks.

Weaknesses: assumes the paper account is used only by this bot. Position sizes don't yet use confidence.
GitHub's schedule decides when the run reaches the paper step: on a morning it starts after ~8 AM ET the book
waits a day (warning on the health check; many in a row mean the schedule needs a different trigger). Fractional
orders can only be "day" orders at Alpaca, so "opening auction only" can't be left to the broker; the window is
our own check, with a 15-minute margin. A deferred stop-loss exit waits up to a day.
While nothing passes, the core book is all SPY, so only discovery names test the exit rules, and the gap to SPY says
nothing about picking. The data-check gate treats every FAIL alike: a Reddit outage also delays a rebalance a day, and
shadow books don't have the gate, so B can differ from the live book after such a night.

### Discovery watchlist (side lane)

`src/k_discovery/discovery.py` -> `data/discovery/`

Goal: catch lesser-known names **before** they go mainstream. Every night:
1. Count Reddit mentions and news headlines for **every** ticker, not just S&P 500 names.
2. Flag tickers **outside** the core universe whose attention jumped from a quiet base: <= 1 mention/day over
   the prior 20 trading days, >= 4 in the last 3 days at >= 3x the old rate, on >= 2 of those days, from
   >= 2 places (subreddits or news).
3. Keep only real, tradable stocks: price >= $3, >= $2M average daily dollar volume, 20+ days of prices,
   not an ETF/fund. This also removes most fake tickers (a word with no prices).
4. The top 5 go into a **research record**: bought at the next open, sold 5 trading days later, scored vs
   SPY, in `data/discovery/`, kept apart from the core ledger so it can't pollute core results.
5. The same picks are added to tonight's signals with `sleeve = discovery`, so the **paper book** trades
   them inside its discovery sleeve under the stage 9 rules (20% of the book at most, $40 a name, 25% stop).
   The core ledger, confidence and report headline ignore those rows. `RTSA_DISCOVERY_PAPER=0` turns this off.
6. For each resolved pick we also check whether attention **kept growing** afterwards, which tests the real
   thesis ("we saw it early") separately from whether the stock went up.

On real data from the last ~6 months it flags about 8 names a night before the liquidity filter (e.g. CROX,
LYFT, HUBS, CLSK, AMKR).

Weaknesses: thresholds are first guesses, not tuned; the research record ignores the wider bid/ask spreads
of small stocks (the paper book pays them); Reddit's ticker matcher still misreads some words; the first run downloads prices for a few hundred
candidate symbols (one-time, a few minutes).

### Small-cap universe (test universe for crowd effects)

`src/i_pipeline/smallcap.py` -> `data/market/smallcap_membership.csv`, `data/market/prices_smallcap.csv.gz`

Meme and spread effects happen in small companies, but the core universe is the S&P 500. This is a second,
research universe: the **Russell 2000, point in time**.
1. **Members:** iShares publishes the full IWM holdings file for past dates for free. We store one file per
   month-end since 2020 (US equities only). On day D a stock is a member if it was in IWM at the latest
   month-end on or before D, so names that later grew, shrank, were bought or went bust are in the universe
   exactly while they were members. A file whose own date is more than a week from the date asked for is
   rejected (the site answers some bad dates with *today's* list, which would leak the future into the past).
2. **Fallback:** if past files can't be had, today's holdings are stored once (`source = current_only`) and
   every report built on it opens with a survivorship-bias warning.
3. **Prices:** Yahoo, from 2021, in their own file (names already in the core price file are skipped), so the
   core feature store and S&P 500 tests are untouched. Refreshed nightly (evening step `smallcap`, membership
   re-checked monthly).
4. **Tradable filter:** on day D, price >= $5 and 20-day average dollar volume >= $2M (the discovery sleeve's
   floors). Tests run on tradable member-days only.
5. `build_features(universe="smallcap")` builds any input on this universe (never saved over the core store);
   `scripts/eval/smallcap_eval.py` re-tests the crowd / meme / reaction inputs at 1, 2 and 5 days and the four
   leads as event studies vs **SPY and IWM** (IWM removes the plain size effect), pre-holdout only.
   Run it on GitHub: Actions > nlp-bakeoff > task `smallcap_eval` (report: `data/pipeline/smallcap/latest.md`).

6. **Fallback in use: a Russell-2000-*like* list.** iShares' past files can't be read from GitHub's runners, so
   each month-end the 2,000 most traded US-listed stocks (60-day dollar volume, price >= $1) that were not S&P 500
   members that day become the universe (`dollar_volume_membership`).
7. **Delisted companies put back (2026-12-09, `src/i_pipeline/delisted.py`).** The candidate list used to be
   today's SEC listing priced by Yahoo, so any company that went bust, was bought or was dropped before today was
   simply missing: every lead was measured on survivors only. Now: Tiingo's free public ticker file (first and
   last price day of every US stock, no key) plus Alpaca's inactive assets give the names that stopped trading
   since 2021; Alpaca's free daily bars give their prices, asked `asof` a day the symbol was still in use (symbols
   get reused). A name whose bars run up to today was renamed, not delisted, and is dropped (its history is under
   the new name). They are ranked with the survivors at every month-end. Their Reddit mentions are read again
   from stored posts with the live collision gate, only for posts made while they traded
   (`data/nlp/post_tickers_delisted.csv.gz`, merged in `texts.post_tickers`). After a stock's last bar the
   research code holds the last close as the exit (`hold_last_close`), so a holding period that runs past a
   delisting still counts. List: `data/market/smallcap_delisted.csv` (refreshed monthly with the universe).

First run (2026-12-09): 3,839 delisted names priced, 913 of them in the universe at some month-end; the viral-peak
lead was unchanged (see "Where the system stands today").

Weaknesses: monthly resolution (a mid-month IPO joins at the next month-end); a name neither Tiingo nor Alpaca
knows is still missing, and the last-close exit treats a bankruptcy like a cash buyout at the last trade (real
holders of a bust company often got less, so "avoid" results are if anything understated); iShares can change its site
without notice (the fallback keeps it running, biased); class-share tickers (e.g. `MOG A`) may not match
Yahoo's spelling.

### Leads watchlist (small caps, side lane)

`src/k_discovery/leads.py` -> `data/discovery/leads_*.csv`

Four inputs came close to the bar without clearing it. Instead of waiting years, they are traded **small** so
we learn from real picks, and each one is turned down automatically if it keeps losing.

| lead | fires when (known by the 6 PM run) | direction | home horizon | why we watch it |
|---|---|---|---|---|
| `insider_cluster` | 2+ different insiders bought on the open market within ~2 months; the 2nd filing in the last 5 trading days | buy | 20 days | +1.23% vs SPY at 60 days, t 1.7 |
| `crowd_spread` | Reddit talk reached a subreddit that hadn't mentioned the stock in 20 days (`crowd.new_subs_3d` >= 1) | buy | 5 days | +0.75% per 5 days, t 1.7 (non-S&P names) |
| `news_shrug` | unusual news attention with a small price move, top 10% that day (`reaction.news_shrug_5d`) | buy | 5 days | t ~2.1 on 12 months |
| `viral_top` | its most popular post in 5 days is in the top 10% that day (`crowd.top_post_5d`) | **avoid** | 2 days | a short-term top, t -2.3 |

Every night, on tradable small caps outside the core universe:
1. **Flags.** Every lead that fires is recorded for every name (up to 60 per lead a night), not just the picks,
   and resolved at the lead's home horizon vs SPY and vs IWM. That is each lead's own live record.
2. **Weights.** A lead's expected edge = its research prior (halved, because near-misses overstate) blended with
   its live record: `(n_live x live_mean + 30 x prior) / (n_live + 30)`. After ~30 live flags the record counts
   as much as the research and then takes over. A lead is **benched** (weight 0) when, after 40+ flags, its
   live t is <= -1 against its direction, or when the blend points the wrong way. When `smallcap_eval` has run,
   its small-cap results replace the S&P 500 numbers as priors. Every weight or status change goes to
   `leads_adjustments.csv` with the numbers behind it.
3. **Confidence.** For a name: expected 5-day excess = sum of its active leads' edges (scaled to 5 days);
   uncertainty = their standard errors combined; confidence = chance the excess is above zero. Bands:
   high >= 70%, medium >= 60%, low below.
4. **Picks.** Confidence >= 55%, not at a viral peak, not bought in the last 5 trading days: at most 3 a night.
   They go to tonight's signals as `sleeve = discovery`, ranked **ahead** of the attention-acceleration picks,
   so the paper book's discovery rules size them (20% of the book in total, $40 a name, $5 / $300M floors,
   25% stop, out before earnings, 4-week max hold). `RTSA_LEADS=0` turns the step off,
   `RTSA_LEADS_PAPER=0` keeps the record but trades nothing.
5. The evening report shows each lead's prior, live record and status, tonight's shortlist and the latest
   weight changes.

Weaknesses: the priors come from small, partly biased samples (the spread and viral leads were found on
discovery names); `top_post_5d` uses the highest engagement ever seen for a post, so it leans slightly on the
future; insider clusters need the SEC feed to keep running for small caps (the nightly Form 4 fetch now includes
the current Russell 2000); live records from 2026-12-07 on are inside the locked holdout, which is fine for
self-weighting but must not be used to *redesign* the leads before the final test; a $40 position in a small
cap pays a much wider bid/ask spread than the record assumes.

### 10. Evening report

`src/j_ledger/report.py` -> `data/reports/latest.md` (and `evening_YYYYMMDD.md`)

Summary, each step's result, what changed (status changes, verdict changes), what finished its 5 days,
what each signal picked tonight, the scorecard, **confidence** (bar, top signals, tonight's picks with
ranges, log changes, calibration), **data checks** (only problems, near the top), **luck tests** (q-values,
StepM, family SPA p after the monthly re-check), **discovery** (picks, sleeve record), **leads watchlist** (each lead's
prior, live record and status, tonight's shortlist, weight changes), **segment tilts**, paper trading,
and data snapshot health.

**Emails and the agent log** (2026-12-14, `src/n_dashboard/agent_log.py`; Colin: "email me only when something
needs me"). Email (`ALERT_*` secrets) goes out only for:
- **a red night**: any health FAIL (`health.alert`; WARNs are not emailed);
- **broken several nights**: an evening step FAILED, or a nightly social collector failed or was blocked, on each of
  the last 3 runs (`agent_log.streaks`; the same issue at most once a week, `data/reports/needs_you_sent.json`);
- **a big issue in your account**: concentration, or a holding 15%+ vs SPY in 5 days (`holdings.email_worthy`);
- **the Sunday summary**: four lines (`digest.py`).

Every email is a **Cense email** (`src/n_dashboard/email_html.py`, 2026-12-14): one layout built from a small model
(status, title, one-line lead, labeled rows, links), sent as HTML with a plain-text twin. White card on a parchment
light page (Carbon tokens), status as a word with a shape (brass ● all fine, amber ▲ needs a look, red ■ failed), tickers in mono,
green and red only on returns, tables and inline styles so Gmail keeps it; Apple Mail and other clients that follow
the system theme get the dark palette. The watchdog and the early-failure heads-up use it too (standard library only).

Everything else goes to the **agent log**, for an agent to read and act on: `data/reports/agent_inbox.jsonl` (one
JSON object per item per night: date, source, kind, level, subject, detail, emailed, private; 120 days) and
`data/reports/agent_digest.json` (rolling 7 days: nights, failed steps, Reddit posts, social rows and nightly
collector statuses, research jobs with their last status, streaks, tonight's health problems, inbox items). Both
are inside the encrypted snapshot. `agent_digest_public.json` drops private items (holdings) and is uploaded by the
nightly as the `agent-digest` artifact (30 days), so an agent without the data passphrase can read it with
`gh api repos/KirbysGit/sentimentTrader/actions/artifacts?name=agent-digest`.

Weaknesses and bottlenecks:
- **Nothing acts on the agent log yet.** It is written for an agent (a Claude session, or a future scheduled job)
  to read; until one does, items that don't email are only seen on the dashboard.
- **Streaks count runs, not calendar nights.** A night that never ran (watchdog's job) doesn't break or extend one.
- **15% is a judgment call** for "big move"; 10-15% moves still show on the Portfolio page.

### 11. Dashboard (seeing the system at a glance)

`backend/src/n_dashboard/export.py` (data) + `dashboard/` (site: plain HTML/CSS/JS, no build step, no libraries)
-> GitHub Pages, published by `.github/workflows/nightly.yml` every night and by `.github/workflows/dashboard.yml`
when the site changes (or by hand).

- **Pipeline Explorer (System > Pipeline, 2026-12-11; replaced the static Flow map).** A pannable, zoomable canvas
  of the whole system that is **always there, with or without data**. Inputs sit at the top and feed down a vertical
  conveyor through four tinted stage regions (Collect `#A5D8F3`, Process `#729FF5`, Decide `#5268E8`, Act and learn
  `#A49AD6`). Node shape tells the type: source (small rounded), processor (rectangle with a stage rail), storage
  (cylinder), decision gate (outlined, cut corners), output (wide, top rule); feedback is a dashed return line
  (ledger -> combine). A component feeding three or more below it gets one trunk and a bus, like a conveyor. A
  persistent, collapsible inspector on the right shows the selected component, connection or stage in four tabs:
  **Overview** (what it does, parts, last night), **Data** (receives, sends, produces; each a link to that
  component), **History** (last 14 nights) and **Code** (the files that implement it and its section of this doc).
  Also: search by name or step number (`/`), collapsible stages, a minimap, stage headings pinned to the left edge
  while panning, semantic zoom (far out, only the four stages), keyboard access, and deep links (`#flow/2b`).
  **Nothing moves unless Replay is on**: Replay is a labeled reconstruction of the last nightly run from its step
  results (components light up in dependency order, dots travel along the connections, a failed step stops its
  dots; real timings aren't recorded, so the banner says so; off under reduced motion). Status lights come from the
  last run only (`export.FLOW_STEPS`, matched by step number): only a failed step, a crashed collection or an empty
  feed is "failed"; a data check that flags one input is a warning. The system panel names the bottleneck: first
  failed step, else the first that let nothing through, else the first warning.
  **One definition file:** `dashboard/pipeline.js` lists every stage, component (id, step number, stage, type, what
  it does, parts, outputs, code paths, doc heading, position) and connection (what passes along it, data or
  feedback); `dashboard/explorer.js` only draws it. A new component or step goes in `pipeline.js`, `FLOW_STEPS` and
  this doc with the same number; a test checks that every `FLOW_STEPS` number has a node, that every code path and
  doc heading exists, and that nothing is unconnected. **Why no library:** the site has no build step and holds
  decrypted private data, so it loads no third-party script; React Flow needs React and a bundler, and Cytoscape or
  JointJS would add a CDN dependency and still need custom shapes and an HTML inspector. The layout is a fixed
  conveyor (stage, row, x) rather than an auto-layout, so ~900 lines of plain SVG cover it; ELK.js (standalone
  bundle) is the drop-in if the graph outgrows hand positions. Visual rules: `docs/DESIGN_STANDARDS.md`.
  **Plain-language notes (2026-12-13).** Every component carries an `about` note in `pipeline.js`: what it is,
  why it is in the system (the crowd question it answers), what it can and can't tell us, and its status today as
  one word from `statusWords` (in use, waiting, watching, no edge yet, too new, stand-in, benched) plus a sentence.
  On the canvas a small (i) in each component's corner shows the "why" and the status on hover; clicking it opens
  the full note at the top of the inspector's Overview tab (the technical "how it works" follows). A test checks
  every component has a complete note from the shared word list and no quant jargon (t-stats, out-of-sample,
  beta...), so a new input can't be added without saying why it's there. Weakness: the status sentences are written
  by hand from the latest research runs, so a result that changes has to be updated there in the same pull request
  (nothing reads them from the nightly numbers yet).
  `build_dashboard.py` copies all of `dashboard/` (including `brand/`) and stamps one hash over `app.js`,
  `style.css`, `brand/carbon.css`, `pipeline.js`, `explorer.js` and `explorer.css` into index.html (`?v=<hash>`)
  so a browser never runs an old script against new data (that once left the tab blank).
- **What it shows (Scrip 2026-12-11, Market 2026-12-14, Cense Overview 2026-12-21).** Six sections (Market is described above). **Overview**: an open
  strip of four numbers (your account total, watch only; the paper book's value; the book vs SPY; what the book holds
  or targets, never called a fill), then **Needs attention** as the page's heading (failed or stale runs, unbuilt
  sections, heads-ups on your holdings; the page-wide banners move here) and **What changed tonight** (trades, the
  model's call, signals that changed status, leads, data notes), with a side column for the paper book vs SPY chart
  (1M / 3M / All) and your **largest holdings**, and the last nightly run as a footer line. The header shows the
  snapshot time and the price date separately ("not live"). **Portfolio**: positions first, then heads-ups, sector
  exposure, look-through and crypto. **Paper book** (was Performance): book and SPY, book minus SPY, A/B/C shadow
  books, discovery sleeve, last orders. **Research** (sub-nav): Signals (strongest inputs vs the pass bar, luck
  tests, ledger scorecard, confidence ranges, status changes); Crowd and news (was Hype: Reddit attention with
  sparklines, news counts, small-cap leads, discovery, viral-peak avoid list, each lead's record); Sources (one deep view per source, below); Graph (every
  company with a GICS sector; links: co-movement, supply chain, shared directors, competitors, 10-K mentions;
  color = last 5 days vs SPY, size = Reddit mentions). **System** (sub-nav): Pipeline (the explorer above) and Nightly runs (live
  GitHub Actions history + evening-step matrix, health, data checks). Old hash links still work.
- **Market page (the market's voice, 2026-12-14).** Colin wanted to stay in the know without reading each
  platform's table on its own. `src/n_dashboard/voice.py` builds the `voice` section of the summary; the
  **Market** tab (second, after Overview) shows it. Five parts, top to bottom: (1) SPY today / 5 / 20 days and two
  or three plain sentences (which sector led and lagged over 5 days, small caps against SPY, what the crowd is
  loudest about and what is rising fastest); (2) **top stories**: Alpaca headlines since the close before the last
  session, roundups dropped ("stocks moving...", 4+ tickers), headlines that share a ticker and ~30% of their wording
  counted as one story, names we have no price for dropped, ranked by coverage (number of articles), the size of its
  stocks' move against SPY and how much the crowd talks about them (analyst price-target notes ranked down); each is
  paired with its stocks' return minus SPY that session and a reaction word (jumped / rose / barely moved / fell /
  dropped); headlines after the session's close (1 PM on early-close days) are a separate "After the close"
  list (up to 5, never paired with the finished session's move); the headline opens to Alpaca's short summary;
  (3) **worth attention**: per platform, mentions in the last 3 days (Reddit: resolved mention counts; Stocktwits
  and Bluesky: unique authors per ticker per day from the social archive) as a share of that platform's talk and
  against its normal (the 28 days before, once a platform has 7+ days of history); every platform gets an equal
  vote; a name is "loud" if in the top 8 by share, "rising" at 2x+ normal with a minimum count; a platform
  "agrees" (and gets a mark) only when the name is among its 15 loudest or at 2x+ its normal there; sorted by how many
  platforms agree; (4) **sub-markets**: IWM, QQQ, SMH, the 11 SPDR sector funds and an equal-weight basket of
  Reddit's 10 most-talked-about names, each against SPY today / 5 days, with its share of all the talk (n/a for
  QQQ: no free, reliable Nasdaq-100 member list to count against);
  (5) **biggest moves**: the 8 largest one-session moves against SPY among the names we follow, tagged with what
  came with them (news in 3 days, crowd talk, both, or "no story found"). The Overview's "Tonight" list gets one
  line (SPY's day, the two loudest names, the top story). **News text:** we keep the headline and Alpaca's short
  summary (free); article bodies are available free (`include_content`) but not downloaded, and the page judges a
  story by the market's reaction, not its tone. **Display only:** fixed, hand-set thresholds at the top of
  `voice.py`, nothing fitted to returns, nothing feeds the feature store, model, ledger or paper book, so the freeze
  and the locked holdout are untouched. The social archive is only on disk in the nightly, so the nightly saves the
  section to `data/reports/market_voice.json`; a site-only rebuild reuses it only when its prices date matches
  `prices_daily.csv`, otherwise it rebuilds without them and the page says Stocktwits and Bluesky aren't in it. Small
  caps are priced too (so their stories pair with a move), but only talked-about ones can take a "biggest moves" slot.
- **Sources page (2026-12-14).** Colin: "say you click on Reddit... what subreddits are we pulling from? What is the
  hype per subreddit?... What are some less confident things that are kind of appearing across every subreddit?"
  `src/n_dashboard/sources.py` builds the `sources` section; **Research > Sources** shows one view per source
  (`#sources/reddit`, `/stocktwits`, `/bluesky`, `/news`; `#sources/reddit/<subreddit>` opens one subreddit), and
  the Reddit, Alpaca news and Social archive nodes on System > Pipeline link to it. **Reddit**: posts from the wide
  archive (all 22 subreddits, author ids, flairs, stickied mod posts dropped) plus the processed posts of the 7 core
  subreddits for days before the archive began. Tickers in archive posts come from a light reader: $cashtags, plus
  listed upper-case symbols that pass the same collision gate as the live extractor (`ticker_resolver.py`; no
  company-name matching). Per subreddit: posts and people in the last 3 days against its own normal (the 28 days
  before, once it has 7+ days), its **voice** over 7 days (share of posts tagged meme, hype, research, question,
  news link, gain/loss screenshot, sarcasm by `a_social/tags.py`, newest 400 posts, and the lean of its meme language
  from `l_nlp/slang.py`, summed up in one sentence), top 3 flairs, the 5 names most people talk about (new to that
  subreddit or 2x its normal there, headlines, 5 days vs SPY) and its 3 most-engaged posts (points + 2x comments as
  stored). **Early spread**: names outside the 15 most-posted-about that turned up in 3+ subreddits in 3 days; each
  with the subreddits in order of first appearance (new ones marked), distinct authors ("one account" = cross-posting,
  ranked last), the timing against Alpaca news (a real headline, not a roundup or analyst note, in the 7 days
  before the first post = "after the news"; one after = "talk first, news N h later"; none = "no news yet"), 5 days vs
  SPY ("already moved" at 10%+) and an example title. **Stocktwits**: loudest and rising by unique authors with the
  self-labelled bullish share. **Bluesky**: loudest, rising, and names found only by the broad phrase search (not on
  the watch list). **News**: publishers, share of roundups and analyst notes, most covered, and "the crowd got there
  first": names with 3+ Reddit posts in 2+ subreddits in the 5 days before their first real headline. Display only,
  hand-set constants at the top of `sources.py`; saved to `data/reports/sources.json` (temp file, then swapped in) for
  site-only rebuilds (same rule as the Market page). **Cutoff:** everything (posts, messages, headlines) stops at
  6 PM New York on the last priced session, so a run GitHub starts the next morning doesn't mix next-morning talk into
  the night's report. **People:** a post with no author on file (core posts from before the archive, deleted
  accounts) never counts as a person; "people vs normal" is shown only where a subreddit has 7+ days of authors.
  Each subreddit also shows its people in the last 3 days against its own 3-day people normal; Stocktwits and
  Bluesky messages with no author id stay unknown too. Bluesky's "found only by phrase" list counts only rows from a
  recorded phrase query and drops any name a cashtag search also found. "First headline" and "crowd first" only see
  the news we have stored (the page says how many days back that is), so "talk first" means first within that window.
  A daytime rebuild (`dashboard.yml`) has no social archive on disk: it reuses the nightly's `sources.json`, and
  before the first nightly with this page it shows a **partial view** (core subreddits' older posts only, "authors not
  on file", the 15 research subreddits "not loaded") instead of "0 people" and "0 posts". Image and link posts (gain
  screenshots, charts) are stored and counted like any post; only their tickers depend on the title.
  **Beyond tickers (2026-12-14, Colin: "how can we begin to drift away from overfitting just to tickers?").** Every
  post also gets a **kind** from cheap fixed rules (`src/a_social/post_kinds.py`, versioned): gain, loss, YOLO,
  research, news, chart, question, meme or other (flair first, then "$300 to 13k" / "+412%" style titles, then words;
  an image that is none of those is a meme), plus an image flag (link domain, `post_hint`, gallery). The Reddit view
  adds **Crowd mood** (the mix of kinds in the last 3 days against the normal mix, a "euphoria" number = gains + YOLOs
  minus losses + questions in share points, the share of image posts, the share of posters who are new faces, and
  posts claiming 10x or more), **Wins, losses and YOLOs** (the most-engaged result posts with the multiple when the
  title has one) and **Themes** (talk about a fixed list of themes, with or without a ticker, against the fund each
  lines up with: `src/a_social/themes.py`, frozen 2026-12-14); each subreddit's detail shows its own mood. Mood uses
  archived posts only on both sides (the core subreddits' older processed posts have no flair or image flag), so it
  has no normal until the archive has 7 days of history; new faces need 7 days of authors too. Since the same day the
  archive also stores each post's `post_hint`, gallery and video flags and its image links (`image_urls`, up to 10;
  links only, never the pictures), so screenshots can be read later. Display only; the research rows are listed below.
  **Image reader** (`src/a_social/image_reader.py`, `img-v1`, last collector of the nightly social step, ~10% of its
  budget, at most 150 images a night, most-engaged posts first, `RTSA_IMAGES=0` off): fetches each image post's first
  3 images from Reddit's own image hosts into memory, shrinks them, reads them with **RapidOCR** (free, Apache-2.0,
  PaddleOCR models on onnxruntime, ~1 s an image on a CPU runner, models inside the wheel) and drops the picture. It
  stores only what it read, as archive kind `reddit_images` (id `t3_xxx#img0`): the text (cut to 1,500 characters),
  an image kind from fixed rules (gain / loss screenshot = a brokerage screen with a signed result, position, chart,
  captioned image, picture), the P&L % and $ it shows, option contracts ("LUNR 12.5C 1/16"), $tickers, OCR
  confidence and a short hash to spot reposts. The Sources page shows "screenshot says ..." next to result posts and
  **What people are riding**: tickers on gain, loss and position screenshots by how many different people, with
  counts of gain vs loss shots and the typical result. Weaknesses: screenshots can be edited and OCR misreads digits
  (it is "what the picture says", not a fact); gain posts are survivorship-biased and arrive after the move, so they
  measure hype, not skill; memes with no text aren't understood (a small free vision model, Qwen3-VL-2B on llama.cpp,
  is the next step for those); an image host that refuses GitHub's runners shows as "blocked", not a failure.
  Only public post titles leave the snapshot (Reddit titles from the title field; no bodies, no author ids, no
  Bluesky text).
- **Look inside a source (2026-12-14).** Colin: "I see Reddit, it says 7 finance subreddits... what are the 7?...
  I would love to see the way you analyze a post." On System > Pipeline every Collect box now carries its service's
  mark (Reddit, Bluesky, Wikipedia from Simple Icons, CC0, bundled in `dashboard/source-logos.js`; a 2-3 letter
  monogram such as AL, YF, SEC where no free mark exists), never fetched by the browser. Reddit, Alpaca news and
  the Social archive show a stacked card and a **Look inside** button (or double-click): a sub-map of that source
  (`#inside/reddit`, `/news`, `/social`) drawn by the same explorer from `insides` in `dashboard/pipeline.js`. The
  Reddit sub-map lists the 7 live subreddits and the 15 stored-only ones (each with posts in 3 days, its voice, top
  names, newest posts and comments), then every reading step in order (ticker finder, collision check, the old
  per-subreddit sentiment model, VADER, hype rules, slang reader, FinBERT, WSB model, benched judges, archive tags)
  and what each feeds (Reddit, NLP and crowd inputs; scoring; picks), with a then-and-now table against the first
  SentimentTrader. **Walk through a post** (`#inside/reddit/walk`) runs up to 3 real recent core posts (a meme post,
  a research post, one where the collision check threw out a look-alike word) through the real code in 12 steps:
  `src/n_dashboard/inside.py` calls the live extractor's own steps (`RedditProcessor` with its sentiment model
  swapped out), the slang reader and hype rules, and reads the stored judge scores (`data/nlp/scores_*.csv.gz`) and
  the stored old-model sentiment; a score with no stored value is recomputed (rules) or shown as "not read yet"
  (models). The last step says plainly what is used tonight, tested, stored only or only shown. Built inside the
  `sources` section (`sources.inside`, cached with `sources.json`), display only, feeds nothing.
  **Privacy change from the Sources page:** this view ships post excerpts (first 280 characters), comment and
  Stocktwits/Bluesky text and up to 900 characters of each walked post **inside the encrypted summary**; still no
  author names, handles or ids. **Weak spots:** it is a nightly snapshot, not live (the page says "as of"); the walk
  re-runs the rules on today's code, so a post read before a rule change can show a different answer than the night
  it was scored; a post the models haven't scored yet shows "not read yet"; without the ticker lists on disk (a bare
  checkout) the walk falls back to the Sources page's light reader and says so. The walk reads title + body only; the nightly also reads the top comments collected with the post, so the walk shows the nightly's own kept tickers beside its own (from `post_tickers_all.csv`). The "used for a trade" verdict counts only passing inputs built from Reddit (news-only numbers under the NLP judges, such as `news_tone_5d`, don't count). Handles and emails written inside any shown text (u/name, @name, a@b.com) are replaced with u/[user], @[user] and [email], in the walk's normalized text too. Timestamps are made UTC before the cutoff. Reddit links are shipped only when they are a plain post link (/r/<sub>/comments/<id>/), so profile links never leave; malformed points or comment counts count as 0 rather than emptying the list. Posts after the report's 6 PM cutoff are left out of both the newest posts and the walk. Stored scores and post tickers are looked up in chunks (those files only grow). A walk that ran without the live extractor, or posts that failed to trace, are listed in the section's errors so a degraded night isn't read as a quiet one.
- **Company logos (2026-12-13).** `src/n_dashboard/logos.py` picks the tickers the site lists (your holdings and
  look-through names first, then paper orders, picks, leads, discovery, Reddit and news; at most 160, not the
  graph's hundreds), fetches each logo from `nvstly/icons` on GitHub (free, no key, transparent PNGs for most NYSE
  and NASDAQ names), trims and shrinks it to a 48 px WebP (~1.5 KB) and puts it **inside the encrypted summary**
  (`logos`: ticker -> data URI + a "light" flag for logos drawn white for dark screens, which get a dark tile in the
  light theme). Why not load logos in the browser: a request for "VOO.png" would tell the logo host what you hold;
  separate image files on the public site would leak the list through their names. Cache:
  `data/private/logos.json` (found: 60 days, missing: retried after 14). Lookups run only when `RTSA_LOGOS=1`
  (set on the nightly's dashboard build, which pushes the data and so keeps the cache; the read-only `dashboard.yml`
  rebuild and tests use the cache only), capped at 90 s per build including requests in flight. Index funds and
  ETFs are never looked up. Funds, ETFs, crypto and misses show a neutral two-letter monogram.
- **Motion (2026-12-13).** The first time a page opens in a visit, its sections fade in 50 ms apart, key numbers
  fade up at their real value (no count-up through values the data never had), chart lines draw left to right and
  bars grow; switching tabs slides the active-tab marker and
  fades the page in (220 ms). A theme switch, resize or re-sort never replays it, nothing loops, and
  `prefers-reduced-motion` turns all of it off (the final numbers are in the HTML from the start). While the
  summary downloads and decrypts, a static skeleton of the Overview shows (no shimmer). The Pipeline Explorer is
  unchanged: dots move only in Replay. Rules: `docs/DESIGN_STANDARDS.md` "Motion" and "Company logos".
- **Brand (Cense, 2026-12-21; was Scrip Glacier).** The Cense kit's own SVGs, icons and Carbon tokens
  (`carbon.css` / `carbon.json`) live in `dashboard/brand/` (not redrawn); `style.css` maps the tokens to the site's
  names. Dark by default; the light theme (parchment, ink, darker brass for text) is provisional, because the handoff
  approves light only for the logo so far. Green and red mean outcomes (returns) only; "ok" is a brass check, and
  every status has a shape or word, not color alone. Storage keys, route hashes, secret names and the repo keep their
  old names. Weaknesses: the wordmark weight and tracking are a starting point awaiting Colin's review, and no
  trademark or domain check has been done on the name.
- **How the data gets there safely.** `export.build()` reads only files the evening already wrote and keeps
  summaries (no keys, account numbers, raw posts or logs). The repo and its Pages site are public, so
  `scripts/ci/build_dashboard.py` encrypts the JSON (AES-256-GCM, key from the `DASHBOARD_PASSPHRASE` secret via
  PBKDF2) and the browser decrypts it after you type the passphrase once. Without the secret the site ships with
  no data. `--plain` (unencrypted, for local previews) refuses to run on Actions.
- **Each section on its own.** A broken section is left empty and named in a banner; the rest still shows.
- **Nightly health banner (2026-12-09).** Every page shows a banner when tonight's health check found a problem
  (0 Reddit posts, a failed step, a stale feed) or when the data is more than 36 hours old (checked in the browser,
  so a night that never ran still shows). Runs has a "Tonight's health" card with every non-OK row.
- **My holdings (watch only).** `src/n_dashboard/holdings.py` reads your Fidelity positions export from the
  `HOLDINGS_CSV` secret (account numbers and names dropped, cash and crypto skipped, accounts summed), maps each
  name to a sector (GICS list, else Yahoo, cached in `data/private/`; funds are their own bucket), and adds the
  names the S&P graph lacks as extra nodes. Heads-ups per name: Reddit spike (3x its 30-day average, 10+
  mentions), viral peak (leads `viral_top` flag), news burst (8+ headlines in 3 days), big move (10%+ vs SPY in
  5 days), sector swing (sector average 4%+ vs SPY in 5 days), earnings within 5 days. The nightly build can
  email through any SMTP account (`ALERT_SMTP_*` secrets), but **only concentration and big moves of 15%+ vs SPY**
  (2026-12-14; at most 6 lines, "+N more on the dashboard"); every other heads-up is on the Portfolio page and in
  the private part of the agent log. `data/private/alerts_sent.csv` (inside the encrypted snapshot) stops the same
  name + reason repeating for 5 days. Nothing here trades.
- **Fund look-through + concentration.** Each fund's value is spread over its sector weights and its top holdings
  (Yahoo `funds_data`, cached a week in `data/private/fund_lookthrough.json`), giving exposure by sector (direct
  vs through funds), by name and by theme (sub-industry). One sector or theme at 40%+ of the account raises a
  `concentration` heads-up (emailed at most every 30 days).
- **Holdings coach (2026-12-14).** `src/n_dashboard/coach.py` turns the heads-ups into suggestions (the
  "Coach" button on every page opens a side panel; `dashboard/coach.js`). For each stock held it sets a **plan ahead
  of time**, meant to be entered once as free Fidelity price alerts: *add below* = 200-day average (only while the
  stock is under 15% of the account), *trim above* = the price at which it would be 20% of the account, *review
  below* = 3-month high minus 2.5 typical one-month moves (not a stop: re-check why you own it). One valuation
  basis: values are the Fidelity export's (same as the look-through); each stock is moved to its latest close from
  the export's own price with everything else held as exported, so "past the trim price" and "over 20%" always
  agree across cards, the plan table and the answers; prices come from the nightly
  price file only (no live lookup, which would tell a third party what you hold), rescaled to real unadjusted
  closes so they can be typed into a broker alert. Names without local price history get no levels and say so. Each card
  (concentration, big move, earnings ahead, a name at its trim or review line, Reddit talk **building** over a week
  before any spike, spike, viral peak, news burst) gives what it means in dollars, 2-4 options with what each is
  good for and costs, one suggested default, when doing nothing is right, and what to set ahead. Concentration
  options: do nothing, point new money elsewhere (to the fund you hold with the least of that sector), trim a
  quarter of the excess each quarter (moved out of that sector), or rebalance on one date a year; the new-money
  option is dropped when it would take more than the account's current size. The Fidelity export's account names are read
  only to compute each position's share held outside IRAs/401(k)s (`taxable_%`, whole-word match; unknown when
  the export has no account name), then dropped; tax notes are hedged ("may be taxed", "check"). Question chips
  ("Should I trim NVDA?", "What if MU drops 20%?") are answered from the same numbers. Overview's "Needs attention"
  shows at most three coach lines instead of the raw heads-ups; Portfolio gets a "Your plan" table. Everything
  ships inside the encrypted summary; display only, never trades, never feeds the model, paper book or holdout.
  The trained local agent that could replace these rules is a plan only: `docs/LOCAL_AGENT_PLAN.md`.
  Since 2026-12-19 every card also carries one plain instruction (`do`: account weight + "Do: ..." with the price
  level), the panel opens with a **Today** line (the first card worth a decision, or "No action needed today"), and
  the holdings email puts the same "Do:" line under each big move and concentration row.
- **Coinbase balances (watch only).** `src/n_dashboard/coinbase.py` reads spot balances, cost basis and unrealized
  P&L with a View-only CDP key (`COINBASE_API_KEY_NAME`, `COINBASE_API_PRIVATE_KEY`; ES256 JWT, GET only). It
  checks `key_permissions` first and reads nothing if the key can trade or transfer. Shown on the Holdings tab
  only; crypto stays out of signals and trading.
- `dashboard/index.html?demo` shows synthetic numbers (`demo.json`, `scripts/ci/dashboard_demo.py`).

Weaknesses and bottlenecks:
- **The coach's limits are hand-set, not learned or tested.** 15% / 20% per stock and 40% per sector are common
  rules of thumb, not Colin's own targets; the review line is a volatility rule, not a prediction. It doesn't know
  his goals, tax lots or holding periods (only the taxable share), and suggestions haven't been scored against
  simply holding. Plan levels need about 60 days of prices (200 for the add level) and are a night old. Weights
  are as of the last Fidelity export: a big move since then isn't in them (the trim price still catches it).
  Held names outside the price file (small caps, ADRs) get no levels until they are added to it.
- **Market page rules are first guesses.** "Loud", "rising" (2x normal), story grouping (shared ticker + ~30% of the
  wording) and story ranking are hand-set for readability; a story can be split in two or two different stories
  merged. Stocktwits and Bluesky started Dec 11, so they have no "normal" until ~7 days of history, and Stocktwits
  is read per symbol (busy names are sampled), so its counts say who is talking more than how much. Alpaca's free
  news is the Benzinga feed: no engagement numbers, so "top" means most covered and most reacted-to, not most read.
  Macro headlines carry no ticker and are paired with SPY's day. Big moves only cover names with prices on file
  (S&P list, ETFs, small caps the crowd talks about).
- **Source views are a reading aid, not evidence.** The extra 15 subreddits, Stocktwits and Bluesky started Dec 11,
  so their "normal" is thin until January; the light ticker reader misses company names ("Nvidia") in archive posts
  and can still let a listed symbol that is also slang through; points and comments are as stored (usually within a
  day of posting), so a post that took off later ranks low; Stocktwits and Bluesky only answer for names we ask
  about (watch list), so they confirm more than they discover; "talk first" only means first among what we collect
  (Alpaca's free news is mostly Benzinga, and a story can break elsewhere first); and the voice tags are cheap
  rules, so "research" means "written like research".
- **Logo coverage.** One free source (a community icon set, no stated license; logos are their companies'
  trademarks, used here for identification on a private page). ETFs, mutual funds and some small caps have no
  logo there and show a monogram; a wrong or outdated logo can only be fixed upstream or by adding a second
  source in `logos.SOURCES`. Every logo adds ~2 KB to the encrypted summary.
- **Once a night.** The site is as fresh as the last nightly run (plus the live GitHub run list); nothing
  intraday. The Overview says "Prices through the <date> close" so it never looks live.
- **Overview sentences are rules, not judgment.** "Needs attention" and "Tonight" are built in the browser from
  fields already in the summary (health, run steps, holdings alerts, ledger events, decisions); a new kind of
  event shows up there only if `pageOverview` in `app.js` is taught about it.
- **Pipeline positions are hand-set.** Each component's x and row live in `pipeline.js`; a new component needs a
  free spot, and edges route around nodes with a simple clear-lane search, not a layout engine. Fine at ~30
  components; past ~60, switch to ELK.js. Replay order is reconstructed (dependency order), not timed: the
  nightly doesn't record per-step start and end times yet.
- **Flow counts are a summary, not a funnel.** Each stage's number is a different unit (posts, stocks, inputs,
  orders), so the row shows where things stop, not an exact drop-off rate. The dots come from the evening steps only;
  past nights' health rows aren't kept, so a night with a WARN data check but no failed step shows green there.
  Box-to-step mapping lives in `export.FLOW_STEPS`: a new evening step must be added to it or it won't color
  any box. A nightly that started before a merge republishes the site from its older checkout; re-run
  Actions > dashboard after merging a site change if a nightly is running.
- **Graph = S&P names only.** Nodes come from `industries.csv` (GICS list); discovery and small-cap names have
  no sector there, so they show in the Hype tab but not on the graph. Edges are capped (4 per company per
  layer, 3 for co-movement at rho >= 0.5) to keep the page fast, so it is a view, not the full graph.
- **Passphrase on the device.** "Remember on this device" keeps it in the browser's local storage; use the lock
  button on shared computers. Anyone with the passphrase can read the summary, nothing more.
- **Holdings go stale.** Fidelity has no public API for personal accounts, so positions are only as fresh as the
  last CSV pasted into the secret. Look-through uses only each fund's top ~10 holdings by name (the rest counts
  by sector only), and depends on Yahoo's free fund data, which can lag or be missing. Heads-up thresholds
  (including 40% concentration) are first guesses, not tested signals. Coinbase cost basis is Coinbase's own
  figure and can be incomplete for coins moved in from elsewhere.
- **Export reads prices_daily.csv in chunks** for 5-day returns and co-movement; it adds a little time after
  the data push, never to collection.

---

## Daily self-review

`docs/review/README.md` (questions and limits), `docs/review/EXPERIMENTS.md` (the experiment register),
`backend/scripts/review/nightly_facts.py`, `backend/src/i_pipeline/experiments.py`

Each morning a scheduled Claude task works backwards from the goal (invest autonomously), names the weakest link today,
and ends each question in fix, test, keep or park, with at most one action a day. Its log is one GitHub issue, and open actions
are issues labeled `review-action`. Colin gets a note of five lines or fewer.

- **Facts.** `nightly_facts.py` reads the last run's health table, refused sources and the agent log's public half
  (printed in the run log by `run_summary.py` as one `AGENT-DIGEST` line), run times, failed workflows, open actions
  and pull requests.
- **Blind on purpose.** It never sees how signals, picks or the paper book have done since 2026-12-07, so it can't tune
  the system on the locked test.
- **Experiments.** One a week, at most 24 before 2027-06-17, each written down and committed before it runs, on
  pre-holdout data and existing inputs, all against one bar (t 2.64). A pass is only a candidate for the next locked
  test. Run with Actions > nlp-bakeoff > task `experiment`; it reads the data snapshot and never writes it.
- **What it may change.** Breakages and safety gaps. Trading rules, money, keys and the holdout wait for Colin.

Weaknesses: Claude reviewing its own work has blind spots (the weekly review by other models is the second opinion, and
now fails visibly when nobody answers); the pre-holdout data has been searched many times, so a pass there is weak
evidence; being blind means it can't notice a live signal going wrong, which stays with the ledger and with Colin.

## Where the system stands today (2026-12-07)

- No input passes the out-of-sample bar, so the strategy holds SPY. The earlier "edge" on a hand-picked
  list was hindsight; on the point-in-time S&P 500 nothing beats SPY reliably yet.
- Reddit inputs add nothing so far; news inputs have only ~7 months of history.
- NLP bake-off (2026-12-07): no text judge predicts 5-day returns yet (best |t| ~1.7). Hand-written hype rules
  are the only judge that tells WSB from SecurityAnalysis; the small zero-shot model and 0.5B LLM failed that
  check and are too slow on a free runner, so they are benched. See stage 2b.
- Meme language + crowd spread (2026-12-07): the slang reader tells WSB from the serious subs (0.19 vs <= 0.04),
  but no meme or spread feature passes at 1, 2 or 5 days. Leads on small caps outside the S&P 500: spread to
  new subreddits (+0.75%/5 days, t 1.7) and "most popular post = short-term top" (t -2.3 at 2 days). See 2c.
- Alternative inputs (2026-12-07, research run before the holdout): **none passes** (54 inputs in that run, bar
  t >= 2.9). Congress trades are lagged noise: by filing date, member purchases beat SPY by -0.05% (5 days),
  +0.17% (20), +0.45% (60), all with |t| < 1.4, and by *trade* date (hindsight) there is nothing either.
  Nancy Pelosi's 64 purchases lagged SPY (-1.3% over 5 days; too few to mean much). Net congressional buying
  over 60 days has t ~2.4, below the bar and in the "buying is bad" direction. Short interest, reaction and
  Wikipedia features are noise; Wikipedia attention per dollar traded flipped sign (t -3.5 against the learned
  direction), which is a warning sign, not an edge. "News that gets a shrug" looks promising (t ~2.1) on only
  12 months.
- Insider buying (2026-12-07, SEC data 2017 to mid-October, pre-holdout): **none passes**. Any insider purchase
  in an S&P 500 stock is ~0 vs SPY at 5/20/60 days (4,061 events). The only lead is **cluster buying** (2+
  insiders within ~2 months, 751 events): +0.39% over 5 days (t 1.7) and +1.23% over 60 days (t 1.7, positive
  in 6 of 9 years), short of the bar. CEO/CFO buys show a small 5-day bump (t 1.3) and run the wrong way over
  the full walk-forward record. Discretionary insider sales predict nothing.
- Small-cap re-test (2026-12-07, pre-holdout, Oct 2025 to Nov 2026, ~1,850 tradable names a day): iShares'
  files couldn't be parsed from GitHub's runners, so the run used the dollar-volume Russell-2000-like list
  (survivorship bias: leans optimistic). **Viral peak is a real warning sign on small caps**: after a name's
  most popular post hits the top 10%, it lagged SPY by 0.8% over 2 days (t -2.6), 1.8% over 5 (t -3.8) and
  5.2% over 20 (t -5.5), and IWM by about the same, n = 529 events, one year. Spread to new subreddits did
  **not** hold up (0.0% at 5 days, -1.4% at 20 days, t -2.7) and news shrugs were flat (+0.06% at 5 days).
  Of 84 feature-horizon tests, only `reddit.mentions_z20` at 2 days cleared the bar (OOS t 3.1 vs 3.04), barely.
  Insider clusters had no small-cap events in the cloud data. With these priors the leads watchlist starts with
  `crowd_spread` benched and `news_shrug` too weak to pick on its own; the avoid flag is the useful part for now.
- Small-cap re-test **with delisted companies** (2026-12-09, Actions run 48222897070, same window): 3,839 delisted
  US stocks since 2021 priced (Tiingo list 5,639 + Alpaca inactive 2,237 candidates), 913 of them were in the
  universe at some month-end. **The viral-peak lead survives the fix almost unchanged**: vs SPY -0.77% over 2 days
  (t -2.44), -1.58% over 5 (t -3.61), -5.06% over 20 (t -5.62) and -9.2% over 60 (t -6.7), n ~630; survivors only
  gives the same numbers (-1.59% / t -3.64 at 5 days). Only 4 of its events were on names that later delisted, so
  survivorship wasn't what made it look good; 13 months is still its main weakness. Where delisted names did matter:
  insider clusters look worse with them (20 days -0.29% vs +0.02% survivors only; the delisted names alone -1.2%),
  and news shrugs on later-delisted names jumped (+9.1% over 20 days, n 42, likely buyouts). Still 0 of 84
  feature tests pass (bar 3.04; `reddit.mentions_z20` at 2 days now OOS t 3.00, just under).
- Stock graph + domains (2026-12-08): 22 neighbor inputs (industry, co-movers, 10-K supply chain, shared directors)
  and 14 domain inputs (sector, sub-industry). None passes; domains edge out neighbors, and hot sector attention
  (next-day t 3.06 vs bar 3.11, ~10 months) is the closest call. See stage 2a.
- On the live ledger replay, one signal (earnings hold window) rates HIGH confidence (+0.7% per 5 days,
  80% range +0.3% to +1.1%) while its 12-month backtest does not pass: worth watching, not trading.

## Research candidates from the source views (after the holdout only)

The Sources page shows things that could become inputs. During the feature freeze none of them is built as an
input, and nothing collected from 2026-12-07 may be used to pick or tune them. When research reopens they are
tested on **pre-holdout Reddit history only** (the 7 core subreddits back to early 2026, plus the Arctic Shift
backfill), as one family in the plan's "one lane per source, family scores" layout, then once on the holdout:

| Candidate | Idea | Note |
|---|---|---|
| `reddit_sub.<name>_share` | a name's share of one subreddit's talk vs its normal (per-community attention, not pooled) | pooled mentions already fail; per-community may not |
| `spread.new_subs_3d_quiet` | subreddits new to a name in 3 days, only while the name is outside the loudest 15 | `crowd.new_subs_3d` exists, pooled and loud-or-quiet; this is the "quiet" version |
| `spread.distinct_authors` | early spread weighted by distinct people (one account counts once) | the variant bake-off's author_spread was negative on small caps: test the sign, don't assume it |
| `spread.talk_before_news` | spread that happens with no real headline in the 7 days before | the preventative standard as a feature; needs point-in-time news (Alpaca from late April 2026 only) |
| `voice.<sub>_lean` | the bullish / bearish lean of a subreddit's meme language on a name | small samples per subreddit; shrink to the pooled lean |
| `crowd_first.lead_h` | hours the crowd led the first headline | event-study style (sparse), not a daily cross-section |

| `mood.euphoria` | share points of gain + YOLO posts minus loss + question posts, per subreddit and pooled, vs its normal | market-level (SPY / IWM), not per name; Cookson et al. 2025: social sentiment follows returns and reverses over ~20 days, so pre-register a 20-day horizon; few episodes, so it needs the multi-year Arctic Shift backfill (which carries flair, domain and `post_hint`) |
| `mood.newcomers_share` | share of posters with no earlier post in the archive | Bradley et al. 2024: WSB research stopped predicting after the 2021 influx; use as a gate on the others too |
| `mood.image_share` | share of image posts (screenshots, charts, memes) | Gu, Hirshleifer, Teoh and Wu 2025: image-based sentiment on Stocktwits predicts next-month returns, mostly small caps |
| `theme.<key>_vs_normal` | talk about a fixed theme (no ticker needed) vs its normal, against the theme's fund | themes frozen 2026-12-14 (`src/a_social/themes.py`); new themes only with a new dated version |

Each would be one member of a "Reddit communities" family score, so the family, not each member, faces the bar.
The four `mood` / `theme` rows are a second family, "crowd mood", tested once at a pre-registered 20-day horizon.

## Biggest bottlenecks and open questions (start here when looking for flaws)

1. **Data depth.** Social and news inputs need years, not months, to clear a strict bar. Nothing fixes this
   except time and keeping the nightly collection running without gaps.
2. **Locked holdout.** 2026-12-07 to 2027-06-07 is hidden from all research and tuning
   (`src/i_pipeline/holdout.py`); it is scored once from 2027-06-17. Don't change rules because of what the live
   ledger shows in that window. The rules of that test (what it measures, the pass bar, what happens after) are
   written down in advance in `docs/HOLDOUT_PLAN.md`. Weakness: 25 weekly periods can catch a broken edge but
   can't prove a small real one, so an honest result is likely PROMISING or FAIL even if the idea works a little.
3. **Strict bar vs weak signals.** The multiple-testing bar protects against luck but can hide small real
   effects. Fewer, better-motivated inputs lower the bar. Because only inputs that pass alone are combined, the live
   model holds SPY and weak signals never get to add up. **Version 2** (`docs/VERSION2_PREREG.md`, score built, not tested)
   tests the other way: a fixed, equal-weight blend of groups, including company financials, which no input covers today.
4. **Horizon.** The live system tests 5-day returns; 1- and 2-day labels exist for research (stage 3) and nothing
   passed there either. Since 2026-12-15 one research target is pre-registered: 20 days vs the size benchmark, graded
   through four family scores (stage 3, `docs/TARGET_20D_PREREG.md`); the live switch waits for the holdout.
5. **Costs.** Backtests assume 5 bps per side; real small-cap and discovery trades cost more.
   Each backtest table (`report_YYYYMMDD.md`, `summary_*.csv`, and the holdout final test) also shows its
   **worst calendar month** vs SPY, net of costs (weeks count in their rebalance month). Reporting only: the
   5 bps and the rest of the frozen procedure are unchanged.
6. **Confidence isn't used for sizing yet.** Picks are equal weight regardless of confidence.
7. **Reading text vs reading the crowd.** The NLP judges score what a text *says*; the thesis is about how
   the crowd *reacts*. `news_reaction_vs_tone_5d` is the first bridge; reaction features (price and volume
   right after a headline or Reddit spike) now exist as the `reaction` inputs; none passes yet.
8. **Meme stocks vs the universe.** The crowd's favourite names are mostly small caps outside the S&P 500, and
   Reddit engagement isn't stored point-in-time, so upvote velocity is measured with a blurred clock (stage 2c).
   The small-cap universe now lets the crowd inputs be tested on the right stocks; the clock problem remains.
9. **Silent failures (fixed 2026-12-09).** A night where Reddit refused the login used to look like a quiet
   night. The health check, the early-failure email and the afternoon watchdog now cover empty collections,
   failed steps, stale feeds, runs that never start and runs that die early; email needs the optional `ALERT_*`
   secrets, the dashboard banner and red run don't. The watchdog leans on GitHub's start times, which drift: it
   waits 22 h after a slot (GitHub has started the nightly up to 17.5 h late), so a truly skipped night is flagged
   one to two days later, and if GitHub ever starts runs more than ~22 h late it will cry wolf again.
10. **Small-cap leads trade before they pass.** That is deliberate (learn from real picks), capped by the
   discovery sleeve ($200 in total) and self-correcting, but its live record is a small sample for months.
11. **New social sources are untestable until June 2027.** Stocktwits, Bluesky and the wide Reddit archive started
   2026-12-11, inside the locked holdout, so they are stored, not scored (1b). The variant bake-off (2d) uses Reddit
   history with backfilled authors meanwhile. Stocktwits' keyless access may be blocked at any time; X costs
   $0.005 a post read and waits until the model earns.
12. **Responsive inputs.** Most inputs that exist today (news counts, mention spikes, reactions) fire on the same day
   as the story or after it. The preventative standard (top of this doc) asks for leading measures: where talk
   starts and how it spreads before the news. The Sources page shows them; the research candidates above wait for
   the end of the holdout.
13. **GitHub's schedule is late and uneven.** The 6:17 PM ET nightly usually starts 6-7 AM ET the next day. Data
   is labeled by market session (`session_day`) and paper orders pass the order window (stage 9), so lateness
   costs at most a day of trading, never a wrong fill; a free trigger that starts on time would remove the delay.

## Where the files are

| what | path (under `backend/`) |
|---|---|
| 6 PM job | `src/orchestrator.py`, `src/evening.py` |
| inputs and features | `src/i_pipeline/` (`sources/` = one file per data source) |
| ledger, confidence, segments, report | `src/j_ledger/` |
| discovery, leads watchlist | `src/k_discovery/` (`discovery.py`, `leads.py`) |
| small-cap universe + re-test | `src/i_pipeline/smallcap.py`, `delisted.py` (survivorship fix), `src/i_pipeline/smallcap_eval.py`, `scripts/eval/smallcap_eval.py` |
| nightly health, heads-ups, watchdog, agent log, emails | `src/n_dashboard/health.py`, `src/n_dashboard/agent_log.py`, `src/n_dashboard/email_html.py`, `scripts/ci/health_check.py`, `scripts/ci/run_summary.py`, `scripts/ci/watchdog.py`, `../.github/workflows/nightly-watchdog.yml` |
| stock relationship graph | `src/m_graph/` (`store.py` schema + queries, `industry.py`, `people.py`, `tenk.py`, `correlation.py`), `src/i_pipeline/sources/graph.py`, `scripts/eval/graph_eval.py` |
| alternative data (download) | `src/i_pipeline/alt/` (insider, congress, wiki, short_interest) |
| locked holdout + final test rules | `src/i_pipeline/holdout.py`, `../docs/HOLDOUT_PLAN.md` |
| version 2 rules, financials loader and score | `../docs/VERSION2_PREREG.md`, `src/o_version2/` |
| real-money limits and gate (planned) | `../docs/MONEY_RULES.md` |
| luck tests, data checks | `src/i_pipeline/luck.py`, `luck_eval.py`, `checks.py`, `scripts/eval/luck_eval.py` |
| event studies, feature dictionary | `src/i_pipeline/event_study.py`, `dictionary.py`, `scripts/eval/run_alt_inputs.py`, `docs/FEATURES.md` |
| NLP judges + bake-off | `src/l_nlp/`, `src/i_pipeline/sources/nlp.py`, `scripts/eval/nlp_bakeoff.py` |
| social archive (storage only), weekly digest | `src/a_social/` (`collect.py`, `reddit_archive.py`, `stocktwits.py`, `bluesky.py`, `reddit_authors.py`, `archive.py`, `tags.py`), `src/n_dashboard/digest.py`, `scripts/ci/data_store.py social-pull/social-push` |
| social variant bake-off | `src/l_nlp/variants.py`, `scripts/eval/social_variants.py` |
| WSB slang, meme + crowd spread | `src/l_nlp/slang.py`, `src/l_nlp/meme_eval.py`, `src/i_pipeline/sources/crowd.py`, `scripts/eval/meme_eval.py` |
| paper trading | `src/h_trade/` |
| dashboard | `src/n_dashboard/export.py`, `scripts/ci/build_dashboard.py`, `scripts/ci/dashboard_demo.py`, `../dashboard/` (site), `../.github/workflows/dashboard.yml` |
| detailed notes | `INPUT_PIPELINE.md`, `EVENING.md` |
| outputs | `data/pipeline/`, `data/nlp/`, `data/ledger/`, `data/discovery/`, `data/trading/`, `data/reports/` |
