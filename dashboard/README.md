# Cense dashboard

Cense (formerly Scrip, originally SentimentTrader) is a static site (plain HTML, CSS and JavaScript, no build step) that shows what
the system did each night. Free: GitHub Pages + GitHub Actions. The repository, storage keys, data files and the
`DASHBOARD_PASSPHRASE` secret keep their old names; only what you see was renamed.

## Layout: simple first, detail one click away

Six sections in the top bar: **Overview**, **Market** (the market's voice: sub-markets vs SPY, top 10 stories paired
with their moves, what's worth attention across Reddit, Stocktwits and Bluesky, the biggest moves; display only,
`backend/src/n_dashboard/voice.py`), **Portfolio** (your holdings), **Paper book**, **Research** (Signals,
Crowd and news, Sources: one deep view per source, `backend/src/n_dashboard/sources.py`, Graph) and **System** (Pipeline, Nightly runs). Research and System pages sit behind a small
sub-nav; the old `#signals`, `#hype`, `#graph`, `#flow` and `#runs` links still work.

The **Overview** (Cense layout, 2026-12-21) opens with an open strip of four numbers, each linking to its page:
your account total (watch only), the paper book's value, the book vs SPY, and what the book holds or targets (a
target is never called a fill). Below it, a briefing column with "Needs attention" as the page heading and "What
changed tonight", and a narrower side column with the book-vs-SPY chart and your largest holdings; the last nightly
run is a footer line. The header shows the snapshot time and the price date separately. It answers four questions
and nothing else:
1. **How is the money doing?** Paper book value, its lead or gap against SPY in one sentence, what it holds,
   and a book-vs-SPY chart (1M / 3M / All).
2. **Does anything need me?** Failed or stale nightly runs, sections that couldn't be built, heads-ups on your
   holdings. Empty means "Nothing needs you tonight." (The page-wide banners show on the other pages instead.)
3. **What changed tonight?** Trades, the model's call, signals that changed status, small-cap leads, data notes
   and how the run went, one line each, each linking to its detail page.
4. **What do I hold?** Account total and the five biggest positions with share of account and 5 days vs SPY.

A new section belongs on a detail page; at most one line on the Overview.

## Brand (Cense, Carbon theme)

`dashboard/brand/` holds the supplied Cense kit files, unchanged: horizontal, stacked, symbol and wordmark SVGs (dark,
light, mono ink, mono ivory, all-brass), app icons and favicon, `carbon.css` / `carbon.json` tokens, their contrast
table (`carbon-contrast.md`) and the Manrope font licence (the wordmark is outlined Manrope). `style.css` maps the
tokens onto the site's own names (`--page`, `--surface`, `--accent` ...). Dark is the default; the light theme is
provisional until a light application is approved. Brass is for brand, navigation selection and the primary series;
**green and red mean returns only** (a calm brass check means "ok"), and every status also has a shape or a word.
Don't redraw the logo in CSS or text; replace the SVGs from a newer kit instead. Rules: `docs/DESIGN_STANDARDS.md`
("Cense brand"). The handoff's reference images stay out of the repo (they hold private holdings).

**Next passes from the Cense handoff** (not built yet): one ticker profile reachable from Market, Portfolio, Research
and the Overview; a Research three-pane workspace (list, evidence, inspector) that separates interesting, validated,
targeted, order sent and fill confirmed; a Paper book that traces each order back to its as-of evidence (target vs
order vs fill); and Pipeline Explorer additions (minimap, semantic zoom, real run replay). Markets only with verified
data. Each pass is reviewed side by side with Colin before the next.

## Logos and motion

Tickers carry their company logo (holdings, orders, leads, research tables). The logos are fetched at build time by
`backend/src/n_dashboard/logos.py` from the free `nvstly/icons` set on GitHub and travel **inside** the encrypted
summary, so the browser never asks anyone for a logo by ticker (that would reveal what you hold). Funds and anything
missing show a two-letter monogram. Motion is limited to a one-time reveal per page (key numbers fading up, lines
drawing in, bars growing), a sliding tab marker and hover states; `prefers-reduced-motion` turns it off. Rules:
`docs/DESIGN_STANDARDS.md` ("Motion", "Company logos").

## How it gets data

1. The nightly workflow runs as usual, then `backend/scripts/ci/build_dashboard.py` builds one JSON summary
   (`backend/src/n_dashboard/export.py`) from files the evening steps already wrote.
2. The summary is encrypted with the `DASHBOARD_PASSPHRASE` secret (AES-256-GCM, PBKDF2 key) into
   `data.enc.json`, because the repo and the Pages site are public.
3. The site is published to GitHub Pages. In the browser you type the passphrase once; it is decrypted locally
   with the Web Crypto API and (if you tick "Remember") kept on that device. The lock icon forgets it.

No keys, account numbers, raw posts or logs are in the summary.

## The Pipeline Explorer: how it all fits

**System > Pipeline** is a pannable, zoomable map of the whole system, always there even with no data. Inputs sit
at the top and feed down through four stages (Collect, Process, Decide, Act and learn). Click any component,
connection or stage heading and the inspector on the right says what it does, what it receives and sends, how it did
on the last 14 nights, and which files implement it. `/` searches by name or step number (`2b`), `F` fits the
whole map, `H` goes back to the top, `#flow/2b` links straight to a component. **Replay** reconstructs the last
nightly run (dots move only there); the normal view never animates.

Everything is drawn from `pipeline.js` (one definition of every component and connection); `explorer.js` only draws
it. To add a component, add it there with its step number, code paths and position; a test checks the step numbers
match `export.FLOW_STEPS` and that every code path exists. Visual rules: `docs/DESIGN_STANDARDS.md`.

## One-time setup

1. **Settings > Pages > Build and deployment > Source: GitHub Actions.**
2. **Settings > Secrets and variables > Actions > New repository secret:** `DASHBOARD_PASSPHRASE`, 12+ characters
   (a different one from `DATA_PASSPHRASE`). This is what you type on the site.
3. Run **Actions > dashboard > Run workflow** once (or wait for the nightly run).
   The site is at `https://<owner>.github.io/<repo>/`.

## My holdings (watch only) + heads-ups

Your own long-term positions get their own tab (exposure by sector and sub-industry, gains, 5 days vs SPY) and a
"My holdings" switch on the graph. Nothing here ever trades.

- **Load / update them:** export Fidelity's *Portfolio Positions* CSV (Positions > Download), open it in Notepad,
  copy everything, and paste it into the Actions secret **`HOLDINGS_CSV`** (Settings > Secrets and variables >
  Actions; "Update" when you re-export). Then Actions > dashboard > Run workflow, or wait for the nightly run.
  Account numbers and names are dropped when it's read; cash and crypto are skipped. Fidelity has no public API
  for personal accounts, so re-exporting is the way to keep it current.
- **Heads-ups** (Holdings tab + a banner on Overview): Reddit spike (3x its usual mentions), viral peak (a known
  short-term-top warning), news burst, big move (10%+ vs SPY in 5 days), sector swing (sector 4%+ vs SPY in
  5 days), earnings within 5 days, and **too concentrated**: one sector or one theme (sub-industry) above 40%
  of the account.
- **Funds are looked through.** VOO, QQQ, SCHD and friends are spread over their sectors, and their top holdings
  (about 10 each, from Yahoo, refreshed weekly) count toward those names, so NVDA in QQQ adds to your NVDA.
  Funds Yahoo has no breakdown for (gold, bitcoin ETFs) stay in "other funds".
- **Crypto on Coinbase (watch only, optional):** at portal.cdp.coinbase.com > API Keys > *Secret API Keys* >
  Create API key: permissions **View** only (leave Trade and Transfer off), advanced settings > signature
  algorithm **ECDSA** (not Ed25519), no IP allowlist. Save the key, then add two secrets:
  `COINBASE_API_KEY_NAME` (the `organizations/.../apiKeys/...` name) and `COINBASE_API_PRIVATE_KEY` (the whole
  `-----BEGIN EC PRIVATE KEY----- ... -----END EC PRIVATE KEY-----` block). The build refuses a key that can trade
  or transfer. Balances show on the Holdings tab only; crypto never enters the signals or the paper book.
- **Email them to yourself (free, optional):** with Gmail, turn on 2-step verification, create an *app password*
  (Google Account > Security > App passwords), then add three secrets: `ALERT_SMTP_USER` (your Gmail address),
  `ALERT_SMTP_PASS` (the app password), `ALERT_EMAIL_TO` (where to send). The nightly run mails only new heads-ups
  (the same name + reason is not repeated for 5 days). Any other SMTP works with `ALERT_SMTP_HOST` / `ALERT_SMTP_PORT`.

## Local preview

```
cd backend
python scripts/ci/build_dashboard.py --site ../_site --plain   # needs a pulled data folder (data_store.py pull)
python -m http.server -d ../_site 8000                          # open http://localhost:8000
```

Without data: open `dashboard/index.html?demo` through any local server for synthetic numbers
(`python scripts/ci/dashboard_demo.py` regenerates `demo.json`).

## Notes on the pipeline map

Every component on System > Pipeline has a small (i): hover for why it is in the system, click for the full note
(what it is, why it's here, what it can and can't tell us, and its honest status). The text lives in one place,
the `about` field of each node in `pipeline.js`; a test (`test_every_pipeline_component_says_why_it_is_there`)
fails if a component has none, uses a status word outside `statusWords`, or slips into jargon.
