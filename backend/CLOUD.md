# Nightly run in the cloud (GitHub Actions)

The nightly collection and evening steps run on GitHub's free runners every day at 23:17 UTC (6:17 PM New York
in winter, 7:17 PM in summer), so a PC that is off never costs a day of data. The workflow is
`.github/workflows/nightly.yml`. It does exactly what the PC's scheduled task did: `python src/orchestrator.py`
(Reddit + prices, then snapshots, model, ledger, paper trading, report).

Cost: $0. The repo is public, and Actions minutes on public repos are free. (If the repo is ever made private,
the free tier is 2,000 minutes a month; one run takes about 30 to 45 minutes, so daily runs would fit, just.)

## Where the data lives between runs

Each runner starts blank. `scripts/ci/data_store.py` keeps `backend/data/` as encrypted snapshots on one GitHub
release, tag `data-store` (assets `data-YYYYMMDD-HHMMSS.tar.gz.enc`, the newest 10 kept, so 10 nights of
backups). The run pulls the newest snapshot first and pushes a new one at the end, even if a step failed.

* Encrypted with AES-256-GCM from `DATA_PASSPHRASE`, because a public repo's releases are public.
* A push that is less than 70% of the previous snapshot's size is refused (data was probably lost); re-run by
  hand with "force push" ticked if the shrink is intended.
* `data/reasoning/` (a debug dump of ~350 MB and growing) is not stored.
* The run's full output goes to `data/logs/nightly_*.log` inside the snapshot. The public Actions page only
  shows ok / FAILED per step and which data sources answered.

To look at the data on your PC (needs only `DATA_PASSPHRASE` in `.env`):

```
cd backend
python scripts/ci/data_store.py list
python scripts/ci/data_store.py pull --to ../cloud_data   # or no --to to overwrite data/
```

To roll back a bad night: delete the newest asset on the `data-store` release; the next run starts from the one before.

## Secrets to add once

GitHub: repo > Settings > Secrets and variables > Actions > New repository secret. Copy each value from your
`.env`:

| secret | used for |
|---|---|
| `DATA_PASSPHRASE` | unlocking the data snapshots (required: the run stops without it) |
| `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, `REFRESH_TOKEN` | Reddit collection |
| `ALPACA_PAPER_API_KEY`, `ALPACA_PAPER_SECRET_KEY` | paper trading and Alpaca news |
| `RTSA_SEC_USER_AGENT` | insider (Form 4) downloads: SEC requires a contact, e.g. `rtsa-research <your email or GitHub noreply address>`. Without it the insider feed is skipped. |
| `ALERT_SMTP_USER`, `ALERT_SMTP_PASS`, `ALERT_EMAIL_TO` (optional) | heads-up emails: nightly health problems (0 Reddit posts, failed step, stale feed), early failures, the afternoon watchdog, and holdings heads-ups. Gmail + an app password works; `ALERT_SMTP_HOST` / `ALERT_SMTP_PORT` for other providers. Without them the dashboard banner and the red run still show problems. |

## Running it by hand

Actions tab > nightly > Run workflow. Options: "evening only" skips Reddit/price collection; "force push"
skips the shrink check.

## The PC

Turn off the PC's scheduled task once the cloud run has worked for a night: two runs would both place paper
trades on the same Alpaca account. GitHub emails you when a run fails (a red run means a step failed; the data
is still saved).

## When something goes wrong

- **Health check** (step before the data push, `scripts/ci/health_check.py`): Reddit posts vs normal, subreddits
  refusing (login), crashed stages, failed evening steps, stale feeds. Any FAIL: heads-up email + dashboard banner +
  the run ends red ("Step results").
- **Early failure**: if install or the data pull fails, one email right away.
- **Watchdog** (`nightly-watchdog.yml`, daily 17:40 UTC): no run since the schedule, a hung run, a run that died
  before its checks, or the nightly workflow disabled -> email and a red watchdog run. It also re-enables both
  schedules every day, so GitHub's 60-days-without-activity rule can't turn them off during a quiet stretch.
  Run it by hand: Actions > nightly-watchdog > Run workflow.

## Alternative data (insider, congress, Wikipedia, short interest)

The `altdata` evening step downloads four free feeds (see docs/ARCHITECTURE.md, stage 1). Their history is
large, so the first nights fill it in a slice at a time (House filings and Wikipedia articles are capped per
night) and the rest of the run is never held up. After about a week everything is caught up and each feed takes
seconds to a few minutes. SEC sometimes refuses data-center addresses ("Request Rate Threshold Exceeded"); the
step then reports the insider feed as blocked and carries on.

## Sources from GitHub's runners

`scripts/ci/check_sources.py` runs first each night and prints which sources answered. Nasdaq's earnings
calendar and Google Trends often refuse cloud machines; both already fall back (earnings dates from Yahoo,
Trends skipped). If Yahoo starts refusing too, that shows up here first.

## NLP bake-off job

Actions > nlp-bakeoff > Run workflow scores the whole stored history of Reddit posts and headlines with every
NLP judge (up to ~5 hours, default 4 hours of scoring), saves the scores into the snapshot and prints the
comparison tables (numbers only; example texts stay in `data/pipeline/nlp_bakeoff/latest.md` in the snapshot).
It shares the nightly run's lock, so the two never write the snapshot at the same time. The nightly run scores
new texts on its own within 20 minutes.

Optional free LLM API judge (`llm_api`): add a secret `RTSA_NLP_API_KEY` and two repository variables
`RTSA_NLP_API_URL` (e.g. `https://api.groq.com/openai/v1`) and `RTSA_NLP_API_MODEL`. Without them it is skipped.
