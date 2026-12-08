# SentimentTrader dashboard

A static site (plain HTML, CSS and JavaScript, no build step) that shows what the system did each night:
runs, paper book vs SPY, signals, hype and the stock relationship graph. Free: GitHub Pages + GitHub Actions.

## How it gets data

1. The nightly workflow runs as usual, then `backend/scripts/ci/build_dashboard.py` builds one JSON summary
   (`backend/src/n_dashboard/export.py`) from files the evening steps already wrote.
2. The summary is encrypted with the `DASHBOARD_PASSPHRASE` secret (AES-256-GCM, PBKDF2 key) into
   `data.enc.json`, because the repo and the Pages site are public.
3. The site is published to GitHub Pages. In the browser you type the passphrase once; it is decrypted locally
   with the Web Crypto API and (if you tick "Remember") kept on that device. The lock icon forgets it.

No keys, account numbers, raw posts or logs are in the summary.

## One-time setup

1. **Settings > Pages > Build and deployment > Source: GitHub Actions.**
2. **Settings > Secrets and variables > Actions > New repository secret:** `DASHBOARD_PASSPHRASE`, 12+ characters
   (a different one from `DATA_PASSPHRASE`). This is what you type on the site.
3. Run **Actions > dashboard > Run workflow** once (or wait for the nightly run).
   The site is at `https://<owner>.github.io/<repo>/`.

## Local preview

```
cd backend
python scripts/ci/build_dashboard.py --site ../_site --plain   # needs a pulled data folder (data_store.py pull)
python -m http.server -d ../_site 8000                          # open http://localhost:8000
```

Without data: open `dashboard/index.html?demo` through any local server for synthetic numbers
(`python scripts/ci/dashboard_demo.py` regenerates `demo.json`).
