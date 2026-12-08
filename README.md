# sentimentTrader

Side project. The idea: trade how the crowd *reacts* to stuff (Reddit hype, news, insider buys, which stocks move
together), not the stuff itself. Long game is a small, boring, self-correcting setup that slowly makes passive
income. Everything runs on free data and free tools.

Right now it's paper trading only: a fake $1,000 book in Alpaca that holds SPY until something actually beats SPY
out of sample. Nothing has yet, so it holds SPY.

## What it does every night

Around 6:17 PM ET a GitHub Actions job:

1. grabs Reddit posts, news headlines, prices, options, insider filings and a few other free feeds
2. turns them into ~hundreds of inputs per stock (hype, tone, meme talk, neighbors in the stock graph, etc.)
3. tests every input on months it never saw, and only trusts the ones that clear a strict bar
4. logs what every input would have picked and scores it vs SPY a week later, so losers get turned down
5. trades the paper book (or just holds SPY), plus a tiny side sleeve for small-cap "leads"
6. writes a report and updates the dashboard

Data is saved as encrypted snapshots on the `data-store` release, so the repo stays public without leaking anything.

## Where to look

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**: the whole system in plain language, with the weak spots of each stage. Start here.
- **Dashboard**: https://kirbysgit.github.io/sentimentTrader/ (runs, P&L vs SPY, signals, hype, stock graph). Passphrase protected. Setup notes in [dashboard/README.md](dashboard/README.md).
- **Nightly runs**: the Actions tab (`nightly`).
- Code lives in `backend/src` (one folder per stage). Tests: `cd backend && python -m pytest -q`.

## Running it yourself

```
cd backend
python -m venv venv && venv\Scripts\activate   # or source venv/bin/activate
pip install -r requirements.txt
python scripts/pipeline/run_evening.py --no-fetch --dry-run
```

More in `backend/CLOUD.md` and `backend/EVENING.md`.
