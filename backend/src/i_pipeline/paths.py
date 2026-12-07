"""Paths for the input pipeline. Kept separate from utils/path_config so this stage can evolve
without touching the daily collector's config."""
from pathlib import Path

backend_dir = Path(__file__).resolve().parents[2]
data_dir = backend_dir / "data"

# free market data we download (prices, earnings dates, FRED macro, options snapshots).
market_dir = data_dir / "market"
prices_path = market_dir / "prices_daily.csv"
earnings_path = market_dir / "earnings_dates.csv"
fred_path = market_dir / "fred_macro.csv"
options_dir = market_dir / "options"
earnings_calendar_dir = market_dir / "earnings_calendar"
membership_path = market_dir / "sp500_membership.csv"
sectors_path = market_dir / "sectors.csv"
news_dir = market_dir / "news"
news_path = news_dir / "alpaca_news.csv.gz"

# existing reddit master table written by the daily runner (read-only here).
reddit_daily_path = data_dir / "processed" / "reddit" / "by_day" / "reddit_daily_all.csv"
reddit_snapshots_dir = data_dir / "processed" / "reddit" / "asof"

# pipeline outputs.
pipeline_dir = data_dir / "pipeline"
features_path = pipeline_dir / "features.csv.gz"
feature_catalog_path = pipeline_dir / "feature_catalog.csv"
input_status_path = pipeline_dir / "input_status.csv"
input_status_history_path = pipeline_dir / "input_status_history.csv"
backtest_dir = pipeline_dir / "backtest"
signals_dir = pipeline_dir / "signals"
segment_weights_path = pipeline_dir / "segment_weights.csv"

# signal ledger (every signal's live paper record), paper trading logs, evening reports.
ledger_dir = data_dir / "ledger"
trading_dir = data_dir / "trading"
reports_dir = data_dir / "reports"

# discovery watchlist: lesser-known names outside the core universe, with their own simulated sleeve.
discovery_dir = data_dir / "discovery"


# alternative data (insider Form 4, congressional trades, Wikipedia attention, FINRA short interest).
insider_dir = market_dir / "insider"
insider_path = insider_dir / "insider_trades.csv.gz"
congress_dir = market_dir / "congress"
congress_path = congress_dir / "congress_trades.csv.gz"
wiki_dir = market_dir / "wiki"
wiki_map_path = wiki_dir / "wiki_articles.csv"
wiki_views_path = wiki_dir / "wiki_pageviews.csv.gz"
short_interest_path = market_dir / "short_interest.csv.gz"
feature_dictionary_path = pipeline_dir / "feature_dictionary.csv"
event_study_dir = pipeline_dir / "event_study"


def ensure_dirs() -> None:
    for d in (insider_dir, congress_dir, wiki_dir, event_study_dir, market_dir, options_dir, earnings_calendar_dir, news_dir, pipeline_dir, backtest_dir, signals_dir,
              reddit_snapshots_dir, ledger_dir, trading_dir, reports_dir, discovery_dir):
        d.mkdir(parents=True, exist_ok=True)
