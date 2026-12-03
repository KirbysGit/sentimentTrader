"""Paper-trading rules. Fake money only: the client knows only Alpaca's paper URL.

Kept in its own file (not utils/config.py) so the trading rules can change without touching the
collector's config.
"""

paper_trading = {
    # master switch for the evening step. with no ALPACA_PAPER_* keys it only logs what it would do.
    "enabled": True,
    # the book we manage inside the paper account, in dollars. matches the planned real allocation
    # (~$1,000) so paper results look like what real money would see. fractional shares are used.
    "capital_usd": 1000.0,
    # share of the book invested; the rest stays cash.
    "invest_pct": 0.98,
    # what to hold when no input passes its out-of-sample test (today: always). the SPY-hold baseline.
    "baseline_symbol": "SPY",
    # when the model does have picks: at most this many names, equal weight.
    "max_positions": 10,
    # rebalance once a week (0=Mon .. 4=Fri, evening run -> fills at the next open), matching the
    # 5-day label and the weekly backtest. also rebalances any day the book is empty or switches
    # between "baseline" and "model picks".
    "rebalance_weekday": 4,
    # skip trades smaller than this many dollars, or within this share of a position's target.
    "min_trade_usd": 5.0,
    "drift_tolerance": 0.15,
    # if the book lost this much since the prior close, close everything and trip the kill switch.
    "daily_loss_limit_pct": 0.05,
    # refuse to trade on signals older than this many calendar days (stale data).
    "max_signal_age_days": 4,
}
