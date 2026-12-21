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
    # orders go in only while the market is closed and at least this many minutes before the open of the session
    # right after the signals' session; later than that the run places nothing and the next run retries
    # (src/h_trade/timing.py). Keeps every fill at the open, never mid-session.
    "order_cutoff_min": 15,
}


# ---------------------------------------------------------------- exit and risk rules
# Picked 2026-12-03 (thread "Research exit and risk rules"): option B runs on the paper book; A and C run
# alongside as simulated "shadow books" on the same picks (src/h_trade/shadow.py) so after 8-12 weeks the
# numbers say which rules to keep. Evidence behind the numbers: Kaminski & Lo 2014 and Lo & Remorov 2017
# (tight stops usually lose after costs), Moreira & Muir 2017 (scale down volatile exposure),
# Barber & Odean 2008 / Bali, Cakici & Whitelaw 2011 (hyped, lottery-like small stocks underperform).
#
# Sleeves: a signal row with sleeve == "discovery" is a small/lesser-known ticker; anything else is "core".
# Every percentage below is a share of the book ($1,000), not of the sleeve.
_COMMON = {
    "core_max_pct": 0.10,              # most one core name can hold ($100)
    "core_min_pct": 0.0,               # smallest core position when sizing by volatility
    "discovery_sleeve_pct": 0.20,      # most the discovery sleeve can hold in total ($200)
    "discovery_name_max_pct": 0.04,    # most one discovery name can hold ($40)
    "sizing": "equal",                 # "equal" or "inverse_vol" (equal risk per name)
    # discovery filters (core names are S&P 500 members and skip them)
    "min_price": 5.0,                  # SEC penny-stock line
    "min_dollar_volume": 2_000_000,    # 20-day average close x volume
    "min_market_cap": None,            # dollars; checked only when a market cap is known
    "max_spike_pct": None,             # skip names with a one-day jump above this in the last 20 days
    # exits
    "max_hold_days": None,             # sell at the rebalance after this many days, sit out one week
    "discovery_stop_pct": None,        # close-price stop on discovery names, from entry
    "discovery_stop_vol_mult": None,   # ... or this many 20-day average daily moves, whichever is wider
    "stop_pct": None,                  # close-price stop on every name, from entry
    "trailing_stop_pct": None,         # close-price stop on every name, from its best close since entry
    "take_profit_pct": None,           # sell part of a name once it is up this much from entry
    "take_profit_fraction": 0.5,
    "exit_discovery_before_earnings": False,
    # book-level brake: book trails SPY by this much from its best relative point -> all SPY for brake_days
    "drawdown_brake_pct": None,
    "brake_days": 28,
}

risk_variants = {
    "A": {**_COMMON},
    "B": {**_COMMON, "sizing": "inverse_vol", "core_min_pct": 0.03, "min_market_cap": 300_000_000,
          "max_spike_pct": 0.15, "max_hold_days": 28, "discovery_stop_pct": 0.25, "discovery_stop_vol_mult": 3.0,
          "exit_discovery_before_earnings": True, "drawdown_brake_pct": 0.10},
    "C": {**_COMMON, "stop_pct": 0.08, "trailing_stop_pct": 0.12, "take_profit_pct": 0.20,
          "drawdown_brake_pct": 0.10},
}

# which variant the real paper book follows; the shadow books simulate all of them.
live_variant = "B"
