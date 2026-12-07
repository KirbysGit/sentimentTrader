"""
Exit and risk rules shared by the live paper book (paper_trader.py) and the shadow books (shadow.py).

Everything here is a pure function of prices, signals and a rules dict from config.risk_variants, so the
live book and the simulated A / B / C books make exactly the same decisions on the same data.

  price_stats()      per-ticker close, 20-day average daily move, dollar volume, biggest one-day jump
  screen()           which picks pass the discovery filters (price, liquidity, market cap, recent spike)
  size_targets()     dollars per name: sleeve caps, per-name caps, equal or inverse-volatility weights;
                     whatever the caps leave unused goes to SPY instead of sitting in cash
  daily_exits()      stop-losses, trailing stops, take-profit and pre-earnings exits, checked every evening
  aged_out()         names held past max_hold_days (checked on rebalance days)
  update_brake()     the book-vs-SPY drawdown brake
"""
from __future__ import annotations

import pandas as pd

from src.i_pipeline import paths

BASELINE = "SPY"


# ---------------------------------------------------------------- data

def load_prices(tickers=None) -> pd.DataFrame:
    if not paths.prices_path.exists():
        return pd.DataFrame()
    try:
        p = pd.read_csv(paths.prices_path)
    except Exception:
        return pd.DataFrame()
    if tickers is not None:
        p = p[p["ticker"].isin(set(tickers))]
    # small caps (leads watchlist) and discovery names keep their prices in their own files: add the missing ones,
    # or the discovery-sleeve screen would reject them for "no recent price data".
    want = None if tickers is None else set(tickers) - set(p["ticker"])
    if want is None or want:
        for extra in (paths.market_dir / "prices_smallcap.csv.gz", paths.discovery_dir / "prices.csv"):
            try:
                if not extra.exists():
                    continue
                e = pd.read_csv(extra)
                e = e[~e["ticker"].isin(set(p["ticker"]))]
                if want is not None:
                    e = e[e["ticker"].isin(want)]
                if len(e):
                    p = pd.concat([p, e], ignore_index=True)
            except Exception:
                continue
    return p


def price_stats(prices: pd.DataFrame, tickers, asof=None, window: int = 20) -> pd.DataFrame:
    """One row per ticker: close, avg_move (mean |daily return|), dollar_volume, max_jump, over `window` days."""
    cols = ["close", "avg_move", "dollar_volume", "max_jump", "date"]
    if prices is None or prices.empty:
        return pd.DataFrame(columns=cols)
    p = prices[prices["ticker"].isin(set(tickers))].copy()
    if asof is not None:
        p = p[pd.to_datetime(p["date"]) <= pd.Timestamp(asof)]
    if p.empty:
        return pd.DataFrame(columns=cols)
    p = p.sort_values(["ticker", "date"])
    px = p["adj_close"].where(p["adj_close"].notna(), p["close"]) if "adj_close" in p else p["close"]
    p["ret"] = px.groupby(p["ticker"]).pct_change()
    vol = p["volume"] if "volume" in p else float("nan")
    p["dv"] = p["close"] * vol
    out = {}
    for t, g in p.groupby("ticker"):
        g = g.tail(window + 1)
        r = g["ret"].dropna().tail(window)
        out[t] = {"close": float(g["close"].iloc[-1]), "avg_move": float(r.abs().mean()) if len(r) else float("nan"),
                  "dollar_volume": float(g["dv"].tail(window).mean()), "max_jump": float(r.max()) if len(r) else float("nan"),
                  "date": str(g["date"].iloc[-1])[:10]}
    return pd.DataFrame.from_dict(out, orient="index", columns=cols)


def latest_earnings_calendar() -> pd.DataFrame:
    try:
        files = sorted(paths.earnings_calendar_dir.glob("earnings_cal_*.csv"))
        return pd.read_csv(files[-1]) if files else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def market_caps(signals: pd.DataFrame | None, calendar: pd.DataFrame | None) -> dict:
    """Free market caps: a market_cap column on the signals, else Nasdaq's earnings calendar snapshot."""
    caps = {}
    for df in (calendar, signals):
        if df is not None and not df.empty and "market_cap" in df.columns:
            v = pd.to_numeric(df["market_cap"].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
            caps.update({t: float(c) for t, c in zip(df["ticker"], v) if c == c and c > 0})
    return caps


# ---------------------------------------------------------------- entry: screen + size

def _num(stats: pd.DataFrame, t: str, col: str) -> float:
    try:
        v = float(stats.at[t, col])
        return v if v == v else float("nan")
    except Exception:
        return float("nan")


def screen(picks: pd.DataFrame, stats: pd.DataFrame, rules: dict, caps: dict | None = None,
           cooldown: dict | None = None, today=None) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Drop picks that fail the filters. Returns (kept picks, [(ticker, reason dropped)])."""
    caps, cooldown = caps or {}, cooldown or {}
    keep, dropped = [], []
    today = pd.Timestamp(today) if today is not None else None
    for _, r in picks.iterrows():
        t = r["ticker"]
        until = cooldown.get(t)
        if until and today is not None and today < pd.Timestamp(until):
            dropped.append((t, f"sitting out until {until} after an exit"))
            continue
        if r.get("sleeve", "core") != "discovery":
            keep.append(r)
            continue
        close, dv, jump = _num(stats, t, "close"), _num(stats, t, "dollar_volume"), _num(stats, t, "max_jump")
        why = None
        if close != close:
            why = "no recent price data"
        elif close < float(rules["min_price"]):
            why = f"price ${close:,.2f} under the ${rules['min_price']:g} floor"
        elif dv == dv and dv < float(rules["min_dollar_volume"]):
            why = f"trades ${dv / 1e6:,.1f}M a day, under the ${rules['min_dollar_volume'] / 1e6:g}M floor"
        elif rules.get("min_market_cap") and t in caps and caps[t] < float(rules["min_market_cap"]):
            why = f"market cap ${caps[t] / 1e6:,.0f}M under ${rules['min_market_cap'] / 1e6:,.0f}M"
        elif rules.get("max_spike_pct") and jump == jump and jump > float(rules["max_spike_pct"]):
            why = f"jumped {jump:.0%} in one day in the last 20 days (crowd already moved)"
        if why:
            dropped.append((t, why))
        else:
            keep.append(r)
    kept = pd.DataFrame(keep) if keep else picks.iloc[0:0]
    return kept, dropped


def _weights(tickers, stats: pd.DataFrame, rules: dict) -> dict:
    if not tickers:
        return {}
    if rules.get("sizing") == "inverse_vol":
        mv = {t: _num(stats, t, "avg_move") for t in tickers}
        good = [v for v in mv.values() if v == v and v > 0]
        fill = sorted(good)[len(good) // 2] if good else 1.0  # unknown volatility -> the median
        raw = {t: 1.0 / (v if v == v and v > 0 else fill) for t, v in mv.items()}
    else:
        raw = {t: 1.0 for t in tickers}
    s = sum(raw.values())
    return {t: v / s for t, v in raw.items()}


def size_targets(picks: pd.DataFrame, stats: pd.DataFrame, rules: dict, book: float, invest: float) -> dict:
    """Dollar target per ticker. Discovery first (sleeve cap, per-name cap), then core (per-name cap and floor);
    whatever is left of `invest` goes to SPY."""
    if picks is None or picks.empty:
        return {BASELINE: invest}
    sleeve = picks.get("sleeve", pd.Series("core", index=picks.index)).fillna("core")
    disc = list(picks.loc[sleeve == "discovery", "ticker"])
    core = list(picks.loc[sleeve != "discovery", "ticker"])
    out: dict = {}
    d_cap = float(rules["discovery_name_max_pct"]) * book
    d_budget = min(float(rules["discovery_sleeve_pct"]) * book, d_cap * len(disc), invest)
    for t, w in _weights(disc, stats, rules).items():
        out[t] = min(w * d_budget, d_cap)
    c_budget = invest - sum(out.values())
    c_max, c_min = float(rules["core_max_pct"]) * book, float(rules.get("core_min_pct") or 0) * book
    cw = {t: min(max(w * c_budget, c_min), c_max) for t, w in _weights(core, stats, rules).items()}
    tot = sum(cw.values())
    if tot > c_budget > 0:  # the floor pushed us over budget: scale down
        cw = {t: v * c_budget / tot for t, v in cw.items()}
    out.update(cw)
    left = invest - sum(out.values())
    if left > 1.0 and BASELINE not in out:
        out[BASELINE] = left
    return out


# ---------------------------------------------------------------- exits

def daily_exits(holdings: dict, stats: pd.DataFrame, rules: dict, today, calendar: pd.DataFrame | None = None) -> dict:
    """holdings: {ticker: {"entry": price, "high": best close since entry, "sleeve": ..., "price": tonight's close}}.
    Returns {ticker: (fraction to sell, reason)} for names that hit a rule tonight. SPY is never stopped out."""
    out = {}
    today = pd.Timestamp(today).normalize()
    next_day = (today + pd.offsets.BDay(1)).normalize()
    reporting = set()
    if rules.get("exit_discovery_before_earnings") and calendar is not None and not calendar.empty:
        rd = pd.to_datetime(calendar["report_date"], errors="coerce")
        reporting = set(calendar.loc[(rd > today) & (rd <= next_day), "ticker"])
    for t, h in holdings.items():
        if t == BASELINE:
            continue
        entry, px = float(h.get("entry") or 0), float(h.get("price") or 0)
        if entry <= 0 or px <= 0:
            continue
        high = max(float(h.get("high") or entry), px)
        chg = px / entry - 1
        disc = h.get("sleeve") == "discovery"
        if disc and rules.get("discovery_stop_pct"):
            stop = float(rules["discovery_stop_pct"])
            mv = _num(stats, t, "avg_move")
            if rules.get("discovery_stop_vol_mult") and mv == mv:
                stop = max(stop, float(rules["discovery_stop_vol_mult"]) * mv)
            if chg <= -stop:
                out[t] = (1.0, f"discovery stop: down {chg:.1%} from entry (limit -{stop:.0%})")
                continue
        if rules.get("stop_pct") and chg <= -float(rules["stop_pct"]):
            out[t] = (1.0, f"stop-loss: down {chg:.1%} from entry (limit -{float(rules['stop_pct']):.0%})")
            continue
        if rules.get("trailing_stop_pct") and px / high - 1 <= -float(rules["trailing_stop_pct"]):
            out[t] = (1.0, f"trailing stop: {px / high - 1:.1%} from its best close (limit -{float(rules['trailing_stop_pct']):.0%})")
            continue
        if disc and t in reporting:
            out[t] = (1.0, "reports earnings before the next close: discovery names don't hold through earnings")
            continue
        if rules.get("take_profit_pct") and chg >= float(rules["take_profit_pct"]) and not h.get("took_profit"):
            out[t] = (float(rules.get("take_profit_fraction") or 0.5),
                      f"take profit: up {chg:.1%} from entry, selling {float(rules.get('take_profit_fraction') or 0.5):.0%}")
    return out


def aged_out(holdings: dict, rules: dict, today) -> dict:
    """{ticker: reason} for names held max_hold_days or longer (checked on rebalance days)."""
    n = rules.get("max_hold_days")
    if not n:
        return {}
    today = pd.Timestamp(today).normalize()
    out = {}
    for t, h in holdings.items():
        if t == BASELINE or not h.get("date"):
            continue
        days = (today - pd.Timestamp(h["date"])).days
        if days >= int(n):
            out[t] = f"held {days} days (max {n}): selling, it can come back after a week off"
    return out


def cooldown_until(today, days: int = 7) -> str:
    return (pd.Timestamp(today).normalize() + pd.Timedelta(days=days)).date().isoformat()


def update_brake(state: dict, book_ret: float, spy_ret: float, rules: dict, today) -> tuple[bool, str]:
    """Track the book's value relative to SPY (both as growth of $1). If it falls drawdown_brake_pct below its
    best point, hold SPY for brake_days. Mutates state: rel_peak, brake_until. Returns (braking, reason)."""
    lim = rules.get("drawdown_brake_pct")
    today = pd.Timestamp(today).normalize()
    if not lim:
        return False, ""
    until = state.get("brake_until")
    if until and today < pd.Timestamp(until):
        return True, f"drawdown brake on until {until}: holding {BASELINE}"
    if until:  # brake finished: start the relative peak fresh
        state.pop("brake_until", None)
        state["rel_peak"] = None
    rel = (1 + book_ret) / (1 + spy_ret) if spy_ret > -1 else 1.0
    peak = max(float(state.get("rel_peak") or rel), rel)
    state["rel_peak"] = peak
    dd = rel / peak - 1
    if dd <= -float(lim):
        state["brake_until"] = (today + pd.Timedelta(days=int(rules.get("brake_days") or 28))).date().isoformat()
        state["rel_peak"] = None
        return True, (f"drawdown brake: the book trails {BASELINE} by {-dd:.1%} from its best point "
                      f"(limit {float(lim):.0%}); holding {BASELINE} until {state['brake_until']}")
    return False, ""
