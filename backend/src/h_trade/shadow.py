"""
Shadow books: the same picks run through each exit-rule option (config.risk_variants A, B, C), simulated
at closing prices. Nothing is sent to Alpaca. The point is a fair side-by-side record: after 8-12 weeks,
data/trading/shadow_equity.csv says which exit rules earned their keep vs SPY.

  A  time exits only: equal weight, size caps and discovery filters, no stops
  B  time exits + guard rails (what the live paper book runs): volatility sizing, wide discovery stop,
     spike filter, 4-week max hold, pre-earnings exit for discovery names, drawdown brake
  C  active stops: 8% stop, 12% trailing stop, sell half at +20%, drawdown brake

Every book starts with the same $1,000 on the same evening, fills at that evening's close, and uses the
weekly rebalance from config.paper_trading. One run per price date; re-running the same evening is a no-op.
Files: data/trading/shadow_state.json, shadow_equity.csv (one row per book per evening), shadow_trades.csv.
"""
from __future__ import annotations

import json

import pandas as pd

from src.h_trade import risk as R
from src.h_trade.config import paper_trading as CFG, risk_variants
from src.h_trade.paper_trader import _picks, is_rebalance_day, latest_signals
from src.i_pipeline import paths



def _path(name: str):
    return paths.trading_dir / name  # looked up at call time so tests and RTSA paths can redirect it


def _load() -> dict:
    p = _path("shadow_state.json")
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        return {}


def _append(path, rows) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)


def _value(book: dict) -> float:
    return book["cash"] + sum(h["shares"] * h["price"] for h in book["holdings"].values())


def _trade(book: dict, t: str, usd: float, px: float, day: str, sleeve: str, why: str, trades: list, variant: str) -> None:
    """Buy (usd > 0) or sell (usd < 0) at px. Fractional shares, no costs beyond the close price."""
    if px <= 0 or abs(usd) < 0.01:
        return
    h = book["holdings"].get(t)
    if usd < 0 and h:
        usd = -min(-usd, h["shares"] * px)
    sh = usd / px
    if h is None:
        h = book["holdings"][t] = {"shares": 0.0, "entry": px, "high": px, "price": px, "date": day, "sleeve": sleeve}
    elif usd > 0:  # average up/down the entry price
        h["entry"] = (h["entry"] * h["shares"] + usd) / (h["shares"] + sh)
    h["shares"] += sh
    book["cash"] -= usd
    if h["shares"] * px < 0.01:
        book["holdings"].pop(t)
    trades.append({"date": day, "variant": variant, "ticker": t, "side": "buy" if usd > 0 else "sell",
                   "usd": round(abs(usd), 2), "price": round(px, 4), "reason": why})


def run_shadow(signals: pd.DataFrame | None = None, prices: pd.DataFrame | None = None, today=None) -> dict:
    signals = latest_signals() if signals is None else signals
    picks_all = _picks(signals)
    st = _load()
    books = st.get("books", {})
    held = set().union(*[set(b["holdings"]) for b in books.values()]) if books else set()
    base = str(CFG["baseline_symbol"])
    tickers = set(picks_all["ticker"]) | held | {base}
    prices = R.load_prices(tickers) if prices is None else prices
    if prices.empty or base not in set(prices["ticker"]):
        return {"status": "no prices"}
    day_ts = pd.Timestamp(today).normalize() if today is not None else pd.to_datetime(prices.loc[prices["ticker"] == base, "date"]).max()
    day = day_ts.date().isoformat()
    if st.get("last_date") == day:
        return {"status": f"already ran for {day}"}
    stats = R.price_stats(prices, tickers, asof=day_ts)
    spy = R._num(stats, base, "close")
    if spy != spy:
        return {"status": "no SPY price"}
    capital = float(CFG["capital_usd"])
    if not st.get("start_spy"):
        st.update({"start_date": day, "start_spy": spy})
    spy_ret = spy / float(st["start_spy"]) - 1
    calendar = R.latest_earnings_calendar()
    caps = R.market_caps(signals, calendar)
    stale = True
    if signals is not None and not signals.empty:
        stale = (day_ts - pd.to_datetime(signals["date"]).max().normalize()).days > int(CFG["max_signal_age_days"])

    trades, rows = [], []
    for v, rules in risk_variants.items():
        b = books.setdefault(v, {"cash": capital, "holdings": {}, "cooldown": {}})
        for t, h in b["holdings"].items():  # mark to tonight's close
            c = R._num(stats, t, "close")
            if c == c:
                h["price"] = c
                h["high"] = max(h.get("high", c), c)
        # nightly exits
        for t, (frac, why) in R.daily_exits(b["holdings"], stats, rules, day_ts, calendar).items():
            h = b["holdings"][t]
            _trade(b, t, -h["shares"] * h["price"] * frac, h["price"], day, h["sleeve"], why, trades, v)
            if frac >= 1.0:
                b["cooldown"][t] = R.cooldown_until(day_ts)
            elif t in b["holdings"]:
                b["holdings"][t]["took_profit"] = True
        b["cooldown"] = {t: d for t, d in b["cooldown"].items() if pd.Timestamp(d) > day_ts}
        value = _value(b)
        braking, why_brake = R.update_brake(b, value / capital - 1, spy_ret, rules, day_ts)
        picks = picks_all.iloc[0:0] if (braking or stale) else picks_all
        mode = "brake" if braking else ("model" if not picks.empty else "baseline")
        wanted = mode   # before the entry filters, as in the live book
        rebalance, why_rb = is_rebalance_day(day_ts, b["holdings"], wanted, b)
        if rebalance and (not stale or not b["holdings"]):
            if not braking:
                for t in R.aged_out(b["holdings"], rules, day_ts):
                    b["cooldown"][t] = R.cooldown_until(day_ts)
                picks, _ = R.screen(picks, stats, rules, caps, b["cooldown"], day_ts)
                mode = "model" if not picks.empty else "baseline"
            invest = value * float(CFG["invest_pct"])
            targets = R.size_targets(picks, stats, rules, value, invest) if mode == "model" else {base: invest}
            sleeves = dict(zip(picks["ticker"], picks["sleeve"])) if not picks.empty else {}
            for t in list(b["holdings"]):
                if t not in targets:
                    h = b["holdings"][t]
                    _trade(b, t, -h["shares"] * h["price"], h["price"], day, h["sleeve"], f"{why_rb}; not in targets", trades, v)
            for t, tgt in targets.items():
                px = R._num(stats, t, "close")
                if px != px:
                    continue
                cur = b["holdings"][t]["shares"] * px if t in b["holdings"] else 0.0
                diff = tgt - cur
                if abs(diff) >= max(float(CFG["min_trade_usd"]), float(CFG["drift_tolerance"]) * tgt):
                    _trade(b, t, diff, px, day, sleeves.get(t, "core"), f"{why_rb}; {mode}", trades, v)
            b.update({"mode": mode, "wanted": wanted, "last_rebalance": day})
        value = _value(b)
        rows.append({"date": day, "variant": v, "value": round(value, 2), "return_%": round(100 * (value / capital - 1), 3),
                     "spy_return_%": round(100 * spy_ret, 3), "vs_spy_%": round(100 * (value / capital - 1 - spy_ret), 3),
                     "mode": b.get("mode", mode), "names": len(b["holdings"]), "cash": round(b["cash"], 2),
                     "note": why_brake})
    st.update({"books": books, "last_date": day})
    paths.trading_dir.mkdir(parents=True, exist_ok=True)
    _path("shadow_state.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
    _append(_path("shadow_equity.csv"), rows)
    _append(_path("shadow_trades.csv"), trades)
    return {"status": "ok", "date": day, **{r["variant"]: r["vs_spy_%"] for r in rows}}
