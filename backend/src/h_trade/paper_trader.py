"""
Paper trader: turns the evening model's output into orders on an Alpaca PAPER account (fake money).

What it holds:
  * the model's picks (equal weight, at most max_positions) on days when at least one input passes
    its out-of-sample test, otherwise
  * the SPY-hold baseline (today, since nothing passes yet).
Either way it manages a "book" of `capital_usd` (default $1,000, the planned real allocation) inside the
paper account, with fractional shares, so the paper P&L looks like what real money would see.

Checks, in order, every run:
  1. kill switch file exists          -> do nothing, log why.
  2. no paper keys in .env            -> dry run: log what it would do, place nothing.
  3. account blocked / not active     -> do nothing.
  4. book down >= daily loss limit    -> cancel orders, close everything, trip the kill switch.
  5. signals missing or stale         -> keep what we hold, place nothing.
  5a. order window (timing.py): orders are sent only while the market is closed, before the open of the session
     right after the signals' session, and only if none were sent for that session yet. Otherwise the run places
     nothing (exits wait for the next run, a due rebalance is marked for retry) and says why.
  5b. tonight's data checks: any FAIL (or checks that didn't finish) means no rebalance, so no new entries, on
     numbers that are probably wrong. Exits still run, and so does the drawdown brake's move to SPY. The skipped
     rebalance is retried by the next run with clean data.
  6. exit rules, every evening (config.risk_variants[live_variant], option B): discovery stop, pre-earnings
     exit, and the book-vs-SPY drawdown brake. Rules live in risk.py and are shared with the shadow books.
  7. rebalance day? (weekly, or the book is empty, or it switches between baseline, model picks and brake)
     no  -> hold.   yes -> sell names held past max_hold_days, screen discovery picks, size every name
     (sleeve caps, per-name caps, volatility), park what the caps leave unused in SPY, then trade.

Every decision gets a row with a plain reason in data/trading/paper_decisions.csv, one summary row per run
goes to data/trading/paper_runs.csv, and the book's value next to SPY's goes to data/trading/paper_equity.csv.

Assumes the paper account is used only by this bot: anything it holds that the targets don't include
gets closed.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.h_trade.alpaca_paper import AlpacaPaper, paper_keys
from src.h_trade import risk as R
from src.h_trade import timing
from src.h_trade.config import live_variant, paper_trading as CFG, risk_variants
from src.i_pipeline import paths

trading_dir = paths.trading_dir
kill_switch_path = trading_dir / "KILL_SWITCH"
decisions_log = trading_dir / "paper_decisions.csv"
runs_log = trading_dir / "paper_runs.csv"
equity_log = trading_dir / "paper_equity.csv"
state_path = trading_dir / "paper_state.json"

ORDER_TAG = timing.ORDER_TAG


# ---------------------------------------------------------------- kill switch + state

def kill_switch_reason() -> str | None:
    if kill_switch_path.exists():
        return kill_switch_path.read_text(encoding="utf-8").strip() or "kill switch on"
    return None


def trip_kill_switch(reason: str) -> None:
    trading_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    kill_switch_path.write_text(f"{stamp} {reason}\n", encoding="utf-8")


def clear_kill_switch() -> bool:
    if kill_switch_path.exists():
        kill_switch_path.unlink()
        return True
    return False


def load_state() -> dict:
    if state_path.exists():
        try:
            return json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_state(st: dict) -> None:
    trading_dir.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(st, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- logging

def _append(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)


class _Log:
    def __init__(self, run_id: str, mode: str, signal_date: str):
        self.run_id, self.mode, self.signal_date = run_id, mode, signal_date
        self.rows: list[dict] = []

    def add(self, ticker: str, action: str, reason: str, target_usd=None, usd=0.0, side="", order_id="", status=""):
        self.rows.append({
            "run_id": self.run_id, "utc_time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "mode": self.mode, "signal_date": self.signal_date, "ticker": ticker, "action": action, "side": side,
            "usd": round(float(usd or 0), 2), "target_usd": "" if target_usd is None else round(float(target_usd), 2),
            "reason": reason, "order_id": order_id, "order_status": status,
        })


def _finish(log: _Log, summary: dict) -> dict:
    _append(decisions_log, log.rows)
    summary = {"run_id": log.run_id, "utc_time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "mode": log.mode, "signal_date": log.signal_date, **summary}
    _append(runs_log, [summary])
    return summary


# ---------------------------------------------------------------- targets

def latest_signals() -> pd.DataFrame | None:
    files = sorted(paths.signals_dir.glob("signals_*.csv"))
    return pd.read_csv(files[-1]) if files else None


def _picks(signals: pd.DataFrame | None) -> pd.DataFrame:
    """Tonight's picks in rank order (at most max_positions), with a sleeve column ("core" unless the signal says
    "discovery"). Empty when nothing passes."""
    cols = ["ticker", "rank", "sleeve"]
    if signals is None or signals.empty or "pick" not in signals.columns:
        return pd.DataFrame(columns=cols)
    p = signals[signals["pick"].astype(bool)].sort_values("rank").copy()
    p["sleeve"] = p["sleeve"].fillna("core") if "sleeve" in p.columns else "core"
    # core picks and discovery picks are capped separately: discovery names come from the discovery watchlist
    # (src/k_discovery) and are limited by the discovery sleeve's own caps in risk.size_targets.
    core = p[p["sleeve"] != "discovery"].head(int(CFG["max_positions"]))
    disc = p[p["sleeve"] == "discovery"].head(int(CFG["max_positions"]))
    return pd.concat([core, disc]).reset_index(drop=True)


def _refresh_entries(state: dict, positions: dict | None, stats: pd.DataFrame, today) -> dict:
    """Entry price, date, best close and sleeve for every held name, kept in state["entries"].
    Paper mode trusts Alpaca's average entry price and tonight's price; the simulated book uses closes."""
    entries = state.setdefault("entries", {})
    if positions is not None:
        for t in list(entries):
            if t not in positions:
                entries.pop(t)
        for t, p in positions.items():
            e = entries.setdefault(t, {"date": pd.Timestamp(today).date().isoformat(), "sleeve": "core"})
            e["entry"] = float(p.get("avg_entry_price") or p.get("current_price") or 0) or None
            e["price"] = float(p.get("current_price") or 0) or None
    else:
        for t, e in entries.items():
            c = R._num(stats, t, "close")
            e["price"] = c if c == c else None
    for e in entries.values():
        if e.get("price"):
            e["high"] = max(float(e.get("high") or 0), e["price"], float(e.get("entry") or 0))
    return entries


def is_rebalance_day(today: pd.Timestamp, held: dict, new_mode: str, state: dict) -> tuple[bool, str]:
    if not held:
        return True, "book is empty"
    if state.get("rebalance_incomplete"):
        return True, "retrying orders that failed in the last rebalance"
    # compare what the signals asked for, not what was left after the entry filters: picks that are all filtered out
    # leave the book in "baseline", which used to look like a switch again every night
    was = state.get("wanted") or state.get("mode")
    if was and was != new_mode:
        return True, f"switching from {was} to {new_mode}"
    if today.weekday() == int(CFG["rebalance_weekday"]):
        return True, "weekly rebalance day"
    last = state.get("last_rebalance")
    if last and (today - pd.Timestamp(last)).days >= 7:
        return True, "more than a week since the last rebalance"
    return False, "not a rebalance day"


def _spy_close() -> tuple[str, float] | tuple[None, None]:
    try:
        p = pd.read_csv(paths.prices_path, usecols=["date", "ticker", "close", "adj_close"])
        s = p[p["ticker"] == CFG["baseline_symbol"]].sort_values("date")
        if s.empty:
            return None, None
        r = s.iloc[-1]
        return str(r["date"])[:10], float(r["adj_close"] if r["adj_close"] == r["adj_close"] else r["close"])
    except Exception:
        return None, None


def log_equity(today: str, equity: float, book: float, state: dict) -> dict:
    """One row per evening: the book's value and SPY's, both since the book started."""
    spy_date, spy = _spy_close()
    if spy and not state.get("start_spy"):
        state["start_spy"] = spy
    row = {"date": today, "account_equity": round(equity, 2), "book_value": round(book, 2),
           "book_return_%": round(100 * (book / float(CFG["capital_usd"]) - 1), 3),
           "spy_date": spy_date or "", "spy_close": spy or "",
           "spy_return_%": round(100 * (spy / state["start_spy"] - 1), 3) if spy and state.get("start_spy") else ""}
    if row["spy_return_%"] != "":
        row["book_vs_spy_%"] = round(row["book_return_%"] - row["spy_return_%"], 3)
    old = pd.read_csv(equity_log) if equity_log.exists() else pd.DataFrame()
    if not old.empty:
        old = old[old["date"].astype(str) != today]
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(equity_log, index=False)
    return row


def _save(today, equity, book, state, persist: bool) -> None:
    if persist:
        log_equity(today.date().isoformat(), equity, book, state)
        save_state(state)


# ---------------------------------------------------------------- flatten

def flatten(client: AlpacaPaper, log: _Log, reason: str) -> None:
    client.cancel_all_orders()
    for p in client.positions():
        sym = p["symbol"]
        try:
            o = client.close_position(sym)
            log.add(sym, "close", reason, usd=abs(float(p["market_value"])), side="sell" if p["side"] == "long" else "buy",
                    order_id=(o or {}).get("id", ""), status=(o or {}).get("status", ""))
        except Exception as e:  # keep going so one bad symbol doesn't leave the rest open
            log.add(sym, "close_failed", f"{reason}; error: {e}")


def _close(client: AlpacaPaper, sym: str, p: dict, cid: str) -> dict:
    """Close a whole position with a market day order that carries our session-tagged id (Alpaca's own
    close-position call can't take one, and the id is how timing.check spots orders already sent)."""
    side = "sell" if p.get("side", "long") == "long" else "buy"
    # Alpaca's own qty string (up to 9 decimals) is passed through untouched: rounding it would sell more than is held
    # (order rejected) or leave a sliver behind.
    from decimal import Decimal
    q = Decimal(str(p["qty"]).strip()).copy_abs()
    if q == 0:
        raise ValueError(f"{sym}: position quantity is 0, nothing to close")
    qty = format(q.normalize(), "f")   # exact, fixed-point (no "1E+1")
    return client.submit_market_order(sym, side, cid, qty=qty)


# ---------------------------------------------------------------- main step

def run_paper_trading(signals: pd.DataFrame | None = None, run_id: str | None = None, dry_run: bool = False,
                      today: pd.Timestamp | None = None, client: AlpacaPaper | None = None,
                      data_problems: list[str] | None = None) -> dict:
    """data_problems: tonight's failed data checks (evening.py); any of them blocks the rebalance, never an exit."""
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    # "today" is the market session the run belongs to (the latest weekday whose close has passed), not the runner's
    # calendar date: GitHub starts the nightly anywhere from 6 PM to the next morning, and the weekly rebalance day,
    # stale-signal check and equity row must not depend on how late it started.
    if today is None:
        from src.i_pipeline.fetch import session_day
        today = session_day()
    today = pd.Timestamp(today).normalize()
    signals = latest_signals() if signals is None else signals
    signal_date = pd.to_datetime(signals["date"]).max() if signals is not None and not signals.empty else None
    signal_date_s = "" if signal_date is None else f"{signal_date:%Y-%m-%d}"

    if client is None and not dry_run:
        keys = paper_keys()
        client = AlpacaPaper(*keys) if keys else None
    mode = "paper" if (client is not None and not dry_run) else "dry_run"
    log = _Log(run_id, mode, signal_date_s)
    state = load_state()
    # a manual --dry-run must never reset the real paper book's state or equity history.
    # an explicit --dry-run (keys or not) is a preview only: nothing is saved. Without keys the scheduled run
    # keeps a simulated dry-run book, which is archived when real paper trading starts (no mixed history).
    persist = not dry_run
    if not persist:
        state = {}
    capital = float(CFG["capital_usd"])

    # 1. kill switch.
    why = kill_switch_reason()
    if why:
        log.add("*", "skip", f"kill switch is on ({why}). run scripts/pipeline/run_paper_trade.py --resume to clear it.")
        return _finish(log, {"status": "killed", "orders": 0})

    # 2. account state. the book's value = capital + whatever the account made since the book started.
    if mode == "paper":
        acct = client.account()
        if acct.get("status") != "ACTIVE" or acct.get("trading_blocked") or acct.get("account_blocked"):
            log.add("*", "skip", f"account not tradable (status={acct.get('status')})")
            return _finish(log, {"status": "account_blocked", "orders": 0})
        equity = float(acct["equity"])
        last_equity = float(acct.get("last_equity") or equity)
        positions = {p["symbol"]: p for p in client.positions()}
    else:
        equity = last_equity = float(state.get("start_equity") or capital)
        positions = {}
        log.add("*", "note", "dry run (no ALPACA_PAPER_API_KEY / ALPACA_PAPER_SECRET_KEY in .env, or --dry-run): nothing is sent")
    if not state.get("start_equity") or state.get("start_mode") != mode:
        # first run (or first run with real paper keys after dry runs): the book starts now.
        if state.get("start_mode") and equity_log.exists() and persist:
            equity_log.rename(equity_log.with_name(f"paper_equity_{state['start_mode']}_until_{today:%Y%m%d}.csv"))
        state = {"start_equity": equity, "start_date": today.date().isoformat(), "capital_usd": capital, "start_mode": mode}
    start_equity = float(state["start_equity"])
    book = capital + (equity - start_equity)
    book_prev = capital + (last_equity - start_equity)
    day_pnl_pct = (book - book_prev) / book_prev if book_prev > 0 else 0.0
    base = {"account_equity": round(equity, 2), "book_value": round(book, 2), "book_day_pnl_pct": round(day_pnl_pct, 5)}

    # 3. daily loss limit on the book.
    limit = float(CFG["daily_loss_limit_pct"])
    if day_pnl_pct <= -limit:
        reason = f"book lost {day_pnl_pct:.2%} today, over the {limit:.0%} limit"
        if mode == "paper":
            flatten(client, log, reason)
        trip_kill_switch(reason)
        log.add("*", "kill", reason + ". closed all positions and turned the kill switch on.")
        _save(today, equity, book, state, persist)
        return _finish(log, {**base, "status": "loss_limit_tripped", "orders": 0})

    # 3b. order window (after the loss-limit flatten, which must never wait on the broker's clock): may orders built from these signals go in right now? (asked of Alpaca's clock + calendar)
    sig_day = signal_date if signal_date is not None else today
    if mode == "paper":
        gate = timing.check(client, sig_day, cutoff_min=float(CFG.get("order_cutoff_min", 15)))
    else:
        gate = timing.simulated(sig_day)
    base.update({"target_session": gate.target, "order_window": gate.status})
    if not gate.ok:
        log.add("*", "note", f"order window {gate.status}: {gate.reason}")
    cid_prefix = timing.order_prefix(gate.target or today.date().isoformat())

    # 4. stale or missing signals -> hold what we have.
    if signal_date is not None:
        age = (today - signal_date.normalize()).days
        if age > int(CFG["max_signal_age_days"]):
            log.add("*", "hold", f"latest signals are from {signal_date_s}, {age} days old (max {CFG['max_signal_age_days']}); not trading on stale data")
            _save(today, equity, book, state, persist)
            return _finish(log, {**base, "status": "stale_signals", "orders": 0})
    rules = risk_variants[live_variant]
    held = positions if mode == "paper" else state.get("dry_holdings", {})
    picks = _picks(signals)
    prices = R.load_prices(set(picks["ticker"]) | set(held) | {CFG["baseline_symbol"]})
    stats = R.price_stats(prices, set(picks["ticker"]) | set(held), asof=today)
    calendar = R.latest_earnings_calendar()
    entries = _refresh_entries(state, positions if mode == "paper" else None, stats, today)

    # 5. did the last rebalance really happen? Orders the broker rejected, cancelled or let expire unfilled after the
    # run that sent them saw "accepted" mean it didn't: retry it now (accepted fills are not resent: the retry sizes
    # against the positions they made).
    last_sess = state.get("last_order_session")
    if mode == "paper" and last_sess and last_sess != gate.target and gate.bot_orders:
        bad = timing.unfilled_rebalance_orders(gate.bot_orders, last_sess)
        if bad:
            state["rebalance_incomplete"] = True
            log.add("*", "note", f"{len(bad)} rebalance order(s) for the {last_sess} open were rejected, cancelled or "
                                 "expired unfilled; rebalancing again")
        state.pop("last_order_session", None)

    # 5a. cancel this bot's own unfilled orders for EARLIER sessions (before any exit or close, so none of them can
    # block a sell for lack of shares). Orders already tagged for tonight's target session are kept.
    if mode == "paper" and gate.ok:
        for o in client.open_orders():
            cid = str(o.get("client_order_id", ""))
            if cid.startswith(ORDER_TAG + "-") and not cid.startswith(cid_prefix):
                client.cancel_order(o["id"])
                log.add(o["symbol"], "cancel", "unfilled order from an earlier run", order_id=o["id"])

    # 5b. exit rules that run every evening.
    exits = R.daily_exits(entries, stats, rules, today, calendar)
    cooldown = {t: d for t, d in (state.get("cooldown") or {}).items() if pd.Timestamp(d) > today}
    orders = failed = exits_deferred = 0
    for sym, (frac, why) in exits.items():
        if sym not in held:
            continue
        mv = abs(float(positions[sym]["market_value"])) if mode == "paper" else float(held[sym])
        usd = mv * frac
        if mode != "paper":
            log.add(sym, "would_sell", why, usd=usd, side="sell")
        elif f"{cid_prefix}{sym}-x" in gate.sent_ids:
            log.add(sym, "hold", f"{why}; exit already sent for the {gate.target} open by an earlier run", usd=usd)
            positions.pop(sym, None)   # its shares are already promised to that order: the rebalance leaves it alone
            continue
        elif not gate.ok or not gate.still_open():
            log.add(sym, "exit_deferred", f"{why}; not sent: {gate.reason if not gate.ok else timing.CROSSED}",
                    usd=usd, side="sell")
            exits_deferred += 1   # not carried in state: tomorrow's run re-checks the exit rule on fresh prices
            continue
        else:
            try:
                if frac >= 1.0:
                    o = _close(client, sym, positions[sym], f"{cid_prefix}{sym}-x")
                else:
                    o = client.submit_market_order(sym, "sell", f"{cid_prefix}{sym}-x", notional=round(usd, 2))
                orders += 1
                log.add(sym, "exit", why, usd=usd, side="sell", order_id=(o or {}).get("id", ""), status=(o or {}).get("status", ""))
            except Exception as e:
                failed += 1
                log.add(sym, "exit_failed", f"{why}; error: {e}", usd=usd)
                continue
        if frac >= 1.0:
            cooldown[sym] = R.cooldown_until(today)
            entries.pop(sym, None)
            positions.pop(sym, None)
            if mode != "paper":
                held.pop(sym, None)
        else:
            entries[sym]["took_profit"] = True
            if mode != "paper":
                held[sym] = mv - usd
            else:   # the rebalance below must size against what is left, not sell the same shares again
                positions[sym] = {**positions[sym], "market_value": str(mv - usd)}

    spy_date, spy = _spy_close()
    spy_ret = (spy / state["start_spy"] - 1) if spy and state.get("start_spy") else 0.0
    braking, why_brake = R.update_brake(state, book / capital - 1, spy_ret, rules, today)

    if braking:
        new_mode, picks = "brake", picks.iloc[0:0]
    else:
        new_mode = "model" if not picks.empty else "baseline"
    if signal_date is None:
        log.add("*", "note", f"no model signals on disk; holding the {CFG['baseline_symbol']} baseline")

    # 6. rebalance day?
    wanted = new_mode   # before the entry filters
    rebalance, why_rb = is_rebalance_day(today, held, wanted, state)
    invest = book * float(CFG["invest_pct"])
    if rebalance and not braking:
        for sym, why in R.aged_out(entries, rules, today).items():
            cooldown[sym] = R.cooldown_until(today)
            log.add(sym, "note", why)
        picks, dropped = R.screen(picks, stats, rules, R.market_caps(signals, calendar), cooldown, today)
        for sym, why in dropped:
            log.add(sym, "skip", f"pick filtered out: {why}")
        if picks.empty and new_mode == "model":
            new_mode = "baseline"
    state["cooldown"] = cooldown
    targets = R.size_targets(picks, stats, rules, book, invest) if new_mode == "model" else {CFG["baseline_symbol"]: invest}
    if not rebalance:
        for sym, p in positions.items():
            log.add(sym, "hold", f"{why_rb}; holding until the next weekly rebalance", target_usd=targets.get(sym, 0.0),
                    usd=abs(float(p["market_value"])))
        if mode != "paper":
            state["dry_holdings"] = held
        _save(today, equity, book, state, persist)
        return _finish(log, {**base, "status": "exits_deferred" if exits_deferred else ("hold" if not orders else "exits_only"),
                             "orders": orders, "exits_deferred": exits_deferred,
                             "strategy": state.get("mode", new_mode)})

    why_target = ("model picks (option " + live_variant + " sizing): " + ", ".join(targets)) if new_mode == "model" else \
        why_brake if new_mode == "brake" else \
        f"no input passes its out-of-sample test, so the book holds the {CFG['baseline_symbol']} baseline"
    sleeves = dict(zip(picks["ticker"], picks["sleeve"])) if "sleeve" in picks.columns else {}

    # tonight's data failed its checks: no new entries or resizing on numbers that are probably wrong. Protective moves
    # are not held back: exits already went out above, and the brake (all SPY) is allowed through.
    if data_problems and new_mode != "brake" and gate.status != "already_placed":
        why = "data checks failed tonight (" + ", ".join(data_problems[:4]) + ")"
        for sym in sorted(set(targets) | set(held)):
            cur = (abs(float(positions[sym]["market_value"])) if sym in positions else 0.0) if mode == "paper" else float(held.get(sym, 0.0))
            tgt = targets.get(sym, 0.0)
            log.add(sym, "deferred", f"{why_rb}; ${cur:,.2f} -> ${tgt:,.2f}; not sent: {why}", target_usd=tgt, usd=abs(tgt - cur))
        state["rebalance_incomplete"] = True
        if mode == "paper" and orders:
            state["last_order_session"] = gate.target
        if mode != "paper":
            state["dry_holdings"] = held
        _save(today, equity, book, state, persist)
        return _finish(log, {**base, "status": "data_check_failed", "orders": orders, "exits_deferred": exits_deferred,
                             "strategy": state.get("mode", new_mode)})

    # outside the order window: record what the rebalance would do, send nothing. "already placed" means an earlier
    # run already sent this session's orders (state is left as it is); late / missed / unchecked mark the rebalance
    # for retry, so the next run rebalances for its own next open whatever weekday it is.
    if mode == "paper" and not gate.ok:
        for sym, p in positions.items():
            if sym not in targets:
                log.add(sym, "deferred_close", f"{why_rb}; not sent: {gate.reason}", target_usd=0.0,
                        usd=abs(float(p["market_value"])))
        for sym, tgt in targets.items():
            cur = abs(float(positions[sym]["market_value"])) if sym in positions else 0.0
            log.add(sym, "deferred", f"{why_rb}; ${cur:,.2f} -> ${tgt:,.2f}; not sent: {gate.reason}", target_usd=tgt,
                    usd=abs(tgt - cur))
        if gate.status != "already_placed":
            state["rebalance_incomplete"] = True
        _save(today, equity, book, state, persist)
        return _finish(log, {**base, "status": "already_placed" if gate.status == "already_placed" else "deferred",
                             "orders": orders, "exits_deferred": exits_deferred, "strategy": state.get("mode", new_mode)})

    # 6a. close what the targets no longer include. The window is re-checked before every order: a batch that started
    # in time but ran into the cutoff stops there and the rest is retried next run (never sent mid-session).
    crossed = 0
    for sym, p in positions.items():
        if sym in targets:
            continue
        mv = abs(float(p["market_value"]))
        if not gate.still_open():
            crossed += 1
            log.add(sym, "deferred_close", f"{why_rb}; not sent: {timing.CROSSED}", target_usd=0.0, usd=mv)
            continue
        try:
            o = _close(client, sym, p, f"{cid_prefix}{sym}-c")
            orders += 1
            log.add(sym, "close", f"{why_rb}; not in today's targets ({why_target})", target_usd=0.0, usd=mv,
                    side="sell" if p["side"] == "long" else "buy", order_id=(o or {}).get("id", ""), status=(o or {}).get("status", ""))
        except Exception as e:
            failed += 1
            log.add(sym, "close_failed", f"error: {e}", target_usd=0.0, usd=mv)

    # 6b. resize / open toward each target (dollar notional, fractional shares).
    held_dry = {}
    for sym, tgt in targets.items():
        cur = abs(float(positions[sym]["market_value"])) if sym in positions else 0.0
        diff = tgt - cur
        if abs(diff) < max(float(CFG["min_trade_usd"]), float(CFG["drift_tolerance"]) * tgt):
            log.add(sym, "hold", f"{why_rb}; ${cur:,.2f} is close enough to the ${tgt:,.2f} target", target_usd=tgt, usd=cur)
            held_dry[sym] = tgt
            continue
        side = "buy" if diff > 0 else "sell"
        why = f"{why_rb}; {why_target}; ${cur:,.2f} -> ${tgt:,.2f}"
        if cur == 0:
            entries[sym] = {"date": today.date().isoformat(), "sleeve": sleeves.get(sym, "core"),
                            "entry": R._num(stats, sym, "close") if mode != "paper" else None}
        if mode != "paper":
            log.add(sym, "would_" + ("open" if cur == 0 else side), why, target_usd=tgt, usd=abs(diff), side=side)
            held_dry[sym] = tgt
            continue
        a = client.asset(sym)
        if not a or not a.get("tradable"):
            log.add(sym, "skip", "not tradable on alpaca", target_usd=tgt)
            continue
        if not gate.still_open():   # checked after the asset lookup, right before the order goes out
            crossed += 1
            log.add(sym, "deferred", f"{why}; not sent: {timing.CROSSED}", target_usd=tgt, usd=abs(diff), side=side)
            continue
        try:
            cid = f"{cid_prefix}{sym}"
            if a.get("fractionable"):
                o = client.submit_market_order(sym, side, cid, notional=abs(diff))
            else:
                px = float(positions[sym]["current_price"]) if sym in positions else client.latest_price(sym)
                qty = int(abs(diff) // px) if px else 0
                if qty < 1:
                    log.add(sym, "skip", f"not fractionable and one share (${px or 0:,.2f}) is more than the ${abs(diff):,.2f} needed", target_usd=tgt)
                    continue
                o = client.submit_market_order(sym, side, cid, qty=qty)
            orders += 1
            log.add(sym, "open" if cur == 0 else side, why, target_usd=tgt, usd=abs(diff), side=side,
                    order_id=o.get("id", ""), status=o.get("status", ""))
        except Exception as e:
            failed += 1
            log.add(sym, "order_failed", f"{why}; error: {e}", target_usd=tgt, usd=abs(diff), side=side)

    if failed or crossed:
        # keep the old mode/date so the next run rebalances again and retries what failed or wasn't sent. Orders
        # that were accepted aren't resent: the next run sizes against the positions they produced.
        state["rebalance_incomplete"] = True
    else:
        state.update({"mode": new_mode, "wanted": wanted, "last_rebalance": today.date().isoformat(), "rebalance_incomplete": False})
    if mode == "paper" and orders:
        state["last_order_session"] = gate.target   # checked by the next run (step 5)
    if mode != "paper":
        state["dry_holdings"] = held_dry
    state["entries"] = {t: e for t, e in entries.items() if t in targets}
    _save(today, equity, book, state, persist)
    return _finish(log, {**base, "status": "rebalance_incomplete" if failed or crossed else "rebalanced", "orders": orders,
                         "failed": failed, "not_sent_cutoff": crossed, "exits_deferred": exits_deferred, "strategy": new_mode,
                         "targets": ";".join(f"{t}:{v:.2f}" for t, v in targets.items())})


# ---------------------------------------------------------------- manual controls

def kill_now(reason: str = "manual kill") -> dict:
    """Turn the kill switch on and, if paper keys exist, cancel orders and close every position."""
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    keys = paper_keys()
    log = _Log(run_id, "paper" if keys else "dry_run", "")
    trip_kill_switch(reason)
    if keys:
        flatten(AlpacaPaper(*keys), log, reason)
    log.add("*", "kill", f"{reason}. kill switch on.")
    return _finish(log, {"status": "killed_manually", "orders": 0})


def status() -> dict:
    keys = paper_keys()
    st = load_state()
    out = {"kill_switch": kill_switch_reason() or "off", "keys": "paper keys found" if keys else "no paper keys",
           "book_capital": CFG["capital_usd"], "strategy": st.get("mode", "not started"),
           "last_rebalance": st.get("last_rebalance", "")}
    if keys:
        c = AlpacaPaper(*keys)
        a = c.account()
        sig = latest_signals()
        if sig is not None and not sig.empty:
            w = timing.check(c, pd.to_datetime(sig["date"]).max(), cutoff_min=float(CFG.get("order_cutoff_min", 15)))
            out["order_window"] = f"{w.status}: {w.reason}"
        out.update({"equity": a.get("equity"), "last_equity": a.get("last_equity"), "cash": a.get("cash"),
                    "positions": [(p["symbol"], p["side"], p["qty"], p["market_value"], p["unrealized_pl"]) for p in c.positions()],
                    "open_orders": [(o["symbol"], o["side"], o.get("qty") or o.get("notional"), o["status"]) for o in c.open_orders()]})
    return out
