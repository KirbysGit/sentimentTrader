"""When paper orders may be sent: the safety gate in front of every Alpaca order.

Why it exists: GitHub starts the 6:17 PM ET nightly anywhere from on time to ~13 h late, usually 6-7 AM ET the next
morning, and the paper step runs near its end. Market day orders sent while the market is closed wait and fill at
the next 9:30 AM open, which is what the backtests and the 5-day labels assume. A slower morning would push the
step past the open: the same orders would then fill mid-session at whatever the price is, or, if the run slipped
past a whole session, trade one day's signals at the wrong session. (Fractional orders can only be "day" orders at
Alpaca, so the broker can't enforce "opening auction only" for us; this gate does.)

The rule, asked of Alpaca's own clock and calendar (so exchange holidays and early closes are handled):

  target session  = the first trading session after the session the signals were built from
  send orders     only if the market is closed now, its next open IS the target session, and that open is more
                  than `order_cutoff_min` minutes away
  late            (market already open, or too close to the open) -> place nothing; the rebalance is retried by
                  the next run, which targets its own next open
  missed          (the target session already happened)            -> place nothing, same retry
  already placed  (an order tagged for the target session exists)  -> place nothing new: a re-run, or a run whose
                  data push failed after it traded, can never send the same orders twice
  can't check     (clock / calendar / order list unreachable)      -> place nothing (fail closed)

Order ids carry the target session (rtsa-YYYYMMDD-SYMBOL...), which is what makes "already placed" checkable from
Alpaca itself, not from our saved state.

The daily loss-limit flatten in paper_trader.py does not wait for this gate: it is an emergency exit.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import pandas as pd

NY_TZ = "America/New_York"
ORDER_TAG = "rtsa"
CROSSED = "the order cutoff before the open passed while this run was sending; the next run retries"
ORDER_SCAN_LIMIT = 500   # Alpaca's page size for the order list; a full page can't prove "none sent" -> fail closed


@dataclass
class Window:
    ok: bool                 # True -> orders may be sent now
    status: str              # open_window | late | missed | already_placed | unchecked | simulated
    reason: str              # plain-language reason, logged with every skipped order
    target: str = ""         # target session, YYYY-MM-DD ("" when unknown)
    minutes_to_open: Optional[float] = None
    sent_ids: list = field(default_factory=list)   # this session's order ids already at Alpaca (exits included)
    bot_orders: list = field(default_factory=list)  # this bot's orders of the last week: {client_order_id, status, filled_qty}
    _budget_min: Optional[float] = field(default=None, repr=False)   # minutes this window stays open after _t0
    _t0: float = field(default_factory=time.monotonic, repr=False)

    def still_open(self) -> bool:
        """Re-checked before every order: still more than the cutoff before the open? Measured on this machine's
        monotonic clock from the moment Alpaca's clock was read, so a slow batch can't cross the cutoff unnoticed."""
        if not self.ok:
            return False
        if self.status == "simulated" or self.minutes_to_open is None or self._budget_min is None:
            return True
        return (time.monotonic() - self._t0) / 60.0 < self._budget_min

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("_t0", None)
        d.pop("_budget_min", None)
        return d


def order_prefix(target: str) -> str:
    """Prefix of every client_order_id meant for the `target` session (YYYY-MM-DD)."""
    return f"{ORDER_TAG}-{target.replace('-', '')}-"


def _ny(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return (t if t.tzinfo else t.tz_localize("UTC")).tz_convert(NY_TZ)


def _sessions(cal: list) -> list[tuple[date, pd.Timestamp]]:
    """Alpaca /v2/calendar rows -> [(session date, its open as a NY timestamp)], sorted."""
    out = []
    for row in cal or []:
        d = pd.Timestamp(row["date"]).date()
        o = str(row.get("open") or "09:30")
        out.append((d, pd.Timestamp(f"{d} {o}").tz_localize(NY_TZ)))
    return sorted(out)


def target_session(signal_day, cal: list) -> Optional[date]:
    """First trading session strictly after the signals' session."""
    sd = pd.Timestamp(signal_day).date()
    for d, _ in _sessions(cal):
        if d > sd:
            return d
    return None


def check(client, signal_day, cutoff_min: float = 15.0, now: Optional[datetime] = None) -> Window:
    """Ask Alpaca whether orders built from `signal_day`'s signals may be sent right now (see module doc). Anything
    unexpected (a failed request, a missing or malformed field) returns "unchecked": no orders, never a crash."""
    t0 = time.monotonic()   # the cutoff budget starts before the first broker call, so their time counts against it
    try:
        w = _check(client, signal_day, cutoff_min, now)
    except Exception as ex:
        return Window(False, "unchecked", f"Alpaca's clock, calendar or order list was unreadable "
                                          f"({type(ex).__name__}); placing nothing rather than guessing")
    w._t0 = t0
    return w


def _check(client, signal_day, cutoff_min: float, now: Optional[datetime]) -> Window:
    sd = pd.Timestamp(signal_day).date()
    clock = client.clock()
    cal = client.calendar(sd.isoformat(), (sd + timedelta(days=14)).isoformat())
    if not isinstance(clock, dict) or not isinstance(clock.get("is_open"), bool) or not clock.get("next_open"):
        raise ValueError("clock payload without is_open / next_open")
    tgt = target_session(sd, cal)
    if tgt is None:
        return Window(False, "unchecked", f"Alpaca's calendar shows no session after {sd}; placing nothing")
    t = tgt.isoformat()
    now_ny = _ny(now or clock.get("timestamp") or datetime.now(timezone.utc))
    next_open = _ny(clock["next_open"])
    retry = "the next run retries the rebalance for its own next open"

    # orders already sent for this session come first: a late re-run of a night that DID trade must say so
    # (and leave the state alone), not mark the rebalance for retry.
    recent = client.orders_since((now_ny - pd.Timedelta(days=7)).tz_convert("UTC").isoformat())
    if not isinstance(recent, list):
        raise ValueError("order list is not a list")
    bot = [{"client_order_id": str(o.get("client_order_id", "")), "status": str(o.get("status", "")),
            "filled_qty": str(o.get("filled_qty") or "0")}
           for o in recent if str(o.get("client_order_id", "")).startswith(ORDER_TAG + "-")]
    mine = [str(o.get("client_order_id", "")) for o in recent
            if str(o.get("client_order_id", "")).startswith(order_prefix(t))]
    # Exit orders (-x) alone don't make the session "placed": a later run may still owe the rebalance. Their ids are
    # passed on so the same exit is never sent twice. Any rebalance order (open / resize / close) does.
    if [c for c in mine if not c.endswith("-x")]:
        return Window(False, "already_placed", f"{len(mine)} order(s) for the {t} session already sent by an earlier "
                                               "run; placing nothing new", t, sent_ids=mine, bot_orders=bot)
    if len(recent) >= ORDER_SCAN_LIMIT:
        return Window(False, "unchecked", f"{len(recent)} orders in the last week fill a whole page, so the list can't "
                                          "prove none was sent for this session; placing nothing", t)

    if clock["is_open"]:
        if now_ny.date() == tgt:
            return Window(False, "late", f"the market is open for the {t} session these signals target; it is "
                                         f"{now_ny:%H:%M} ET, so orders now would fill mid-session, not at the open "
                                         f"the book is measured on; {retry}", t)
        return Window(False, "missed", f"signals from {sd} target the {t} session, which has passed (the market is "
                                       f"open for {now_ny.date()}); {retry}", t)
    if next_open.date() != tgt:
        if next_open.date() > tgt:
            return Window(False, "missed", f"signals from {sd} target the {t} session, but the next open is "
                                           f"{next_open.date()}: that session has passed; {retry}", t)
        return Window(False, "unchecked", f"signals from {sd} target {t}, but the next open is {next_open.date()}, "
                                          "earlier than that (signals dated ahead of the market?); placing nothing", t)
    mins = (next_open - now_ny).total_seconds() / 60.0
    if mins < cutoff_min:
        return Window(False, "late", f"{mins:.0f} min before the {t} open (cutoff {cutoff_min:.0f} min): too close "
                                     f"for a market order to be sure of the open; {retry}", t, round(mins, 1))
    return Window(True, "open_window", f"market closed, next open {t} {next_open:%H:%M} ET in {mins / 60:.1f} h", t,
                  round(mins, 1), sent_ids=mine, bot_orders=bot, _budget_min=mins - cutoff_min)


def unfilled_rebalance_orders(bot_orders: list, session: str) -> list:
    """Rebalance orders (not exits) sent for `session` that the broker later rejected, cancelled or let expire with
    nothing filled: that rebalance didn't happen, even though the run that sent it thought it did."""
    pre = order_prefix(session)
    return [o["client_order_id"] for o in bot_orders
            if o["client_order_id"].startswith(pre) and not o["client_order_id"].endswith("-x")
            and o["status"] in ("rejected", "canceled", "expired") and float(o["filled_qty"] or 0) == 0]


def simulated(signal_day) -> Window:
    """Dry runs / the simulated book: no broker, nothing to protect; target = next weekday."""
    d = pd.Timestamp(signal_day) + pd.offsets.BDay(1)
    return Window(True, "simulated", "simulated book, no orders sent", d.date().isoformat())
