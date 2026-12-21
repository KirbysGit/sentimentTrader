"""The holdings coach: turns the Portfolio heads-ups into plain suggestions, with a plan set before a move happens.

Display only. Nothing here trades, feeds the model or the paper book, or touches the locked holdout. It reads the
'holdings' section holdings.py already built (positions, exposure, heads-ups), daily closes for the names held, and
the Reddit counts the evening already has, then writes `holdings.coach` into the encrypted dashboard summary
(never a public file: the repo and site are public, the holdings are not).

What it gives, per the "preventative, not responsive" standard (Dec 14 2026):
    plan      one row per stock held: three price levels worked out ahead of time, meant to be set once as free
              price alerts at the broker, so a move is met with a decision already made:
                add_below     the stock's 200-day average, a level long-term buyers watch; only while the position
                              is under NAME_TARGET_PCT of the account
                trim_above    the price at which this one name would reach NAME_CAP_PCT of the account
                review_below  recent 3-month high minus REVIEW_MONTHS typical one-month moves. Not a stop: below it
                              the trend has likely changed, so re-check why you own it
    items     one card per thing worth a look (concentration, big move, earnings ahead, crowd talk building, viral
              peak, news burst, a name near a level), each with what it means in dollars, the options and their
              trade-offs, a default, and when doing nothing is the right call
    note      a one-paragraph daily summary
    answers   canned questions ("Should I trim NVDA?") answered from the same numbers: the Coach panel's chat feel

Every rule here is a fixed, explainable threshold. Nothing is learned yet: the trained local agent is a later plan
(docs/LOCAL_AGENT_PLAN.md). Wording is suggestions, not orders.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.i_pipeline import paths

NAME_TARGET_PCT = 15.0     # one stock (direct holding) above this: stop adding to it
NAME_CAP_PCT = 20.0        # one stock above this: the trim line (trim back toward the target)
SECTOR_CAP_PCT = 40.0      # same limit as holdings.CONCENTRATION_PCT
REVIEW_MONTHS = 2.5        # review line: this many typical one-month moves below the 3-month high
NEAR_PCT = 3.0             # "near a level" when the last close is within this % of it
BUILD_X, BUILD_MIN = 2.0, 3.0   # crowd talk building: last 7 days' daily average >= 2x the 30 days before, >= 3/day


# ---- prices ---------------------------------------------------------------------------------------------------

def price_history(tickers: List[str], lookup: bool = False, days: int = 400) -> Dict[str, pd.Series]:
    """Daily closes for the names held, from the nightly price file only (never a live lookup: asking a third
    party about these tickers would leak the holdings). The series is split/dividend-adjusted for the shape and
    rescaled so its last value is the real (unadjusted) close, so levels are prices you can type into a broker
    alert. `lookup` is accepted for symmetry with holdings.py and ignored."""
    global PRICE_ERROR
    PRICE_ERROR = None
    out: Dict[str, pd.Series] = {}
    want = set(tickers)
    if not want or not paths.prices_path.exists():
        return out
    try:
        parts = []
        for ch in pd.read_csv(paths.prices_path, usecols=lambda c: c in ("date", "ticker", "close", "adj_close"), chunksize=500_000):
            parts.append(ch[ch["ticker"].isin(want)])
        p = pd.concat(parts) if parts else pd.DataFrame()
        if p.empty:
            return out
        p["date"] = pd.to_datetime(p["date"], utc=True, errors="coerce").dt.tz_localize(None).dt.normalize()
        p["close"] = pd.to_numeric(p["close"], errors="coerce")
        p["adj"] = pd.to_numeric(p["adj_close"], errors="coerce").fillna(p["close"]) if "adj_close" in p else p["close"]
        p = p.dropna(subset=["date", "close", "adj"]).drop_duplicates(["date", "ticker"], keep="last")
        for t, g in p.groupby("ticker"):
            g = g.sort_values("date")
            g = g[g["date"] >= g["date"].max() - pd.Timedelta(days=days)]
            last_close, last_adj = float(g["close"].iloc[-1]), float(g["adj"].iloc[-1])
            if last_adj > 0:
                out[t] = g.set_index("date")["adj"] * (last_close / last_adj)
    except Exception as ex:   # a broken price file is reported (build log + coach.price_error), never fatal
        PRICE_ERROR = f"{type(ex).__name__}: {str(ex)[:160]}"
        print(f"coach: price file unreadable ({PRICE_ERROR}); plan levels skipped tonight")
    return out


PRICE_ERROR: Optional[str] = None


def levels(s: pd.Series) -> dict:
    """Last close, 200-day average, 3-month high, typical one-month move (%), and the review line."""
    s = s.dropna()
    if len(s) < 60:
        return {}
    last = float(s.iloc[-1])
    vol_d = float(np.log(s).diff().iloc[-126:].std())
    month = vol_d * math.sqrt(21) if vol_d == vol_d else np.nan
    hi3 = float(s.iloc[-63:].max())
    ma200 = float(s.iloc[-200:].mean()) if len(s) >= 200 else np.nan
    review = hi3 * math.exp(-REVIEW_MONTHS * month) if month == month else np.nan
    hi52 = float(s.iloc[-252:].max())
    return {"price": last, "price_date": s.index[-1].date().isoformat() if hasattr(s.index[-1], "date") else None, "ma200": ma200, "high_3m": hi3, "high_52w": hi52, "month_move_%": 100 * month,
            "review_below": review, "off_high_%": 100 * (last / hi52 - 1)}


def trim_price(price: float, value: float, total: float, cap_pct: float) -> float:
    """Price at which a position worth `value` (at `price`) becomes cap_pct of an account worth `total`,
    everything else unchanged. Solves v*k / (O + v*k) = c for k."""
    other, c = total - value, cap_pct / 100
    if value <= 0 or other <= 0 or not (0 < c < 1):
        return np.nan
    return price * (c * other) / (value * (1 - c))


# ---- small formatting helpers (plain words, whole dollars) -----------------------------------------------------

def _usd(x) -> str:
    if x is None or x != x:
        return "–"
    return f"${x:,.0f}" if abs(x) >= 100 else f"${x:,.2f}"


def _pct(x, d=0) -> str:
    return "–" if x is None or x != x else f"{x:.{d}f}%"


def _spct(x, d=1) -> str:
    return "–" if x is None or x != x else f"{x:+.{d}f}%"


def _num(x) -> bool:
    return isinstance(x, (int, float)) and x == x


def _opt(label: str, what: str, upside: str, downside: str, default: bool = False) -> dict:
    return {"label": label, "what": what, "upside": upside, "downside": downside, "default": default}


def _alerts_line(trim, review, over_cap: bool) -> str:
    if review != review or review is None:
        return "No price history here yet, so no plan levels for this one."
    if over_cap:
        return f"It's over your one-name line now. Price alert to set in Fidelity: below {_usd(review)}."
    return f"Price alerts to set in Fidelity: above {_usd(trim)}, below {_usd(review)}."


# ---- the plan per name -----------------------------------------------------------------------------------------

def plan_rows(pos: pd.DataFrame, total: float, hist: Dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for r in pos.itertuples():
        if r.is_fund:
            continue
        lv = levels(hist.get(r.ticker, pd.Series(dtype=float)))
        w = float(r._asdict().get("weight_pct", np.nan))
        row = {"ticker": r.ticker, "value": float(r.value), "weight_%": w, "gain_%": r._asdict().get("gain_pct", np.nan),
               "taxable_%": r._asdict().get("taxable_pct", np.nan), **lv}
        if lv:
            p = lv["price"]
            # One basis: the export's values (same as the sector look-through). This stock is moved to tonight's
            # close from the export's own price, everything else held as exported, so "price >= trim_above" and
            # "weight now >= cap" are the same statement and every card and answer below agrees.
            ep = pd.to_numeric(r._asdict().get("export_price", np.nan), errors="coerce")
            anchor = float(ep) if ep == ep and ep > 0 else p
            k = p / anchor
            v_now = float(r.value) * k
            w_now = 100 * v_now / (total - float(r.value) + v_now) if total > float(r.value) else w
            row.update({"weight_export_%": w, "value": v_now, "weight_%": w_now, "account_now": total - float(r.value) + v_now})
            ta = trim_price(anchor, float(r.value), total, NAME_CAP_PCT)
            row["trim_above"] = ta if w_now < NAME_CAP_PCT else np.nan
            row["add_below"] = lv["ma200"] if w_now < NAME_TARGET_PCT else np.nan
            w = w_now
            st = "in range"
            ta = row["trim_above"]
            if w >= NAME_CAP_PCT:
                st = "at trim line"
            elif ta == ta and p >= ta * (1 - NEAR_PCT / 100):
                st = "near trim line"
            elif lv["review_below"] == lv["review_below"] and p <= lv["review_below"]:
                st = "below review line"
            elif lv["review_below"] == lv["review_below"] and p <= lv["review_below"] * (1 + NEAR_PCT / 100):
                st = "near review line"
            elif row["add_below"] == row["add_below"] and p <= row["add_below"]:
                st = "in add zone"
            row["status"] = st
        else:
            row["status"] = "no price history"
        rows.append(row)
    return pd.DataFrame(rows)


# ---- the cards -------------------------------------------------------------------------------------------------

def _concentration_item(sec: dict, total: float, funds: List[dict], plan: pd.DataFrame) -> dict:
    w, name = float(sec["weight_%"]), sec["sector"]
    val = total * w / 100
    over = val - total * SECTOR_CAP_PCT / 100
    c = SECTOR_CAP_PCT / 100
    # the held fund with the least of THIS sector; new money N into a fund holding a share f of it reaches the
    # limit when (val + f*N) / (total + N) = c, i.e. N = (val - c*total) / (c - f); only funds with f < c can get there
    fund = min((f for f in funds if f["sectors"].get(name, 0.0) < c), key=lambda f: f["sectors"].get(name, 0.0), default=None)
    f_share = fund["sectors"].get(name, 0.0) if fund else 0.0
    new_money = (val - c * total) / (c - f_share)
    big = plan[plan.get("sector", pd.Series(dtype=str)) == name] if "sector" in plan else plan.iloc[0:0]
    biggest = big.sort_values("value", ascending=False).iloc[0] if not big.empty else None
    where = (f"a fund you already hold that has only {100 * f_share:.0f}% in it ({fund['ticker']})" if fund else f"a broad fund with little {name}")
    tax_note = ""
    if biggest is not None and biggest.get("taxable_%", np.nan) == biggest.get("taxable_%", np.nan):
        tf = 100 - float(biggest["taxable_%"])
        if tf >= 50:
            tax_note = (f" Most of your {biggest['ticker']} looks to be in a retirement-type account (going by the account name), where a sale "
                        "usually isn't taxed; check before relying on it.")
        elif biggest.get("gain_%", np.nan) == biggest.get("gain_%", np.nan) and biggest["gain_%"] > 0:
            tax_note = (f" Your {biggest['ticker']} shows a gain and looks to be in a regular account, so a sale may be taxed; "
                        "how much depends on how long each lot was held.")
    practical = new_money <= total          # more than doubling the account just to dilute one sector isn't a plan
    lean = new_money <= 0.5 * total
    opts = [
        _opt("Do nothing", f"Keep the tilt. You're betting more on {name} than the market does.",
             "No selling, no tax, nothing to time.", f"A bad year for {name} hits {_pct(w)} of the account, not {_pct(SECTOR_CAP_PCT)}."),
        _opt("Point new money elsewhere", (f"Put the next {_usd(new_money)} you add into {where}, until {name} is back under {_pct(SECTOR_CAP_PCT)}." if fund else
                                           f"Put new money into {where} until {name} is back under {_pct(SECTOR_CAP_PCT)}: at least {_usd(new_money)}, more if that fund holds some {name}."),
             "Nothing sold, no tax, and you keep your winners.", "Slow: it only works as fast as you add money.", default=lean),
        _opt("Trim a little at a time", f"Sell about {_usd(over / 4)} of {name} a quarter for a year ({_usd(over)} in all), biggest position first, and put the money into something outside {name} (it only counts if it leaves the sector).",
             "Gets you there in a year, and spreading it out means you don't have to pick the top.", "Taxable if sold outside an IRA; if the sector keeps climbing you'll have sold some of it." + tax_note,
             default=not lean),
        _opt("Rebalance once a year", f"Pick one date (say your birthday) and bring every sector back under {_pct(SECTOR_CAP_PCT)} then.",
             "A rule instead of a feeling; works the same in up and down years.", "Lets the tilt grow for up to a year in between."),
    ]
    if not practical:
        opts = [o for o in opts if o["label"] != "Point new money elsewhere"]
        opts[1]["default"] = True    # trim a little at a time
    dflt = next(o for o in opts if o["default"])
    return {"id": f"conc:{name}", "kind": "concentration", "ticker": "ACCOUNT", "tone": "warn", "priority": 1,
            "title": f"{name} is {_pct(w)} of your money",
            "means": f"{_usd(val)} of your {_usd(total)} is in {name}, counting what your funds hold. That's {_usd(over)} above the {_pct(SECTOR_CAP_PCT)} line. "
                     f"It's not wrong in itself, but one bad stretch for {name} would move most of your account at once.",
            "options": opts, "default": dflt["label"], "default_why": dflt["what"],
            "nothing_ok": "Doing nothing is fine if you're comfortable with a big tilt toward this sector for years and won't need this money soon.",
            "plan": f"Rule to set now: no new money into {name} until it's under {_pct(SECTOR_CAP_PCT)}."}


def _move_item(p: dict, move: float, viral: bool, n_news: int) -> dict:
    t, up = p["ticker"], move > 0
    w, price = p.get("weight_%", np.nan), p.get("price", np.nan)
    review, trim = p.get("review_below", np.nan), p.get("trim_above", np.nan)
    over_cap = w == w and w >= NAME_CAP_PCT
    if up:
        trim_amt = p["value"] - p["value"] * (NAME_TARGET_PCT / w) if over_cap else np.nan
        opts = [
            _opt("Do nothing", "Let it run; your plan levels already cover a turn.", "No tax, no timing.", "Gives back some of the jump if it reverses, which often happens after a fast week."),
            _opt("Trim back to target", f"Sell about {_usd(trim_amt)} to bring {t} back to {_pct(NAME_TARGET_PCT)}." if over_cap else f"Only if it crosses {_usd(trim)}, where it would be {_pct(NAME_CAP_PCT)} of the account.",
                 "Banks part of the gain; keeps one name from running the account.", "Taxable outside an IRA; you own less if it keeps going.", default=over_cap),
            _opt("Move the review line up", f"Raise your price alert to the new review line, {_usd(review)}.",
                 "Protects the jump without selling anything now.", "An alert, not an order: you still decide when it fires.", default=not over_cap),
        ]
        means = (f"{t} beat SPY by {move:.1f} points in 5 days, about {_usd(p['value'] * move / 100)} more than the same money in SPY. "
                 f"It's {_usd(p['value'])}, {_pct(w, 1)} of your account. "
                 + ("That's above your one-name line, so this is the moment the plan was for." if over_cap else "It's still under your one-name line, so nothing has to happen."))
        if viral:
            means += " Its Reddit posts are in the day's top 10%; in this project's research that marked short-term tops."
        nothing = "Doing nothing is right while it's under your trim line: chasing or dumping after one fast week is the reactive move."
    else:
        known = review == review and price == price
        below = known and price <= review
        opts = [
            _opt("Do nothing", "Hold; it's a move, not a verdict.", "Doesn't lock in the drop, and you keep the rebound if it comes back.", "If something real changed, waiting can cost more."),
            _opt("Re-check why you own it", f"{n_news} headlines in 3 days. Read two, and ask: is the reason I bought still true?" if n_news else "Ask: is the reason I bought still true? Nothing big in the news feed.",
                 "Separates noise from a broken story.", "Takes 15 minutes.", default=below),
            _opt("Add on the dip", (f"Only if it's in your add zone (under {_usd(p.get('add_below'))}) and under {_pct(NAME_TARGET_PCT)} of the account." if _num(p.get("add_below"))
                                    else f"Not now: it's already {_pct(w, 1)} of the account." if w == w and w >= NAME_TARGET_PCT
                                    else "No add level yet (it needs 200 days of prices here); only with money you'd add anyway."),
                 "Buys more of something you believe in, cheaper.", "Doubles down if the story did change."),
        ]
        if not below:
            opts[0]["default"] = True
        means = (f"{t} trailed SPY by {abs(move):.1f} points in 5 days. It's {_pct(w, 1)} of your account, so it did about {_usd(p['value'] * abs(move) / 100)} worse than the same money in SPY (that's against SPY, not necessarily a loss). "
                 + ("There's no review line for it yet (not enough price history here), so judge it on why you own it." if not known else
                    f"It's below its review line ({_usd(review)}): a bigger drop than its normal swings explain." if below else
                    f"It's still above its review line ({_usd(review)}), so this is inside its normal swings."))
        nothing = ("Doing nothing is right while it's above the review line and the reason you bought it still holds." if known
                   else "Doing nothing is right while the reason you bought it still holds.")
    dflt = next(o for o in opts if o["default"])
    return {"id": f"move:{t}", "kind": "big_move", "ticker": t, "tone": "warn", "priority": 2,
            "title": f"{t} {'jumped' if up else 'dropped'} {abs(move):.0f}% against SPY this week",
            "means": means, "options": opts, "default": dflt["label"], "default_why": dflt["what"], "nothing_ok": nothing,
            "plan": _alerts_line(trim, review, over_cap)}


def _earnings_item(p: dict, when: str, iv: Optional[float]) -> dict:
    t, w = p["ticker"], p.get("weight_%", np.nan)
    over = w == w and w >= NAME_CAP_PCT
    swing = f" Options price about {iv * math.sqrt(30 / 365) * 100:.0f}% of movement over the next month." if iv and iv == iv else ""
    opts = [
        _opt("Hold through it", "Keep the position as is.", "Earnings surprises cut both ways; long-term holders usually ride them.", f"A one-day gap of 10% on {_pct(w, 1)} of your account is {_usd(p['value'] * 0.10)}.", default=not over),
        _opt("Trim before", f"Sell down to {_pct(NAME_TARGET_PCT)} before the report." if over else "Only if it's more than you can stomach seeing move 10% overnight.",
             "Smaller hit if the report disappoints.", "Taxable outside an IRA; smaller gain if it beats.", default=over),
    ]
    dflt = next(o for o in opts if o["default"])
    return {"id": f"earn:{t}", "kind": "earnings_soon", "ticker": t, "tone": "info", "priority": 3,
            "title": f"{t} reports {when}",
            "means": f"{t} is {_pct(w, 1)} of your account. Stocks often move more on earnings day than in a normal week.{swing}",
            "options": opts, "default": dflt["label"], "default_why": dflt["what"],
            "nothing_ok": "Doing nothing is the usual right answer for a position under your one-name line.",
            "plan": "Decide before the report, not the morning after."}


def _crowd_item(p: dict, kind: str, detail: str) -> dict:
    t = p["ticker"]
    titles = {"crowd_building": f"Talk about {t} is building", "reddit_spike": f"Reddit is suddenly loud about {t}",
              "viral_peak": f"{t} has a viral Reddit post", "news_burst": f"{t} is all over the news"}
    opts = [
        _opt("Do nothing yet", "Watch it; talk isn't a price move.", "Most crowd spikes fade without changing a long-term holding.", "If it's a top forming, waiting gives some back.", default=True),
        _opt("Set the trim alert now", (f"Put a price alert at {_usd(p.get('trim_above'))} so a crowd-driven run meets a plan." if _num(p.get("trim_above"))
                                        else f"It's already over your {_pct(NAME_CAP_PCT)} line: a crowd-driven run is a good moment to trim back toward {_pct(NAME_TARGET_PCT)}." if (p.get("weight_%") or 0) >= NAME_CAP_PCT
                                        else "No price history here yet, so there's no trim level to set; watch it instead."),
             "Preventative: the decision is made before the move.", "None, it's only an alert."),
    ]
    early = kind == "crowd_building"
    return {"id": f"{kind}:{t}", "kind": kind, "ticker": t, "tone": "info", "priority": 4,
            "title": titles.get(kind, f"{t}: {kind}"),
            "means": (detail.rstrip(".") or "Unusual attention") + (". This is the early sign the project looks for: talk rising before any news." if early else ".")
                     + f" It's {_usd(p.get('value'))}, {_pct(p.get('weight_%'), 1)} of your account.",
            "options": opts, "default": opts[0]["label"], "default_why": opts[0]["what"],
            "nothing_ok": "Doing nothing is right unless it's also near your trim line.",
            "plan": _alerts_line(p.get("trim_above"), p.get("review_below"), (p.get("weight_%") or 0) >= NAME_CAP_PCT)}


def _level_item(p: dict) -> Optional[dict]:
    t, st = p["ticker"], p.get("status")
    # "in add zone" stays in the plan table only: a stock at its long-term average isn't something to act on today
    if st not in ("near trim line", "at trim line", "below review line", "near review line"):
        return None
    price, w = p.get("price"), p.get("weight_%")
    if st in ("near trim line", "at trim line"):
        amt = p["value"] - p["value"] * NAME_TARGET_PCT / w if w and w > NAME_TARGET_PCT else 0
        title = f"{t} is {'at' if st == 'at trim line' else 'close to'} your trim line"
        means = f"At {_usd(price)}, {t} is {_pct(w, 1)} of your account (line: {_pct(NAME_CAP_PCT)}). Trimming back to {_pct(NAME_TARGET_PCT)} would mean selling about {_usd(amt)}."
        opts = [_opt("Trim to target", f"Sell about {_usd(amt)}.", "Locks in part of a winner, keeps one name from running the account.", "Taxable outside an IRA.", default=st == "at trim line"),
                _opt("Do nothing", "Hold and keep the alert.", "No tax now.", "One name keeps growing as a share of everything.", default=st != "at trim line")]
    else:
        title = f"{t} is {'below' if st == 'below review line' else 'near'} its review line"
        means = (f"At {_usd(price)} it's {p.get('off_high_%', 0):.0f}% off its 52-week high; review line {_usd(p.get('review_below'))}. "
                 f"That's a bigger drop than its usual swings. It's {_usd(p['value'])}, {_pct(w, 1)} of your account.")
        opts = [_opt("Re-check why you own it", "Is the reason you bought still true? If yes, hold; if no, sell on your own schedule.", "A decision on purpose, not in a panic.", "15 minutes of reading.", default=st == "below review line"),
                _opt("Do nothing", "Hold.", "Avoids selling at a low.", "If the story broke, it can keep falling.", default=st != "below review line")]
    dflt = next(o for o in opts if o["default"])
    return {"id": f"level:{t}", "kind": "level", "ticker": t, "tone": "warn" if st in ("at trim line", "below review line") else "info",
            "priority": 2 if st in ("at trim line", "below review line") else 4, "title": title, "means": means, "options": opts,
            "default": dflt["label"], "default_why": dflt["what"],
            "nothing_ok": ("Doing nothing is fine if you'd be comfortable with one stock this big for years; the line is your rule, not a law."
                           if st in ("near trim line", "at trim line") else
                           "Doing nothing is right if the reason you bought it still holds; drops this size happen to good companies too."),
            "plan": _alerts_line(p.get("trim_above"), p.get("review_below"), (w or 0) >= NAME_CAP_PCT)}


def crowd_building(reddit: Optional[pd.DataFrame], held: List[str]) -> Dict[str, str]:
    """Held names whose Reddit talk has been rising for a week, before any one-day spike: last 7 days' daily
    average >= BUILD_X times the 30 days before it, and at least BUILD_MIN a day."""
    if reddit is None or reddit.empty:
        return {}
    reddit = reddit.assign(date=pd.to_datetime(reddit["date"], errors="coerce").dt.normalize()).dropna(subset=["date"])
    if reddit.empty:
        return {}
    last = reddit["date"].max()
    r = reddit[reddit["ticker"].isin(held) & (reddit["date"] > last - pd.Timedelta(days=38))]
    out = {}
    for t, g in r.groupby("ticker"):
        d = g.groupby("date")["mention_count"].sum().reindex(pd.date_range(last - pd.Timedelta(days=36), last), fill_value=0)
        recent, before = d.iloc[-7:].mean(), d.iloc[:-7].mean()
        if recent >= BUILD_MIN and recent >= BUILD_X * max(before, 0.5):
            out[t] = f"{recent:.1f} Reddit mentions a day this week vs {before:.1f} the month before"
    return out


def _iv(tickers: List[str]) -> Dict[str, float]:
    try:
        out: Dict[str, float] = {}
        for f in sorted(paths.options_dir.glob("options_*.csv"))[-5:][::-1]:   # newest first, last 5 snapshots
            o = pd.read_csv(f, usecols=lambda c: c in ("ticker", "iv_30d"))
            o = o[o["ticker"].isin(set(tickers) - set(out))]
            for t, v in zip(o["ticker"], pd.to_numeric(o["iv_30d"], errors="coerce")):
                if v == v and v > 0:
                    out[t] = float(v)
        return out
    except Exception:
        return {}


# ---- answers for the chips -------------------------------------------------------------------------------------

def answers(plan: pd.DataFrame, total: float, conc: List[dict], items: List[dict]) -> List[dict]:
    out = []
    for p in plan.sort_values("value", ascending=False).head(6).to_dict("records"):
        t, w = p["ticker"], p.get("weight_%", np.nan)
        px = p.get("price")
        if not isinstance(px, (int, float)) or px != px:   # no usable price history for this name: no levels to talk about
            continue
        over = w >= NAME_CAP_PCT
        trim_amt = p["value"] - p["value"] * NAME_TARGET_PCT / w if w > NAME_TARGET_PCT else 0
        out.append({"q": f"Should I trim {t}?", "ticker": t,
                    "a": (f"By your plan, yes: it's {_pct(w, 1)} of the account, over the {_pct(NAME_CAP_PCT)} line. Selling about {_usd(trim_amt)} brings it to {_pct(NAME_TARGET_PCT)}. "
                          "Spreading that over a few months means you don't have to call the top." if over else
                          f"Not by your plan. It's {_pct(w, 1)} of the account; the trim line is {_usd(p.get('trim_above'))}, where it would be {_pct(NAME_CAP_PCT)}. "
                          "Set a price alert there and let it come to you.")})
        drop = p["value"] * 0.2
        below = p.get("review_below") == p.get("review_below") and p["price"] * 0.8 <= p["review_below"]
        out.append({"q": f"What if {t} drops 20%?", "ticker": t,
                    "a": f"You'd lose about {_usd(drop)}, {100 * drop / (p.get('account_now') or total):.1f}% of the whole account. It would land at {_usd(p['price'] * 0.8)}, "
                         + ("under its review line: time to re-check why you own it, not an automatic sell." if below else
                            f"still above its review line ({_usd(p.get('review_below'))}): inside what it normally does. The plan would be to hold.")})
        if _num(p.get("add_below")):
            out.append({"q": f"Should I buy more {t}?", "ticker": t,
                        "a": f"Your plan says add below {_usd(p['add_below'])} (its 200-day average). It's at {_usd(p['price'])}, "
                             + ("so new money here is reasonable." if p["price"] <= p["add_below"] else "so waiting for a pullback is the plan; buying now is chasing a little.")})
        elif w >= NAME_TARGET_PCT:
            out.append({"q": f"Should I buy more {t}?", "ticker": t,
                        "a": f"Not by your plan: it's already {_pct(w, 1)} of the account, over the {_pct(NAME_TARGET_PCT)} target for one name."})
        else:
            out.append({"q": f"Should I buy more {t}?", "ticker": t,
                        "a": f"It's {_pct(w, 1)} of the account, under the {_pct(NAME_TARGET_PCT)} target, but there's no add level yet "
                             "(it needs 200 days of prices here). New money you'd add anyway is fine; no rush."})
    if conc:
        c = conc[0]
        out.append({"q": "Am I too concentrated?", "ticker": "ACCOUNT", "a": c["means"] + f" Suggested: {c['default'].lower()}. {c['default_why']}"})
    else:
        out.append({"q": "Am I too concentrated?", "ticker": "ACCOUNT", "a": f"No sector is over {_pct(SECTOR_CAP_PCT)} of the account once your funds are looked through. Nothing to rebalance."})
    out.append({"q": "Do I need to do anything today?", "ticker": "ACCOUNT",
                "a": ("No. " if not any(i["tone"] == "warn" for i in items) else "One or two things are worth a look; none of them are urgent. ")
                     + "The plan levels are there so a move meets a decision already made. Setting them as Fidelity price alerts takes five minutes and is the most useful thing to do this week."})
    return out


# ---- the section -----------------------------------------------------------------------------------------------

def build(hsec: dict, reddit: Optional[pd.DataFrame] = None, lookup: bool = False, lookthrough: Optional[dict] = None) -> dict:
    """holdings section (holdings.build_section) -> coach dict for the summary."""
    pos = pd.DataFrame(hsec.get("positions") or [])
    if pos.empty:
        return {}
    total = float(hsec.get("total_value") or pos["value"].sum())
    pos = pos.rename(columns={"weight_%": "weight_pct", "gain_%": "gain_pct", "taxable_%": "taxable_pct"})
    stocks = list(pos.loc[~pos["is_fund"].astype(bool), "ticker"])
    hist = price_history(stocks, lookup=lookup)
    # one valuation basis: values and weights are the Fidelity export's (same as the sector look-through);
    # tonight's close is only compared with price levels. A quote more than 5 days older than the newest is dropped.
    newest = max((x.index.max() for x in hist.values() if len(x)), default=None)
    hist = {t: x for t, x in hist.items() if len(x) and newest is not None and x.index.max() >= newest - pd.Timedelta(days=5)}
    plan = plan_rows(pos, total, hist)
    if not plan.empty:
        plan["sector"] = plan["ticker"].map(dict(zip(pos["ticker"], pos.get("sector", pd.Series(dtype=str)))))
    by_t = {r["ticker"]: r for r in plan.to_dict("records")} if not plan.empty else {}
    alerts = hsec.get("alerts") or []
    viral = {a["ticker"] for a in alerts if a.get("kind") == "viral_peak"}
    news = {}
    for a in alerts:
        first = (str(a.get("detail") or "").split() or [""])[0]
        if a.get("kind") == "news_burst" and first.isdigit():
            news[a["ticker"]] = int(first)
    funds = []
    for t in pos.loc[pos["is_fund"].astype(bool), "ticker"]:
        sw = ((lookthrough or {}).get(t) or {}).get("sectors") or {}
        if sw:
            tot_w = sum(sw.values()) or 1.0
            eq = ((lookthrough or {}).get(t) or {}).get("equity")
            eq = 1.0 if eq is None else min(max(float(eq), 0.0), 1.0)
            funds.append({"ticker": t, "sectors": {k: eq * v / tot_w for k, v in sw.items()}})

    items: List[dict] = []
    conc = []
    for s in hsec.get("by_sector") or []:
        if s.get("weight_%", 0) >= SECTOR_CAP_PCT and s.get("sector") not in ("Funds", "Other funds (gold, bitcoin, ...)", "Bonds and cash (inside funds)"):
            # sector shares come from the export's values (funds looked through), so the dollars use the export's total
            conc.append(_concentration_item(s, total, funds, plan))
    items += conc
    done = set()
    for a in alerts:
        t, k = a.get("ticker"), a.get("kind")
        p = by_t.get(t)
        if p is None or (t, k) in done:
            continue
        done.add((t, k))
        if k == "big_move":
            try:
                mv = float(str(a["detail"]).split("%")[0])
            except ValueError:
                continue
            items.append(_move_item(p, mv, t in viral, news.get(t, 0)))
        elif k == "earnings_soon":
            when = str(a.get("detail", "")).replace("reports ", "")
            items.append(_earnings_item(p, when, _iv([t]).get(t)))
        elif k in ("reddit_spike", "viral_peak", "news_burst"):
            items.append(_crowd_item(p, k, a.get("detail", "")))
    for t, why in crowd_building(reddit, list(by_t)).items():
        # a name that's already loud tonight isn't "building": the spike / viral card covers it
        if not any(a.get("ticker") == t and a.get("kind") in ("reddit_spike", "viral_peak") for a in alerts):
            items.append(_crowd_item(by_t[t], "crowd_building", why))
    for p in by_t.values():   # a level card shows even next to a big-move card: a trim or review line is its own decision
        it = _level_item(p)
        if it:
            items.append(it)
    items.sort(key=lambda i: (i["priority"], i["ticker"]))

    n_warn = sum(i["tone"] == "warn" for i in items)
    priced = [t for t, r in by_t.items() if isinstance(r.get("price"), float) and r["price"] == r["price"]]
    calm = [t for t in priced if not any(i["ticker"] == t for i in items)]
    unpriced = sorted(set(by_t) - set(priced))
    gap = f" No price history here for {', '.join(unpriced)}, so no plan levels for {'it' if len(unpriced) == 1 else 'them'}." if unpriced else ""
    if not items:
        note = (f"Nothing needs a decision today. {'All ' + str(len(calm)) + ' of your priced stocks are' if unpriced else 'All ' + str(len(calm)) + ' of your stocks are'} inside their plan levels: doing nothing is the plan." + gap)
    else:
        first = items[0]
        note = (f"{len(items)} thing{'s' if len(items) != 1 else ''} worth a look, {n_warn} worth a decision. "
                f"Start with: {first['title'].rstrip('.')}. Suggested: {first['default'].lower()}. "
                + (f"For the other {len(calm)} stocks, doing nothing is the plan." if calm else "") + gap)
    # one plain instruction per card ("do"), and the single most useful thing for today: the cards already pick a
    # default, this says it as a sentence you can act on, with the account weight for scale
    for it in items:
        pr = by_t.get(it["ticker"]) or {}
        size = f"{_pct(pr.get('weight_%'), 1)} of your account. " if _num(pr.get("weight_%")) else ""
        it["do"] = size + f"Do: {it['default'].lower()}. {it['default_why']}"
    warn = [i for i in items if i["tone"] == "warn"]
    today = (f"{warn[0]['title']}: {warn[0]['default'].lower()}. {warn[0]['default_why']}" if warn else
             "No action needed today. Your plan levels cover the next move; if you haven't yet, set them as Fidelity price alerts.")
    from .export import _rows
    cols = ["ticker", "sector", "price", "value", "weight_%", "weight_export_%", "account_now", "gain_%", "add_below", "trim_above", "review_below",
            "ma200", "high_52w", "off_high_%", "month_move_%", "status"]
    return {"note": note, "today": today, "items": items, "plan": _rows(plan.sort_values("value", ascending=False), cols) if not plan.empty else [],
            "answers": answers(plan, total, conc, items) if not plan.empty else [],
            "no_prices": unpriced, "weights_as_of": "export", "price_error": PRICE_ERROR,
            "rules": {"name_target_%": NAME_TARGET_PCT, "name_cap_%": NAME_CAP_PCT, "sector_cap_%": SECTOR_CAP_PCT,
                      "review_months": REVIEW_MONTHS}}
