"""Company financials from SEC filings (free, no key), as they were known on each day.

Source: data.sec.gov "company facts", one file per company with every number it tagged in a 10-K / 10-Q.

Three rules keep the past honest:
  * FIRST FILED: a number is the one first published for that period. Later corrections are ignored.
  * NEXT DAY: a filing dated D is used from the first trading day after D.
  * STALE: nothing is used once the newest balance sheet or income period is more than MAX_AGE_DAYS old.

Measures (docs/VERSION2_PREREG.md): gross profit / assets, asset growth, share count growth (Business quality);
book / market value and trailing earnings / market value (Value). Trailing = last four quarters.

Shares: a filing's share count is on that day's split basis while Yahoo's `close` is on today's, so both sides are
moved with the split history. A stock whose split history couldn't be fetched gets no share-based measure (missing,
never a guess).

Not wired into the nightly run, and not an input of version 1.
"""
from __future__ import annotations

import json
import time
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from src.i_pipeline import paths
from src.i_pipeline.alt.http import Polite

FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
FILINGS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
FRAME_URL = "https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/USD/CY{y}Q{q}I.json"
SPLITS_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{t}"
data_dir = paths.data_dir / "version2" / "financials"
FORMS = {"10-K", "10-Q", "10-KT", "10-QT", "20-F", "40-F"}   # amendments (/A) are corrections: left out
MAX_AGE_DAYS = 200           # a 10-K can come ~150 days after the last 10-Q's quarter end; older than this is stale
HANDOVER_DAYS = 180          # two companies may share a ticker this long when one takes it over from the other
MIN_ASSETS_FOR_RATIO = 1e6
MAX_BOOK_TO_MARKET = 10.0    # above this the share count is on another class's basis (e.g. Berkshire A vs B)
MAX_SHARE_CHANGE = 5.0       # a year's change beyond this many times (splits removed) is a typing slip in a filing, most
MAX_ASSET_CHANGE = 10.0      # often thousands entered as single shares. Which year is wrong is unknown: left missing

# measure -> tags, best first. Companies switch tags over the years, so the tag with the newest period wins.
TAGS: Dict[str, List[str]] = {
    "gross_profit": ["GrossProfit"],
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet"],
    "cost": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    # after preferred dividends second; ProfitLoss last, because it includes what belongs to outside owners
    "net_income": ["NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"],
    "assets": ["Assets"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    # weighted average first: it covers every share class, while the cover-page count is missing for those companies
    "shares": ["WeightedAverageNumberOfSharesOutstandingBasic", "EntityCommonStockSharesOutstanding",
               "CommonStockSharesOutstanding"],
}
WANTED = {t for ts in TAGS.values() for t in ts}
FACT_COLS = ["cik", "tag", "start", "end", "val", "filed"]
MEASURES = ["gross_profit_assets", "asset_growth", "share_growth", "book_to_market", "earnings_to_market"]


# ---------- collect ----------

def parse_company_facts(doc: dict, cik: int, accn: Optional[str] = None) -> pd.DataFrame:
    """The tags we use, one row per (tag, period), first filed value only. `accn`: only what that filing reported."""
    rows = []
    for tax in ("us-gaap", "dei"):
        for tag, body in (doc.get("facts", {}).get(tax, {}) or {}).items():
            if tag not in WANTED:
                continue
            for unit, items in body.get("units", {}).items():
                if unit not in ("USD", "shares"):
                    continue
                rows += [(cik, tag, i.get("start"), i["end"], i["val"], i["filed"]) for i in items
                         if i.get("form") in FORMS and i.get("val") is not None and accn in (None, i.get("accn"))]
    d = pd.DataFrame(rows, columns=FACT_COLS)
    for c in ("start", "end", "filed"):
        d[c] = pd.to_datetime(d[c], errors="coerce")
    d["val"] = pd.to_numeric(d["val"], errors="coerce").astype(float)
    d = d.dropna(subset=["end", "filed", "val"]).sort_values("filed", kind="stable")
    return d.drop_duplicates(["tag", "start", "end"], keep="first").reset_index(drop=True)


def fetch_facts(ciks: Iterable[int], max_age_days: float = 7, budget_min: float = 30.0, http: Optional[Polite] = None,
                verbose: bool = True) -> str:
    """Download each company's facts, skipping recent copies. Resumable: stops at the time budget."""
    cdir = data_dir / "facts"
    cdir.mkdir(parents=True, exist_ok=True)
    http = http or Polite(min_gap=0.125)   # 8 a second, under SEC's 10
    t0, got, skipped, none, failed = time.time(), 0, 0, 0, 0
    ciks = sorted({int(c) for c in ciks})
    for n, cik in enumerate(ciks):
        f = cdir / f"{cik}.csv.gz"
        if f.exists() and time.time() - f.stat().st_mtime < max_age_days * 86400:
            skipped += 1
            continue
        if time.time() - t0 > budget_min * 60:
            return f"stopped at the time budget: {got} fetched, {len(ciks) - n} left"
        r = http.get(FACTS_URL.format(cik=cik))
        if r.status_code == 403:   # SEC's block page: stop, don't hammer it
            raise RuntimeError("sec.gov refused the connection (set RTSA_SEC_USER_AGENT, or wait)")
        if r.status_code == 404:   # no tagged filings
            none += 1
            continue
        if r.status_code != 200:
            failed += 1
            continue
        parse_company_facts(json.loads(r.content), cik).to_csv(f, index=False)
        got += 1
    msg = f"{got} fetched, {skipped} recent, {none} without tagged filings, {failed} failed"
    if verbose:
        print(f"  financials: {msg}")
    return msg


def load_facts(ciks: Optional[Iterable[int]] = None) -> pd.DataFrame:
    keep = None if ciks is None else {int(c) for c in ciks}
    files = [f for d in ("facts", "misfiled") for f in sorted((data_dir / d).glob("*.csv.gz"))
             if keep is None or int(f.name.split(".")[0]) in keep]
    if not files:
        return pd.DataFrame(columns=FACT_COLS)
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for c in ("start", "end", "filed"):
        d[c] = pd.to_datetime(d[c])   # after joining: a company with no rows would turn the dates back into text
    d = d.sort_values(["cik", "filed"], kind="stable")
    return d.drop_duplicates(["cik", "tag", "start", "end"], keep="first").reset_index(drop=True)


# ---------- reports the feed put under another company ----------
# A utility or property company often files one report together with its subsidiaries. Since mid-2026 SEC's feed lists
# many of those reports under a subsidiary's number, with the parent's figures in them, and the parent's own file stops.

def missing_reports(filings_doc: dict, have_filed: Iterable, since: pd.Timestamp) -> pd.DataFrame:
    """(accn, end, filed) of the company's 10-K / 10-Q filings since `since` that its facts have nothing from."""
    r = filings_doc["filings"]["recent"]
    d = pd.DataFrame({"accn": r["accessionNumber"], "form": r["form"], "end": pd.to_datetime(r["reportDate"], errors="coerce"),
                      "filed": pd.to_datetime(r["filingDate"], errors="coerce")})
    d = d[d["form"].isin(FORMS) & (d["filed"] >= since) & d["end"].notna() & ~d["filed"].isin(pd.DatetimeIndex(have_filed))]
    return d[["accn", "end", "filed"]].reset_index(drop=True)


def same_company(new: pd.DataFrame, known: pd.DataFrame) -> bool:
    """A report repeats last year's figures: they must be the ones this company published itself."""
    m = new.merge(known, on=["tag", "start", "end"], suffixes=("", "_known"))
    m = m[~m["tag"].str.contains("Shares")]                              # splits restate these
    if "Assets" not in set(m["tag"]) or len(m) < 3:
        return False
    return bool(((m["val"] - m["val_known"]).abs() <= 0.005 * m["val_known"].abs()).mean() >= 0.8)


def fetch_misfiled(ciks: Iterable[int], since_days: int = 400, budget_min: float = 15.0, http: Optional[Polite] = None,
                   today: Optional[pd.Timestamp] = None) -> Dict[str, list]:
    """Find reports missing from a company's own facts under the other numbers in SEC's feed, and keep them apart in
    `misfiled/` (facts/ is rewritten at each download). Returns {"found": [...], "not_found": [...], "rejected": [...],
    "skipped": [...]} of (cik, accn); run it after fetch_facts."""
    http = http or Polite(min_gap=0.125)
    mdir = data_dir / "misfiled"
    mdir.mkdir(parents=True, exist_ok=True)
    since = (today or pd.Timestamp.now().normalize()) - pd.Timedelta(days=since_days)
    t0, out = time.time(), {"found": [], "not_found": [], "rejected": [], "skipped": []}
    frames: Dict[tuple, Dict[str, int]] = {}

    def get(url):
        r = http.get(url)
        if r.status_code == 403:
            raise RuntimeError("sec.gov refused the connection (set RTSA_SEC_USER_AGENT, or wait)")
        return json.loads(r.content) if r.status_code == 200 else None

    def holder(accn, end):
        """Whose number the feed lists this filing under."""
        q = (end - pd.Timedelta(days=15)).to_period("Q")                  # a quarter can end a few days into the next
        for period in (q, q - 1):                                         # quarters that end mid-season land in either
            for tag in ("Assets", "StockholdersEquity"):
                key = (tag, period.year, period.quarter)
                if key not in frames:
                    doc = get(FRAME_URL.format(tag=tag, y=period.year, q=period.quarter)) or {"data": []}
                    frames[key] = {x["accn"]: int(x["cik"]) for x in doc["data"]}
                if accn in frames[key]:
                    return frames[key][accn]
        return None

    for cik in sorted({int(c) for c in ciks}):
        known = load_facts([cik])
        if known.empty:
            continue
        if time.time() - t0 > budget_min * 60:
            out["skipped"].append((cik, None))
            continue
        filings = get(FILINGS_URL.format(cik=cik))
        if filings is None:
            out["skipped"].append((cik, None))
            continue
        for m in missing_reports(filings, known["filed"].unique(), since).sort_values("filed").itertuples():
            other = holder(m.accn, m.end)
            if other is None or other == cik:
                out["not_found"].append((cik, m.accn))
                continue
            doc = get(FACTS_URL.format(cik=other))
            new = parse_company_facts(doc, cik, accn=m.accn) if doc else pd.DataFrame(columns=FACT_COLS)
            if not same_company(new, known):
                out["rejected"].append((cik, m.accn))
                continue
            known = pd.concat([known, new], ignore_index=True)
            f = mdir / f"{cik}.csv.gz"
            if f.exists():
                new = pd.concat([pd.read_csv(f, parse_dates=["start", "end", "filed"]), new], ignore_index=True)
            new.to_csv(f, index=False)
            out["found"].append((cik, m.accn))
    return out


def parse_splits(doc: dict) -> List[tuple]:
    """[(ex-date, ratio)] from Yahoo's chart answer; ratio 4.0 = four new shares for one old."""
    res = (doc.get("chart", {}).get("result") or [None])[0]
    if res is None:
        raise ValueError("no chart in the answer")
    ev = (res.get("events") or {}).get("splits") or {}
    return sorted((pd.Timestamp(int(s["date"]), unit="s").normalize(), float(s["numerator"]) / float(s["denominator"]))
                  for s in ev.values() if float(s.get("denominator") or 0) > 0 and float(s.get("numerator") or 0) > 0)


def fetch_splits(tickers: Iterable[str], start: str = "2015-01-01", http: Optional[Polite] = None) -> pd.DataFrame:
    """Split history. Every ticker that answered has a row (ratio 1 on `start` when it never split), so a ticker
    without rows means "unknown", not "no splits"."""
    http = http or Polite(min_gap=0.3, headers={"User-Agent": "Mozilla/5.0"}, retries=2)
    rows = []
    for t in sorted(set(tickers)):
        try:
            r = http.get(SPLITS_URL.format(t=t), params={"period1": int(pd.Timestamp(start).timestamp()), "interval": "3mo",
                                                         "period2": int(time.time()), "events": "split"})
            if r.status_code != 200:
                continue
            sp = parse_splits(r.json())
        except Exception:
            continue
        rows += [(t, pd.Timestamp(start), 1.0)] + [(t, d, x) for d, x in sp]
    out = pd.DataFrame(rows, columns=["ticker", "date", "ratio"])
    if len(out):
        data_dir.mkdir(parents=True, exist_ok=True)
        out.to_csv(data_dir / "splits.csv", index=False)
    return out


def splits_from_bars(raw: pd.DataFrame, adjusted: pd.DataFrame, start="2015-01-01", min_step: float = 0.03) -> pd.DataFrame:
    """Split history read off two versions of the same prices: as traded, and split-adjusted. Their ratio only moves
    on a split day. Same layout as fetch_splits; steps under `min_step` are rounding of the prices."""
    d = raw.merge(adjusted, on=["ticker", "date"], suffixes=("_raw", "_adj"))
    d = d[(d["close_raw"] > 0) & (d["close_adj"] > 0)].assign(date=lambda x: pd.to_datetime(x["date"])).sort_values("date")
    rows = []
    for t, g in d.groupby("ticker"):
        rows.append((t, pd.Timestamp(start), 1.0))
        f = (g["close_raw"] / g["close_adj"]).to_numpy()
        step = f[:-1] / f[1:]
        rows += [(t, g["date"].iloc[i + 1], round(float(step[i]), 4)) for i in np.flatnonzero(np.abs(np.log(step)) > min_step)]
    return pd.DataFrame(rows, columns=["ticker", "date", "ratio"])


def fetch_missing_splits(close: pd.DataFrame, bars=None) -> pd.DataFrame:
    """Yahoo forgets a company once it is bought or delisted, so its splits are read off Alpaca's free bars, asked for as
    of the last month it traded (symbols get reused). Adds them to splits.csv. `close`: raw_closes()."""
    from src.i_pipeline.fetch import _alpaca_bars
    from src.i_pipeline.news import alpaca_keys
    path = data_dir / "splits.csv"
    known = pd.read_csv(path, parse_dates=["date"]) if path.exists() else pd.DataFrame(columns=["ticker", "date", "ratio"])
    last = close.drop(columns=[t for t in close if t in set(known["ticker"])]).apply(pd.Series.last_valid_index).dropna()
    headers = alpaca_keys()
    if last.empty or (bars is None and not headers):
        print(f"  financials: {len(last)} stocks without a split history" + ("" if last.empty else " (no Alpaca keys)"))
        return known
    bars = bars or (lambda syms, adj, asof: _alpaca_bars(syms, "2016-01-01", adj, "sip", headers, asof=asof))
    found = []
    last = pd.to_datetime(last)
    for _, g in last.groupby(last.dt.to_period("M")):
        asof = f"{g.min():%Y-%m-%d}"
        try:
            raw, adj = (bars(sorted(g.index), a, asof)[["ticker", "date", "close"]] for a in ("raw", "split"))
        except Exception as ex:     # those stocks stay without a split history: missing, never a guess
            print(f"  financials: splits as of {asof} not fetched ({type(ex).__name__})")
            continue
        found.append(splits_from_bars(raw, adj))
    out = pd.concat([known] + [f for f in found if len(f)], ignore_index=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"  financials: split history for {out['ticker'].nunique() - known['ticker'].nunique()} of {len(last)} stocks Yahoo forgot")
    return out


def ticker_ciks(filings: pd.DataFrame, current: Dict[int, str]) -> pd.DataFrame:
    """Which company a ticker meant, and when: (ticker, cik, first, last).

    SEC's own list only has today's companies, which would quietly drop everyone bought or delisted since. Insider
    filings carry the ticker each company used at the time, so they fill in the past (`filings`: ticker, issuer_cik,
    filing_date). A company in today's list keeps its ticker open-ended.

    Some filings name a sister company under the same ticker (Digital Realty's operating partnership), or a wrong one.
    A company that starts using a ticker while another holds it is dropped, when that other is the one in today's list
    or, failing that, has more filings."""
    f = filings.dropna(subset=["ticker", "issuer_cik", "filing_date"])
    f = f[f["ticker"].astype(str).str.len() > 0]
    out = f.groupby(["ticker", "issuer_cik"])["filing_date"].agg(first="min", last="max", n="size").reset_index()
    out = out.rename(columns={"issuer_cik": "cik"})
    out["cik"] = out["cik"].astype(int)
    now = pd.DataFrame([(t, int(c)) for c, t in current.items()], columns=["ticker", "cik"])
    out = out.merge(now.assign(live=True), on=["ticker", "cik"], how="outer")
    live = out["live"].eq(True)
    out.loc[live, "last"] = pd.Timestamp.max.normalize()
    # in today's list but no insider filing yet: a new company taking over (Exxon's 2026 parent), from the old one's last one
    filed = out[out["n"].notna()]
    other_live = set(filed.loc[filed["last"] == pd.Timestamp.max.normalize(), "ticker"])
    out = out[out["n"].notna() | ~out["ticker"].isin(other_live)].copy()
    before = out["ticker"].map(filed.groupby("ticker")["last"].max())
    out["first"] = out["first"].fillna(before).fillna(pd.Timestamp("1990-01-01"))
    live = out["last"].eq(pd.Timestamp.max.normalize())
    out["rank"] = live * 1e9 + out["n"].fillna(0)
    drop = []
    for _, g in out.groupby("ticker"):
        if len(g) > 1:
            for p in g.itertuples():      # a successor's first filing and the old company's last ones can cross a little
                q = g[(g["rank"] > p.rank) & (g["first"] <= p.first) & (g["last"] - pd.Timedelta(days=HANDOVER_DAYS) > p.first)]
                if len(q):
                    drop.append(p.Index)
    out = out.drop(index=drop)
    return out[["ticker", "cik", "first", "last"]].sort_values(["ticker", "first"]).reset_index(drop=True)


def with_old_tickers(tc: pd.DataFrame, price_symbols: Dict[str, str]) -> pd.DataFrame:
    """Prices of a renamed stock sit under its newest ticker (VIAC's under PSKY), also for the years before the rename.
    Copy the old ticker's companies to the new one, so those years find the company that filed then.
    `price_symbols`: index symbol -> symbol its prices are under (membership.resolve_price_symbols)."""
    old = [tc[tc["ticker"] == s].assign(ticker=p) for s, p in price_symbols.items() if s != p]
    return pd.concat([tc] + old, ignore_index=True).sort_values("first").drop_duplicates(["ticker", "cik"]).reset_index(drop=True)


def cik_on(tc: pd.DataFrame, ticker: str, dates: pd.DatetimeIndex) -> pd.Series:
    """The company behind `ticker` on each date. With several, the one that started using it last by that date;
    before the first one's record, the first."""
    g = tc[tc["ticker"] == ticker].sort_values("first")
    if g.empty:
        return pd.Series(np.nan, index=dates)
    pos = np.searchsorted(g["first"].values, dates.values, side="right") - 1
    return pd.Series(g["cik"].to_numpy()[np.maximum(pos, 0)].astype(float), index=dates)


# ---------- measures, per filing ----------

def _newest(known: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Known rows of the tag (for this measure) whose newest period is latest; earlier tag in TAGS wins a tie."""
    best, best_end = known.iloc[0:0], pd.Timestamp.min
    for tag in TAGS[measure]:
        g = known[known["tag"] == tag]
        if len(g) and g["end"].max() > best_end:
            best, best_end = g, g["end"].max()
    return best


def trailing_year(g: pd.DataFrame) -> tuple:
    """(value, period end) of the last four quarters from the periods known so far; (nan, NaT) if it can't be built.

    A full year is used as is. Mid-year: last full year + this year to date - the same stretch a year earlier."""
    g = g.dropna(subset=["start"])
    if g.empty:
        return np.nan, pd.NaT
    days = (g["end"] - g["start"]).dt.days + 1
    end = g["end"].max()
    year = g[days.between(350, 380)]
    if year.empty:
        return np.nan, pd.NaT
    fy = year.loc[year["end"].idxmax()]
    if fy["end"] == end:
        return float(fy["val"]), end
    ytd = g[(g["end"] == end) & ((g["start"] - fy["end"]).dt.days.between(-6, 8))]
    if ytd.empty or (end - fy["end"]).days > 380:
        return np.nan, pd.NaT
    ytd = ytd.iloc[0]
    prior = g[((g["start"] - fy["start"]).dt.days.abs() <= 7) & ((ytd["end"] - g["end"]).dt.days.between(357, 373))]
    if prior.empty:
        return np.nan, pd.NaT
    return float(fy["val"] + ytd["val"] - prior.iloc[0]["val"]), end


def _trailing(known: pd.DataFrame, measure: str) -> tuple:
    """trailing_year from the tag that reaches the newest period end; earlier tag in TAGS wins a tie.

    Each tag is tried on its own: some companies use one tag in their 10-Qs and another in the 10-K, so the tag with
    the newest quarter may have no full year to build on."""
    best = (np.nan, pd.NaT)
    for tag in TAGS[measure]:
        v, end = trailing_year(known[known["tag"] == tag])
        if pd.notna(end) and (pd.isna(best[1]) or end > best[1]):
            best = (v, end)
    return best


def _latest(g: pd.DataFrame) -> Optional[pd.Series]:
    """Newest point-in-time value (shares: the shortest period when several end together)."""
    if g.empty:
        return None
    g = g[g["end"] == g["end"].max()]
    return g.iloc[0] if g["start"].isna().all() else g.loc[g["start"].idxmax()]


def _year_ago(g: pd.DataFrame, now: pd.Series) -> Optional[pd.Series]:
    h = g[(now["end"] - g["end"]).dt.days.between(350, 380)]
    if pd.notna(now["start"]) and len(h):   # averages: compare periods of the same length
        length = (now["end"] - now["start"]).days
        h = h[((h["end"] - h["start"]).dt.days - length).abs() <= 10]
    return None if h.empty else h.loc[h["end"].idxmax()]


def per_filing(facts: pd.DataFrame, since=None) -> pd.DataFrame:
    """One row per company and filing day (from `since` on): what the measures need, using only what was filed by then.

    share_* columns keep the filing date of each count, because that date sets its split basis."""
    out = []
    for cik, g in facts.groupby("cik"):
        for filed in sorted(g["filed"].unique()):
            if since is not None and filed < pd.Timestamp(since):
                continue
            k = g[g["filed"] <= filed]
            row = {"cik": int(cik), "filed": filed}
            a_all = _newest(k, "assets")
            a = _latest(a_all)
            if a is not None and a["val"] > MIN_ASSETS_FOR_RATIO:
                row["balance_end"] = a["end"]
                before = _year_ago(a_all, a)
                if before is not None and before["val"] > MIN_ASSETS_FOR_RATIO:
                    row["asset_growth"] = a["val"] / before["val"] - 1
                gp, gp_end = _trailing(k, "gross_profit")
                rev, rev_end = _trailing(k, "revenue")
                cost, cost_end = _trailing(k, "cost")
                if (pd.isna(gp_end) or (pd.notna(rev_end) and rev_end > gp_end)) and pd.notna(rev_end) and rev_end == cost_end:
                    gp, gp_end = rev - cost, rev_end   # no gross profit line: sales minus cost of sales
                if pd.notna(gp_end) and abs((a["end"] - gp_end).days) <= 10:
                    row["gross_profit_assets"] = gp / a["val"]
            e = _latest(_newest(k, "equity"))
            if e is not None:
                row["equity"], row["equity_end"] = e["val"], e["end"]
            row["earnings"], row["earnings_end"] = _trailing(k, "net_income")
            s_all = _newest(k, "shares")
            s = _latest(s_all)
            if s is not None and s["val"] > 0:
                row.update(shares=s["val"], shares_filed=s["filed"], shares_end=s["end"])
                before = _year_ago(s_all, s)
                if before is not None and before["val"] > 0:
                    row.update(shares_before=before["val"], shares_before_filed=before["filed"])
            out.append(row)
    cols = ["cik", "filed", "balance_end", "gross_profit_assets", "asset_growth", "equity", "equity_end", "earnings",
            "earnings_end", "shares", "shares_filed", "shares_end", "shares_before", "shares_before_filed"]
    r = pd.DataFrame(out).reindex(columns=cols)
    for c in ("filed", "balance_end", "equity_end", "earnings_end", "shares_filed", "shares_end", "shares_before_filed"):
        r[c] = pd.to_datetime(r[c])   # a column nobody filled is all-NaN floats, which can't be compared with dates
    return r


# ---------- measures, per day ----------

def split_factor(splits: pd.DataFrame, ticker: str, since: pd.Series) -> pd.Series:
    """New shares today for one share on each date in `since` (NaN when the ticker's split history is unknown)."""
    g = splits[splits["ticker"] == ticker]
    if g.empty:
        return pd.Series(np.nan, index=since.index)
    f = pd.Series(1.0, index=since.index)
    for d, x in zip(g["date"], g["ratio"]):
        f = f.where(~(since < d), f * x)
    return f.where(since.notna())


def _plausible(ratio: pd.Series, limit: float) -> pd.Series:
    """True where now / a year ago is within `limit` times either way, or unknown."""
    return ratio.isna() | ratio.between(1 / limit, limit)


def daily(filings: pd.DataFrame, tc: pd.DataFrame, close_split_adj: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Long table (date, ticker, MEASURES). `close_split_adj`: Yahoo's `close` (split-adjusted, dividends NOT taken out;
    build.load_prices() replaces it with adj_close, so read the raw file), trading days x tickers."""
    dates = pd.DatetimeIndex(close_split_adj.index)
    by_cik = {c: g.sort_values("filed") for c, g in filings.groupby("cik")}
    out = []
    for t in close_split_adj.columns:
        ck = cik_on(tc, t, dates)
        for c in ck.dropna().unique():
            g = by_cik.get(int(c))
            if g is None:
                continue
            days = dates[(ck == c).to_numpy()]
            pos = np.searchsorted(g["filed"].values, days.values, side="left") - 1   # strictly before the day
            days, pos = days[pos >= 0], pos[pos >= 0]
            if not len(days):
                continue
            f = g.iloc[pos].set_index(days)
            now = pd.Series(days, index=days)

            def fresh(col, when):
                return f[col].where((now - f[when]).dt.days <= MAX_AGE_DAYS)

            d = pd.DataFrame(index=days)
            d["gross_profit_assets"] = fresh("gross_profit_assets", "balance_end")
            assets = fresh("asset_growth", "balance_end")
            d["asset_growth"] = assets.where(_plausible(assets + 1, MAX_ASSET_CHANGE))
            to_today = split_factor(splits, t, f["shares_filed"])
            shares = fresh("shares", "shares_end") * to_today
            before = f["shares_before"] * split_factor(splits, t, f["shares_before_filed"])
            ok_shares = _plausible(shares / before, MAX_SHARE_CHANGE)
            d["share_growth"] = (shares / before - 1).where(ok_shares)
            shares = shares.where(ok_shares)
            value = (shares * close_split_adj.loc[days, t]).where(lambda v: v > 0)
            bm = fresh("equity", "equity_end") / value
            ok = bm.abs() <= MAX_BOOK_TO_MARKET
            d["book_to_market"] = bm.where(ok)
            d["earnings_to_market"] = (fresh("earnings", "earnings_end") / value).where(ok | bm.isna())
            out.append(d.assign(ticker=t).rename_axis("date").reset_index())
    if not out:
        return pd.DataFrame(columns=["date", "ticker"] + MEASURES)
    r = pd.concat(out, ignore_index=True)[["date", "ticker"] + MEASURES]
    return r.replace([np.inf, -np.inf], np.nan).dropna(subset=MEASURES, how="all").reset_index(drop=True)


def raw_closes(start, tickers: Iterable[str]) -> pd.DataFrame:
    """Split-adjusted closes, dividends not taken out (see `daily`), trading days x tickers."""
    p = pd.read_csv(paths.prices_path, usecols=["date", "ticker", "close"])
    p["date"] = pd.to_datetime(p["date"], utc=True).dt.tz_localize(None).dt.normalize()
    p = p[(p["date"] >= pd.Timestamp(start)) & p["ticker"].isin(set(tickers))]
    return p.pivot_table(index="date", columns="ticker", values="close", aggfunc="last")


class _Offline:
    def get(self, url, **kw):
        raise ConnectionError("downloads are off")


def _current_companies(fetch: bool) -> Dict[int, str]:
    """SEC's list of today's companies; without `fetch`, the copy on disk however old it is."""
    from src.i_pipeline.alt.insider import cik_map
    if fetch:
        return cik_map()
    try:
        return cik_map(_Offline())
    except ConnectionError:
        print("  financials: no company list on disk, using tickers from insider filings only")
        return {}


def load_table(start="2019-01-01", fetch: bool = False) -> pd.DataFrame:
    """The daily table for every index member we have prices for, from the files on disk; fetch=True downloads first."""
    from src.i_pipeline.alt.insider import load_insider
    from src.i_pipeline.membership import load_membership, resolve_price_symbols
    have = set(pd.read_csv(paths.prices_path, usecols=["ticker"])["ticker"])
    symbols = resolve_price_symbols(set(load_membership()["symbol"]), have)
    close = raw_closes(start, symbols.values())
    tc = with_old_tickers(ticker_ciks(load_insider(), _current_companies(fetch)), symbols)
    tc = tc[tc["ticker"].isin(close.columns)]
    ciks = sorted(set(tc["cik"]))
    if fetch:
        fetch_facts(ciks)
        out = fetch_misfiled(ciks)
        print("  financials, reports listed elsewhere: " + ", ".join(f"{k} {len(v)}" for k, v in out.items()))
        fetch_splits(close.columns)
        fetch_missing_splits(close)
    splits = pd.read_csv(data_dir / "splits.csv", parse_dates=["date"])
    filings = per_filing(load_facts(ciks), since=pd.Timestamp(start) - pd.Timedelta(days=MAX_AGE_DAYS))
    return daily(filings, tc, close, splits)
