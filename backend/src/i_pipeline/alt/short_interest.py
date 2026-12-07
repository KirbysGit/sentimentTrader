"""Short interest from FINRA (free API, twice a month since Dec 2017, every US-listed stock).

Each row: shares sold short and still open on a settlement date (mid-month and month-end), plus FINRA's
average daily volume. FINRA publishes it about 7 business days after the settlement date, so features
treat a settlement date's numbers as known only PUBLISH_LAG trading days later (see sources/shorts.py).
"""
from __future__ import annotations

from typing import List, Optional

import pandas as pd

from .. import paths
from .http import Polite

URL = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
FIELDS = ["symbolCode", "settlementDate", "currentShortPositionQuantity", "previousShortPositionQuantity",
          "averageDailyVolumeQuantity", "daysToCoverQuantity", "marketClassCode"]
PAGE = 5000


def _http() -> Polite:
    return Polite(min_gap=0.25, headers={"Accept": "application/json"})


def settlement_dates(http: Polite) -> List[str]:
    r = http.post(URL, json={"limit": PAGE, "fields": ["settlementDate"],
                             "compareFilters": [{"compareType": "EQUAL", "fieldName": "symbolCode", "fieldValue": "AAPL"}]})
    r.raise_for_status()
    return sorted({x["settlementDate"] for x in r.json()})


def fetch_date(day: str, http: Polite) -> pd.DataFrame:
    rows, off = [], 0
    while True:
        r = http.post(URL, json={"limit": PAGE, "offset": off, "fields": FIELDS,
                                 "compareFilters": [{"compareType": "EQUAL", "fieldName": "settlementDate", "fieldValue": day}]})
        r.raise_for_status()
        batch = r.json() if r.content else []
        rows += batch
        total = int(r.headers.get("record-total", len(rows)))
        off += PAGE
        if not batch or off >= total:
            break
    d = pd.DataFrame(rows, columns=FIELDS)
    # exchange-listed only (NYSE, Nasdaq, NYSE American, Arca, Cboe); OTC names aren't tradable for us.
    d = d[d["marketClassCode"].isin(["NYSE", "NNM", "NSC", "NCM", "ARCA", "AMEX", "BATS", "NMS"])]
    return d.rename(columns={"symbolCode": "ticker", "settlementDate": "settlement_date",
                             "currentShortPositionQuantity": "short_shares", "previousShortPositionQuantity": "prev_short_shares",
                             "averageDailyVolumeQuantity": "adv", "daysToCoverQuantity": "days_to_cover",
                             "marketClassCode": "market"})


def load_short_interest() -> pd.DataFrame:
    if not paths.short_interest_path.exists():
        return pd.DataFrame(columns=["ticker", "settlement_date", "short_shares"])
    d = pd.read_csv(paths.short_interest_path, parse_dates=["settlement_date"])
    d["ticker"] = d["ticker"].astype(str).str.upper().str.replace(".", "-", regex=False).str.replace("/", "-", regex=False)
    return d


def fetch_short_interest(verbose: bool = True, max_dates: Optional[int] = None) -> str:
    paths.ensure_dirs()
    http = _http()
    old = load_short_interest()
    have = set(old["settlement_date"].dt.strftime("%Y-%m-%d")) if len(old) else set()
    todo = [d for d in settlement_dates(http) if d not in have]
    if max_dates:
        todo = todo[-max_dates:]
    frames = [old] if len(old) else []
    for i, d in enumerate(todo):
        frames.append(fetch_date(d, http).assign(settlement_date=pd.Timestamp(d)))
        if verbose and (i % 20 == 0 or i == len(todo) - 1):
            print(f"  short interest: {d} ({i + 1}/{len(todo)})")
        if i % 25 == 24:   # checkpoint so an interrupted first download keeps its progress
            pd.concat(frames, ignore_index=True).to_csv(paths.short_interest_path, index=False)
    if not frames:
        return "no data"
    out = pd.concat(frames, ignore_index=True).drop_duplicates(["ticker", "settlement_date"], keep="last")
    out.to_csv(paths.short_interest_path, index=False)
    return f"{out['settlement_date'].nunique()} settlement dates, latest {out['settlement_date'].max():%Y-%m-%d}"
