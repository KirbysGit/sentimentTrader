"""Insider trades from SEC Form 4 (free, EDGAR).

Two free feeds, combined:
  1. SEC "Insider Transactions Data Sets": one zip per quarter since 2006 with every Form 3/4/5 already
     parsed into tables. Published a few weeks after each quarter ends.  -> the history
  2. EDGAR daily form index + each Form 4's XML, for the days after the latest quarterly set.  -> the last
     few weeks, refreshed every evening (only filings by companies we price, ~50-300 a day).

We keep open-market purchases (code P) and sales (code S) of common stock. Each row carries the FILING
date: that is when the public could see it, so features use filing date, never trade date.

Timing: EDGAR accepts filings until 10 PM ET; anything accepted after 5:30 PM gets the NEXT business day's
filing date. So a row with filing date D was public by 5:30 PM on D (before our 6 PM run) or earlier.
"""
from __future__ import annotations

import io
import re
import zipfile
from datetime import date, datetime, timedelta
from typing import Dict, Iterable, List, Optional
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from .. import paths
from .http import Polite

DATASET_URL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip"
DAILY_INDEX_URL = "https://www.sec.gov/Archives/edgar/daily-index/{y}/QTR{q}/form.{d:%Y%m%d}.idx"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FIRST_YEAR = 2017

COLS = ["accession", "filing_date", "trans_date", "ticker", "issuer_cik", "owner_cik", "owner_name", "relationship",
        "title", "code", "shares", "price", "value", "acq_disp", "shares_after", "direct", "plan_10b5_1", "feed"]


class SecBlocked(RuntimeError):
    """sec.gov answered with its block page: stop instead of hammering it (or mistaking it for no data)."""


def _check_block(r) -> None:
    if r.status_code == 403 and b"Rate Threshold" in r.content:
        raise SecBlocked("sec.gov is refusing this connection (Request Rate Threshold Exceeded)")


def _http() -> Polite:
    return Polite(min_gap=0.125)   # 8 requests/second, under SEC's 10/s fair-access limit


def norm_ticker(t) -> str:
    """SEC 'BRK.B' / 'brk-b' -> Yahoo style 'BRK-B'."""
    t = str(t or "").strip().upper().replace(".", "-").replace("/", "-")
    return re.sub(r"[^A-Z0-9\-]", "", t)


def _role(rel: str, title: str) -> str:
    rel = (rel or "").lower(); title = (title or "").lower()
    if re.search(r"\b(ceo|chief executive|president)\b", title):
        return "CEO"
    if re.search(r"\b(cfo|chief financial)\b", title):
        return "CFO"
    if "officer" in rel:
        return "officer"
    if "director" in rel:
        return "director"
    if "tenpercent" in rel.replace(" ", "") or "10%" in rel:
        return "10pct_owner"
    return "other"


# ---- 1. quarterly data sets -----------------------------------------------------------------------

def parse_dataset(zbytes: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(zbytes))

    def tsv(name, cols):
        with z.open(name) as f:
            return pd.read_csv(f, sep="\t", usecols=cols, dtype=str, quoting=3, on_bad_lines="skip")

    sub = tsv("SUBMISSION.tsv", lambda c: c in {"ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK",
                                                 "ISSUERTRADINGSYMBOL", "AFF10B5ONE"})
    sub = sub[sub["DOCUMENT_TYPE"].isin(["4"])]
    tr = tsv("NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES",
                                    "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD", "SHRS_OWND_FOLWNG_TRANS",
                                    "DIRECT_INDIRECT_OWNERSHIP"])
    tr = tr[tr["TRANS_CODE"].isin(["P", "S"])]
    own = tsv("REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP",
                                     "RPTOWNER_TITLE"]).drop_duplicates("ACCESSION_NUMBER")
    d = tr.merge(sub, on="ACCESSION_NUMBER").merge(own, on="ACCESSION_NUMBER", how="left")
    if "AFF10B5ONE" not in d.columns:
        d["AFF10B5ONE"] = np.nan
    out = pd.DataFrame({
        "accession": d["ACCESSION_NUMBER"],
        "filing_date": pd.to_datetime(d["FILING_DATE"], format="%d-%b-%Y", errors="coerce"),
        "trans_date": pd.to_datetime(d["TRANS_DATE"], format="%d-%b-%Y", errors="coerce"),
        "ticker": d["ISSUERTRADINGSYMBOL"].map(norm_ticker),
        "issuer_cik": pd.to_numeric(d["ISSUERCIK"], errors="coerce"),
        "owner_cik": pd.to_numeric(d["RPTOWNERCIK"], errors="coerce"),
        "owner_name": d["RPTOWNERNAME"],
        "relationship": d["RPTOWNER_RELATIONSHIP"],
        "title": d["RPTOWNER_TITLE"],
        "code": d["TRANS_CODE"],
        "shares": pd.to_numeric(d["TRANS_SHARES"], errors="coerce"),
        "price": pd.to_numeric(d["TRANS_PRICEPERSHARE"], errors="coerce"),
        "acq_disp": d["TRANS_ACQUIRED_DISP_CD"],
        "shares_after": pd.to_numeric(d["SHRS_OWND_FOLWNG_TRANS"], errors="coerce"),
        "direct": d["DIRECT_INDIRECT_OWNERSHIP"],
        "plan_10b5_1": pd.to_numeric(d["AFF10B5ONE"], errors="coerce"),
        "feed": "dataset",
    })
    out["value"] = out["shares"] * out["price"]
    return out[COLS]


def quarters(first_year: int = FIRST_YEAR, today: Optional[date] = None) -> List[tuple]:
    today = today or date.today()
    out = []
    for y in range(first_year, today.year + 1):
        for q in range(1, 5):
            if date(y, 3 * q - 2, 1) <= today:
                out.append((y, q))
    return out


def fetch_datasets(first_year: int = FIRST_YEAR, verbose: bool = True) -> pd.DataFrame:
    """Download every quarterly set not yet on disk (unpublished quarters are retried each evening).
    Stored per quarter under data/market/insider/q/."""
    http = _http()
    qdir = paths.insider_dir / "q"
    qdir.mkdir(parents=True, exist_ok=True)
    qs = quarters(first_year)
    for i, (y, q) in enumerate(qs):
        f = qdir / f"{y}q{q}.csv.gz"
        if f.exists():
            continue  # a published quarter never changes
        r = http.get(DATASET_URL.format(y=y, q=q))
        if r.status_code == 403 and b"Rate Threshold" in r.content:
            raise SecBlocked("sec.gov is refusing this connection (Request Rate Threshold Exceeded); "
                             "it usually clears within hours. Check RTSA_SEC_USER_AGENT and any VPN.")
        if r.status_code != 200 or r.content[:2] != b"PK":
            if verbose:
                print(f"  insider: {y}q{q} not published yet ({r.status_code})")
            continue
        df = parse_dataset(r.content)
        df.to_csv(f, index=False)
        if verbose:
            print(f"  insider: {y}q{q} {len(df):,} buy/sell rows ({(df['code'] == 'P').sum():,} purchases)")
    return load_datasets()


def load_datasets() -> pd.DataFrame:
    files = sorted((paths.insider_dir / "q").glob("*.csv.gz"))
    if not files:
        return pd.DataFrame(columns=COLS)
    return pd.concat([pd.read_csv(f, parse_dates=["filing_date", "trans_date"]) for f in files], ignore_index=True)


# ---- 2. daily EDGAR filings after the last quarterly set ------------------------------------------

def cik_map(http: Optional[Polite] = None) -> Dict[int, str]:
    """issuer CIK -> ticker for every listed company (SEC's own list, refreshed weekly)."""
    p = paths.insider_dir / "company_tickers.json"
    import json, time
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists() or time.time() - p.stat().st_mtime > 7 * 86400:
        try:
            r = (http or _http()).get(TICKERS_URL)
            _check_block(r)
            r.raise_for_status()
            p.write_bytes(r.content)
        except Exception:
            if not p.exists():   # a stale list is fine (tickers rarely change); no list at all is not
                raise
    d = json.loads(p.read_text())
    out = {}
    for v in d.values():
        out.setdefault(int(v["cik_str"]), norm_ticker(v["ticker"]))
    return out


def _txt(el, path):
    x = el.find(path)
    return None if x is None or x.text is None else x.text.strip()


def parse_form4_xml(xml: str, accession: str, filing_date) -> List[dict]:
    root = ET.fromstring(xml)
    if _txt(root, "documentType") not in ("4",):
        return []
    ticker = norm_ticker(_txt(root, "issuer/issuerTradingSymbol"))
    icik = _txt(root, "issuer/issuerCik")
    ro = root.find("reportingOwner")
    rel = []
    title = None
    ocik = oname = None
    if ro is not None:
        ocik = _txt(ro, "reportingOwnerId/rptOwnerCik"); oname = _txt(ro, "reportingOwnerId/rptOwnerName")
        r = ro.find("reportingOwnerRelationship")
        if r is not None:
            for tag, lab in (("isDirector", "Director"), ("isOfficer", "Officer"), ("isTenPercentOwner", "TenPercentOwner"),
                             ("isOther", "Other")):
                if (_txt(r, tag) or "").lower() in ("1", "true"):
                    rel.append(lab)
            title = _txt(r, "officerTitle")
    plan = _txt(root, "aff10b5One")
    rows = []
    for t in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        code = _txt(t, "transactionCoding/transactionCode")
        if code not in ("P", "S"):
            continue
        sh = pd.to_numeric(_txt(t, "transactionAmounts/transactionShares/value"), errors="coerce")
        px = pd.to_numeric(_txt(t, "transactionAmounts/transactionPricePerShare/value"), errors="coerce")
        rows.append({
            "accession": accession, "filing_date": pd.Timestamp(filing_date),
            "trans_date": pd.to_datetime(_txt(t, "transactionDate/value"), errors="coerce"),
            "ticker": ticker, "issuer_cik": pd.to_numeric(icik, errors="coerce"),
            "owner_cik": pd.to_numeric(ocik, errors="coerce"), "owner_name": oname, "relationship": ",".join(rel),
            "title": title, "code": code, "shares": sh, "price": px, "value": sh * px if sh == sh and px == px else np.nan,
            "acq_disp": _txt(t, "transactionAmounts/transactionAcquiredDisposedCode/value"),
            "shares_after": pd.to_numeric(_txt(t, "postTransactionAmounts/sharesOwnedFollowingTransaction/value"), errors="coerce"),
            "direct": _txt(t, "ownershipNature/directOrIndirectOwnership/value"),
            "plan_10b5_1": 1.0 if (plan or "").lower() in ("1", "true") else 0.0 if plan is not None else np.nan,
            "feed": "daily",
        })
    return rows


def daily_index(day: date, http: Polite) -> pd.DataFrame:
    q = (day.month - 1) // 3 + 1
    r = http.get(DAILY_INDEX_URL.format(y=day.year, q=q, d=day))
    _check_block(r)
    if r.status_code != 200:
        return pd.DataFrame()
    lines = r.text.splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith("----")), None)
    if start is None:
        return pd.DataFrame()
    rows = []
    for l in lines[start + 1:]:
        if not (l.startswith("4 ") or l.startswith("4  ")):
            continue
        # fixed-width: form, company, CIK, date, file name; split from the right is robust.
        parts = l.rsplit(None, 3)
        if len(parts) != 4:
            continue
        head, cik, dfiled, fname = parts
        rows.append({"cik": int(cik), "date": dfiled, "file": fname})
    return pd.DataFrame(rows)


def fetch_recent(since: Optional[date] = None, until: Optional[date] = None, ciks: Optional[Iterable[int]] = None,
                 max_filings: int = 4000, verbose: bool = True) -> pd.DataFrame:
    """Form 4 purchases/sales filed after the last quarterly set, for issuers in `ciks` (default: every
    company we have prices for). Cached per day under data/market/insider/daily/."""
    http = _http()
    ddir = paths.insider_dir / "daily"
    ddir.mkdir(parents=True, exist_ok=True)
    if ciks is None:
        from ..universe import price_symbols
        want = set(price_symbols())
        try:   # the small-cap universe too, for the leads watchlist's insider-cluster lead
            from ..smallcap import current_symbols
            want |= set(current_symbols())
        except Exception:
            pass
        ciks = {c for c, t in cik_map(http).items() if t in want}
    ciks = set(int(c) for c in ciks)
    ds = load_datasets()
    last = ds["filing_date"].max() if len(ds) else pd.Timestamp(date.today() - timedelta(days=90))
    since = since or (last + pd.Timedelta(days=1)).date()
    until = until or date.today()
    n_fetched = 0
    for day in pd.bdate_range(since, until):
        f = ddir / f"form4_{day:%Y%m%d}.csv"
        if f.exists() and day.date() < until - timedelta(days=1):
            continue
        idx = daily_index(day.date(), http)
        if idx.empty:
            continue
        idx = idx[idx["cik"].isin(ciks)].drop_duplicates("file")
        rows, complete = [], True
        for _, r in idx.iterrows():
            if n_fetched >= max_filings:
                complete = False
                break
            acc = r["file"].rsplit("/", 1)[-1].replace(".txt", "")
            resp = http.get(f"https://www.sec.gov/Archives/{r['file']}")
            n_fetched += 1
            if resp.status_code != 200:
                complete = complete and resp.status_code == 404
                continue
            m = re.search(r"<XML>\s*(.*?)\s*</XML>", resp.text, re.S)
            if not m:
                continue
            try:
                rows += parse_form4_xml(m.group(1), acc, day)
            except ET.ParseError:
                continue
        if not complete:
            # cap reached or a transient error: leave the day uncached so the next run fetches it again.
            if verbose:
                print(f"  insider: {day:%Y-%m-%d} incomplete, retried next run")
            if n_fetched >= max_filings:
                break
            continue
        pd.DataFrame(rows, columns=COLS).to_csv(f, index=False)
        if verbose:
            print(f"  insider: {day:%Y-%m-%d} {len(idx)} filings, {sum(1 for x in rows if x['code'] == 'P')} purchase rows")
    return load_recent()


def load_recent() -> pd.DataFrame:
    files = sorted((paths.insider_dir / "daily").glob("form4_*.csv"))
    frames = [pd.read_csv(f, parse_dates=["filing_date", "trans_date"]) for f in files]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLS)


def load_insider() -> pd.DataFrame:
    """Every stored purchase/sale (quarterly sets first; daily rows only for filings the sets don't have)."""
    ds = load_datasets()
    rec = load_recent()
    if len(rec):
        rec = rec[~rec["accession"].isin(set(ds["accession"]))]
    d = pd.concat([x for x in (ds, rec) if len(x)], ignore_index=True) if len(ds) or len(rec) else pd.DataFrame(columns=COLS)
    if d.empty:
        return d
    d["role"] = [_role(a, b) for a, b in zip(d["relationship"].fillna(""), d["title"].fillna(""))]
    return d.dropna(subset=["filing_date"])


def fetch_insider(verbose: bool = True) -> str:
    import os
    from .http import user_agent
    user_agent()   # loads .env
    if not os.getenv("RTSA_SEC_USER_AGENT"):
        return "skipped (set RTSA_SEC_USER_AGENT: SEC requires a contact address)"
    ds = fetch_datasets(verbose=verbose)
    rec = fetch_recent(verbose=verbose)
    return f"{len(ds):,} dataset rows, {len(rec):,} recent rows"
