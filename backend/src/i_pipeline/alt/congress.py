"""Congressional stock trades (free, straight from the official disclosure sites).

The paid "Pelosi tracker" apps resell exactly this public data. Under the STOCK Act every member of
Congress (and their spouse) must report a trade within 45 days on a Periodic Transaction Report (PTR):
  House   disclosures-clerk.house.gov: a yearly index (zip) of every filing + one PDF per PTR
  Senate  efdsearch.senate.gov: a search API + one HTML page per electronic PTR. OFF by default: the
          site requires accepting its terms of use first (see senate_enabled below).
Paper (scanned) filings are skipped: they are a small and shrinking share and can't be read reliably.

Each trade row keeps BOTH dates: trade_date (when they traded) and filed_date (when the public could see
it). Features only ever use filed_date: a trade is unknown to us until it is filed, often weeks later.
Amounts are reported as ranges ($1,001-$15,000 ...); we keep the range and use its midpoint.

Timing: a PTR's filing date is the day the clerk received it; we treat it as known by the 6 PM run on
the NEXT trading day (filings land at all hours and the House index updates overnight).
"""
from __future__ import annotations

import io
import re
import zipfile
from datetime import date
from typing import List, Optional

import numpy as np
import pandas as pd

from .. import paths
from .http import Polite

HOUSE_INDEX = "https://disclosures-clerk.house.gov/public_disc/financial-pdfs/{y}FD.zip"
HOUSE_PTR = "https://disclosures-clerk.house.gov/public_disc/ptr-pdfs/{y}/{doc}.pdf"
SENATE = "https://efdsearch.senate.gov"
FIRST_YEAR = 2017
COLS = ["chamber", "member", "state", "doc_id", "filed_date", "trade_date", "owner", "ticker", "asset", "asset_type",
        "type", "amount_min", "amount_max", "amount_mid"]

DEDUP = ["doc_id", "ticker", "trade_date", "type", "amount_min", "asset_type"]
TYPE_MAP = {"P": "buy", "PURCHASE": "buy", "S": "sell", "S (PARTIAL)": "sell", "SALE (FULL)": "sell",
            "SALE (PARTIAL)": "sell", "SALE": "sell", "E": "exchange", "EXCHANGE": "exchange"}


def _http() -> Polite:
    return Polite(min_gap=0.3)


def _amount(s: str):
    nums = [float(x.replace(",", "")) for x in re.findall(r"\$\s*([\d,]{3,})", s or "")]
    if not nums:
        return np.nan, np.nan
    if re.search(r"over", s or "", re.I) and len(nums) == 1:
        return nums[0], nums[0]
    return nums[0], nums[-1]


# ---- House ---------------------------------------------------------------------------------------

TX_RE = re.compile(
    r"\(([A-Z][A-Z0-9.\-]{0,7})\)(?:\s*\[([A-Z]{2})\])?"    # (TICKER) [ST]/[OP]; filings before ~2018 have no tag
    r"(?:[^\n]*\n){0,2}?\s*"                                   # the row may wrap once or twice
    r"(P|S \(partial\)|S|E)\s+(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}/\d{1,2}/\d{4})\s+"
    r"((?:Over\s+)?\$[\d,]+(?:\s*-\s*(?:\n\s*)?\$[\d,]+)?|Spouse/DC Over \$[\d,]+)", re.I)


def parse_house_text(text: str) -> List[dict]:
    rows = []
    for m in TX_RE.finditer(text):
        tag = (m.group(2) or "ST").upper()
        if tag not in ("ST", "OP"):          # bonds, funds, crypto ... are not stock trades
            continue
        lo, hi = _amount(m.group(6))
        rows.append({"ticker": m.group(1).upper().replace(".", "-"), "asset_type": tag,
                     "type": TYPE_MAP.get(m.group(3).upper(), m.group(3)),
                     "trade_date": pd.to_datetime(m.group(4), format="%m/%d/%Y", errors="coerce"),
                     "amount_min": lo, "amount_max": hi, "asset": None, "owner": None})
    return rows


def house_index(year: int, http: Polite) -> pd.DataFrame:
    r = http.get(HOUSE_INDEX.format(y=year))
    if r.status_code != 200:
        return pd.DataFrame()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    with z.open(f"{year}FD.txt") as f:
        d = pd.read_csv(f, sep="\t", dtype=str, encoding="latin-1")
    d = d[d["FilingType"].str.strip() == "P"]
    d["filed_date"] = pd.to_datetime(d["FilingDate"], format="%m/%d/%Y", errors="coerce")
    d["member"] = (d["First"].fillna("") + " " + d["Last"].fillna("")).str.strip()
    return d.rename(columns={"DocID": "doc_id", "StateDst": "state"})[["doc_id", "member", "state", "filed_date", "Year"]]


MAX_NEW_PER_RUN = 1500   # first-time backfill is ~6,000 PDFs: spread over a few nights (~8 min each)


def fetch_house(first_year: int = FIRST_YEAR, verbose: bool = True, max_new: int = MAX_NEW_PER_RUN) -> pd.DataFrame:
    import pypdf
    http = _http()
    out_dir = paths.congress_dir / "house"
    out_dir.mkdir(parents=True, exist_ok=True)
    done_path = out_dir / "parsed_docs.csv"
    done = pd.read_csv(done_path, dtype={"doc_id": str}) if done_path.exists() else pd.DataFrame(columns=["doc_id", "n_rows", "status"])
    # only finished documents count as done; failed downloads (other than 404) are retried next run.
    ok = done["status"].astype(str).isin(["ok", "paper", "http 404"]) | done["status"].astype(str).str.startswith("pdf error")
    done = done[ok]
    have = set(done["doc_id"].astype(str))
    new_rows, new_done, tried = [], [], 0
    # newest years first, so a capped first night already covers the recent filings that matter tonight.
    for y in range(date.today().year, first_year - 1, -1):
        if tried >= max_new:
            break
        idx = house_index(y, http)
        todo = idx[~idx["doc_id"].astype(str).isin(have)]
        if verbose and len(todo):
            print(f"  congress/house {y}: {len(todo)} new PTRs")
        for _, f in todo.iterrows():
            if tried >= max_new:
                break
            tried += 1
            doc = str(f["doc_id"]).strip()
            if not doc.startswith("2"):        # 8xxxxxxx / 9xxxxxxx = scanned paper filings
                new_done.append({"doc_id": doc, "n_rows": 0, "status": "paper"})
                continue
            r = http.get(HOUSE_PTR.format(y=y, doc=doc))
            if r.status_code != 200 or not r.content.startswith(b"%PDF"):
                if r.status_code == 404:      # permanent: the clerk has no PDF for it
                    new_done.append({"doc_id": doc, "n_rows": 0, "status": "http 404"})
                continue
            try:
                text = "\n".join((p.extract_text() or "") for p in pypdf.PdfReader(io.BytesIO(r.content)).pages)
            except Exception as ex:
                new_done.append({"doc_id": doc, "n_rows": 0, "status": f"pdf error {type(ex).__name__}"})
                continue
            rows = parse_house_text(text)
            for x in rows:
                x.update({"chamber": "house", "member": f["member"], "state": f["state"], "doc_id": doc,
                          "filed_date": f["filed_date"]})
            new_rows += rows
            new_done.append({"doc_id": doc, "n_rows": len(rows), "status": "ok"})
            if len(new_done) % 100 == 0:
                _save_house(out_dir, new_rows, done, new_done)
                if verbose:
                    print(f"    ... {len(new_done)} filings read, {len(new_rows)} trades")
    _save_house(out_dir, new_rows, done, new_done)
    return load_chamber("house")


def _save_house(out_dir, new_rows, done, new_done):
    p = out_dir / "house_trades.csv.gz"
    old = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=COLS)
    new = pd.DataFrame(new_rows, columns=COLS)
    if len(new):
        new["amount_mid"] = (new["amount_min"] + new["amount_max"]) / 2
    allr = pd.concat([old, new], ignore_index=True)
    for c in ("filed_date", "trade_date"):
        allr[c] = pd.to_datetime(allr[c], format="mixed", errors="coerce").dt.normalize()
    allr["doc_id"] = allr["doc_id"].astype(str)
    allr = allr.drop_duplicates(DEDUP, keep="last")
    allr.to_csv(p, index=False)
    pd.concat([done, pd.DataFrame(new_done)], ignore_index=True).drop_duplicates("doc_id", keep="last").to_csv(
        out_dir / "parsed_docs.csv", index=False)


# ---- Senate --------------------------------------------------------------------------------------

def _senate_session(http: Polite) -> str:
    r = http.get(f"{SENATE}/search/home/")
    tok = re.search(r'name="csrfmiddlewaretoken" value="([^"]+)"', r.text)
    if not tok:
        raise RuntimeError("senate eFD: no form token (site layout changed?)")
    http.post(f"{SENATE}/search/home/", data={"csrfmiddlewaretoken": tok.group(1), "prohibition_agreement": "1"},
              headers={"Referer": f"{SENATE}/search/home/"})
    return http.s.cookies.get("csrftoken", "")


def senate_reports(start: str, http: Polite) -> pd.DataFrame:
    csrf = _senate_session(http)
    rows, off = [], 0
    while True:
        r = http.post(f"{SENATE}/search/report/data/", headers={"Referer": f"{SENATE}/search/", "X-CSRFToken": csrf},
                      data={"start": off, "length": 100, "report_types": "[11]", "filer_types": "[]",
                            "submitted_start_date": f"{start} 00:00:00", "submitted_end_date": "",
                            "candidate_state": "", "senator_state": "", "office_id": "", "first_name": "",
                            "last_name": "", "csrfmiddlewaretoken": csrf})
        r.raise_for_status()
        j = r.json()
        for first, last, _full, link, received in j.get("data", []):
            m = re.search(r'href="([^"]+)"', link)
            rows.append({"member": f"{first} {last}".strip(), "url": m.group(1) if m else "", "filed": received})
        off += 100
        if off >= int(j.get("recordsFiltered", 0)) or not j.get("data"):
            break
    d = pd.DataFrame(rows)
    if len(d):
        d["filed_date"] = pd.to_datetime(d["filed"], format="%m/%d/%Y", errors="coerce")
        d["doc_id"] = d["url"].str.extract(r"/ptr/([0-9a-f\-]+)/")[0]
    return d


def parse_senate_ptr(html: str) -> List[dict]:
    rows = []
    body = re.search(r"<tbody>(.*?)</tbody>", html, re.S)
    if not body:
        return rows
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", body.group(1), re.S):
        cells = [re.sub(r"<[^>]+>", " ", c) for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
        cells = [re.sub(r"\s+", " ", c).strip() for c in cells]
        if len(cells) < 8:
            continue
        _n, tdate, owner, ticker, asset, atype, ttype, amount = cells[:8]
        ticker = ticker.strip().upper()
        if not ticker or ticker in ("--", "N/A"):
            continue
        at = "ST" if "stock" in atype.lower() and "option" not in atype.lower() else "OP" if "option" in atype.lower() else atype
        if at not in ("ST", "OP"):
            continue
        lo, hi = _amount(amount)
        rows.append({"ticker": ticker.replace(".", "-"), "asset": asset, "asset_type": at, "owner": owner,
                     "type": TYPE_MAP.get(ttype.upper(), ttype.lower()),
                     "trade_date": pd.to_datetime(tdate, format="%m/%d/%Y", errors="coerce"),
                     "amount_min": lo, "amount_max": hi})
    return rows


def fetch_senate(first_year: int = FIRST_YEAR, verbose: bool = True) -> pd.DataFrame:
    http = _http()
    out_dir = paths.congress_dir / "senate"
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "senate_trades.csv.gz"
    old = pd.read_csv(p, dtype={"doc_id": str}) if p.exists() else pd.DataFrame(columns=COLS)
    have = set(old["doc_id"].astype(str))
    done_p = out_dir / "parsed_docs.csv"
    done = pd.read_csv(done_p, dtype={"doc_id": str}) if done_p.exists() else pd.DataFrame(columns=["doc_id", "n_rows"])
    have |= set(done["doc_id"].astype(str))
    reps = senate_reports(f"01/01/{first_year}", http)
    todo = reps[reps["doc_id"].notna() & ~reps["doc_id"].isin(have)]
    if verbose:
        print(f"  congress/senate: {len(reps)} electronic PTRs listed, {len(todo)} new")
    rows, dn = [], []
    for _, f in todo.iterrows():
        r = http.get(SENATE + f["url"], headers={"Referer": f"{SENATE}/search/"})
        if r.status_code != 200:
            continue
        rr = parse_senate_ptr(r.text)
        for x in rr:
            x.update({"chamber": "senate", "member": f["member"], "state": None, "doc_id": f["doc_id"],
                      "filed_date": f["filed_date"]})
        rows += rr
        dn.append({"doc_id": f["doc_id"], "n_rows": len(rr)})
    new = pd.DataFrame(rows, columns=COLS)
    if len(new):
        new["amount_mid"] = (new["amount_min"] + new["amount_max"]) / 2
    pd.concat([old, new], ignore_index=True).to_csv(p, index=False)
    pd.concat([done, pd.DataFrame(dn)], ignore_index=True).to_csv(done_p, index=False)
    return load_chamber("senate")


def load_chamber(ch: str) -> pd.DataFrame:
    p = paths.congress_dir / ch / f"{ch}_trades.csv.gz"
    if not p.exists():
        return pd.DataFrame(columns=COLS)
    d = pd.read_csv(p, dtype={"doc_id": str})
    for c in ("filed_date", "trade_date"):
        d[c] = pd.to_datetime(d[c], format="mixed", errors="coerce").dt.normalize()
    # typos in filings (year 3031, 1021 ...): a trade can't be after its filing or years before it.
    bad = (d["trade_date"] > d["filed_date"]) | (d["trade_date"] < d["filed_date"] - pd.Timedelta(days=3 * 365))
    d.loc[bad, "trade_date"] = pd.NaT
    return d.drop_duplicates(DEDUP)


def load_congress() -> pd.DataFrame:
    parts = [x for x in (load_chamber("house"), load_chamber("senate")) if len(x)]
    if not parts:
        return pd.DataFrame(columns=COLS)
    d = pd.concat(parts, ignore_index=True)
    d = d.dropna(subset=["filed_date", "ticker"])
    d["lag_days"] = (d["filed_date"] - d["trade_date"]).dt.days
    return d


def senate_enabled() -> bool:
    """The Senate site makes every visitor accept its terms of use (no commercial use, no credit/solicitation
    use) before searching. A script shouldn't click "I agree" on someone's behalf, so the Senate feed is OFF
    until you read the terms at efdsearch.senate.gov yourself and set RTSA_SENATE_EFD=1 in .env."""
    import os
    return os.getenv("RTSA_SENATE_EFD", "0").strip().lower() in ("1", "true", "yes", "on")


def fetch_congress(verbose: bool = True) -> str:
    msgs = []
    chambers = [("house", fetch_house)] + ([("senate", fetch_senate)] if senate_enabled() else [])
    if not senate_enabled():
        msgs.append("senate off (set RTSA_SENATE_EFD=1 after accepting the site's terms)")
    for name, fn in chambers:
        try:
            d = fn(verbose=verbose)
            msgs.append(f"{name} {len(d):,} trades")
        except Exception as ex:  # one chamber's site being down shouldn't stop the other
            msgs.append(f"{name} failed ({type(ex).__name__}: {str(ex)[:80]})")
    return "; ".join(msgs)
