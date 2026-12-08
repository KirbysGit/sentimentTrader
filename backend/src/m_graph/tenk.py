"""Supply-chain and competitor links mined from annual reports (SEC 10-K, free).

Companies name their big customers, suppliers, partners and competitors in the 10-K (Item 1 Business, Item 1A
Risk Factors, Item 7 MD&A). For every 10-K of a stock in our universe we:
  1. strip the HTML, cut the exhibit list at the end (it names every lender and trustee),
  2. split sentences and look for the names of other stocks in the universe (company names from the S&P
     list and SEC's own company titles, with common-word names such as "Target" or "Ball" blocked),
  3. label the link by the nearest relation word in the sentence: customer / supplier / partner /
     competitor, or plain "mention" when there is none.
customer, supplier and partner edges form the `supply` layer; competitor and mention are stored as their own
layers for later tests.

Timing: an edge is known from the day after the filing date (filings accepted after 5:30 PM carry the next
day's date anyway) and trusted for 400 days (the next 10-K replaces it).

SEC fair-access: 8 requests a second at most, and a User-Agent with a contact address (RTSA_SEC_USER_AGENT).
Without it this step is skipped. Work is budgeted in minutes and resumable: done filings are remembered in
tenk_done.csv, so a big backfill can be spread over several runs.
"""
from __future__ import annotations

import html as htmlmod
import json
import math
import os
import re
import time
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from . import store

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
DOC_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"
FORMS = {"10-K", "10-K405", "10-KT"}
SINCE = "2018-01-01"
VALID_DAYS = 400
MAX_DOC_BYTES = 25_000_000
MAX_SENTENCE = 1500

done_path = store.graph_dir / "tenk_done.csv"
filings_path = store.graph_dir / "tenk_filings.csv"
raw_edges_path = store.graph_dir / "tenk_links.csv.gz"

SUFFIXES = {"inc", "incorporated", "corp", "corporation", "co", "company", "companies", "ltd", "limited", "plc",
            "holdings", "holding", "group", "sa", "nv", "ag", "lp", "llc", "the", "de", "new", "class", "a", "b", "c",
            "&", "and", "cos", "n.v", "s.a", "l.p", "trust"}
# single-word names that are everyday words, places or surnames: never matched on their own
COMMON = set("""
target ball gap southern public general american national united first global equity realty progressive regions
citizens principal state trade travelers mosaic universal international energy health financial digital capital
union pacific western eastern northern central texas california florida york america technology technologies systems
solutions services brands resources industries partners properties storage insurance bank airlines motors
entertainment communications pharmaceuticals semiconductor foods stores electric power gas water oil steel chemical
medical labs software networks data cloud exchange markets market life carrier vertex dover jacobs match block
discover news fox ross best simon edison henry johnson williams morgan stanley wells marathon devon apache hess
mid booking expedia? sherwin eaton parker hubbell huntington camden kellogg hormel crown republic waste quest
fidelity schwab northern-trust ameriprise invesco franklin raymond baker lincoln hartford chubb aflac loews
""".replace("?", "").split()) - {"chubb", "aflac", "loews", "hormel", "kellogg", "expedia"}
EXTRA_ALIASES = {"GOOGL": ["Google"], "GOOG": ["Google"], "META": ["Facebook"], "AMZN": ["Amazon", "Amazon Web Services", "AWS"],
                 "MSFT": ["Microsoft"], "AAPL": ["Apple"], "NVDA": ["NVIDIA"], "AMD": ["AMD", "Advanced Micro Devices"],
                 "TSM": ["TSMC"], "BRK-B": ["Berkshire Hathaway"], "WMT": ["Walmart", "Wal-Mart"]}

RELATIONS = [
    ("customer", re.compile(r"\bcustomers?\b|\bclients?\b|\bnet sales to\b|\brevenues? from\b|\bsales to\b|accounted for (?:approximately |about )?\d", re.I)),
    ("supplier", re.compile(r"\bsuppl(?:y|ier|iers|ied|ies)\b|\bvendors?\b|\bmanufactur\w*|\bfoundr\w*|\bsourced?\b|\bpurchases? (?:from|of)\b|\bprovid(?:er|ers|es)\b", re.I)),
    ("partner", re.compile(r"\bpartner\w*|\bcollaborat\w*|\balliances?\b|\bjoint ventures?\b|\blicens\w*|\bagreements? with\b", re.I)),
    ("competitor", re.compile(r"\bcompet\w*|\brivals?\b", re.I)),
]
LAYER_OF = {"customer": "supply", "supplier": "supply", "partner": "supply", "competitor": "competitor", "mention": "mention"}

TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9&'’\.\-]*")
SENT_SPLIT = re.compile(r"(?<=[.;:!?])\s+(?=[A-Z(\"“])|\n\s*\n")


# ---- text ---------------------------------------------------------------------------------------

def html_to_text(raw: str) -> str:
    t = re.sub(r"(?is)<ix:header>.*?</ix:header>", " ", raw)
    t = re.sub(r"(?is)<(script|style|head)[^>]*>.*?</\1>", " ", t)
    t = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|li|h\d)>", "\n\n", t)
    t = re.sub(r"(?s)<[^>]+>", " ", t)
    t = htmlmod.unescape(t).replace("\xa0", " ")
    t = re.sub(r"[ \t\r\f\v]+", " ", t)
    t = re.sub(r"\n\s*(\n\s*)+", "\n\n", t)
    # cut the exhibit index (the LAST "Item 15" heading; the first one is in the table of contents)
    cuts = [m.start() for m in re.finditer(r"(?i)\bitem\s*15\b\.?\s*[-–—:]?\s*exhibits", t)]
    if cuts and cuts[-1] > len(t) * 0.5:
        t = t[:cuts[-1]]
    return t


def _clean_token(tok: str) -> str:
    tok = tok.rstrip(".,;:").replace("’", "'")
    if tok.lower().endswith("'s"):
        tok = tok[:-2]
    return tok


def name_aliases(name: str) -> List[str]:
    """'NVIDIA CORP' -> ['nvidia']; 'The Home Depot, Inc.' -> ['home depot']; 'Amazon.com' -> ['amazon.com', 'amazon']."""
    if not isinstance(name, str) or not name.strip():
        return []
    n = re.sub(r"\(.*?\)", " ", name)
    n = n.replace(",", " ").replace("/", " ")
    toks = [_clean_token(t).lower() for t in TOKEN.findall(n)]
    toks = [t for t in toks if t]
    while toks and toks[0] in {"the"}:
        toks = toks[1:]
    while toks and (toks[-1].rstrip(".") in SUFFIXES):
        toks = toks[:-1]
    if not toks:
        return []
    out = [" ".join(toks)]
    if len(toks) == 1 and toks[0].endswith(".com"):
        out.append(toks[0][:-4])
    return out


def build_aliases(names: Dict[str, Iterable[str]]) -> Dict[str, Set[str]]:
    """ticker -> company names  ->  lowercase alias -> tickers. Common single words and short names are dropped
    (short all-caps names such as 'IBM' are kept under an 'UPPER:' key and only match all-caps text)."""
    out: Dict[str, Set[str]] = {}
    for t, ns in names.items():
        for n in list(ns) + EXTRA_ALIASES.get(t, []):
            for a in name_aliases(n):
                single = " " not in a
                if single and (a in COMMON or len(a) < 4):
                    if n.strip().isupper() and 2 < len(a) <= 5 and a not in COMMON:
                        out.setdefault("UPPER:" + a.upper(), set()).add(t)
                    continue
                out.setdefault(a, set()).add(t)
    return out


def find_mentions(sentence: str, aliases: Dict[str, Set[str]], max_n: int = 5) -> List[Tuple[str, int]]:
    """(ticker, char position) for every company name in the sentence. Names must start with a capital letter."""
    toks = [(m.start(), _clean_token(m.group())) for m in TOKEN.finditer(sentence)]
    found, i = [], 0
    while i < len(toks):
        pos, tok = toks[i]
        if not tok or not (tok[0].isupper() or tok[0].isdigit()):
            i += 1
            continue
        hit = None
        for n in range(min(max_n, len(toks) - i), 0, -1):
            key = " ".join(t.lower() for _, t in toks[i:i + n])
            if key in aliases:
                hit = (aliases[key], n)
                break
            if n == 1 and tok.isupper() and ("UPPER:" + tok) in aliases:
                hit = (aliases["UPPER:" + tok], 1)
        if hit:
            for t in hit[0]:
                found.append((t, pos))
            i += hit[1]
        else:
            i += 1
    return found


def classify(sentence: str, pos: int) -> str:
    """Relation word nearest to the name at `pos`; 'mention' if the sentence has none."""
    best, dist = "mention", 10 ** 9
    for rel, rx in RELATIONS:
        for m in rx.finditer(sentence):
            d = abs(m.start() - pos)
            if d < dist:
                best, dist = rel, d
    return best


def extract_links(text: str, aliases: Dict[str, Set[str]], self_tickers: Set[str]) -> pd.DataFrame:
    """Every (other stock, relation) named in a 10-K's text, with a count and one example sentence."""
    rows = {}
    for s in SENT_SPLIT.split(text):
        s = s.strip()
        if len(s) < 20 or len(s) > MAX_SENTENCE:
            continue
        for t, pos in find_mentions(s, aliases):
            if t in self_tickers:
                continue
            rel = classify(s, pos)
            k = (t, rel)
            if k in rows:
                rows[k][0] += 1
            else:
                rows[k] = [1, s[:240]]
    return pd.DataFrame([{"ticker": t, "relation": r, "count": c, "evidence": ev} for (t, r), (c, ev) in rows.items()],
                        columns=["ticker", "relation", "count", "evidence"])


# ---- SEC downloads ----------------------------------------------------------------------------

def _get(http, url, stream=False):
    from src.i_pipeline.alt.insider import SecBlocked
    r = http.get(url, stream=stream)
    if r.status_code == 403:
        head = r.content[:3000] if not stream else next(r.iter_content(3000), b"")
        if b"Rate Threshold" in head or b"Undeclared Automated Tool" in head:
            raise SecBlocked("sec.gov refused the request (rate limit or missing contact User-Agent)")
    return r


def list_filings(cik: int, http, since: str = SINCE) -> List[dict]:
    """10-K filings of one company since `since` (recent list + older pages as needed)."""
    r = _get(http, SUBMISSIONS_URL.format(cik=int(cik)))
    if r.status_code != 200:
        return []
    d = r.json()
    blocks = [d["filings"]["recent"]]
    for f in d["filings"].get("files", []):
        if f.get("filingTo", "9999") >= since:
            rp = _get(http, SUBMISSIONS_PAGE_URL.format(name=f["name"]))
            if rp.status_code == 200:
                blocks.append(rp.json())
    out = []
    for b in blocks:
        for form, fd, acc, doc in zip(b.get("form", []), b.get("filingDate", []), b.get("accessionNumber", []), b.get("primaryDocument", [])):
            if form in FORMS and fd >= since and doc:
                out.append({"cik": int(cik), "form": form, "filing_date": fd, "accession": acc, "doc": doc,
                            "sic": d.get("sic"), "sic_desc": d.get("sicDescription")})
    return out


def fetch_doc(f: dict, http) -> Optional[str]:
    url = DOC_URL.format(cik=int(f["cik"]), acc=f["accession"].replace("-", ""), doc=f["doc"])
    r = _get(http, url, stream=True)
    if r.status_code != 200:
        return None
    buf, n = [], 0
    for chunk in r.iter_content(1 << 16):
        buf.append(chunk)
        n += len(chunk)
        if n > MAX_DOC_BYTES:
            break
    raw = b"".join(buf)
    return raw.decode("utf-8", errors="ignore") if raw else None


# ---- universe + names ------------------------------------------------------------------------

def universe(since: str = SINCE) -> Dict[str, dict]:
    """ticker -> {cik, names} for every stock that was in the S&P 500 since `since` and that SEC can map."""
    from src.i_pipeline import paths
    from src.i_pipeline.alt.insider import norm_ticker
    from src.i_pipeline.membership import symbols_since, yahoo_symbol
    from . import industry
    syms = {yahoo_symbol(s) for s in symbols_since(since)} if paths.membership_path.exists() else set()
    ind = industry.load()
    syms |= set(ind["ticker"])
    out: Dict[str, dict] = {}
    for t, cik, name in zip(ind["ticker"], ind["cik"], ind["name"]):
        if pd.notna(cik):
            out[t] = {"cik": int(cik), "names": {str(name)}}
    ct = paths.insider_dir / "company_tickers.json"
    if ct.exists():
        for v in json.loads(ct.read_text()).values():
            t = norm_ticker(v["ticker"])
            if t in syms:
                e = out.setdefault(t, {"cik": int(v["cik_str"]), "names": set()})
                e["names"].add(str(v.get("title", "")))
    return out


def _load_csv(p, **kw) -> pd.DataFrame:
    return pd.read_csv(p, **kw) if p.exists() else pd.DataFrame()


def fetch(budget_min: float = 8.0, since: str = SINCE, max_list_refresh: int = 5000, verbose: bool = True, seed: int = 7) -> str:
    """Mine new 10-Ks for up to `budget_min` minutes. Order: filings of the last 60 days first, then the
    backlog in a fixed shuffled order (so a partial backfill covers every year evenly)."""
    from src.i_pipeline.alt.http import user_agent
    from src.i_pipeline.alt.insider import _http, cik_map
    user_agent()
    if not os.getenv("RTSA_SEC_USER_AGENT"):
        return "skipped (set RTSA_SEC_USER_AGENT: SEC requires a contact address)"
    t0 = time.time()
    deadline = t0 + budget_min * 60
    http = _http()
    store.graph_dir.mkdir(parents=True, exist_ok=True)
    try:
        cik_map(http)   # refreshes company_tickers.json (names + CIKs)
    except Exception as ex:
        if verbose:
            print(f"  graph 10-K: company list refresh failed ({ex})")
    uni = universe(since)
    if not uni:
        return "no universe (need industries.csv or the S&P membership file)"
    cik_to_t: Dict[int, Set[str]] = {}
    for t, v in uni.items():
        cik_to_t.setdefault(v["cik"], set()).add(t)
    aliases = build_aliases({t: v["names"] for t, v in uni.items()})

    # 1. filing lists (cached a week per company)
    fl = _load_csv(filings_path)
    listed_at = fl.groupby("cik")["listed_at"].max() if len(fl) else pd.Series(dtype=object)
    now = pd.Timestamp.now()
    stale = [c for c in cik_to_t if c not in listed_at.index or (now - pd.Timestamp(listed_at[c])).days >= 7]
    stale = sorted(stale, key=lambda c: str(listed_at.get(c, "")))[:max_list_refresh]
    new_rows = []
    for c in stale:
        if time.time() > deadline:
            break
        try:
            rows = list_filings(c, http, since)
        except Exception as ex:
            if "SecBlocked" in type(ex).__name__:
                raise
            rows = []
        stamp = now.isoformat(timespec="seconds")
        new_rows += [dict(r, listed_at=stamp) for r in rows] or [{"cik": c, "listed_at": stamp}]
    if new_rows:
        nr = pd.DataFrame(new_rows)
        fl = pd.concat([fl[~fl["cik"].isin(set(nr["cik"]))] if len(fl) else fl, nr], ignore_index=True)
        fl.to_csv(filings_path, index=False)

    # 2. documents
    done = _load_csv(done_path)
    done_acc = set(done["accession"]) if len(done) else set()
    todo = fl.dropna(subset=["accession"]) if len(fl) else fl
    todo = todo[~todo["accession"].isin(done_acc)] if len(todo) else todo
    if todo is None or todo.empty:
        return f"{len(done_acc)} filings mined, nothing new"
    rng = np.random.default_rng(seed)
    todo = todo.assign(_r=rng.random(len(todo)), _recent=pd.to_datetime(todo["filing_date"]) >= now - pd.Timedelta(days=60))
    todo = todo.sort_values(["_recent", "_r"], ascending=[False, True])
    links, dones, n = [], [], 0
    for f in todo.to_dict("records"):
        if time.time() > deadline:
            break
        status, k = "ok", 0
        try:
            raw = fetch_doc(f, http)
            if raw is None:
                status = "missing"
            else:
                lk = extract_links(html_to_text(raw), aliases, cik_to_t.get(int(f["cik"]), set()))
                k = len(lk)
                if k:
                    for t in sorted(cik_to_t.get(int(f["cik"]), set())):
                        links.append(lk.assign(filer=t, cik=int(f["cik"]), accession=f["accession"], filing_date=f["filing_date"]))
        except Exception as ex:
            if "SecBlocked" in type(ex).__name__:
                break
            status = f"error: {type(ex).__name__}"
        dones.append({"accession": f["accession"], "cik": int(f["cik"]), "filing_date": f["filing_date"], "links": k,
                      "status": status, "mined_at": now.isoformat(timespec="seconds")})
        n += 1
        if verbose and n % 100 == 0:
            print(f"  graph 10-K: {n} filings mined ({(time.time() - t0) / 60:.0f} min)")
    if links:
        new = pd.concat(links, ignore_index=True)
        old = _load_csv(raw_edges_path)
        allk = pd.concat([old, new], ignore_index=True) if len(old) else new
        allk.to_csv(raw_edges_path, index=False)
    if dones:
        d = pd.concat([done, pd.DataFrame(dones)], ignore_index=True) if len(done) else pd.DataFrame(dones)
        d.to_csv(done_path, index=False)
    left = len(todo) - n
    return f"{n} filings mined this run ({sum(1 for d in dones if d['status'] == 'ok')} ok), {left} left in the backlog"


def edges(links: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """tenk_links rows -> stored edges of the supply / competitor / mention layers."""
    out = {}
    if links is None or links.empty:
        return {k: store.empty_edges() for k in ("supply", "competitor", "mention")}
    fd = pd.to_datetime(links["filing_date"])
    e = pd.DataFrame({
        "src": "T:" + links["filer"].astype(str), "dst": "T:" + links["ticker"].astype(str),
        "layer": links["relation"].map(LAYER_OF), "relation": links["relation"],
        "weight": 1.0 + np.log(links["count"].astype(float).clip(lower=1)),
        "known_from": fd + pd.Timedelta(days=1), "known_until": fd + pd.Timedelta(days=VALID_DAYS),
        "source": "sec_10k", "evidence": links["evidence"].astype(str).str.slice(0, 240),
    })
    for layer in ("supply", "competitor", "mention"):
        out[layer] = e[e["layer"] == layer]
    return out


def refresh(budget_min: float = 8.0, verbose: bool = True) -> str:
    msg = fetch(budget_min=budget_min, verbose=verbose)
    for layer, e in edges(_load_csv(raw_edges_path)).items():
        store.save_edges(layer, e)
    return msg
