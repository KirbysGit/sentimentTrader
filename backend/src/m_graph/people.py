"""People layer: who sits on which company's board or runs it, from SEC Forms 3/4/5 (free).

The SEC's quarterly "Insider Transactions Data Sets" (the same zips the insider input downloads) list every
Form 3/4/5 with its reporting owner: a SEC CIK that identifies the person across companies, their name, and
whether they are a director, officer (with title) or 10% owner. Everyone who joins a board files a Form 3,
and directors get yearly stock grants (Form 4), so nearly every director and officer of a listed company shows
up at least once a year, not only the ones who trade.

A person linked to two companies (a director on both boards, a CEO who is also a director elsewhere) links
those two stocks: these are "board interlocks", the first step toward the longer-term idea of tracking who
knows whom. A person -> person layer (served together on a board, worked at the same company) fits the same
schema later.

Timing: an edge is known from the day after its first filing and trusted until 15 months after the last one
(people leave boards without filing anything).
"""
from __future__ import annotations

import io
import zipfile
from typing import Optional

import pandas as pd

from . import store

QDIR = store.graph_dir / "people_q"
VALID_DAYS = 450
COLS = ["ticker", "issuer_cik", "owner_cik", "owner_name", "relationship", "title", "first_filed", "last_filed", "n_filings"]


def parse_roster(zbytes: bytes) -> pd.DataFrame:
    """One quarterly form345 zip -> one row per (issuer, owner) with first/last filing date in the quarter."""
    from src.i_pipeline.alt.insider import norm_ticker
    z = zipfile.ZipFile(io.BytesIO(zbytes))

    def tsv(name, cols):
        with z.open(name) as f:
            return pd.read_csv(f, sep="\t", usecols=cols, dtype=str, quoting=3, on_bad_lines="skip")

    sub = tsv("SUBMISSION.tsv", lambda c: c in {"ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERTRADINGSYMBOL"})
    sub = sub[sub["DOCUMENT_TYPE"].astype(str).str.match(r"^[345](/A)?$")]
    own = tsv("REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"])
    d = sub.merge(own, on="ACCESSION_NUMBER")
    if d.empty:
        return pd.DataFrame(columns=COLS)
    d = pd.DataFrame({
        "ticker": d["ISSUERTRADINGSYMBOL"].map(norm_ticker),
        "issuer_cik": pd.to_numeric(d["ISSUERCIK"], errors="coerce"),
        "owner_cik": pd.to_numeric(d["RPTOWNERCIK"], errors="coerce"),
        "owner_name": d["RPTOWNERNAME"],
        "relationship": d["RPTOWNER_RELATIONSHIP"].fillna(""),
        "title": d["RPTOWNER_TITLE"].fillna(""),
        "filed": pd.to_datetime(d["FILING_DATE"], format="%d-%b-%Y", errors="coerce"),
    }).dropna(subset=["owner_cik", "filed"])
    d = d[d["ticker"].str.len() > 0]
    d = d.sort_values("filed")
    g = d.groupby(["ticker", "issuer_cik", "owner_cik"], as_index=False).agg(
        owner_name=("owner_name", "last"), relationship=("relationship", "last"), title=("title", "last"),
        first_filed=("filed", "min"), last_filed=("filed", "max"), n_filings=("filed", "size"))
    return g[COLS]


def fetch(first_year: int = 2017, verbose: bool = True) -> str:
    """Download every quarter not yet on disk (a published quarter never changes)."""
    from src.i_pipeline.alt.insider import DATASET_URL, SecBlocked, _http, quarters
    QDIR.mkdir(parents=True, exist_ok=True)
    http = _http()
    got = 0
    for y, q in quarters(first_year):
        f = QDIR / f"{y}q{q}.csv.gz"
        if f.exists():
            continue
        r = http.get(DATASET_URL.format(y=y, q=q))
        if r.status_code == 403 and b"Rate Threshold" in r.content:
            raise SecBlocked("sec.gov is refusing this connection (Request Rate Threshold Exceeded)")
        if r.status_code != 200 or r.content[:2] != b"PK":
            continue   # not published yet
        df = parse_roster(r.content)
        df.to_csv(f, index=False)
        got += 1
        if verbose:
            print(f"  graph people: {y}q{q} {len(df):,} person-company rows")
    return f"{got} new quarters, {len(list(QDIR.glob('*.csv.gz')))} on disk"


def load_roster() -> pd.DataFrame:
    files = sorted(QDIR.glob("*.csv.gz"))
    if not files:
        return pd.DataFrame(columns=COLS)
    d = pd.concat([pd.read_csv(f, parse_dates=["first_filed", "last_filed"]) for f in files], ignore_index=True)
    return d


def edges(roster: pd.DataFrame) -> pd.DataFrame:
    """Roster rows (any number of quarters) -> stock -> person edges of the people layer, point in time.

    Each quarter's row keeps the role reported THAT quarter. Consecutive quarters with the same role are joined
    into one stint while the gap between filings is under VALID_DAYS; a new role or a longer silence starts a
    new edge. So a 10% owner who becomes a director later is a director only from that later filing, and a
    stint never borrows a future filing to bridge a gap."""
    from src.i_pipeline.alt.insider import _role
    if roster.empty:
        return store.empty_edges()
    r = roster.copy()
    r["relation"] = [_role(a, b).lower() for a, b in zip(r["relationship"].fillna(""), r["title"].fillna(""))]
    r = r.sort_values(["ticker", "owner_cik", "first_filed"]).reset_index(drop=True)
    same = (r["ticker"].eq(r["ticker"].shift()) & r["owner_cik"].eq(r["owner_cik"].shift())
            & r["relation"].eq(r["relation"].shift()))
    prev_last = r.groupby(["ticker", "owner_cik"])["last_filed"].cummax().shift()
    new_stint = ~same | (r["first_filed"] > prev_last + pd.Timedelta(days=VALID_DAYS))
    r["stint"] = new_stint.cumsum()
    g = r.groupby("stint", as_index=False).agg(
        ticker=("ticker", "first"), owner_cik=("owner_cik", "first"), relation=("relation", "first"),
        owner_name=("owner_name", "last"), title=("title", "last"),
        first_filed=("first_filed", "min"), last_filed=("last_filed", "max"))
    return pd.DataFrame({
        "src": "T:" + g["ticker"], "dst": "P:" + g["owner_cik"].astype("int64").astype(str), "layer": "people",
        "relation": g["relation"], "weight": 1.0,
        "known_from": g["first_filed"] + pd.Timedelta(days=1),
        "known_until": g["last_filed"] + pd.Timedelta(days=VALID_DAYS),
        "source": "sec_form345", "evidence": (g["owner_name"].fillna("") + " | " + g["title"].fillna("")).str.slice(0, 120),
    })


def refresh(verbose: bool = True) -> str:
    msg = fetch(verbose=verbose)
    e = edges(load_roster())
    store.save_edges("people", e)
    people = e.loc[e["relation"].isin(store.PEOPLE_RELATIONS), "dst"]
    multi = people.value_counts()
    return f"{msg}; {people.nunique():,} people, {int((multi >= 2).sum()):,} linked to 2+ companies"
