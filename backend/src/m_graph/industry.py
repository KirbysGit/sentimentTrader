"""Industry and sector layers: GICS sector and sub-industry from the free S&P 500 constituents list
(github.com/datasets/s-and-p-500-companies, the same file segments.py uses for sectors).

Point-in-time caveat: the free list only has TODAY's members and today's GICS codes. We keep every company we
have ever seen in industries.csv (append-only), so a name that leaves the index keeps its industry from then
on, but former members that left before the first download have no industry (their industry features are
missing, not zero). GICS codes rarely change, so using today's code for past dates is a small bias.
"""
from __future__ import annotations

import io
from typing import Optional

import pandas as pd

from . import store

URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
industries_path = store.graph_dir / "industries.csv"


def parse_constituents(text: str, as_of=None) -> pd.DataFrame:
    d = pd.read_csv(io.StringIO(text))
    col = {c.lower(): c for c in d.columns}
    sym, sec, sub = col["symbol"], next(c for k, c in col.items() if "sector" in k), next(c for k, c in col.items() if "sub-industry" in k or "sub industry" in k)
    out = pd.DataFrame({
        "ticker": d[sym].astype(str).str.replace(".", "-", regex=False).str.upper().str.strip(),
        "name": d[col["security"]] if "security" in col else "",
        "sector": d[sec].astype(str).str.strip(),
        "sub_industry": d[sub].astype(str).str.strip(),
        "cik": pd.to_numeric(d[col["cik"]], errors="coerce") if "cik" in col else pd.NA,
    })
    out["last_seen"] = pd.Timestamp(as_of or pd.Timestamp.now().normalize()).date()
    return out


def merge(old: Optional[pd.DataFrame], new: pd.DataFrame) -> pd.DataFrame:
    """Today's rows win; companies no longer on the list keep their last known row."""
    if old is None or old.empty:
        return new.reset_index(drop=True)
    keep = old[~old["ticker"].isin(set(new["ticker"]))]
    return pd.concat([new, keep], ignore_index=True).sort_values("ticker").reset_index(drop=True)


def load() -> pd.DataFrame:
    if industries_path.exists():
        return pd.read_csv(industries_path)
    return pd.DataFrame(columns=["ticker", "name", "sector", "sub_industry", "cik", "last_seen"])


def edges(ind: pd.DataFrame) -> dict:
    """industries.csv -> {"industry": edges, "sector": edges}. No point-in-time dates (see module note)."""
    out = {}
    for layer, col, prefix in (("industry", "sub_industry", "IND:"), ("sector", "sector", "SEC:")):
        x = ind.dropna(subset=[col])
        x = x[x[col].astype(str).str.len() > 0]
        out[layer] = pd.DataFrame({"src": "T:" + x["ticker"], "dst": prefix + x[col].astype(str), "layer": layer,
                                   "relation": "member_of", "weight": 1.0, "known_from": pd.NaT, "known_until": pd.NaT,
                                   "source": "gics_constituents", "evidence": x[col].astype(str)})
    return out


def refresh(max_age_days: int = 7, timeout: int = 30) -> str:
    old = load()
    fresh = industries_path.exists() and (pd.Timestamp.now() - pd.Timestamp(industries_path.stat().st_mtime, unit="s")).days < max_age_days
    if not fresh:
        import requests
        r = requests.get(URL, timeout=timeout, headers={"User-Agent": "rtsa-research/1.0 (research script)"})
        r.raise_for_status()
        new = parse_constituents(r.text)
        if len(new) < 400:
            raise ValueError(f"constituents list has only {len(new)} rows; keeping the old file")
        ind = merge(old, new)
        store.graph_dir.mkdir(parents=True, exist_ok=True)
        ind.to_csv(industries_path, index=False)
    else:
        ind = old
    for layer, e in edges(ind).items():
        store.save_edges(layer, e)
    return f"{len(ind)} companies, {ind['sub_industry'].nunique()} sub-industries"
