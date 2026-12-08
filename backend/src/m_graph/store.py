"""The graph schema, storage and the one query everything uses: "which stocks were linked to which, as of D".

Schema (one CSV per layer in data/market/graph/edges_<layer>.csv.gz):

    src, dst      node ids. "T:<ticker>" for stocks; "IND:<GICS sub-industry>", "SEC:<GICS sector>",
                  "P:<SEC CIK of a person>" for the shared nodes that link stocks.
    layer         industry | sector | people | supply | competitor | mention   (corr is computed, not stored)
    relation      what the edge means: member_of, director, officer, ceo, cfo, customer, supplier, partner ...
    weight        strength (1 for membership; sentence count based for 10-K links)
    known_from    first day the link was public (filing date + 1 day for SEC documents)
    known_until   last day we still trust it (NaT = still valid)
    source        where it came from (gics_constituents, sec_form345, sec_10k)
    evidence      short text (a 10-K sentence, a title) so a human can check it

Two kinds of layers:
  * direct: stock -> stock (supply chain, competitors, mentions in 10-Ks)
  * via a shared node: stock -> industry, stock -> person. Two stocks are neighbors when they share a node
    that was valid for both on the date (same sub-industry, same director). Later layers such as
    "person knows person" fit the same schema: a person -> person edge extends the walk by one hop.

Point in time: links_as_of(D) only uses edges with known_from < D <= known_until.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from src.i_pipeline import paths

graph_dir = paths.market_dir / "graph"
EDGE_COLS = ["src", "dst", "layer", "relation", "weight", "known_from", "known_until", "source", "evidence"]

# layers whose edges go stock -> shared node (neighbors = stocks sharing a node)
VIA_LAYERS = {"industry", "sector", "people"}
# layers whose edges go stock -> stock
DIRECT_LAYERS = {"supply", "competitor", "mention"}
# relations of the people layer that count as a person link (10% owners are mostly funds and parent companies)
PEOPLE_RELATIONS = {"director", "officer", "ceo", "cfo"}
# a "person" on more boards than this is almost always an entity (fund, holding company), not a person
MAX_PERSON_COMPANIES = 8


def edges_path(layer: str) -> Path:
    return graph_dir / f"edges_{layer}.csv.gz"


def T(ticker: str) -> str:
    return f"T:{ticker}"


def empty_edges() -> pd.DataFrame:
    return pd.DataFrame(columns=EDGE_COLS)


def normalize(e: pd.DataFrame) -> pd.DataFrame:
    e = e.copy()
    for c in EDGE_COLS:
        if c not in e.columns:
            e[c] = np.nan
    e["known_from"] = pd.to_datetime(e["known_from"], errors="coerce")
    e["known_until"] = pd.to_datetime(e["known_until"], errors="coerce")
    e["weight"] = pd.to_numeric(e["weight"], errors="coerce").fillna(1.0)
    return e[EDGE_COLS]


def save_edges(layer: str, e: pd.DataFrame) -> Path:
    graph_dir.mkdir(parents=True, exist_ok=True)
    p = edges_path(layer)
    normalize(e).assign(layer=layer).to_csv(p, index=False)
    return p


def load_edges(layers: Optional[Iterable[str]] = None) -> pd.DataFrame:
    layers = list(layers) if layers is not None else sorted(VIA_LAYERS | DIRECT_LAYERS)
    frames = []
    for layer in layers:
        p = edges_path(layer)
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        return empty_edges()
    return normalize(pd.concat(frames, ignore_index=True))


def active(e: pd.DataFrame, as_of) -> pd.DataFrame:
    """Edges that were public before `as_of` and not yet expired on it."""
    d = pd.Timestamp(as_of)
    kf = e["known_from"].fillna(pd.Timestamp("1900-01-01"))
    ku = e["known_until"].fillna(pd.Timestamp("2200-01-01"))
    return e[(kf < d) & (ku >= d)]


def _ticker(node: pd.Series) -> pd.Series:
    return node.astype(str).str.slice(2)


def links_as_of(e: pd.DataFrame, as_of, layer: str, tickers: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Stock-to-stock links of one layer valid on `as_of`: columns a, b, weight (both directions, no self links).

    Direct layers: each stored stock->stock edge, made symmetric (a 10-K naming a customer links both ways;
    the relation is kept in the stored edge for later directed tests). Via layers: two stocks sharing a node;
    weight = number of shared nodes (e.g. shared directors)."""
    x = active(e[e["layer"] == layer], as_of)
    if layer == "people":
        x = x[x["relation"].isin(PEOPLE_RELATIONS)]
    keep = set(tickers) if tickers is not None else None
    if x.empty:
        return pd.DataFrame(columns=["a", "b", "weight"])
    if layer in DIRECT_LAYERS:
        x = x[x["src"].str.startswith("T:") & x["dst"].str.startswith("T:")]
        a, b = _ticker(x["src"]), _ticker(x["dst"])
        p = pd.DataFrame({"a": pd.concat([a, b]).values, "b": pd.concat([b, a]).values,
                          "weight": pd.concat([x["weight"], x["weight"]]).values})
        p = p.groupby(["a", "b"], as_index=False)["weight"].max()
    else:
        m = x[x["src"].str.startswith("T:")][["src", "dst"]].drop_duplicates()
        m = m.assign(t=_ticker(m["src"]))
        if layer == "people":   # count companies over every issuer, before narrowing to our universe
            n_co = m.groupby("dst")["t"].nunique()
            m = m[m["dst"].isin(n_co[n_co <= MAX_PERSON_COMPANIES].index)]
        if keep is not None:
            m = m[m["t"].isin(keep)]
        j = m.merge(m, on="dst", suffixes=("_a", "_b"))
        j = j[j["t_a"] != j["t_b"]]
        p = j.groupby(["t_a", "t_b"]).size().reset_index(name="weight").rename(columns={"t_a": "a", "t_b": "b"})
    p = p[p["a"] != p["b"]]
    if keep is not None:
        p = p[p["a"].isin(keep) & p["b"].isin(keep)]
    return p.reset_index(drop=True)


def adjacency(links: pd.DataFrame, tickers: List[str]) -> np.ndarray:
    """links (a, b, weight) -> dense matrix W[i, j] = weight of j as a neighbor of i (rows: tickers order)."""
    n = len(tickers)
    W = np.zeros((n, n))
    if links is None or links.empty:
        return W
    pos = {t: i for i, t in enumerate(tickers)}
    ia = links["a"].map(pos)
    ib = links["b"].map(pos)
    ok = ia.notna() & ib.notna()
    W[ia[ok].astype(int).to_numpy(), ib[ok].astype(int).to_numpy()] = links.loc[ok, "weight"].astype(float).to_numpy()
    np.fill_diagonal(W, 0.0)
    return W


def neighbors(ticker: str, as_of=None, layers: Optional[Iterable[str]] = None, top: int = 10,
              e: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Human view: a stock's neighbors on each stored layer as of a date (default today)."""
    e = load_edges(layers) if e is None else e
    as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now().normalize()
    rows = []
    for layer in (layers or sorted(set(e["layer"].dropna()))):
        p = links_as_of(e, as_of, layer)
        p = p[p["a"] == ticker].sort_values("weight", ascending=False).head(top)
        rows += [{"layer": layer, "neighbor": b, "weight": w} for b, w in zip(p["b"], p["weight"])]
    return pd.DataFrame(rows, columns=["layer", "neighbor", "weight"])


def summary(e: Optional[pd.DataFrame] = None, as_of=None) -> pd.DataFrame:
    """Per layer: stored edges, edges valid on the date, stocks with at least one neighbor."""
    e = load_edges() if e is None else e
    as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now().normalize()
    rows = []
    for layer in sorted(set(e["layer"].dropna())):
        x = e[e["layer"] == layer]
        p = links_as_of(e, as_of, layer)
        rows.append({"layer": layer, "stored_edges": len(x), "valid_edges": len(active(x, as_of)),
                     "stock_links": len(p) // 2, "stocks_linked": p["a"].nunique() if len(p) else 0,
                     "first_known": x["known_from"].min(), "sources": ",".join(sorted(set(x["source"].dropna().astype(str))))})
    return pd.DataFrame(rows)
