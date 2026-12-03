"""Segment weights: does an input work better for small or large stocks, in some sectors, or in some markets?

One global weight per input assumes it works the same everywhere. Often it doesn't (momentum tends to be
stronger in some markets than others, reversal in less liquid names...). This module measures each input
separately inside segments, then shrinks every segment's own number back toward the input's overall number
when the segment has little data, so a handful of lucky weeks can't create a big tilt.

Segments (all free and point-in-time):
  size     terciles of 20-day average dollar volume within that day's universe (small / mid / large).
           Dollar volume stands in for market cap, which has no free point-in-time history.
  sector   GICS sector from the free S&P 500 constituents list (datasets/s-and-p-500-companies on GitHub),
           refreshed weekly. Sectors rarely change, so today's list is used for the past too.
  regime   the market on that day, from SPY alone: trend (close above / below its 200-day average) x
           volatility (20-day realized vol above / below its 1-year median) -> 4 regimes.

For each input f (with its current learned sign s) and each segment g:
  seg_ic     mean daily rank IC inside g (size/sector: only g's stocks that day; regime: days in g),
             over the last TRAIN_MONTHS, stopping before labels that aren't known yet.
  seg_se     its standard error, from non-overlapping weekly blocks. Few weeks or few stocks -> large.
  shrink_w   TAU^2 / (TAU^2 + seg_se^2): how much we trust the segment's own number. A thin or noisy
             segment (a small sector, a rare regime) gets a small weight; a big, steady one a large weight.
  shrunk_ic  global_ic + shrink_w * (seg_ic - global_ic)     (the segment's *own* adjustment shrinks to 0)
  mult       shrunk_ic / global_ic, clipped to [0, MAX_MULT]   (1.0 = no change from the global weight)
  dev_t      (seg_ic - global_ic) / seg_se: is the difference bigger than noise?
  guard      with ~17 segments per input, about one will differ at |t| >= 2 by luck alone. So a tilt is only
             used when |dev_t| clears the same rising bar as everything else (pass_bar(17) ~ 2.5);
             otherwise mult = 1. Shrinkage sets the size of a tilt, the bar decides whether there is one.

The model uses these only for inputs that already PASS the global test, so segments can tilt a working
input but can never let a failing one in through a lucky segment (that would be a multiple-testing trap).
Refreshed monthly (when the inputs are re-checked) -> data/pipeline/segment_weights.csv.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.i_pipeline import paths
from src.i_pipeline.evaluate import EMBARGO, LABEL, block_stats, daily_rank_ic, pass_bar, to_wide

TRAIN_MONTHS = 36
TAU = 0.01              # how far a segment's true IC typically sits from the input's overall IC
MAX_MULT = 2.0
MIN_SEG_NAMES = 8       # a segment needs this many stocks on a day to compute an IC
SIZE_COL = "price.dollar_volume_20d"
SECTOR_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
DIMENSIONS = ("size", "sector", "regime")
COLS = ["feature", "dimension", "segment", "n_blocks", "seg_ic", "seg_se", "global_ic", "shrink_w", "shrunk_ic", "mult",
        "dev_t", "bar_t", "as_of"]


# ---- segment labels ----------------------------------------------------------------------------

def fetch_sectors(max_age_days: int = 7, timeout: int = 30) -> Optional[pd.DataFrame]:
    """Free S&P 500 sector list. Keeps the old file if the download fails."""
    p = paths.sectors_path
    if p.exists() and (pd.Timestamp.now() - pd.Timestamp(p.stat().st_mtime, unit="s")).days < max_age_days:
        return pd.read_csv(p)
    try:
        import requests
        r = requests.get(SECTOR_URL, timeout=timeout, headers={"User-Agent": "Mozilla/5.0 (rtsa research script)"})
        r.raise_for_status()
        import io
        d = pd.read_csv(io.StringIO(r.text))
        sym = next(c for c in d.columns if c.lower() == "symbol")
        sec = next(c for c in d.columns if "sector" in c.lower())
        out = pd.DataFrame({"ticker": d[sym].astype(str).str.replace(".", "-", regex=False).str.upper(), "sector": d[sec]})
        paths.ensure_dirs()
        out.to_csv(p, index=False)
        return out
    except Exception as ex:
        print(f"  segments: sector list download failed ({ex}); {'using the old file' if p.exists() else 'no sectors'}")
        return pd.read_csv(p) if p.exists() else None


def size_buckets(feats: pd.DataFrame) -> pd.DataFrame:
    """date x ticker -> 'small' / 'mid' / 'large' by dollar-volume tercile within each day."""
    if SIZE_COL not in feats.columns:
        return pd.DataFrame()
    w = to_wide(feats, SIZE_COL)
    r = w.rank(axis=1, pct=True)
    out = pd.DataFrame(np.where(r <= 1 / 3, "small", np.where(r <= 2 / 3, "mid", "large")), index=w.index, columns=w.columns)
    return out.where(w.notna())


def regimes(spy_close: pd.Series) -> pd.Series:
    """date -> 'up_calm' / 'up_volatile' / 'down_calm' / 'down_volatile' from SPY's own history (no lookahead)."""
    c = spy_close.sort_index()
    ma = c.rolling(200, min_periods=150).mean()
    trend = np.where(c >= ma, "up", "down")
    vol = c.pct_change(fill_method=None).rolling(20, min_periods=15).std()
    med = vol.rolling(252, min_periods=120).median()
    v = np.where(vol > med, "volatile", "calm")
    out = pd.Series([f"{a}_{b}" for a, b in zip(trend, v)], index=c.index)
    return out.where(med.notna() & ma.notna())


def spy_close() -> pd.Series:
    rows = []
    for chunk in pd.read_csv(paths.prices_path, usecols=["date", "ticker", "close", "adj_close"], chunksize=500_000):
        rows.append(chunk[chunk["ticker"] == "SPY"])
    s = pd.concat(rows)
    s["date"] = pd.to_datetime(s["date"], utc=True).dt.tz_localize(None).dt.normalize()
    s = s.drop_duplicates("date", keep="last").set_index("date").sort_index()
    return pd.to_numeric(s["adj_close"], errors="coerce").fillna(pd.to_numeric(s["close"], errors="coerce"))


def labels_for(feats: pd.DataFrame, sectors: Optional[pd.DataFrame], spy: Optional[pd.Series]) -> Dict[str, object]:
    out: Dict[str, object] = {"size": size_buckets(feats)}
    if sectors is not None and not sectors.empty:
        out["sector"] = dict(zip(sectors["ticker"], sectors["sector"]))
    if spy is not None and len(spy):
        out["regime"] = regimes(spy)
    return out


# ---- measuring -------------------------------------------------------------------------------

def shrink(seg_ic: float, global_ic: float, seg_se: float, tau: float = TAU) -> tuple:
    """(shrink_w, shrunk_ic, mult). A segment's own deviation from the global IC is pulled toward 0 the
    noisier its estimate is (little data -> large seg_se -> small weight); mult is the weight change vs
    the global weight (1 = none)."""
    if seg_se != seg_se or seg_ic != seg_ic or global_ic != global_ic or seg_se <= 0:
        return 0.0, global_ic, 1.0
    w = tau ** 2 / (tau ** 2 + seg_se ** 2)
    s = global_ic + w * (seg_ic - global_ic)
    mult = float(np.clip(s / global_ic, 0.0, MAX_MULT)) if global_ic > 0 else 1.0
    return round(w, 3), s, round(mult, 3)


def segment_table(feats: pd.DataFrame, status: pd.DataFrame, labels: Dict[str, object],
                  features: Optional[List[str]] = None) -> pd.DataFrame:
    """Per (feature, dimension, segment): IC inside the segment, shrunk toward the feature's global IC."""
    feats = feats.copy()
    feats["date"] = pd.to_datetime(feats["date"])
    y = to_wide(feats, LABEL)
    known = y.dropna(how="all").index
    if len(known) <= EMBARGO:
        return pd.DataFrame(columns=COLS)
    end = known[-1]
    start = end - pd.DateOffset(months=TRAIN_MONTHS)
    y = y[(y.index >= start) & (y.index <= end)]
    signs = dict(zip(status["feature"], status["sign"]))
    features = [f for f in (features or list(status["feature"])) if f in feats.columns and signs.get(f)]
    as_of = feats["date"].max().date().isoformat()
    size = labels.get("size")
    size = size.reindex(index=y.index, columns=y.columns) if isinstance(size, pd.DataFrame) and not size.empty else None
    sector = labels.get("sector")
    sec_row = pd.Series([sector.get(t, "Unknown") for t in y.columns], index=y.columns) if sector else None
    regime = labels.get("regime")
    regime = regime.reindex(y.index) if regime is not None else None
    rows = []
    for f in features:
        s = float(signs[f])
        x = to_wide(feats, f).reindex(index=y.index, columns=y.columns)
        g_ic = s * daily_rank_ic(x, y)
        g = block_stats(g_ic)
        gic = g["ic_mean"]
        groups = []
        if size is not None:
            for seg in ("small", "mid", "large"):
                m = size == seg
                groups.append(("size", seg, s * daily_rank_ic(x.where(m), y.where(m), MIN_SEG_NAMES)))
        if sec_row is not None:
            for seg in sorted(sec_row.unique()):
                if seg == "Unknown":   # former members missing from today's list: not a real sector
                    continue
                cols = list(sec_row.index[sec_row == seg])
                groups.append(("sector", seg, s * daily_rank_ic(x[cols], y[cols], MIN_SEG_NAMES)))
        if regime is not None:
            for seg in sorted(regime.dropna().unique()):
                groups.append(("regime", seg, g_ic.where(regime == seg)))
        bar = pass_bar(len(groups))
        for dim, seg, ic in groups:
            st = block_stats(ic.dropna())
            nb = st["n_blocks"]
            se = abs(st["ic_mean"] / st["ic_t"]) if nb >= 2 and st["ic_t"] == st["ic_t"] and st["ic_t"] != 0 else np.nan
            w, sic, mult = shrink(st["ic_mean"], gic, se)
            dev_t = (st["ic_mean"] - gic) / se if se == se and se > 0 else np.nan
            if not (dev_t == dev_t and abs(dev_t) >= bar):
                mult = 1.0   # not distinguishable from luck after the multiple-testing bar: no tilt
            rows.append({"feature": f, "dimension": dim, "segment": seg, "n_blocks": nb, "seg_ic": st["ic_mean"], "seg_se": se,
                         "global_ic": gic, "shrink_w": w, "shrunk_ic": sic, "mult": mult, "dev_t": dev_t,
                         "bar_t": round(bar, 2), "as_of": as_of})
    return pd.DataFrame(rows, columns=COLS)


def refresh(feats: Optional[pd.DataFrame] = None, force: bool = False, features: Optional[List[str]] = None) -> str:
    """Evening step: recompute segment weights once a month (or when forced). Returns a short summary."""
    p = paths.segment_weights_path
    if feats is None:
        from src.i_pipeline.build import load_features
        feats = load_features()
    last = pd.to_datetime(feats["date"]).max()
    if not force and p.exists():
        old = pd.read_csv(p)
        if not old.empty and str(old["as_of"].iloc[0])[:7] == last.strftime("%Y-%m"):
            return f"up to date ({old['as_of'].iloc[0]})"
    if not paths.input_status_path.exists():
        return "no input status yet"
    status = pd.read_csv(paths.input_status_path)
    try:
        spy = spy_close()
    except Exception:
        spy = None
    t = segment_table(feats, status, labels_for(feats, fetch_sectors(), spy), features=features)
    paths.ensure_dirs()
    t.to_csv(p, index=False, float_format="%.5g")
    real = t[t["mult"] != 1.0]
    return f"{t['feature'].nunique()} inputs x {len(t) // max(t['feature'].nunique(), 1)} segments, {len(real)} tilts clear the bar"


# ---- using them (run.daily) --------------------------------------------------------------------

def load_weights() -> pd.DataFrame:
    p = paths.segment_weights_path
    return pd.read_csv(p) if p.exists() else pd.DataFrame(columns=COLS)


def ticker_multipliers(feature: str, today_feats: pd.DataFrame, weights: pd.DataFrame, labels: Dict[str, object],
                       day: pd.Timestamp) -> pd.Series:
    """ticker -> combined segment multiplier for one input tonight: size x sector x regime, clipped to
    [0, MAX_MULT]. Missing segment info -> 1.0 (no tilt)."""
    idx = today_feats.index
    out = pd.Series(1.0, index=idx)
    w = weights[weights["feature"] == feature]
    if w.empty:
        return out
    look = {(r.dimension, r.segment): float(r.mult) for r in w.itertuples()}
    size = labels.get("size")
    if isinstance(size, pd.DataFrame) and day in size.index:
        out *= size.loc[day].reindex(idx).map(lambda s: look.get(("size", s), 1.0)).fillna(1.0)
    sector = labels.get("sector")
    if sector:
        out *= pd.Series([look.get(("sector", sector.get(t, "Unknown")), 1.0) for t in idx], index=idx)
    reg = labels.get("regime")
    if reg is not None and day in reg.index and reg.loc[day] == reg.loc[day]:
        out *= look.get(("regime", reg.loc[day]), 1.0)
    return out.clip(0.0, MAX_MULT)


def tonight_labels(feats: pd.DataFrame) -> Dict[str, object]:
    sectors = pd.read_csv(paths.sectors_path) if paths.sectors_path.exists() else None
    try:
        spy = spy_close()
    except Exception:
        spy = None
    return labels_for(feats, sectors, spy)
