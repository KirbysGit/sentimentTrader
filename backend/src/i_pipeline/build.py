"""Assemble the feature store: one row per (decision date, ticker) with every registered input and the
5-day excess-return label (+ 1- and 2-day research labels). Writes data/pipeline/features.csv.gz and feature_catalog.csv."""
from __future__ import annotations

from typing import List, Optional

import pandas as pd

from . import paths
from .labels import EXTRA_HORIZONS, HORIZON, excess_labels, forward_returns
from .registry import SOURCES, BuildContext, catalog
from .universe import BENCHMARK, TRADABLE, UNIVERSE_MODE
from . import sources  # noqa: F401  (registers sources)


def load_prices(path=None) -> pd.DataFrame:
    p = pd.read_csv(path or paths.prices_path)
    d = pd.to_datetime(p["date"], utc=True).dt.tz_localize(None)
    p["date"] = d.dt.normalize()
    for c in ("open", "high", "low", "close", "adj_close", "volume"):
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p = p.dropna(subset=["close"]).drop_duplicates(["date", "ticker"], keep="last")
    # adjust OHLC by the adj_close/close factor (splits + dividends) so returns are total returns.
    f = (p["adj_close"] / p["close"]).where(p["adj_close"].notna(), 1.0)
    for c in ("open", "high", "low"):
        p[c] = p[c] * f
    p["close"] = p["adj_close"].fillna(p["close"])
    return p


def universe_mode() -> str:
    """'sp500' (point-in-time) when the membership file is on disk, else 'legacy'."""
    if UNIVERSE_MODE == "legacy" or not paths.membership_path.exists():
        return "legacy"
    return "sp500"


def make_context(prices: pd.DataFrame, tickers: Optional[List[str]] = None, start=None) -> BuildContext:
    if tickers is None and universe_mode() == "sp500":
        tickers = sorted(set(prices["ticker"]) - {BENCHMARK})
    tickers = [t for t in (tickers or TRADABLE) if t in set(prices["ticker"])]
    bench = prices[prices["ticker"] == BENCHMARK].set_index("date").sort_index()
    dates = pd.DatetimeIndex(bench.index)
    if start is not None:
        dates = dates[dates >= pd.Timestamp(start)]

    def wide(col, cols=tickers):
        return prices.pivot_table(index="date", columns="ticker", values=col).reindex(index=bench.index, columns=cols)

    ctx = BuildContext(dates=pd.DatetimeIndex(bench.index), tickers=tickers, open=wide("open"), high=wide("high"),
                       low=wide("low"), close=wide("close"), volume=wide("volume"), benchmark=BENCHMARK)
    ctx.extras["benchmark_close"] = bench["close"]
    ctx.extras["benchmark_open"] = bench["open"]
    ctx.extras["start"] = dates[0]
    return ctx


def build_features(prices: Optional[pd.DataFrame] = None, only: Optional[List[str]] = None, save: bool = True,
                   start="2019-01-01", verbose: bool = True, universe: Optional[str] = None,
                   tickers: Optional[List[str]] = None) -> pd.DataFrame:
    """universe=None: the core universe (point-in-time S&P 500, or legacy). universe="smallcap": point-in-time
    Russell 2000 members (src/i_pipeline/smallcap.py), never saved over the core feature store; rows get a
    `tradable` column (price and dollar-volume floors of the discovery sleeve on that day)."""
    paths.ensure_dirs()
    if universe == "smallcap":
        save = False
        if prices is None:
            from . import smallcap
            core = load_prices()
            # benchmarks, plus members whose history is in the core file (e.g. former S&P 500 names: the
            # small-cap downloader skips those on purpose)
            core = core[core["ticker"].isin({BENCHMARK, "IWM"} | set(smallcap.symbols_since(str(start))))]
            sc = smallcap.load_prices(start=str((pd.Timestamp(start) - pd.Timedelta(days=200)).date()))
            prices = pd.concat([core, sc], ignore_index=True)
        if tickers is None:
            tickers = sorted(set(prices["ticker"]) - {BENCHMARK, "IWM"})
    prices = load_prices() if prices is None else prices
    ctx = make_context(prices, tickers=tickers)

    # price first: other sources reuse its beta / vol.
    order = ["price"] + [n for n in SOURCES if n != "price"]
    frames = []
    for name in order:
        if only and name not in only and name != "price":
            continue
        src = SOURCES[name]()
        if not src.available(ctx):
            if verbose:
                print(f"  source {name:9s} skipped (no data on disk yet)")
            continue
        df = src.build(ctx)
        if df is None or df.empty:
            if verbose:
                print(f"  source {name:9s} produced no rows")
            continue
        frames.append(df.set_index(["date", "ticker"]))
        if verbose:
            feats = [c for c in df.columns if c not in ("date", "ticker")]
            cov = df[feats].notna().mean().mean()
            print(f"  source {name:9s} {len(feats):2d} features, avg non-missing {cov:.0%}")

    feats = pd.concat(frames, axis=1)

    lab = excess_labels(ctx.open, ctx.extras["benchmark_open"], HORIZON)
    fwd = forward_returns(ctx.open, HORIZON)
    lab_cols = {
        "y_excess_5d": lab.reindex(index=ctx.dates, columns=ctx.tickers).to_numpy().ravel(),
        "y_fwd_5d": fwd.reindex(index=ctx.dates, columns=ctx.tickers).to_numpy().ravel(),
    }
    for h in EXTRA_HORIZONS:
        lh = excess_labels(ctx.open, ctx.extras["benchmark_open"], h)
        lab_cols[f"y_excess_{h}d"] = lh.reindex(index=ctx.dates, columns=ctx.tickers).to_numpy().ravel()
    labels = pd.DataFrame(lab_cols, index=pd.MultiIndex.from_product([ctx.dates, ctx.tickers], names=["date", "ticker"]))
    out = feats.join(labels, how="left").reset_index()
    out = out[out["date"] >= pd.Timestamp(start)]
    # drop rows where the ticker didn't trade yet (no close).
    has_px = ctx.close.reindex(index=ctx.dates, columns=ctx.tickers).notna().to_numpy().ravel()
    keep = pd.Series(has_px, index=pd.MultiIndex.from_product([ctx.dates, ctx.tickers])).reindex(
        pd.MultiIndex.from_frame(out[["date", "ticker"]])).to_numpy()
    out = out[keep].reset_index(drop=True)

    mode = "smallcap" if universe == "smallcap" else universe_mode()
    if mode == "smallcap":
        from . import smallcap
        mask = smallcap.membership_mask(ctx.dates, set(ctx.tickers))
        m = mask.stack()
        m = m[m]
        member_idx = pd.MultiIndex.from_tuples(list(m.index), names=["date", "ticker"])
        out = out[pd.MultiIndex.from_frame(out[["date", "ticker"]]).isin(member_idx)].reset_index(drop=True)
        trad = smallcap.tradable_mask(prices[prices["ticker"].isin(set(ctx.tickers))]).stack()
        trad = trad[trad]
        out["tradable"] = pd.MultiIndex.from_frame(out[["date", "ticker"]]).isin(
            pd.MultiIndex.from_tuples(list(trad.index), names=["date", "ticker"]))
    elif mode == "sp500":
        # point-in-time universe: keep (D, ticker) only if the stock was an S&P 500 member on D.
        # features were computed on full price histories first (rolling windows need the past anyway).
        from .membership import membership_mask
        mask = membership_mask(ctx.dates, set(ctx.tickers))
        m = mask.stack()
        m = m[m]
        member_idx = pd.MultiIndex.from_tuples(list(m.index), names=["date", "ticker"])
        keep = pd.MultiIndex.from_frame(out[["date", "ticker"]]).isin(member_idx)
        out = out[keep].reset_index(drop=True)
    if verbose:
        print(f"  universe: {mode} ({out.groupby('date')['ticker'].nunique().median():.0f} names on a typical day)")

    if save:
        out.to_csv(paths.features_path, index=False, float_format="%.6g")
        catalog().to_csv(paths.feature_catalog_path, index=False)
        if verbose:
            print(f"  wrote {paths.features_path.name}: {len(out):,} rows x {out.shape[1]} cols, "
                  f"{out['date'].min().date()} -> {out['date'].max().date()}")
    return out


def load_features() -> pd.DataFrame:
    f = pd.read_csv(paths.features_path, parse_dates=["date"])
    return f
